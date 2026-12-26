"""SM121 (GB10, 48-SM) wave-packed g_steps=4 mHC tuning defaults, reachability, and GPU parity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.norm import mhc
from b12x.norm.mhc import _ops as mhc_ops
from b12x.norm.mhc import _tuning
from b12x.norm.mhc._tuning import MhcConfig, MhcQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping, PreparationSession
from b12x.preparation.types import require_prepared
from b12x.testing.mhc import make_inputs, post_reference, pre_reference

from ..conftest import require_b12x
from ._mhc import bind, prepare
from .test_mhc_lagged import _lagged_reference

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "B300")
_SM89 = DeviceIdentity("nvidia", (8, 9), 128, "L40S")


def _query(
    *,
    tokens: int,
    hidden: int,
    lagged_mix: bool = True,
    operation: str = "post_pre",
    has_norm_weight: bool = True,
    norm_weight_dtype: str = "bfloat16",
    effort: str = "default",
    pin: bool | None = None,
) -> MhcQuery:
    controls = {"B12X_AUTOTUNE_EFFORT": effort}
    if pin is not None:
        controls["B12X_MHC_PREFILL_TF32_MMA"] = "1" if pin else "0"
    return MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=hidden,
        split_k=hidden // 64,
        operation=operation,
        expanded_residual=(operation == "pre"),
        has_norm_weight=has_norm_weight,
        norm_weight_dtype=norm_weight_dtype,
        lagged_mix=lagged_mix,
        rms_eps=1e-6,
        norm_eps=1e-6 if has_norm_weight else 0.0,
        smem_limit=99 << 10,
        controls=FrozenMapping(controls),
    )


def _fused_m64(k_splits: int) -> MhcConfig:
    return MhcConfig(
        backend="tf32_fused",
        projection_tile_m=64,
        projection_tile_n=24,
        projection_tile_k=128,
        projection_num_stages=2,
        projection_num_m_warps=4,
        projection_num_n_warps=3,
        projection_k_splits=k_splits,
        lagged_prepare=False,
        partials_per_cta=4,
    )


def _native_default() -> MhcConfig:
    return MhcConfig(
        backend="native",
        projection_tile_m=16,
        projection_tile_n=8,
        projection_tile_k=256,
        projection_num_stages=1,
        projection_num_m_warps=1,
        projection_num_n_warps=1,
        projection_k_splits=1,
        lagged_prepare=False,
        partials_per_cta=4,
    )


def _require_sm121() -> torch.device:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 (GB10) hardware required")
    return device


def test_candidate_contract_version():
    assert TUNING.candidate_contract_version == 48


@pytest.mark.parametrize(
    ("hidden", "tokens", "expected_ks"),
    [
        # H=4096 (total_steps=128, g4_units=32 -> g4_splits=(4, 8, 16, 32))
        (4096, 1, 32),
        (4096, 7, 32),
        (4096, 8, 32),
        (4096, 16, 32),
        (4096, 32, 32),
        (4096, 63, 32),
        (4096, 64, 32),
        (4096, 65, 16),
        (4096, 96, 16),
        (4096, 128, 16),
        (4096, 192, 16),
        (4096, 193, 8),
        (4096, 256, 8),
        (4096, 384, 8),
        (4096, 385, 4),
        (4096, 512, 4),
        (4096, 768, 4),
        (4096, 769, 8),
        (4096, 1024, 8),
        (4096, 4096, 8),
        # H=5120 (total_steps=160, g4_units=40 -> g4_splits=(4, 5, 8, 10, 20, 40))
        (5120, 1, 40),
        (5120, 7, 40),
        (5120, 8, 40),
        (5120, 16, 40),
        (5120, 48, 40),
        (5120, 64, 40),
        (5120, 65, 20),
        (5120, 128, 20),
        (5120, 129, 10),
        (5120, 256, 10),
        (5120, 257, 8),
        (5120, 384, 8),
        (5120, 385, 5),
        (5120, 512, 5),
        (5120, 576, 5),
        (5120, 577, 4),
        (5120, 768, 4),
        (5120, 769, 8),
        (5120, 1024, 8),
        (5120, 4096, 8),
        # H=7168 (total_steps=224, g4_units=56 -> g4_splits=(4, 7, 8, 14, 28, 56))
        (7168, 1, 28),
        (7168, 7, 28),
        (7168, 8, 28),
        (7168, 32, 28),
        (7168, 64, 28),
        (7168, 65, 14),
        (7168, 128, 14),
        (7168, 192, 14),
        (7168, 193, 8),
        (7168, 256, 8),
        (7168, 384, 8),
        (7168, 385, 4),
        (7168, 512, 4),
        (7168, 768, 4),
        (7168, 769, 8),
        (7168, 1024, 8),
        (7168, 4096, 8),
    ],
)
@pytest.mark.parametrize("operation", ["post_pre", "pre"])
@pytest.mark.parametrize("has_norm_weight", [True, False])
def test_sm121_lagged_wave_packed_defaults(
    hidden, tokens, expected_ks, operation, has_norm_weight
):
    q = _query(
        tokens=tokens,
        hidden=hidden,
        lagged_mix=True,
        operation=operation,
        has_norm_weight=has_norm_weight,
    )
    assert TUNING.default_config(q, _SM121) == _fused_m64(expected_ks)


@pytest.mark.parametrize(
    ("hidden", "tokens", "expected"),
    [
        (4096, 1, _native_default()),
        (4096, 4, _native_default()),
        (4096, 7, _native_default()),
        (4096, 8, _fused_m64(32)),
        (4096, 64, _fused_m64(32)),
        (4096, 96, _fused_m64(16)),
        (4096, 512, _fused_m64(4)),
        (4096, 1024, _fused_m64(8)),
        (5120, 1, _native_default()),
        (5120, 4, _native_default()),
        (5120, 7, _native_default()),
        (5120, 8, _fused_m64(40)),
        (5120, 64, _fused_m64(40)),
        (5120, 128, _fused_m64(20)),
        (5120, 256, _fused_m64(10)),
        (5120, 512, _fused_m64(5)),
        (5120, 768, _fused_m64(4)),
        (5120, 769, _fused_m64(8)),
        (7168, 1, _native_default()),
        (7168, 7, _native_default()),
        (7168, 8, _fused_m64(28)),
        (7168, 64, _fused_m64(28)),
        (7168, 128, _fused_m64(14)),
        (7168, 256, _fused_m64(8)),
        (7168, 512, _fused_m64(4)),
        (7168, 1024, _fused_m64(8)),
    ],
)
@pytest.mark.parametrize("norm_weight_dtype", ["bfloat16", "float32"])
def test_sm121_nonlagged_defaults_and_norm_dtypes(
    hidden, tokens, expected, norm_weight_dtype
):
    q = _query(
        tokens=tokens,
        hidden=hidden,
        lagged_mix=False,
        norm_weight_dtype=norm_weight_dtype,
    )
    assert TUNING.default_config(q, _SM121) == expected


def test_sm121_controls_and_defensive_sm_count():
    # Explicit TF32 pins bypass SM121 fused defaults.
    assert (
        TUNING.default_config(_query(tokens=64, hidden=5120, pin=False), _SM121).backend
        == "native"
    )
    assert (
        TUNING.default_config(_query(tokens=64, hidden=5120, pin=True), _SM121).backend
        == "tf32_tma"
    )

    # Defensive sm_count handling: missing, zero, bool, or varied SM counts stay valid and reachable.
    q = _query(tokens=64, hidden=7168, lagged_mix=True)
    for bad_dev in (
        SimpleNamespace(compute_capability=(12, 1)),
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
        SimpleNamespace(compute_capability=(12, 1), sm_count=True),
    ):
        cfg = TUNING.default_config(q, bad_dev)
        assert cfg == _fused_m64(8)
        TUNING.validate_config(q, cfg, bad_dev)

    sm121_16 = DeviceIdentity("nvidia", (12, 1), 16, "synthetic SM121-16")
    sm121_64 = DeviceIdentity("nvidia", (12, 1), 64, "synthetic SM121-64")
    assert TUNING.default_config(q, sm121_16) == _fused_m64(14)
    assert TUNING.default_config(q, sm121_64) == _fused_m64(56)
    for dev in (sm121_16, sm121_64):
        cfg = TUNING.default_config(q, dev)
        assert cfg in {c for _, c in TUNING.choices(q, dev)}


@pytest.mark.parametrize("device", [_SM120, _SM103, _SM89, None])
def test_non_sm121_defaults_and_choices_unchanged(device):
    # Non-lagged decode stays native below M=52 and never exposes tf32_fused below M=52.
    for tokens in (4, 8, 12, 32, 48):
        q = _query(tokens=tokens, hidden=5120, lagged_mix=False)
        assert TUNING.default_config(q, device) == _native_default()
        assert "tf32_fused" not in {c.backend for _, c in TUNING.choices(q, device)}

    # Non-lagged M=64 keeps tile_m=16, k_splits=total_steps and does not expose tile_m=64 or g4 k_splits.
    q64 = _query(tokens=64, hidden=5120, lagged_mix=False)
    assert TUNING.default_config(q64, device) == MhcConfig(
        backend="tf32_fused",
        projection_tile_m=16,
        projection_tile_n=24,
        projection_tile_k=128,
        projection_num_stages=1,
        projection_num_m_warps=1,
        projection_num_n_warps=3,
        projection_k_splits=160,
    )
    fused_64 = [c for _, c in TUNING.choices(q64, device) if c.backend == "tf32_fused"]
    assert {c.projection_tile_m for c in fused_64} == {16}
    assert {c.projection_k_splits for c in fused_64} == {160}

    # Lagged M=512 keeps tf32_tma on non-SM121 targets.
    q512_lag = _query(tokens=512, hidden=5120, lagged_mix=True)
    assert TUNING.default_config(q512_lag, device).backend == "tf32_tma"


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


def test_sm121_autotuner_reachability_and_cpu_fuzz_sweep():
    expected_g4 = {
        4096: {4, 8, 16, 32},
        5120: {4, 5, 8, 10, 20, 40},
        7168: {4, 7, 8, 14, 28, 56},
    }
    for hidden in (4096, 5120, 7168):
        total_steps = hidden // 32
        for tokens in (
            1,
            3,
            4,
            7,
            8,
            12,
            16,
            32,
            64,
            65,
            128,
            256,
            384,
            512,
            768,
            769,
            1024,
            2048,
        ):
            for lagged_mix in (False, True):
                for operation in ("post_pre", "pre"):
                    for has_norm in (True, False):
                        for effort in ("off", "default", "audit"):
                            q = _query(
                                tokens=tokens,
                                hidden=hidden,
                                lagged_mix=lagged_mix,
                                operation=operation,
                                has_norm_weight=has_norm,
                                effort=effort,
                            )
                            cfg = TUNING.default_config(q, _SM121)
                            TUNING.validate_config(q, cfg, _SM121)
                            if effort == "off":
                                conf = TUNING.configure(q, device=_SM121)
                                [(choice, yielded)] = list(TUNING.iterate(conf))
                                assert yielded == cfg
                                assert TUNING.lower(q, _SM121, choice) == cfg
                            else:
                                space = TUNING.parameter_space(q, _SM121)
                                space.validate(_assignment(cfg))
                                if lagged_mix or tokens >= 4:
                                    knobs = {k.name: set(k.values) for k in space.knobs}
                                    assert "tf32_fused" in knobs["backend"]
                                    assert knobs["fused_tile_m"] == {16, 32, 64}
                                    assert knobs["fused_res_cs_store"] == {-1, 0, 1}
                                    assert knobs["fused_k_splits"] == set(
                                        _tuning._fused_k_splits_legal_values(
                                            total_steps
                                        )
                                    )
                                    assert (
                                        expected_g4[hidden] <= knobs["fused_k_splits"]
                                    )
                                    assert total_steps in knobs["fused_k_splits"]
                                if (
                                    effort == "default"
                                    and operation == "post_pre"
                                    and has_norm
                                ):
                                    choices = [c for _, c in TUNING.choices(q, _SM121)]
                                    assert cfg in choices


def _base_sm121_config(query: MhcQuery) -> MhcConfig:
    """Exact pre-change SM121 default config (for live GPU parity comparisons)."""
    total_steps = query.hidden_size // 32
    if not query.lagged_mix and query.max_tokens < 12:
        return _native_default()
    if query.max_tokens >= 256 and total_steps % 8 == 0:
        return _tuning._fused_config(query, tile_m=64, k_splits=8)
    if query.max_tokens >= 64:
        tile_m = 64 if query.max_tokens >= 128 else 32
        default_ks = 10 if total_steps % 10 == 0 else 16
        return _tuning._fused_config(query, tile_m=tile_m, k_splits=default_ks)
    return _tuning._fused_config(query, tile_m=16, k_splits=total_steps)


@pytest.mark.parametrize(
    ("hidden", "phase", "lagged_mix", "rows", "expected_ks"),
    [
        (4096, "post_pre", True, 1, 32),
        (4096, "post_pre", False, 8, 32),
        (4096, "post_pre", True, 33, 32),
        (4096, "post_pre", True, 512, 4),
        (5120, "post_pre", True, 17, 40),
        (5120, "post_pre", False, 8, 40),
        (5120, "post_pre", True, 64, 40),
        (5120, "post_pre", False, 128, 20),
        (5120, "post_pre", True, 512, 5),
        (5120, "pre", True, 16, 40),
        (7168, "post_pre", True, 1, 28),
        (7168, "post_pre", False, 8, 28),
        (7168, "post_pre", True, 65, 14),
        (7168, "post_pre", True, 512, 4),
        (7168, "pre", False, 32, 28),
    ],
)
def test_sm121_live_plan_parity_against_fp32_and_base_override(
    hidden, phase, lagged_mix, rows, expected_ks
):
    device = _require_sm121()
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9411, device=device
    )
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        norm_weight=norm,
        norm_eps=1e-6,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    if lagged_mix:
        options["pre_mix"] = incoming
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    run = getattr(mhc, "run_" + phase)
    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        # Live unmocked default plan
        default_plan = prepare(session, phase, args, options)
        assert default_plan.prepared.selection.config == _fused_m64(expected_ks)
        state = require_prepared(default_plan, "norm.mhc")
        assert mhc.supports_inplace_post_pre(state) is True
        if lagged_mix:
            assert mhc.supports_fused_finalize_mxfp8(state) is True

        # Exact base config via override
        base_cfg = _base_sm121_config(default_plan.query)
        base_decl = mhc.plan(
            mhc.Caps(device=device, max_tokens=rows, hidden_size=hidden),
            invocation=FrozenMapping(
                {
                    "operation": phase,
                    "output_mode": "provided",
                    "expanded_residual": phase == "pre",
                    "lagged_mix": lagged_mix,
                    "has_norm_weight": True,
                    "norm_weight_dtype": "bfloat16",
                    "has_fn_bf16": False,
                    "rms_eps": 1e-6,
                    "hc_eps": 1e-6,
                    "sinkhorn_iters": 20,
                    "norm_eps": 1e-6,
                }
            ),
            override=base_cfg,
        )
        base_plan = prepare(session, phase, args, options, plan=base_decl)
        session.freeze()

        pre_def = torch.full_like(incoming, float("nan")) if lagged_mix else None
        pre_base = torch.full_like(incoming, float("nan")) if lagged_mix else None
        b_def = bind(default_plan, pre_out=pre_def)
        b_base = bind(base_plan, pre_out=pre_base)

        # Poison scratch and outputs with NaN/0xFF before execution
        for b in (b_def, b_base):
            b.partials.fill_(float("nan"))
            b.out.fill_(float("nan"))
            b.y.fill_(float("nan"))
            b.post_buffer.fill_(float("nan"))
            b.comb_buffer.fill_(float("nan"))

        actual_def = run(*args, binding=b_def, **options)
        actual_base = run(*args, binding=b_base, **options)
        torch.cuda.synchronize(device)

        # Independent FP32 reference check + parity against base override
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual_def[0], expected_residual, rtol=0, atol=8e-3)
        torch.testing.assert_close(actual_def[0], actual_base[0], rtol=0, atol=8e-3)
        if lagged_mix:
            post_ref, comb_ref, y_ref, pre_ref = _lagged_reference(
                actual_def[0], fn, scale, bias, incoming, norm
            )
            for got, ref in (
                (actual_def[1], post_ref),
                (actual_def[2], comb_ref),
                (pre_def, pre_ref),
            ):
                torch.testing.assert_close(got, ref, rtol=2e-5, atol=4e-5)
            torch.testing.assert_close(actual_def[3], y_ref, rtol=1e-2, atol=8e-3)
            torch.testing.assert_close(
                actual_def[3], actual_base[3], rtol=1e-2, atol=8e-3
            )
        else:
            mixed, post_ref, comb_ref = pre_reference(
                actual_def[0],
                fn,
                scale,
                bias,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
            for got, ref in ((actual_def[1], post_ref), (actual_def[2], comb_ref)):
                torch.testing.assert_close(got, ref, rtol=2e-5, atol=4e-5)
            inv_rms = torch.rsqrt(
                mixed.float().square().mean(dim=-1, keepdim=True) + 1e-6
            )
            y_ref = (mixed.float() * inv_rms * norm.float()).to(torch.bfloat16)
            torch.testing.assert_close(actual_def[3], y_ref, rtol=1e-2, atol=8e-3)
            torch.testing.assert_close(
                actual_def[3], actual_base[3], rtol=1e-2, atol=8e-3
            )

        # Frozen CUDAGraph replay under live-mutated inputs with NaN-refilled outputs
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual_graph = run(*args, binding=b_def, **options)
        for scale_factor in (0.75, 1.25):
            residual.mul_(scale_factor)
            if phase == "post_pre":
                x.mul_(scale_factor)
            b_def.partials.fill_(float("nan"))
            b_def.out.fill_(float("nan"))
            b_def.y.fill_(float("nan"))
            b_def.post_buffer.fill_(float("nan"))
            b_def.comb_buffer.fill_(float("nan"))
            if pre_def is not None:
                pre_def.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            exp_res = (
                residual
                if phase == "pre"
                else post_reference(x, residual, prev_post, prev_comb)
            )
            torch.testing.assert_close(actual_graph[0], exp_res, rtol=0, atol=8e-3)
            if lagged_mix:
                post_ref, comb_ref, y_ref, pre_ref = _lagged_reference(
                    actual_graph[0], fn, scale, bias, incoming, norm
                )
                torch.testing.assert_close(
                    actual_graph[1], post_ref, rtol=2e-5, atol=4e-5
                )
                torch.testing.assert_close(
                    actual_graph[2], comb_ref, rtol=2e-5, atol=4e-5
                )
                torch.testing.assert_close(pre_def, pre_ref, rtol=2e-5, atol=4e-5)
                torch.testing.assert_close(actual_graph[3], y_ref, rtol=1e-2, atol=8e-3)
            else:
                mixed, post_ref, comb_ref = pre_reference(
                    actual_graph[0],
                    fn,
                    scale,
                    bias,
                    rms_eps=1e-6,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                )
                torch.testing.assert_close(
                    actual_graph[1], post_ref, rtol=2e-5, atol=4e-5
                )
                torch.testing.assert_close(
                    actual_graph[2], comb_ref, rtol=2e-5, atol=4e-5
                )
                inv_rms = torch.rsqrt(
                    mixed.float().square().mean(dim=-1, keepdim=True) + 1e-6
                )
                y_ref = (mixed.float() * inv_rms * norm.float()).to(torch.bfloat16)
                torch.testing.assert_close(actual_graph[3], y_ref, rtol=1e-2, atol=8e-3)


@pytest.mark.parametrize(
    ("hidden", "rows", "expected_ks"),
    [
        (5120, 16, 40),
        (5120, 64, 40),
        (5120, 512, 5),
        (7168, 16, 28),
        (7168, 512, 4),
    ],
)
def test_sm121_default_plan_fused_finalize_mxfp8_parity(hidden, rows, expected_ks):
    device = _require_sm121()
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9427, device=device
    )
    incoming = (
        torch.tensor([0.5, 0.25, 0.15, 0.1], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        norm_weight=norm,
        norm_eps=1e-6,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        pre_mix=incoming,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        x,
        residual,
        prev_post.contiguous(),
        prev_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        plan = prepare(session, "post_pre", args, options)
        assert plan.prepared.selection.config == _fused_m64(expected_ks)
        state = require_prepared(plan, "norm.mhc")
        assert mhc.supports_inplace_post_pre(state) is True
        assert mhc.supports_fused_finalize_mxfp8(state) is True
        session.freeze()

        pre_mx = torch.full_like(incoming, float("nan"))
        binding = bind(plan, pre_out=pre_mx)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        binding.post_buffer.fill_(float("nan"))
        binding.comb_buffer.fill_(float("nan"))
        res_mx = residual.clone()
        fp8_vals = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        scale_mma_bytes = ((rows + 127) // 128) * (((hidden // 32) + 3) // 4) * 512
        fp8_scale_mma = torch.full(
            (scale_mma_bytes,), 0xFF, dtype=torch.uint8, device=device
        )

        mhc_ops.post_pre_lagged_inplace_mxfp8(
            x,
            res_mx,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
            None,
            incoming,
            norm,
            binding.partials,
            binding.y,
            binding.post_buffer,
            binding.comb_buffer,
            pre_mx,
            fp8_vals,
            fp8_scale_mma,
            True,
            1e-4,
            plan.handle,
            rows,
            1e-6,
            1e-6,
            20,
            1e-6,
        )
        torch.cuda.synchronize(device)
        exp_res = post_reference(x, residual, prev_post, prev_comb)
        post_ref, comb_ref, y_ref, pre_ref = _lagged_reference(
            res_mx, fn, scale, bias, incoming, norm
        )
        torch.testing.assert_close(res_mx, exp_res, rtol=0, atol=8e-3)
        torch.testing.assert_close(binding.y[:rows], y_ref, rtol=1e-2, atol=8e-3)
        torch.testing.assert_close(
            binding.post_buffer[:rows], post_ref, rtol=2e-5, atol=4e-5
        )
        torch.testing.assert_close(
            binding.comb_buffer[:rows], comb_ref, rtol=2e-5, atol=4e-5
        )
        torch.testing.assert_close(pre_mx, pre_ref, rtol=2e-5, atol=4e-5)
        assert torch.isfinite(fp8_vals.float()).all()


@pytest.mark.parametrize("tokens", (8, 16))
@pytest.mark.parametrize("effort", ("off", "default", "audit"))
def test_explicit_decode_controls_preserve_native_route_on_sm121(
    tokens: int, effort: str
) -> None:
    from b12x.norm.mhc._preparation import _lower_native

    # Explicit B12X_MHC_DECODE_SPLITS + B12X_MHC_DECODE_TILE_N keep the native decode route.
    q_both = MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=False,
        lagged_mix=False,
        smem_limit=101376,
        controls=FrozenMapping(
            {
                "B12X_AUTOTUNE_EFFORT": effort,
                "B12X_MHC_DECODE_SPLITS": "4",
                "B12X_MHC_DECODE_TILE_N": "3",
            }
        ),
    )
    cfg = TUNING.default_config(q_both, _SM121)
    assert cfg.backend == "native"
    TUNING.validate_config(q_both, cfg, _SM121)
    choices = [c for _, c in TUNING.choices(q_both, _SM121)]
    assert cfg in choices
    assert all(c.backend == "native" for c in choices)
    launch = _lower_native(q_both, cfg, SimpleNamespace(identity=_SM121))
    assert launch.route == "decode"
    assert launch.source_splits == 4
    assert launch.decode_tile_n == 3

    # Explicit B12X_MHC_DECODE_TILE_N alone also preserves native decode and overrides tile_n.
    q_tile_only = MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=False,
        lagged_mix=False,
        smem_limit=101376,
        controls=FrozenMapping(
            {
                "B12X_AUTOTUNE_EFFORT": effort,
                "B12X_MHC_DECODE_TILE_N": "3",
            }
        ),
    )
    cfg_tile = TUNING.default_config(q_tile_only, _SM121)
    assert cfg_tile.backend == "native"
    launch_tile = _lower_native(q_tile_only, cfg_tile, SimpleNamespace(identity=_SM121))
    assert launch_tile.route == "decode"
    assert launch_tile.source_splits == (8 if tokens >= 10 else 4)
    assert launch_tile.decode_tile_n == 3

    # Without explicit decode controls, SM121 retains tf32_fused promotion.
    q_default = MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=False,
        lagged_mix=False,
        smem_limit=101376,
        controls=FrozenMapping({"B12X_AUTOTUNE_EFFORT": effort}),
    )
    assert TUNING.default_config(q_default, _SM121).backend == "tf32_fused"


@pytest.mark.parametrize(
    ("tokens", "splits", "expect_bf16x2"),
    [(8, 4, False), (16, 4, True), (16, 16, False)],
)
def test_explicit_decode_controls_live_execution_parity_on_sm121(
    tokens: int, splits: int, expect_bf16x2: bool, monkeypatch
) -> None:
    from b12x.norm.mhc._preparation import _lower_native

    device = _require_sm121()
    hidden = 4096
    residual, x, fn, scale, bias = make_inputs(
        tokens=tokens, hidden_size=hidden, seed=1400 + tokens, device=device
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        x,
        residual,
        prev_post.contiguous(),
        prev_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    options = dict(
        norm_weight=None,
        norm_eps=0.0,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    with monkeypatch.context() as controls:
        controls.setenv("B12X_AUTOTUNE_EFFORT", "off")
        controls.setenv("B12X_MHC_DECODE_SPLITS", str(splits))
        controls.setenv("B12X_MHC_DECODE_TILE_N", "3")
        with PreparationSession(
            device=device, autotune=False, compile_workers=4
        ) as session:
            plan = prepare(session, "post_pre", args, options)
            cfg = plan.prepared.selection.config
            assert cfg.backend == "native"
            launch = _lower_native(plan.query, cfg, plan.prepared.device)
            assert launch.route == "decode"
            assert launch.source_splits == splits
            assert launch.decode_tile_n == 3
            assert launch.decode_bf16x2 is expect_bf16x2
            session.freeze()

            binding = bind(plan)
            binding.y.fill_(float("nan"))
            binding.post_buffer.fill_(float("nan"))
            binding.comb_buffer.fill_(float("nan"))
            next_residual, next_post, next_comb, y = mhc.run_post_pre(
                *args, binding=binding, **options
            )
            torch.cuda.synchronize(device)
            ref_next_res = post_reference(
                x, residual, prev_post.contiguous(), prev_comb.contiguous()
            )
            ref_y, ref_post, ref_comb = pre_reference(
                ref_next_res,
                fn,
                scale,
                bias,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
            assert torch.isfinite(y).all()
            assert torch.isfinite(next_residual).all()
            torch.testing.assert_close(
                next_residual.float(), ref_next_res.float(), atol=5e-2, rtol=2e-2
            )
            torch.testing.assert_close(y.float(), ref_y.float(), atol=5e-2, rtol=2e-2)
            torch.testing.assert_close(
                next_post.float(), ref_post.float(), atol=2e-2, rtol=2e-2
            )
            torch.testing.assert_close(
                next_comb.float(), ref_comb.float(), atol=2e-2, rtol=2e-2
            )


def test_explicit_decode_controls_preserve_decode_route_lagged_and_m96_cpu() -> None:
    """Explicit decode controls keep lagged_prepare=False on lagged_mix=True M=8 and route=decode on has_norm_weight=True M=96."""
    from dataclasses import replace
    from types import SimpleNamespace

    from b12x.norm.mhc._preparation import _lower_native
    from b12x.norm.mhc._tuning import TUNING, MhcQuery

    fake_dev = SimpleNamespace(identity=_SM121)
    pinned_controls = FrozenMapping(
        {
            "B12X_MHC_DECODE_SPLITS": "4",
            "B12X_MHC_DECODE_TILE_N": "3",
        }
    )

    # Case 1: lagged_mix=True, M=8, H=4096 -> every candidate has lagged_prepare=False and lowers to decode (4, 3).
    for effort in ("off", "default", "audit"):
        q_lag = MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=8,
            hidden_size=4096,
            split_k=64,
            lagged_mix=True,
            has_norm_weight=False,
            smem_limit=101376,
            controls=FrozenMapping(
                {
                    **dict(pinned_controls),
                    "B12X_AUTOTUNE_EFFORT": effort,
                }
            ),
        )
        cfg_lag = TUNING.default_config(q_lag, _SM121)
        assert cfg_lag.backend == "native"
        assert cfg_lag.lagged_prepare is False
        TUNING.validate_config(q_lag, cfg_lag, _SM121)
        with pytest.raises(ValueError, match="lagged_prepare=False"):
            TUNING.validate_config(q_lag, replace(cfg_lag, lagged_prepare=True), _SM121)
        choices_lag = [c for _, c in TUNING.choices(q_lag, _SM121)]
        assert cfg_lag in choices_lag
        assert all(c.backend == "native" and not c.lagged_prepare for c in choices_lag)
        for c in choices_lag:
            launch = _lower_native(q_lag, c, fake_dev)
            assert launch.route == "decode"
            assert launch.source_splits == 4
            assert launch.decode_tile_n == 3

    # Case 2: has_norm_weight=True at M=96 (block_m threshold) and M=384 with
    # has_fn_bf16=True (bf16_tma / bf16_mma threshold) -> native lowering preserves
    # decode (4, 3) ahead of all native prefill routes.
    for max_tokens, has_fn_bf16, extra_controls in (
        (96, False, {}),
        (384, True, {}),
        (384, True, {"B12X_MHC_PREFILL_BF16_TMA": "0"}),
    ):
        for effort in ("off", "default", "audit"):
            q_prefill = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=max_tokens,
                hidden_size=4096,
                split_k=64,
                lagged_mix=False,
                has_norm_weight=True,
                has_fn_bf16=has_fn_bf16,
                smem_limit=101376,
                controls=FrozenMapping(
                    {
                        **dict(pinned_controls),
                        **extra_controls,
                        "B12X_AUTOTUNE_EFFORT": effort,
                    }
                ),
            )
            cfg_prefill = TUNING.default_config(q_prefill, _SM121)
            assert cfg_prefill.backend == "native"
            TUNING.validate_config(q_prefill, cfg_prefill, _SM121)
            choices_prefill = [c for _, c in TUNING.choices(q_prefill, _SM121)]
            assert cfg_prefill in choices_prefill
            for c in choices_prefill:
                launch = _lower_native(q_prefill, c, fake_dev)
                assert launch.route == "decode"
                assert launch.source_splits == 4
                assert launch.decode_tile_n == 3


def test_explicit_decode_controls_zero_splits_and_tile_only_lagged_h5120_cross_arch_cpu() -> (
    None
):
    """DECODE_SPLITS=0 pins native decode across architectures; tile-only DECODE_TILE_N=3 pins only on SM121 H=4096 M>=8."""
    from b12x.norm.mhc._preparation import _lower_native

    control_variants = [
        {"B12X_MHC_DECODE_SPLITS": "0"},
        {"B12X_MHC_DECODE_TILE_N": "3"},
        {"B12X_MHC_DECODE_SPLITS": "0", "B12X_MHC_DECODE_TILE_N": "3"},
    ]
    shapes = (
        (5120, 80, 8),
        (4096, 64, 4),
        (4096, 64, 8),
    )
    for dev in (_SM121, _SM120, _SM103, None):
        fake_dev = SimpleNamespace(identity=dev) if dev is not None else None
        for hidden_size, split_k, max_tokens in shapes:
            is_sm121_split_n = dev == _SM121 and hidden_size == 4096 and max_tokens >= 8
            for controls in control_variants:
                pins_native_decode = (
                    "B12X_MHC_DECODE_SPLITS" in controls or is_sm121_split_n
                )
                for has_norm in (False, True):
                    for effort in ("off", "default", "audit"):
                        q = MhcQuery(
                            operation="post_pre",
                            dtype="bfloat16",
                            max_tokens=max_tokens,
                            hidden_size=hidden_size,
                            split_k=split_k,
                            lagged_mix=True,
                            has_norm_weight=has_norm,
                            smem_limit=101376,
                            controls=FrozenMapping(
                                {
                                    **controls,
                                    "B12X_AUTOTUNE_EFFORT": effort,
                                }
                            ),
                        )
                        cfg = TUNING.configure(q, device=dev).default
                        choices = [c for _, c in TUNING.choices(q, dev)]
                        assert cfg in choices
                        if effort == "off":
                            assert choices == [cfg]
                        if pins_native_decode:
                            assert cfg.backend == "native"
                            assert cfg.lagged_prepare is False
                            assert all(
                                c.backend == "native" and not c.lagged_prepare
                                for c in choices
                            )
                            if fake_dev is not None:
                                launch = _lower_native(q, cfg, fake_dev)
                                assert launch.route == "decode"
                                if (
                                    is_sm121_split_n
                                    and "B12X_MHC_DECODE_SPLITS" not in controls
                                ):
                                    assert launch.source_splits == 4
                                    assert launch.decode_tile_n == 3
                                else:
                                    assert launch.source_splits == 0
                                    assert launch.decode_tile_n == 0
                        else:
                            q_unpinned = MhcQuery(
                                operation="post_pre",
                                dtype="bfloat16",
                                max_tokens=max_tokens,
                                hidden_size=hidden_size,
                                split_k=split_k,
                                lagged_mix=True,
                                has_norm_weight=has_norm,
                                smem_limit=101376,
                                controls=FrozenMapping(
                                    {"B12X_AUTOTUNE_EFFORT": effort}
                                ),
                            )
                            cfg_unpinned = TUNING.configure(
                                q_unpinned, device=dev
                            ).default
                            choices_unpinned = [
                                c for _, c in TUNING.choices(q_unpinned, dev)
                            ]
                            assert cfg == cfg_unpinned
                            assert choices == choices_unpinned
                            assert cfg.backend == "tf32_fused"


def test_decode_controls_combined_with_tf32_and_bf16_pins_on_lagged_post_pre_cpu() -> (
    None
):
    """B12X_MHC_PREFILL_TF32_MMA and B12X_MHC_PREFILL_BF16_MMA combine consistently with decode controls."""
    from dataclasses import replace

    from b12x.norm.mhc._preparation import _lower_native

    fake_sm121 = SimpleNamespace(identity=_SM121)
    decode_variants = (
        ({"B12X_MHC_DECODE_SPLITS": "4", "B12X_MHC_DECODE_TILE_N": "3"}, 4, 3),
        ({"B12X_MHC_DECODE_SPLITS": "0"}, 0, 0),
        ({"B12X_MHC_DECODE_TILE_N": "3"}, 4, 3),
    )
    # Disabling TF32/BF16 MMA alongside active decode controls still pins lagged_prepare=False.
    for pin_name in ("B12X_MHC_PREFILL_TF32_MMA", "B12X_MHC_PREFILL_BF16_MMA"):
        for decode_controls, want_splits, want_tile in decode_variants:
            for has_norm in (False, True):
                for effort in ("off", "default", "audit"):
                    q = MhcQuery(
                        operation="post_pre",
                        dtype="bfloat16",
                        max_tokens=8,
                        hidden_size=4096,
                        split_k=64,
                        lagged_mix=True,
                        has_norm_weight=has_norm,
                        smem_limit=101376,
                        controls=FrozenMapping(
                            {
                                pin_name: "0",
                                **decode_controls,
                                "B12X_AUTOTUNE_EFFORT": effort,
                            }
                        ),
                    )
                    cfg = TUNING.configure(q, device=_SM121).default
                    assert cfg.backend == "native"
                    assert cfg.lagged_prepare is False
                    with pytest.raises(ValueError, match="lagged_prepare=False"):
                        TUNING.validate_config(
                            q, replace(cfg, lagged_prepare=True), _SM121
                        )
                    choices = [c for _, c in TUNING.choices(q, _SM121)]
                    assert cfg in choices
                    assert all(
                        c.backend == "native" and not c.lagged_prepare for c in choices
                    )
                    launch = _lower_native(q, cfg, fake_sm121)
                    assert launch.route == "decode"
                    assert launch.source_splits == want_splits
                    assert launch.decode_tile_n == want_tile

    # Explicit TF32 pin="1" wins on TF32-eligible queries (has_norm_weight=True)
    # and falls back to pinned native decode when TF32 is ineligible (has_norm_weight=False).
    for decode_controls, want_splits, want_tile in decode_variants:
        for effort in ("off", "default", "audit"):
            q_eligible = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=8,
                hidden_size=4096,
                split_k=64,
                lagged_mix=True,
                has_norm_weight=True,
                smem_limit=101376,
                controls=FrozenMapping(
                    {
                        "B12X_MHC_PREFILL_TF32_MMA": "1",
                        **decode_controls,
                        "B12X_AUTOTUNE_EFFORT": effort,
                    }
                ),
            )
            cfg_el = TUNING.configure(q_eligible, device=_SM121).default
            assert cfg_el.backend == "tf32_tma"
            choices_el = [c for _, c in TUNING.choices(q_eligible, _SM121)]
            assert cfg_el in choices_el
            assert all(c.backend == "tf32_tma" for c in choices_el)
            assert _lower_native(q_eligible, cfg_el, fake_sm121).route == "tf32"

            q_ineligible = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=8,
                hidden_size=4096,
                split_k=64,
                lagged_mix=True,
                has_norm_weight=False,
                smem_limit=101376,
                controls=FrozenMapping(
                    {
                        "B12X_MHC_PREFILL_TF32_MMA": "1",
                        **decode_controls,
                        "B12X_AUTOTUNE_EFFORT": effort,
                    }
                ),
            )
            cfg_in = TUNING.configure(q_ineligible, device=_SM121).default
            assert cfg_in.backend == "native"
            assert cfg_in.lagged_prepare is False
            choices_in = [c for _, c in TUNING.choices(q_ineligible, _SM121)]
            assert cfg_in in choices_in
            assert all(
                c.backend == "native" and not c.lagged_prepare for c in choices_in
            )
            launch_in = _lower_native(q_ineligible, cfg_in, fake_sm121)
            assert launch_in.route == "decode"
            assert launch_in.source_splits == want_splits
            assert launch_in.decode_tile_n == want_tile


def test_decode_tile_n_only_outside_sm121_band_preserves_routes_and_validates_values_cpu() -> (
    None
):
    """DECODE_TILE_N alone outside SM121 H=4096 M>=8 preserves lagged/TF32/prefill routes, while invalid values fail everywhere."""
    from b12x.norm.mhc._preparation import _lower_native

    # Outside SM121 H=4096 M>=8, DECODE_TILE_N="3" alone preserves lagged_prepare=True
    # when TF32 is disabled and preserves native bf16_tma prefill at M=384.
    for dev, hidden_size, split_k, max_tokens in (
        (_SM120, 4096, 64, 8),
        (_SM103, 4096, 64, 8),
        (_SM121, 5120, 80, 8),
        (_SM121, 4096, 64, 4),
    ):
        q_lag = MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            split_k=split_k,
            lagged_mix=True,
            has_norm_weight=False,
            smem_limit=101376,
            controls=FrozenMapping(
                {
                    "B12X_MHC_PREFILL_TF32_MMA": "0",
                    "B12X_MHC_DECODE_TILE_N": "3",
                }
            ),
        )
        cfg_lag = TUNING.configure(q_lag, device=dev).default
        assert cfg_lag.backend == "native"
        assert cfg_lag.lagged_prepare is True
        assert (
            _lower_native(q_lag, cfg_lag, SimpleNamespace(identity=dev)).route
            == "post_pre"
        )

    q_prefill = MhcQuery(
        operation="post_pre",
        dtype="bfloat16",
        max_tokens=384,
        hidden_size=4096,
        split_k=64,
        lagged_mix=False,
        has_norm_weight=True,
        has_fn_bf16=True,
        smem_limit=101376,
        controls=FrozenMapping(
            {
                "B12X_MHC_PREFILL_TF32_MMA": "0",
                "B12X_MHC_DECODE_TILE_N": "3",
            }
        ),
    )
    cfg_prefill = TUNING.configure(q_prefill, device=_SM120).default
    assert cfg_prefill.backend == "native"
    assert (
        _lower_native(q_prefill, cfg_prefill, SimpleNamespace(identity=_SM120)).route
        == "bf16_tma"
    )

    # Malformed B12X_MHC_DECODE_TILE_N fails consistently across all shapes, architectures, and SPLITS=0.
    for bad_val in ("5", "abc", "0", "-3"):
        for dev, hidden_size, split_k, max_tokens, extra in (
            (_SM121, 4096, 64, 8, {}),
            (_SM121, 5120, 80, 8, {}),
            (_SM121, 4096, 64, 4, {}),
            (_SM120, 4096, 64, 8, {}),
            (_SM103, 4096, 64, 8, {}),
            (None, 4096, 64, 8, {}),
            (_SM121, 4096, 64, 8, {"B12X_MHC_DECODE_SPLITS": "0"}),
        ):
            q_bad = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=max_tokens,
                hidden_size=hidden_size,
                split_k=split_k,
                lagged_mix=False,
                has_norm_weight=False,
                smem_limit=101376,
                controls=FrozenMapping(
                    {
                        **extra,
                        "B12X_MHC_DECODE_TILE_N": bad_val,
                    }
                ),
            )
            with pytest.raises(ValueError, match="decode tile_n must divide 24"):
                TUNING.configure(q_bad, device=dev)
            cfg_native = TUNING.default_config(
                MhcQuery(
                    operation="post_pre",
                    dtype="bfloat16",
                    max_tokens=max_tokens,
                    hidden_size=hidden_size,
                    split_k=split_k,
                    lagged_mix=False,
                    has_norm_weight=False,
                    smem_limit=101376,
                    controls=FrozenMapping({"B12X_MHC_PREFILL_TF32_MMA": "0"}),
                ),
                dev,
            )
            with pytest.raises(ValueError, match="decode tile_n must divide 24"):
                _lower_native(q_bad, cfg_native, SimpleNamespace(identity=dev))


def test_decode_split_geometry_validation_and_bf16x2_alignment_cpu() -> None:
    """Split-N validation rejects unconstructible/malformed splits at query time and disables automatic bf16x2 when slice width is 256."""
    from b12x.norm.mhc._kernels import MHCPostPreDecodeSplitNPartialKernel
    from b12x.norm.mhc._preparation import _lower_native

    fake_sm121 = SimpleNamespace(identity=_SM121)

    # H=4096, M=16, splits=16 has 256 elements/split: legal scalar split-N, disables auto bf16x2.
    for effort in ("off", "default", "audit"):
        q_s16 = MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=16,
            hidden_size=4096,
            split_k=64,
            lagged_mix=False,
            has_norm_weight=False,
            smem_limit=101376,
            controls=FrozenMapping(
                {
                    "B12X_MHC_DECODE_SPLITS": "16",
                    "B12X_AUTOTUNE_EFFORT": effort,
                }
            ),
        )
        cfg = TUNING.configure(q_s16, device=_SM121).default
        assert cfg.backend == "native"
        choices = [c for _, c in TUNING.choices(q_s16, _SM121)]
        assert cfg in choices
        if effort == "off":
            assert choices == [cfg]
        launch = _lower_native(q_s16, cfg, fake_sm121)
        assert launch.route == "decode"
        assert launch.source_splits == 16
        assert launch.decode_tile_n == 3
        assert launch.decode_bf16x2 is False
        MHCPostPreDecodeSplitNPartialKernel(
            hidden_size=4096,
            split_k=64,
            source_splits=launch.source_splits,
            tile_n=launch.decode_tile_n,
            bf16x2=launch.decode_bf16x2,
            compute_gram=False,
        )

    # Explicit B12X_MHC_DECODE_BF16X2="1" with 256-aligned splits=16 fails at query validation and lowering.
    q_s16_bf16x2 = MhcQuery(
        operation="post_pre",
        dtype="bfloat16",
        max_tokens=16,
        hidden_size=4096,
        split_k=64,
        lagged_mix=False,
        has_norm_weight=False,
        smem_limit=101376,
        controls=FrozenMapping(
            {
                "B12X_MHC_DECODE_SPLITS": "16",
                "B12X_MHC_DECODE_BF16X2": "1",
            }
        ),
    )
    with pytest.raises(ValueError, match="divisible by 512"):
        TUNING.configure(q_s16_bf16x2, device=_SM121)
    cfg_native = TUNING.default_config(
        MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=16,
            hidden_size=4096,
            split_k=64,
            lagged_mix=False,
            has_norm_weight=False,
            smem_limit=101376,
            controls=FrozenMapping({"B12X_MHC_PREFILL_TF32_MMA": "0"}),
        ),
        _SM121,
    )
    with pytest.raises(ValueError, match="divisible by 512"):
        _lower_native(q_s16_bf16x2, cfg_native, fake_sm121)

    # Unconstructible and malformed B12X_MHC_DECODE_SPLITS fail consistently at query validation and lowering.
    bad_cases = (
        (4096, 64, "32"),
        (5120, 80, "8"),
        (7168, 112, "8"),
        (4096, 64, "abc"),
        (4096, 64, "-1"),
        (4096, 64, "33"),
        (4096, 64, "3"),
    )
    for hidden_size, split_k, bad_splits in bad_cases:
        for dev in (_SM121, _SM120, _SM103, None):
            q_bad = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=8,
                hidden_size=hidden_size,
                split_k=split_k,
                lagged_mix=False,
                has_norm_weight=False,
                smem_limit=101376,
                controls=FrozenMapping({"B12X_MHC_DECODE_SPLITS": bad_splits}),
            )
            with pytest.raises(ValueError, match="decode source splits"):
                TUNING.configure(q_bad, device=dev)
            with pytest.raises(ValueError, match="decode source splits"):
                _lower_native(q_bad, cfg_native, SimpleNamespace(identity=dev))

    from b12x.norm.mhc._kernels import MHCFinalizeGramKernel
    from b12x.norm.mhc._preparation import _finalize_options

    # Exhaustive sweep over splits 0..33 x all divisors of 24 across H in {4096, 5120, 7168}:
    # every accepted split/tile geometry constructs both partial and finalize kernels cleanly.
    tile_divisors = (1, 2, 3, 4, 6, 8, 12, 24)
    for hidden_size, split_k in ((4096, 64), (5120, 80), (7168, 112)):
        for has_norm_weight in (False, True):
            for tokens in (1, 8, 16):
                for splits in range(0, 34):
                    valid_split = splits == 0 or (
                        1 <= splits <= 32
                        and hidden_size % splits == 0
                        and (hidden_size // splits) % 256 == 0
                    )
                    for tile_n in tile_divisors:
                        q = MhcQuery(
                            operation="post_pre",
                            dtype="bfloat16",
                            max_tokens=tokens,
                            hidden_size=hidden_size,
                            split_k=split_k,
                            lagged_mix=False,
                            has_norm_weight=has_norm_weight,
                            norm_weight_dtype="bfloat16" if has_norm_weight else None,
                            smem_limit=101376,
                            controls=FrozenMapping(
                                {
                                    "B12X_MHC_DECODE_SPLITS": str(splits),
                                    "B12X_MHC_DECODE_TILE_N": str(tile_n),
                                    "B12X_AUTOTUNE_EFFORT": "off",
                                }
                            ),
                        )
                        if not valid_split:
                            with pytest.raises(
                                ValueError, match="decode source splits"
                            ):
                                TUNING.configure(q, device=_SM121)
                            continue
                        cfg = TUNING.configure(q, device=_SM121).default
                        launch = _lower_native(q, cfg, fake_sm121)
                        assert launch.route == "decode"
                        assert launch.source_splits == splits
                        if splits > 0:
                            assert launch.decode_tile_n == tile_n
                            MHCPostPreDecodeSplitNPartialKernel(
                                hidden_size=hidden_size,
                                split_k=split_k,
                                source_splits=launch.source_splits,
                                tile_n=launch.decode_tile_n,
                                bf16x2=launch.decode_bf16x2,
                                compute_gram=has_norm_weight,
                            )
                        else:
                            assert launch.decode_tile_n == 0
                        fin_opts = _finalize_options(q, cfg, launch)
                        fin_threads = fin_opts.pop("single_cta_threads")
                        MHCFinalizeGramKernel(
                            hidden_size=hidden_size,
                            split_k=split_k,
                            single_cta=fin_threads > 0,
                            single_cta_threads=fin_threads if fin_threads > 0 else 512,
                            **fin_opts,
                        )


def test_decode_finalize_geometry_validation_and_group_selection_cpu() -> None:
    """Single-CTA finalizer rejects <64 threads when normalized, picks valid automatic groups, and rejects fractional controls."""
    from b12x.norm.mhc._kernels import (
        MHCPostPreDecodeSplitNPartialKernel,
        MHCFinalizeGramKernel,
    )
    from b12x.norm.mhc._preparation import _finalize_options, _lower_native

    fake_sm121 = SimpleNamespace(identity=_SM121)
    cfg_native = TUNING.default_config(
        MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=16,
            hidden_size=4096,
            split_k=64,
            lagged_mix=False,
            has_norm_weight=False,
            smem_limit=101376,
            controls=FrozenMapping({"B12X_MHC_PREFILL_TF32_MMA": "0"}),
        ),
        _SM121,
    )

    # 1. Normalized single-CTA finalization with 32 threads is rejected across tuning, lowering, and kernel construction.
    for effort in ("off", "default", "audit"):
        q_norm_t32 = MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=16,
            hidden_size=4096,
            split_k=64,
            lagged_mix=False,
            has_norm_weight=True,
            norm_weight_dtype="bfloat16",
            smem_limit=101376,
            controls=FrozenMapping(
                {
                    "B12X_MHC_DECODE_SPLITS": "16",
                    "B12X_MHC_DECODE_FINALIZE_THREADS": "32",
                    "B12X_AUTOTUNE_EFFORT": effort,
                }
            ),
        )
        with pytest.raises(ValueError, match="at least 64 threads"):
            TUNING.configure(q_norm_t32, device=_SM121)
        with pytest.raises(ValueError, match="at least 64 threads"):
            _lower_native(
                q_norm_t32,
                cfg_native,
                fake_sm121,
            )

    with pytest.raises(ValueError, match="single_cta_threads >= 64"):
        MHCFinalizeGramKernel(
            hidden_size=4096,
            split_k=64,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
            fuse_norm=True,
            single_cta=True,
            single_cta_threads=32,
            single_cta_groups=1,
            active_source_splits=16,
        )

    # Unnormalized single-CTA finalization with 32 threads remains valid and constructible.
    q_unnorm_t32 = MhcQuery(
        operation="post_pre",
        dtype="bfloat16",
        max_tokens=16,
        hidden_size=4096,
        split_k=64,
        lagged_mix=False,
        has_norm_weight=False,
        smem_limit=101376,
        controls=FrozenMapping(
            {
                "B12X_MHC_DECODE_SPLITS": "16",
                "B12X_MHC_DECODE_FINALIZE_THREADS": "32",
                "B12X_AUTOTUNE_EFFORT": "off",
            }
        ),
    )
    cfg_t32 = TUNING.configure(q_unnorm_t32, device=_SM121).default
    launch_t32 = _lower_native(q_unnorm_t32, cfg_t32, fake_sm121)
    assert launch_t32.finalize_threads == 32
    assert launch_t32.finalize_groups == 1
    assert launch_t32.decode_bf16x2 is False
    MHCPostPreDecodeSplitNPartialKernel(
        hidden_size=4096,
        split_k=64,
        source_splits=launch_t32.source_splits,
        tile_n=launch_t32.decode_tile_n,
        bf16x2=launch_t32.decode_bf16x2,
        compute_gram=False,
    )
    fin_opts = _finalize_options(q_unnorm_t32, cfg_t32, launch_t32)
    fin_threads = fin_opts.pop("single_cta_threads")
    MHCFinalizeGramKernel(
        hidden_size=4096,
        split_k=64,
        single_cta=True,
        single_cta_threads=fin_threads,
        **fin_opts,
    )

    # 2. Automatic group selection for THREADS=128 at M=16 selects 8 for H=4096 and 4 for H=5120/7168.
    for hidden_size, split_k, expected_groups in (
        (4096, 64, 8),
        (5120, 80, 4),
        (7168, 112, 4),
    ):
        for has_norm_weight in (False, True):
            for effort in ("off", "default", "audit"):
                q = MhcQuery(
                    operation="post_pre",
                    dtype="bfloat16",
                    max_tokens=16,
                    hidden_size=hidden_size,
                    split_k=split_k,
                    lagged_mix=False,
                    has_norm_weight=has_norm_weight,
                    norm_weight_dtype="bfloat16" if has_norm_weight else None,
                    smem_limit=101376,
                    controls=FrozenMapping(
                        {
                            "B12X_MHC_DECODE_SPLITS": "4",
                            "B12X_MHC_DECODE_FINALIZE_THREADS": "128",
                            "B12X_AUTOTUNE_EFFORT": effort,
                        }
                    ),
                )
                cfg = TUNING.configure(q, device=_SM121).default
                launch = _lower_native(q, cfg, fake_sm121)
                assert launch.route == "decode"
                assert launch.finalize_threads == 128
                assert launch.finalize_groups == expected_groups
                MHCPostPreDecodeSplitNPartialKernel(
                    hidden_size=hidden_size,
                    split_k=split_k,
                    source_splits=launch.source_splits,
                    tile_n=launch.decode_tile_n,
                    bf16x2=launch.decode_bf16x2,
                    compute_gram=has_norm_weight,
                )
                fin_opts = _finalize_options(q, cfg, launch)
                fin_threads = fin_opts.pop("single_cta_threads")
                MHCFinalizeGramKernel(
                    hidden_size=hidden_size,
                    split_k=split_k,
                    single_cta=True,
                    single_cta_threads=fin_threads,
                    **fin_opts,
                )

    # 3. Explicit incompatible combined threads * groups fails consistently before compilation.
    for hidden_size, split_k in ((5120, 80), (7168, 112)):
        for effort in ("off", "default", "audit"):
            q_bad_groups = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=16,
                hidden_size=hidden_size,
                split_k=split_k,
                lagged_mix=False,
                has_norm_weight=True,
                norm_weight_dtype="bfloat16",
                smem_limit=101376,
                controls=FrozenMapping(
                    {
                        "B12X_MHC_DECODE_SPLITS": "4",
                        "B12X_MHC_DECODE_FINALIZE_THREADS": "128",
                        "B12X_MHC_DECODE_FINALIZE_CTAS": "8",
                        "B12X_AUTOTUNE_EFFORT": effort,
                    }
                ),
            )
            with pytest.raises(ValueError, match=r"2 \* finalizer threads \* groups"):
                TUNING.configure(q_bad_groups, device=_SM121)
            with pytest.raises(ValueError, match=r"2 \* finalizer threads \* groups"):
                _lower_native(
                    q_bad_groups,
                    cfg_native,
                    fake_sm121,
                )

    # 4. Programmatic fractional and boolean values are rejected across decode controls.
    for bad_value in (4.9, 1.0, True, False):
        for key, match in (
            ("B12X_MHC_DECODE_SPLITS", "decode source splits"),
            ("B12X_MHC_DECODE_TILE_N", "decode tile_n"),
            ("B12X_MHC_DECODE_FINALIZE_THREADS", "finalizer threads"),
            ("B12X_MHC_DECODE_FINALIZE_CTAS", "finalizer CTA groups"),
        ):
            controls_dict = {key: bad_value}
            if key == "B12X_MHC_DECODE_FINALIZE_CTAS":
                controls_dict["B12X_MHC_DECODE_FINALIZE_THREADS"] = "128"
            q_bad_ctrl = MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=16,
                hidden_size=4096,
                split_k=64,
                lagged_mix=False,
                has_norm_weight=False,
                smem_limit=101376,
                controls=FrozenMapping(controls_dict),
            )
            with pytest.raises(ValueError, match=match):
                TUNING.configure(q_bad_ctrl, device=_SM121)

    # 5. Finalizer thread override sweep across hidden sizes, norm modes, and token counts.
    for hidden_size, split_k in ((4096, 64), (5120, 80), (7168, 112)):
        for has_norm_weight in (False, True):
            for tokens in (1, 10, 16):
                for threads in (0, 32, 64, 128, 256, 512, 1024):
                    valid_threads = threads == 0 or (
                        hidden_size % (2 * threads) == 0
                        and (not has_norm_weight or threads >= 64)
                    )
                    q = MhcQuery(
                        operation="post_pre",
                        dtype="bfloat16",
                        max_tokens=tokens,
                        hidden_size=hidden_size,
                        split_k=split_k,
                        lagged_mix=False,
                        has_norm_weight=has_norm_weight,
                        norm_weight_dtype="bfloat16" if has_norm_weight else None,
                        smem_limit=101376,
                        controls=FrozenMapping(
                            {
                                "B12X_MHC_DECODE_SPLITS": "4",
                                "B12X_MHC_DECODE_FINALIZE_THREADS": str(threads),
                                "B12X_AUTOTUNE_EFFORT": "off",
                            }
                        ),
                    )
                    if not valid_threads:
                        with pytest.raises(ValueError):
                            TUNING.configure(q, device=_SM121)
                        with pytest.raises(ValueError):
                            _lower_native(
                                q,
                                cfg_native,
                                fake_sm121,
                            )
                        continue
                    cfg = TUNING.configure(q, device=_SM121).default
                    launch = _lower_native(q, cfg, fake_sm121)
                    assert launch.finalize_threads == threads
                    fin_opts = _finalize_options(q, cfg, launch)
                    fin_threads = fin_opts.pop("single_cta_threads")
                    MHCFinalizeGramKernel(
                        hidden_size=hidden_size,
                        split_k=split_k,
                        single_cta=fin_threads > 0,
                        single_cta_threads=fin_threads if fin_threads > 0 else 512,
                        **fin_opts,
                    )


@pytest.mark.parametrize(
    ("hidden", "expected_groups"),
    [
        (5120, 4),
        (7168, 4),
    ],
)
def test_decode_finalize_auto_groups_live_execution_parity_on_sm121(
    hidden: int, expected_groups: int, monkeypatch
) -> None:
    """B12X_MHC_DECODE_FINALIZE_THREADS=128 selects 4 groups on H=5120/7168 and matches FP32 reference."""
    from b12x.norm.mhc._preparation import _lower_native

    device = _require_sm121()
    tokens = 16
    residual, x, fn, scale, bias = make_inputs(
        tokens=tokens, hidden_size=hidden, seed=1700 + hidden, device=device
    )
    norm_weight = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        x,
        residual,
        prev_post.contiguous(),
        prev_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    options = dict(
        norm_weight=norm_weight,
        norm_eps=1e-6,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    with monkeypatch.context() as controls:
        controls.setenv("B12X_AUTOTUNE_EFFORT", "off")
        controls.setenv("B12X_MHC_DECODE_SPLITS", "4")
        controls.setenv("B12X_MHC_DECODE_FINALIZE_THREADS", "128")
        with PreparationSession(
            device=device, autotune=False, compile_workers=4
        ) as session:
            plan = prepare(session, "post_pre", args, options)
            cfg = plan.prepared.selection.config
            assert cfg.backend == "native"
            launch = _lower_native(plan.query, cfg, plan.prepared.device)
            assert launch.route == "decode"
            assert launch.source_splits == 4
            assert launch.finalize_threads == 128
            assert launch.finalize_groups == expected_groups
            session.freeze()

            binding = bind(plan)
            binding.y.fill_(float("nan"))
            binding.post_buffer.fill_(float("nan"))
            binding.comb_buffer.fill_(float("nan"))
            next_residual, next_post, next_comb, y = mhc.run_post_pre(
                *args, binding=binding, **options
            )
            torch.cuda.synchronize(device)
            ref_next_res = post_reference(
                x, residual, prev_post.contiguous(), prev_comb.contiguous()
            )
            ref_mixed, ref_post, ref_comb = pre_reference(
                ref_next_res,
                fn,
                scale,
                bias,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
            inv_rms = torch.rsqrt(
                ref_mixed.float().square().mean(dim=-1, keepdim=True) + 1e-6
            )
            ref_y = (ref_mixed.float() * inv_rms * norm_weight.float()).to(
                torch.bfloat16
            )
            assert torch.isfinite(y).all()
            assert torch.isfinite(next_residual).all()
            torch.testing.assert_close(
                next_residual.float(), ref_next_res.float(), atol=5e-2, rtol=2e-2
            )
            torch.testing.assert_close(y.float(), ref_y.float(), atol=5e-2, rtol=2e-2)
            torch.testing.assert_close(
                next_post.float(), ref_post.float(), atol=2e-2, rtol=2e-2
            )
            torch.testing.assert_close(
                next_comb.float(), ref_comb.float(), atol=2e-2, rtol=2e-2
            )


def test_mhc_finalize_gram_kernel_rejects_zero_single_cta_threads_cpu() -> None:
    """Direct MHCFinalizeGramKernel construction with single_cta=True and single_cta_threads=0 raises ValueError, not ZeroDivisionError."""
    from b12x.norm.mhc._kernels import MHCFinalizeGramKernel

    for bad_threads in (0, -32, 16, 1056):
        with pytest.raises(ValueError, match="single_cta_threads"):
            MHCFinalizeGramKernel(
                hidden_size=4096,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=1e-6,
                single_cta=True,
                single_cta_threads=bad_threads,
                single_cta_groups=1,
            )


def test_mhc_l2_size_bytes_and_default_res_cs_store_device_aware_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM121 uses a 24 MiB L2 threshold for fused .cs stores; SM120/SM103/None keep 96 MiB."""
    from b12x._lib.intrinsics import arch
    from b12x.norm.mhc import _fused_tf32

    sm121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10")
    assert _tuning.mhc_l2_size_bytes(_SM121) == (24 << 20)
    assert _tuning.mhc_l2_size_bytes(sm121_40) == (24 << 20)
    assert _tuning.mhc_l2_size_bytes(SimpleNamespace(identity=_SM121)) == (24 << 20)
    assert _tuning.mhc_l2_size_bytes(_SM120) == (96 << 20)
    assert _tuning.mhc_l2_size_bytes(_SM103) == (96 << 20)
    assert _tuning.mhc_l2_size_bytes(_SM89) == (96 << 20)
    assert _tuning.mhc_l2_size_bytes(None) == (96 << 20)
    assert _tuning.mhc_l2_size_bytes(torch.device("cpu")) == (96 << 20)

    # Residual sizes at H=5120 (4-stream BF16):
    # M=256 -> 10 MiB, M=512 -> 20 MiB, M=640 -> 25 MiB, M=1024 -> 40 MiB,
    # M=2048 -> 80 MiB, M=3072 -> 120 MiB.
    for tokens, expected_sm121, expected_sm120 in (
        (256, False, False),
        (512, False, False),
        (640, True, False),
        (1024, True, False),
        (2048, True, False),
        (3072, True, True),
    ):
        res_bytes = tokens * 4 * 5120 * 2
        assert (
            _fused_tf32.mhc_default_res_cs_store(
                res_bytes, is_decode=False, device=_SM121
            )
            is expected_sm121
        )
        assert (
            _fused_tf32.mhc_default_res_cs_store(
                res_bytes, is_decode=False, device=sm121_40
            )
            is expected_sm121
        )
        assert (
            _fused_tf32.mhc_default_res_cs_store(
                res_bytes, is_decode=False, device=_SM120
            )
            is expected_sm120
        )
        assert (
            _fused_tf32.mhc_default_res_cs_store(
                res_bytes, is_decode=False, device=_SM103
            )
            is expected_sm120
        )
        assert (
            _fused_tf32.mhc_default_res_cs_store(res_bytes, is_decode=False)
            is expected_sm120
        )
        assert (
            _fused_tf32.mhc_default_res_cs_store(
                res_bytes, is_decode=True, device=_SM121
            )
            is True
        )

    # Direct torch.device("cuda:0") resolution routes through get_sm_version.
    monkeypatch.setattr(arch, "get_sm_version", lambda _ordinal=None: 121)
    assert _tuning.mhc_l2_size_bytes(torch.device("cuda:0")) == (24 << 20)
    assert (
        _fused_tf32.mhc_default_res_cs_store(
            2048 * 4 * 5120 * 2, is_decode=False, device=torch.device("cuda:0")
        )
        is True
    )
    monkeypatch.setattr(arch, "get_sm_version", lambda _ordinal=None: 120)
    assert _tuning.mhc_l2_size_bytes(torch.device("cuda:0")) == (96 << 20)
    assert (
        _fused_tf32.mhc_default_res_cs_store(
            2048 * 4 * 5120 * 2, is_decode=False, device=torch.device("cuda:0")
        )
        is False
    )


def test_mhc_lower_native_resolves_sm121_res_cs_store_cpu() -> None:
    """_lower_native resolves auto fused_res_cs_store from device.identity for offline compile parity."""
    from dataclasses import replace

    from b12x.norm.mhc._preparation import _lower_native

    sm121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10")
    for dev in (_SM121, sm121_40):
        fake_dev = SimpleNamespace(identity=dev)
        for tokens, expected_cs in (
            (256, False),
            (512, False),
            (1024, True),
            (2048, True),
        ):
            q = _query(tokens=tokens, hidden=5120, lagged_mix=True)
            cfg = TUNING.configure(q, device=dev).default
            assert cfg.backend == "tf32_fused"
            assert cfg.fused_res_cs_store == -1
            native = _lower_native(q, cfg, fake_dev)
            assert native.fused_res_cs_store is expected_cs

            # Explicit override 0 / 1 always supersedes auto.
            assert (
                _lower_native(
                    q, replace(cfg, fused_res_cs_store=0), fake_dev
                ).fused_res_cs_store
                is False
            )
            assert (
                _lower_native(
                    q, replace(cfg, fused_res_cs_store=1), fake_dev
                ).fused_res_cs_store
                is True
            )

    # SM120/SM103 keep 96 MiB auto threshold unchanged.
    for dev in (_SM120, _SM103):
        fake_dev = SimpleNamespace(identity=dev)
        q2048 = _query(tokens=2048, hidden=5120, lagged_mix=True)
        cfg2048 = replace(_fused_m64(10), fused_res_cs_store=-1)
        assert _lower_native(q2048, cfg2048, fake_dev).fused_res_cs_store is False
        q3072 = _query(tokens=3072, hidden=5120, lagged_mix=True)
        assert _lower_native(q3072, cfg2048, fake_dev).fused_res_cs_store is True


def test_mhc_sm121_default_res_cs_store_graph_parity_gpu() -> None:
    """On SM121, default mHC preparation enables .cs stores at M=2048 and disables at M=256 with CUDAGraph parity."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only L2 threshold default verification")

    from b12x.norm.mhc._preparation import _lower_native

    hidden = 5120
    for tokens, expected_cs in ((256, False), (2048, True)):
        residual, x, fn, scale, bias = make_inputs(
            tokens=tokens, hidden_size=hidden, seed=9137, device=device
        )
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
        _, prev_post, prev_comb = pre_reference(
            residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
        )
        args = (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=2
        ) as session:
            plan = prepare(session, "post_pre", args, options)
            prepared_state = require_prepared(plan, TUNING.component_id)
            cfg = prepared_state.config
            assert cfg.backend == "tf32_fused"
            assert cfg.fused_res_cs_store == -1
            native = _lower_native(plan.query, cfg, plan.prepared.device)
            assert native.fused_res_cs_store is expected_cs
            assert (
                prepared_state.launchers["partial"].keywords["res_cs_store"]
                is expected_cs
            )
            session.freeze()

            pred_out = torch.full_like(incoming, float("nan"))
            binding = bind(plan, pre_out=pred_out)
            binding.out.fill_(float("nan"))
            binding.y.fill_(float("nan"))
            binding.post_buffer.fill_(float("nan"))
            binding.comb_buffer.fill_(float("nan"))

            # Warm up once, then capture and replay in a CUDA graph.
            mhc.run_post_pre(*args, binding=binding, **options)
            torch.cuda.synchronize(device)
            binding.out.fill_(float("nan"))
            binding.y.fill_(float("nan"))
            binding.post_buffer.fill_(float("nan"))
            binding.comb_buffer.fill_(float("nan"))
            pred_out.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    next_res, next_post, next_comb, y = mhc.run_post_pre(
                        *args, binding=binding, **options
                    )
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

            ref_res = post_reference(
                x, residual, prev_post.contiguous(), prev_comb.contiguous()
            )
            ref_post, ref_comb, ref_y, ref_pre = _lagged_reference(
                next_res, fn, scale, bias, incoming, norm
            )
            assert torch.isfinite(next_res).all()
            assert torch.isfinite(y).all()
            assert torch.isfinite(next_post).all()
            assert torch.isfinite(next_comb).all()
            assert torch.isfinite(pred_out).all()
            torch.testing.assert_close(next_res, ref_res, rtol=1e-2, atol=8e-3)
            torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=8e-3)
            torch.testing.assert_close(
                next_post.float(), ref_post.float(), rtol=2e-5, atol=4e-5
            )
            torch.testing.assert_close(
                next_comb.float(), ref_comb.float(), rtol=2e-5, atol=4e-5
            )
            torch.testing.assert_close(
                pred_out.float(), ref_pre.float(), rtol=2e-5, atol=4e-5
            )
