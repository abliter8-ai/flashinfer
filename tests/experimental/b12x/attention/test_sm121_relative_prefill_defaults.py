"""Contract, autotuner reachability, and GB10 CUDA parity tests for SM121 relative_prefill."""

from __future__ import annotations

import pytest
import torch

from b12x.attention.relative_prefill._tuning import (
    TUNING,
    RelativePrefillConfig,
    RelativePrefillQuery,
    _base_default_config,
    _default_config,
    _validate_config,
)
from b12x.preparation import DeviceIdentity, detect_device

from ..conftest import require_b12x

GB10 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="nvidia gb10",
)
SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="nvidia rtx 5090",
)
SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="nvidia b300",
)
SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="nvidia rtx 4090",
)


def _iter_configs(
    query: RelativePrefillQuery, device: DeviceIdentity | None
) -> list[RelativePrefillConfig]:
    return [cfg for _, cfg in TUNING.iterate(TUNING.configure(query, device=device))]


def _query(
    *,
    num_q_heads: int = 24,
    num_kv_heads: int = 8,
    max_total_q: int = 2048,
    max_batch: int = 1,
    sm_count: int = 48,
    window_left: int = -1,
    autotune_effort: str = "default",
) -> RelativePrefillQuery:
    return RelativePrefillQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=max_batch,
        max_total_q=max_total_q,
        sm_count=sm_count,
        window_left=window_left,
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q"),
    [
        (24, 8, 128),
        (24, 8, 512),
        (24, 8, 2048),
        (24, 8, 4096),
        (12, 4, 1024),
        (12, 4, 2048),
        (12, 4, 4096),
        (6, 2, 4096),
        (24, 4, 128),
        (24, 4, 1024),
        (24, 4, 2048),
        (24, 4, 4096),
        (12, 2, 512),
        (12, 2, 2048),
        (12, 2, 4096),
        (32, 4, 2048),
        (16, 4, 2048),
        (16, 8, 2048),
    ],
)
def test_sm121_windowed_relative_prefill_uses_ungrouped_q64(
    hq: int, hkv: int, max_total_q: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        window_left=1023,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=16,
        q_in_smem=False,
    )


def test_sm121_windowed_small_q_keeps_base_default() -> None:
    q = _query(num_q_heads=24, num_kv_heads=8, max_total_q=64, window_left=1023)
    assert TUNING.default_config(q, GB10) == _base_default_config(q)


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "want_min_stages"),
    [
        (24, 8, 256, 4),
        (24, 8, 512, 4),
        (24, 8, 1024, 4),
        (24, 8, 2048, 16),
        (24, 8, 4096, 16),
        (12, 4, 512, 4),
        (12, 4, 1024, 4),
        (12, 4, 2048, 16),
        (12, 4, 4096, 16),
        (6, 2, 1024, 4),
        (6, 2, 2048, 16),
        (6, 2, 4096, 16),
        (24, 4, 256, 4),
        (24, 4, 512, 4),
        (24, 4, 2048, 16),
        (24, 4, 4096, 16),
        (12, 2, 512, 4),
        (12, 2, 2048, 16),
        (12, 2, 4096, 16),
        (12, 2, 8192, 16),
        (16, 16, 4096, 16),
    ],
)
def test_sm121_full_relative_prefill_uses_ungrouped_q64_no_split(
    hq: int, hkv: int, max_total_q: int, want_min_stages: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        window_left=-1,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=want_min_stages,
        q_in_smem=False,
    )


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "want_splits"),
    [
        # Short-Q chunked prefills where legacy split_kv >= 3 is needed on 48 SMs.
        (12, 4, 256, 3),
        (6, 2, 256, 6),
        (12, 2, 256, 3),
        (6, 2, 512, 3),
        # Tiny Q below the SM121 promotion threshold.
        (24, 8, 64, 6),
        (24, 8, 128, 3),
    ],
)
def test_sm121_full_short_q_preserves_legacy_split_kv(
    hq: int, hkv: int, max_total_q: int, want_splits: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        window_left=-1,
    )
    base = _base_default_config(q)
    assert base.max_splits == want_splits
    assert TUNING.default_config(q, GB10) == base


@pytest.mark.parametrize("device", [SM120, SM103, None])
@pytest.mark.parametrize("window_left", [-1, 1023])
@pytest.mark.parametrize(
    ("hq", "hkv", "t"), [(24, 8, 4096), (24, 4, 2048), (12, 2, 4096)]
)
def test_non_sm121_defaults_are_unchanged(
    device: DeviceIdentity | None,
    window_left: int,
    hq: int,
    hkv: int,
    t: int,
) -> None:
    sm = 170 if device is None else device.sm_count
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=t,
        sm_count=sm,
        window_left=window_left,
    )
    assert TUNING.default_config(q, device) == _base_default_config(q)
    # One-argument helper compatibility is preserved.
    assert _default_config(q) == _base_default_config(q)


def test_autotuner_knobs_reach_sm121_and_legacy_configs_across_efforts() -> None:
    assert TUNING.candidate_contract_version == 3
    for window_left in (-1, 1023):
        for hq, hkv, t in ((24, 8, 4096), (24, 4, 2048), (12, 2, 4096), (12, 4, 256)):
            for effort in ("off", "default", "audit"):
                for dev, sm in ((GB10, 48), (SM120, 170), (SM103, 148), (None, 170)):
                    q = _query(
                        num_q_heads=hq,
                        num_kv_heads=hkv,
                        max_total_q=t,
                        sm_count=sm,
                        window_left=window_left,
                        autotune_effort=effort,
                    )
                    default_cfg = TUNING.default_config(q, dev)
                    TUNING.validate_config(q, default_cfg, dev)
                    cands = _iter_configs(q, dev)
                    assert default_cfg in cands
                    if effort == "off":
                        assert cands == [default_cfg]
                    else:
                        base_cfg = _base_default_config(q)
                        assert base_cfg in cands
                        ungrouped_q64 = RelativePrefillConfig(
                            q_tile_tokens=64,
                            grouped=False,
                            stage_rows=64,
                            bn_sub=64,
                            num_stages=3,
                            split_kv=False,
                            max_splits=1,
                            min_stages_per_split=16
                            if (window_left >= 0 or t >= 2048)
                            else 4,
                            q_in_smem=False,
                        )
                        assert ungrouped_q64 in cands
                        if effort == "default":
                            assert len(cands) <= (8 if window_left >= 0 else 16)
                            assert {c.num_stages for c in cands} == {2, 3, 4}
                        if effort == "audit":
                            assert any(c.num_stages == 4 for c in cands)
                            q_default = _query(
                                num_q_heads=hq,
                                num_kv_heads=hkv,
                                max_total_q=t,
                                sm_count=sm,
                                window_left=window_left,
                                autotune_effort="default",
                            )
                            assert set(_iter_configs(q_default, dev)) < set(cands)


def test_parameter_space_propagates_effort_admission_levels_and_small_t_cap() -> None:
    from b12x.preparation._efficiency import AutotuneEffort
    from b12x.preparation._ledger import admission_levels

    for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        q = _query(
            num_q_heads=24,
            num_kv_heads=8,
            max_total_q=2048,
            sm_count=48,
            window_left=-1,
            autotune_effort=effort.value,
        )
        space = TUNING.parameter_space(q, GB10)
        assert space.autotune_effort is effort

    # admission_levels must distinguish default-tier from audit-only candidates.
    q_audit = _query(
        num_q_heads=24,
        num_kv_heads=8,
        max_total_q=2048,
        sm_count=48,
        window_left=-1,
        autotune_effort="audit",
    )
    space_audit = TUNING.parameter_space(q_audit, GB10)
    default_entries = list(
        TUNING.iterate(
            TUNING.configure(
                _query(
                    num_q_heads=24,
                    num_kv_heads=8,
                    max_total_q=2048,
                    sm_count=48,
                    window_left=-1,
                    autotune_effort="default",
                ),
                device=GB10,
            )
        )
    )
    audit_entries = list(TUNING.iterate(TUNING.configure(q_audit, device=GB10)))
    levels, legal_by_effort = admission_levels(space_audit, audit_entries)
    assert "default" in levels
    assert "audit" in levels
    assert sum(1 for lv in levels if lv == "default") == len(default_entries)
    assert legal_by_effort["default"] < legal_by_effort["audit"]

    # Small-T (max_total_q=32 < 64) stays compact while racing stages and split ladder under DEFAULT effort.
    q_small = _query(
        num_q_heads=6,
        num_kv_heads=2,
        max_total_q=32,
        sm_count=48,
        window_left=-1,
        autotune_effort="default",
    )
    small_cands = _iter_configs(q_small, GB10)
    assert TUNING.default_config(q_small, GB10) in small_cands
    assert len(small_cands) <= 12
    assert {c.num_stages for c in small_cands} == {2, 3, 4}
    assert {c.max_splits for c in small_cands if c.split_kv} >= {12, 24, 32}


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "window_left"),
    [
        # Windowed small-head T=128: Q16 fits within one 2-CTA/SM residency wave
        # (ceil(128/16) * Hq = 48..96 <= 96) and ungrouped Q64 < 48 SMs -> keep base.
        (6, 2, 128, 1023),
        (8, 2, 128, 1023),
        (12, 2, 128, 1023),
        (12, 4, 128, 1023),
        # Full MHA (group_size == 1) wave-fill max_splits == 2: ceil(512/64)*3 = 24 < 48 SMs -> keep base.
        (3, 3, 512, -1),
        (2, 2, 768, -1),
    ],
)
def test_sm121_wave_saturation_guard_preserves_base_when_ungrouped_q64_underfills_sms(
    hq: int, hkv: int, max_total_q: int, window_left: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        sm_count=48,
        window_left=window_left,
    )
    assert ((max_total_q + 63) // 64) * hq < q.sm_count
    assert TUNING.default_config(q, GB10) == _base_default_config(q)


def test_validate_config_rejects_split_kv_with_single_split() -> None:
    q = _query(num_q_heads=24, num_kv_heads=8, max_total_q=2048, window_left=-1)
    bad = RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=True,
        max_splits=1,
        min_stages_per_split=16,
        q_in_smem=False,
    )
    with pytest.raises(ValueError, match="max_splits >= 2"):
        _validate_config(q, bad)


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "window_left"),
    [
        # Full Inkling-2 Mini TP2 & Small TP4 (including non-64-multiple T=300)
        (12, 4, 2048, -1),
        (12, 2, 2048, -1),
        (24, 8, 300, -1),
        # Windowed Inkling-2 Mini TP2 & Small TP2 (including non-64-multiple T=300)
        (12, 4, 2048, 1023),
        (24, 4, 2048, 1023),
        (24, 4, 300, 1023),
    ],
)
@torch.inference_mode()
def test_sm121_relative_prefill_default_parity_and_cudagraph(
    hq: int, hkv: int, max_total_q: int, window_left: int
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 (GB10) hardware required")

    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import (
        scratch_specs as rp_scratch_specs,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    caps = rp.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=1,
        max_total_q=max_total_q,
        window_left=window_left,
    )
    plan_def = rp.plan(caps)
    base_cfg = _base_default_config(plan_def.query)
    plan_base = rp.plan(caps, override=base_cfg)

    gen = torch.Generator(device=device).manual_seed(42 + hq + max_total_q)
    q_t = (
        torch.randn(
            (max_total_q, hq, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.2
    )
    if window_left >= 0:
        staged_len = ((max_total_q + window_left + 1 + 63) // 64) * 64
        k_cache = torch.randn(
            (1, staged_len, hkv, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            (1, staged_len, hkv, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        ).to(torch.float8_e4m3fn)
        pt = torch.zeros((1, 1), dtype=torch.int32, device=device)
        lengths = torch.tensor(
            [max_total_q + window_left], dtype=torch.int32, device=device
        )
    else:
        pages = (max_total_q + 127) // 128 + 2
        k_cache = torch.randn(
            (pages, 128, hkv, 128), dtype=torch.bfloat16, device=device, generator=gen
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            (pages, 128, hkv, 128), dtype=torch.bfloat16, device=device, generator=gen
        ).to(torch.float8_e4m3fn)
        pt = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
        lengths = torch.tensor([max_total_q], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, max_total_q], dtype=torch.int32, device=device)
    bias = (
        torch.randn(
            (max_total_q, hq, 1024), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    gate = (
        torch.randn(
            (max_total_q, hq, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.2
    )
    sink = torch.zeros((max_total_q, hq), dtype=torch.bfloat16, device=device)

    def _make_prep(state, plan):
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(state.query, state.config, device)
        )
        out = torch.empty_like(q_t)
        b = state.bind(
            plan=plan,
            scratch=sc,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out,
        )
        return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                plan_def.request(
                    name="sm121-def", prepare_call=lambda st: _make_prep(st, plan_def)
                ),
                plan_base.request(
                    name="legacy-base",
                    prepare_call=lambda st: _make_prep(st, plan_base),
                ),
            )
        )
        st_def = plan_def.prepared.state
        st_base = plan_base.prepared.state
        assert st_def.config.q_tile_tokens == 64
        assert st_def.config.grouped is False
        assert st_def.config.split_kv is False

        out_def = torch.full_like(q_t, float("nan"))
        out_base = torch.full_like(q_t, float("nan"))
        out_graph = torch.full_like(q_t, float("nan"))
        sc_def = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(st_def.query, st_def.config, device)
        )
        sc_base = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(st_base.query, st_base.config, device)
        )
        b_def = st_def.bind(
            plan=plan_def,
            scratch=sc_def,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_def,
        )
        b_base = st_base.bind(
            plan=plan_base,
            scratch=sc_base,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_base,
        )
        st_def.run(b_def)
        st_base.run(b_base)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_base).all()
        torch.testing.assert_close(
            out_def.float(), out_base.float(), atol=2e-2, rtol=2e-2
        )

        # Capture CUDA graph and verify 0-ULP bit-identical replay after mutating inputs.
        b_graph = st_def.bind(
            plan=plan_def,
            scratch=sc_def,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_graph,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st_def.run(b_graph)
        q_t.copy_(
            torch.randn(q_t.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.2
        )
        bias.copy_(
            torch.randn(bias.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.1
        )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_copy = out_graph.clone()

        out_def.fill_(float("nan"))
        st_def.run(b_def)
        torch.cuda.synchronize()
        assert torch.equal(graph_copy, out_def)


_SM121_WINDOWED_Q64 = RelativePrefillConfig(
    q_tile_tokens=64,
    grouped=False,
    stage_rows=64,
    bn_sub=64,
    num_stages=3,
    split_kv=False,
    max_splits=1,
    min_stages_per_split=16,
    q_in_smem=False,
)

_WINDOWED_LEGACY_Q16 = RelativePrefillConfig(
    q_tile_tokens=16,
    grouped=False,
    stage_rows=64,
    bn_sub=64,
    num_stages=3,
    split_kv=False,
    max_splits=1,
    min_stages_per_split=16,
    q_in_smem=False,
)

_SM121_FULL_SHORT_Q64 = RelativePrefillConfig(
    q_tile_tokens=64,
    grouped=False,
    stage_rows=64,
    bn_sub=64,
    num_stages=3,
    split_kv=False,
    max_splits=1,
    min_stages_per_split=4,
    q_in_smem=False,
)


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "max_batch", "window_left"),
    [
        # Short-Q windowed shapes whose Q16 grid exceeds 2 * sm_count = 96 CTAs.
        (64, 8, 24, 1, 1023),
        (64, 8, 32, 1, 1023),
        (48, 8, 33, 1, 1023),
        (48, 8, 40, 1, 1023),
        (48, 8, 48, 1, 1023),
        (64, 8, 48, 1, 1023),
        (64, 8, 64, 1, 1023),
        (48, 8, 64, 1, 63),
        (48, 8, 64, 1, 127),
        (48, 8, 64, 1, 255),
        (48, 8, 64, 1, 511),
        (48, 8, 64, 1, 1023),
        (48, 8, 64, 1, 2047),
        (32, 4, 64, 1, 1023),
        (32, 8, 64, 1, 1023),
        (24, 8, 80, 1, 1023),
        (24, 8, 96, 1, 1023),
        # Small-head windowed shapes where Q64 CTAs < 48 but Q16 CTAs > 96.
        (16, 4, 112, 1, 1023),
        (16, 4, 128, 1, 127),
        (16, 4, 128, 1, 255),
        (16, 4, 128, 1, 1023),
        (16, 4, 128, 1, 2047),
        (12, 4, 192, 1, 1023),
        (8, 4, 256, 1, 1023),
        (6, 2, 320, 1, 1023),
        (6, 2, 384, 1, 1023),
        # Multi-batch windowed shapes with average per-request Q > 16.
        (48, 8, 40, 2, 1023),
        (48, 8, 48, 2, 1023),
        (32, 4, 64, 2, 1023),
        (48, 8, 64, 3, 1023),
        (32, 4, 64, 3, 1023),
        (16, 4, 128, 3, 1023),
        (16, 4, 128, 4, 1023),
    ],
)
def test_sm121_windowed_residency_wave_spill_promotes_to_ungrouped_q64(
    hq: int, hkv: int, max_total_q: int, max_batch: int, window_left: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        max_batch=max_batch,
        window_left=window_left,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == _SM121_WINDOWED_Q64
    for non_sm121, sm in ((SM120, 170), (SM103, 148), (SM89, 128), (None, 170)):
        q_other = _query(
            num_q_heads=hq,
            num_kv_heads=hkv,
            max_total_q=max_total_q,
            max_batch=max_batch,
            sm_count=sm,
            window_left=window_left,
        )
        assert TUNING.default_config(q_other, non_sm121) == _WINDOWED_LEGACY_Q16


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "max_batch"),
    [
        # Q16 CTAs == 96 (exactly one 2-CTA/SM residency wave): keep Q16.
        (48, 8, 32, 1),
        (32, 4, 48, 1),
        (24, 8, 64, 1),
        (24, 4, 64, 1),
        (16, 4, 96, 1),
        (12, 4, 128, 1),
        (12, 2, 128, 1),
        (8, 4, 192, 1),
        (6, 2, 256, 1),
        # Average per-request Q <= 16 (max_total_q <= 16 * max_batch): keep Q16.
        (48, 8, 64, 4),
        (32, 4, 64, 4),
        (16, 4, 128, 8),
        # Below measured lower bound (max_total_q < 24): keep Q16.
        (64, 8, 16, 1),
        (64, 8, 20, 1),
    ],
)
def test_sm121_windowed_residency_wave_boundaries_keep_legacy_q16(
    hq: int, hkv: int, max_total_q: int, max_batch: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        max_batch=max_batch,
        window_left=1023,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == _WINDOWED_LEGACY_Q16


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "legacy_q_tile"),
    [
        # Single-request unsplit full orphan zone: base_ctas in (24, 48), q64_ctas in [48, 96].
        (48, 8, 128, 32),
        (48, 16, 96, 64),
        (48, 16, 128, 64),
        (32, 8, 128, 32),
        (32, 16, 128, 64),
        (64, 16, 64, 32),
        (32, 8, 160, 32),
        (24, 6, 192, 32),
    ],
)
def test_sm121_full_orphan_zone_promotes_to_ungrouped_q64(
    hq: int, hkv: int, max_total_q: int, legacy_q_tile: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        max_batch=1,
        window_left=-1,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == _SM121_FULL_SHORT_Q64

    legacy = RelativePrefillConfig(
        q_tile_tokens=legacy_q_tile,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=4,
        q_in_smem=False,
    )
    assert TUNING.default_config(q, None) == legacy
    for non_sm121 in (SM120, SM103, SM89):
        q_other = _query(
            num_q_heads=hq,
            num_kv_heads=hkv,
            max_total_q=max_total_q,
            max_batch=1,
            sm_count=48,
            window_left=-1,
        )
        assert TUNING.default_config(q_other, non_sm121) == legacy


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "max_batch", "want_q_tile"),
    [
        # Ungrouped Q64 exceeds one 2-CTA/SM residency wave (> 96 CTAs): keep grouped.
        (48, 8, 160, 1, 32),
        (36, 12, 192, 1, 64),
        # Grouped base already fills >= 48 SMs: keep grouped.
        (48, 8, 192, 1, 32),
        (64, 16, 128, 1, 32),
        (32, 8, 224, 1, 32),
        # Single-tile high-Hkv grouped base (base_q_tiles == 1): keep grouped K/V reuse.
        (64, 32, 64, 1, 64),
        # Multi-batch can launch > 96 ungrouped CTAs across per-request boundaries: keep grouped.
        (48, 8, 128, 2, 32),
        (48, 8, 128, 4, 32),
    ],
)
def test_sm121_full_orphan_zone_boundaries_keep_grouped_default(
    hq: int, hkv: int, max_total_q: int, max_batch: int, want_q_tile: int
) -> None:
    q = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        max_batch=max_batch,
        window_left=-1,
    )
    cfg = TUNING.default_config(q, GB10)
    TUNING.validate_config(q, cfg, GB10)
    assert cfg == RelativePrefillConfig(
        q_tile_tokens=want_q_tile,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=4,
        q_in_smem=False,
    )


def test_sm121_relative_prefill_contract_fuzz_sweep_and_defensive_device() -> None:
    # Defensive handling of non-DeviceIdentity objects without compute_capability.
    q_def = _query(num_q_heads=48, num_kv_heads=8, max_total_q=64, window_left=1023)
    assert TUNING.default_config(q_def, object()) == _WINDOWED_LEGACY_Q16

    geometries = (
        (6, 2),
        (8, 4),
        (12, 2),
        (12, 4),
        (16, 4),
        (24, 4),
        (24, 8),
        (32, 4),
        (32, 8),
        (48, 8),
        (48, 16),
        (64, 8),
        (64, 16),
    )
    seq_lens = (16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 512, 2048)
    batches = (1, 2, 4)
    windows = (-1, 127, 1023)

    for hq, hkv in geometries:
        for t in seq_lens:
            for b in batches:
                if b > t:
                    continue
                for wleft in windows:
                    for dev, sm in (
                        (GB10, 48),
                        (GB10, 24),
                        (SM120, 170),
                        (SM103, 148),
                        (SM89, 128),
                        (None, 170),
                    ):
                        q_off = _query(
                            num_q_heads=hq,
                            num_kv_heads=hkv,
                            max_total_q=t,
                            max_batch=b,
                            sm_count=sm,
                            window_left=wleft,
                            autotune_effort="off",
                        )
                        default_cfg = TUNING.default_config(q_off, dev)
                        TUNING.validate_config(q_off, default_cfg, dev)
                        if dev is None or dev.compute_capability != (12, 1):
                            assert default_cfg == _base_default_config(q_off)

                        off_cands = _iter_configs(q_off, dev)
                        assert off_cands == [default_cfg]

                        q_default = _query(
                            num_q_heads=hq,
                            num_kv_heads=hkv,
                            max_total_q=t,
                            max_batch=b,
                            sm_count=sm,
                            window_left=wleft,
                            autotune_effort="default",
                        )
                        default_cands = _iter_configs(q_default, dev)
                        assert default_cfg in default_cands
                        assert _base_default_config(q_default) in default_cands
                        assert len(default_cands) <= (8 if wleft >= 0 else 16)
                        for cand in default_cands:
                            TUNING.validate_config(q_default, cand, dev)


def _reference_relative_prefill_fp32(
    q: torch.Tensor,
    k_u8: torch.Tensor,
    v_u8: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    *,
    window_left: int,
) -> torch.Tensor:
    """Independent FP32 reference for paged full and staged-window relative prefill."""
    import math

    t_total, hq, d = q.shape
    hkv = k_u8.shape[2]
    group_size = hq // hkv
    rel_extent = bias.shape[2]
    scale = 1.0 / math.sqrt(float(d))
    out = torch.empty((t_total, hq, d), dtype=torch.bfloat16, device=q.device)
    k_f32_all = k_u8.view(torch.float8_e4m3fn).float()
    v_f32_all = v_u8.view(torch.float8_e4m3fn).float()
    batch = lengths.numel()
    for b in range(batch):
        q_start = int(cu_seqlens_q[b].item())
        q_end = int(cu_seqlens_q[b + 1].item())
        q_len = q_end - q_start
        kv_len = int(lengths[b].item())
        if window_left >= 0:
            window_size = window_left + 1
            valid_lo = window_size + q_len - kv_len
            assert 0 <= valid_lo <= window_size
            k_seq = k_f32_all[b, valid_lo : window_size + q_len]
            v_seq = v_f32_all[b, valid_lo : window_size + q_len]
        else:
            page_size = k_u8.shape[1]
            num_pages = (kv_len + page_size - 1) // page_size
            pids = page_table[b, :num_pages].long()
            k_seq = k_f32_all[pids].reshape(-1, hkv, d)[:kv_len]
            v_seq = v_f32_all[pids].reshape(-1, hkv, d)[:kv_len]
        q_seq = q[q_start:q_end].float()
        bias_seq = bias[q_start:q_end].float()
        gate_seq = gate[q_start:q_end].float()
        sink_seq = sink[q_start:q_end].float()
        q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)
        k_pos = torch.arange(kv_len, device=q.device)
        dist = q_pos[:, None] - k_pos[None, :]
        valid = dist >= 0
        if window_left >= 0:
            valid = valid & (dist <= window_left)
        in_rel = valid & (dist < rel_extent)
        dist_clamped = dist.clamp(0, rel_extent - 1)
        for h in range(hq):
            kv_h = h // group_size
            scores = (q_seq[:, h, :] @ k_seq[:, kv_h, :].T) * scale
            rel_b = bias_seq[:, h, :].gather(1, dist_clamped)
            scores = scores + torch.where(in_rel, rel_b, torch.zeros_like(rel_b))
            scores = scores.masked_fill(~valid, float("-inf"))
            m = scores.max(dim=-1, keepdim=True).values
            exp_s = torch.exp(scores - m)
            lse = m.squeeze(-1) + torch.log(exp_s.sum(dim=-1))
            probs = exp_s / exp_s.sum(dim=-1, keepdim=True)
            acc = probs @ v_seq[:, kv_h, :]
            sink_scale = torch.sigmoid(lse - sink_seq[:, h]).unsqueeze(-1)
            gated = acc * sink_scale * torch.sigmoid(gate_seq[:, h, :])
            out[q_start:q_end, h, :] = gated.to(torch.bfloat16)
    return out


@pytest.mark.parametrize(
    ("hq", "hkv", "max_batch", "max_total_q", "kv_len", "window_left", "legacy_cfg"),
    [
        # Windowed residency-wave spill: short-Q, small-head, and multi-batch.
        (64, 8, 1, 32, 1055, 1023, _WINDOWED_LEGACY_Q16),
        (48, 8, 1, 64, 1087, 1023, _WINDOWED_LEGACY_Q16),
        (16, 4, 1, 128, 1151, 1023, _WINDOWED_LEGACY_Q16),
        (16, 4, 4, 128, 1055, 1023, _WINDOWED_LEGACY_Q16),
        # Full single-request orphan zone: short KV and cached prefix KV.
        (
            48,
            8,
            1,
            128,
            128,
            -1,
            RelativePrefillConfig(
                q_tile_tokens=32,
                grouped=True,
                stage_rows=64,
                bn_sub=64,
                num_stages=3,
                split_kv=False,
                max_splits=1,
                min_stages_per_split=4,
                q_in_smem=False,
            ),
        ),
        (
            48,
            8,
            1,
            128,
            8192,
            -1,
            RelativePrefillConfig(
                q_tile_tokens=32,
                grouped=True,
                stage_rows=64,
                bn_sub=64,
                num_stages=3,
                split_kv=False,
                max_splits=1,
                min_stages_per_split=4,
                q_in_smem=False,
            ),
        ),
        (
            48,
            16,
            1,
            96,
            1024,
            -1,
            RelativePrefillConfig(
                q_tile_tokens=64,
                grouped=True,
                stage_rows=64,
                bn_sub=64,
                num_stages=3,
                split_kv=False,
                max_splits=1,
                min_stages_per_split=4,
                q_in_smem=False,
            ),
        ),
    ],
)
@torch.inference_mode()
def test_sm121_relative_prefill_wave_and_orphan_parity_and_cudagraph(
    hq: int,
    hkv: int,
    max_batch: int,
    max_total_q: int,
    kv_len: int,
    window_left: int,
    legacy_cfg: RelativePrefillConfig,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 (GB10) hardware required")

    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import (
        scratch_specs as rp_scratch_specs,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    caps = rp.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=max_batch,
        max_total_q=max_total_q,
        window_left=window_left,
    )
    plan_def = rp.plan(caps)
    plan_legacy = rp.plan(caps, override=legacy_cfg)

    gen = torch.Generator(device=device).manual_seed(101 + hq + max_total_q + max_batch)
    q_t = (
        torch.randn(
            (max_total_q, hq, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.2
    )
    if window_left >= 0:
        staged_len = max(
            ((max_total_q + window_left + 1 + 63) // 64) * 64,
            ((kv_len + 63) // 64) * 64,
        )
        k_cache = (
            torch.randn(
                (max_batch, staged_len, hkv, 128),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        v_cache = (
            torch.randn(
                (max_batch, staged_len, hkv, 128),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        pt = torch.zeros((max_batch, 1), dtype=torch.int32, device=device)
        lengths = torch.full((max_batch,), kv_len, dtype=torch.int32, device=device)
    else:
        pages_per_req = (kv_len + 127) // 128 + 1
        total_pages = max_batch * pages_per_req + 2
        k_cache = (
            torch.randn(
                (total_pages, 128, hkv, 128),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        v_cache = (
            torch.randn(
                (total_pages, 128, hkv, 128),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        pt = torch.arange(
            max_batch * pages_per_req, dtype=torch.int32, device=device
        ).view(max_batch, pages_per_req)
        lengths = torch.full((max_batch,), kv_len, dtype=torch.int32, device=device)
    cu_q = torch.linspace(
        0, max_total_q, max_batch + 1, dtype=torch.int32, device=device
    )
    bias = (
        torch.randn(
            (max_total_q, hq, 1024), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    gate = (
        torch.randn(
            (max_total_q, hq, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.2
    )
    sink = (
        torch.randn(
            (max_total_q, hq), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )

    def _poisoned_scratch(state):
        return tuple(
            torch.full(
                sp.shape,
                float("nan") if sp.dtype.is_floating_point else 0,
                dtype=sp.dtype,
                device=device,
            )
            for sp in rp_scratch_specs(state.query, state.config, device)
        )

    def _make_prep(state, plan):
        sc = _poisoned_scratch(state)
        out = torch.full_like(q_t, float("nan"))
        b = state.bind(
            plan=plan,
            scratch=sc,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out,
        )
        return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                plan_def.request(
                    name="sm121-default",
                    prepare_call=lambda st: _make_prep(st, plan_def),
                ),
                plan_legacy.request(
                    name="legacy-override",
                    prepare_call=lambda st: _make_prep(st, plan_legacy),
                ),
            )
        )
        st_def = plan_def.prepared.state
        st_legacy = plan_legacy.prepared.state
        want_def = _SM121_WINDOWED_Q64 if window_left >= 0 else _SM121_FULL_SHORT_Q64
        assert st_def.config == want_def
        assert st_legacy.config == legacy_cfg

        out_def = torch.full_like(q_t, float("nan"))
        out_legacy = torch.full_like(q_t, float("nan"))
        out_graph = torch.full_like(q_t, float("nan"))
        sc_def = _poisoned_scratch(st_def)
        sc_legacy = _poisoned_scratch(st_legacy)
        b_def = st_def.bind(
            plan=plan_def,
            scratch=sc_def,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_def,
        )
        b_legacy = st_legacy.bind(
            plan=plan_legacy,
            scratch=sc_legacy,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_legacy,
        )
        st_def.run(b_def)
        st_legacy.run(b_legacy)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_legacy).all()
        torch.testing.assert_close(
            out_def.float(), out_legacy.float(), atol=1e-3, rtol=1e-3
        )

        # Independent FP32 reference check (keeps short/medium KV fast on GPU).
        if kv_len <= 2048:
            ref = _reference_relative_prefill_fp32(
                q_t,
                k_cache,
                v_cache,
                pt,
                lengths,
                cu_q,
                bias,
                gate,
                sink,
                window_left=window_left,
            )
            torch.testing.assert_close(
                out_def.float(), ref.float(), atol=2e-2, rtol=2e-2
            )

        # Capture CUDAGraph and verify 0-ULP replay under live-mutated inputs.
        b_graph = st_def.bind(
            plan=plan_def,
            scratch=sc_def,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_graph,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st_def.run(b_graph)
        q_t.copy_(
            torch.randn(q_t.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.2
        )
        bias.copy_(
            torch.randn(bias.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.1
        )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_copy = out_graph.clone()

        out_def.fill_(float("nan"))
        st_def.run(b_def)
        torch.cuda.synchronize()
        assert torch.equal(graph_copy, out_def)


def test_cuda_grid_y_and_grid_z_limits_enforced() -> None:
    from dataclasses import replace

    # grid.z = max_batch * max_splits must remain <= 65535 across all archs and efforts.
    q_batch = RelativePrefillQuery(
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=128,
        page_size=64,
        rel_extent=16,
        max_batch=32768,
        max_total_q=32768,
        sm_count=170,
        window_left=-1,
        autotune_effort="default",
    )
    for dev in (GB10, SM120, SM103, None):
        for effort in ("off", "default", "audit"):
            q_eff = replace(q_batch, autotune_effort=effort)
            default_cfg = TUNING.default_config(q_eff, dev)
            TUNING.validate_config(q_eff, default_cfg, dev)
            assert q_eff.max_batch * default_cfg.max_splits <= 65535
            choices = _iter_configs(q_eff, dev)
            assert default_cfg in choices
            for cfg in choices:
                TUNING.validate_config(q_eff, cfg, dev)
                assert q_eff.max_batch * cfg.max_splits <= 65535
    with pytest.raises(ValueError, match="grid.z limit"):
        TUNING.validate_config(
            q_batch,
            replace(TUNING.default_config(q_batch, SM120), split_kv=True, max_splits=2),
            SM120,
        )

    # grid.y = num_kv_heads (grouped) or num_q_heads (ungrouped) must remain <= 65535.
    for window_left in (-1, 1023):
        for total_q in (16, 256, 2048):
            q_wide_h = RelativePrefillQuery(
                num_q_heads=65536,
                num_kv_heads=32768,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_batch=1,
                max_total_q=total_q,
                sm_count=48,
                window_left=window_left,
                autotune_effort="default",
            )
            for dev in (GB10, SM120, SM103, None):
                for effort in ("off", "default", "audit"):
                    q_eff = replace(q_wide_h, autotune_effort=effort)
                    default_cfg = TUNING.default_config(q_eff, dev)
                    TUNING.validate_config(q_eff, default_cfg, dev)
                    assert default_cfg.grouped is True
                    assert default_cfg.split_kv is False
                    choices = _iter_configs(q_eff, dev)
                    assert default_cfg in choices
                    for cfg in choices:
                        TUNING.validate_config(q_eff, cfg, dev)
                        head_grid = (
                            q_eff.num_kv_heads if cfg.grouped else q_eff.num_q_heads
                        )
                        assert head_grid <= 65535
                        assert not cfg.split_kv

    q_wide_full = RelativePrefillQuery(
        num_q_heads=65536,
        num_kv_heads=32768,
        head_dim=128,
        page_size=64,
        rel_extent=16,
        max_batch=1,
        max_total_q=256,
        sm_count=48,
        window_left=-1,
    )
    valid_wide = TUNING.default_config(q_wide_full, GB10)
    with pytest.raises(ValueError, match="grid.y limit"):
        TUNING.validate_config(q_wide_full, replace(valid_wide, grouped=False), GB10)
    with pytest.raises(ValueError, match="grid.y limit"):
        TUNING.validate_config(
            q_wide_full, replace(valid_wide, split_kv=True, max_splits=2), GB10
        )

    # Impossible geometries where no legal grid exists are rejected at query validation.
    with pytest.raises(ValueError, match="grid.z limit"):
        TUNING.validate_query(replace(q_batch, max_batch=65536), SM120)
    with pytest.raises(ValueError, match="grid.y limit"):
        TUNING.validate_query(
            replace(q_wide_full, num_q_heads=131072, num_kv_heads=65536), GB10
        )
    with pytest.raises(ValueError, match="grid.y limit"):
        TUNING.validate_query(
            replace(q_wide_full, num_q_heads=65536, num_kv_heads=4096), GB10
        )
