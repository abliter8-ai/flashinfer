"""CPU contract tests for relative_prefill stage, split-KV, and cross-SM tuning."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from b12x.attention.relative_prefill._tuning import (
    TUNING,
    RelativePrefillConfig,
    RelativePrefillQuery,
    _base_default_config,
    _default_split_count,
    _default_split_ladder,
    _equivalence_key,
    _split_kv_max_splits,
)
from b12x.preparation import DeviceIdentity, MemoryRequirements, ParameterBinding

SM_DEVICES = (
    (DeviceIdentity("nvidia", (12, 1), 40, "nvidia gb10-40"), 40),
    (DeviceIdentity("nvidia", (12, 1), 44, "nvidia gb10-44"), 44),
    (DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10"), 48),
    (DeviceIdentity("nvidia", (12, 0), 170, "nvidia rtx 5090"), 170),
    (DeviceIdentity("nvidia", (12, 0), 188, "nvidia rtx pro 6000"), 188),
)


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


def test_knobs_bindings_and_contract_version() -> None:
    assert TUNING.candidate_contract_version == 3
    by_name = {knob.name: knob for knob in TUNING.knobs}
    assert list(by_name) == [
        "q_tile_tokens",
        "grouped",
        "num_stages",
        "q_in_smem",
        "split_kv",
        "max_splits",
        "min_stages_per_split",
    ]
    assert by_name["split_kv"].binding is ParameterBinding.COMPILE
    assert by_name["max_splits"].binding is ParameterBinding.RUNTIME
    assert dict(by_name["max_splits"].when) == {"split_kv": True}
    assert by_name["max_splits"].otherwise == 1
    assert by_name["min_stages_per_split"].binding is ParameterBinding.COMPILE
    assert dict(by_name["min_stages_per_split"].when) == {"split_kv": True}
    assert by_name["min_stages_per_split"].otherwise is None


@pytest.mark.parametrize(("device", "sm_count"), SM_DEVICES)
@pytest.mark.parametrize("window_left", [-1, 1023])
@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q"),
    [(24, 8, 2048), (12, 4, 256), (24, 4, 2048), (6, 2, 64)],
)
def test_default_effort_races_stages_and_split_ladder_across_sm_counts(
    device: DeviceIdentity,
    sm_count: int,
    window_left: int,
    hq: int,
    hkv: int,
    max_total_q: int,
) -> None:
    q_off = _query(
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_total_q=max_total_q,
        sm_count=sm_count,
        window_left=window_left,
        autotune_effort="off",
    )
    default_cfg = TUNING.default_config(q_off, device)
    off_entries = list(TUNING.choices(q_off, device))
    assert [cfg for _, cfg in off_entries] == [default_cfg]

    q_default = replace(q_off, autotune_effort="default")
    space_default = TUNING.parameter_space(q_default, device)
    default_entries = list(TUNING.choices(q_default, device))
    default_cfgs = [cfg for _, cfg in default_entries]

    # No duplicate configs or duplicate equivalence keys.
    assert len(default_cfgs) == len(set(default_cfgs))
    eq_keys = [_equivalence_key(q_default, device, cfg) for cfg in default_cfgs]
    assert len(eq_keys) == len(set(eq_keys))

    assert default_cfg in default_cfgs
    assert _base_default_config(q_default) in default_cfgs
    assert len(default_cfgs) <= (8 if window_left >= 0 else 16)

    # num_stages must be un-collapsed on the primary default anchor (q_in_smem=False fits 2,3,4).
    default_stage_slice = {
        cfg.num_stages
        for cfg in default_cfgs
        if (
            cfg.q_tile_tokens,
            cfg.grouped,
            cfg.q_in_smem,
            cfg.split_kv,
            cfg.max_splits,
        )
        == (
            default_cfg.q_tile_tokens,
            default_cfg.grouped,
            default_cfg.q_in_smem,
            default_cfg.split_kv,
            default_cfg.max_splits,
        )
    }
    expected_default_stages = (
        {2, 3}
        if (
            default_cfg.q_in_smem
            and (
                (q_default.group_size * (default_cfg.q_tile_tokens // 16))
                if default_cfg.grouped
                else (default_cfg.q_tile_tokens // 16)
            )
            > 8
        )
        else {2, 3, 4}
    )
    assert default_stage_slice == expected_default_stages

    from b12x.attention.relative_prefill._preparation import scratch_specs

    # Every emitted assignment must pass ParameterSpace.validate, lower cleanly, and respect scratch cap.
    for assignment, cfg in default_entries:
        space_default.validate(assignment)
        assert TUNING.lower(q_default, device, assignment) == cfg
        TUNING.validate_config(q_default, cfg, device)
        specs = scratch_specs(q_default, cfg, torch.device("cpu"))
        assert MemoryRequirements(scratch=specs).scratch_nbytes <= 256 << 20
        if cfg.split_kv:
            assert len(specs) == 2
            assert specs[0].shape == (max_total_q, hq, cfg.max_splits, 128)
            assert specs[1].shape == (max_total_q, hq, cfg.max_splits)
        else:
            assert specs == ()

    # For full attention with split budget >= 2, default effort races the compact split ladder.
    split_cap = _split_kv_max_splits(q_default)
    if window_left < 0 and split_cap >= 2:
        base_cfg = _base_default_config(q_default)
        want_ladder = _default_split_ladder(
            q_default,
            q_tile_tokens=base_cfg.q_tile_tokens,
            grouped=base_cfg.grouped,
        )
        seen_splits = {
            cfg.max_splits
            for cfg in default_cfgs
            if cfg.q_tile_tokens == base_cfg.q_tile_tokens
            and cfg.grouped == base_cfg.grouped
            and cfg.num_stages == 3
            and cfg.q_in_smem is False
            and cfg.split_kv
        }
        assert seen_splits == want_ladder
        assert any(
            not cfg.split_kv
            and cfg.q_tile_tokens == base_cfg.q_tile_tokens
            and cfg.grouped == base_cfg.grouped
            for cfg in default_cfgs
        )


@pytest.mark.parametrize(("device", "sm_count"), SM_DEVICES)
def test_audit_covers_full_legal_max_splits_and_min_stages(
    device: DeviceIdentity, sm_count: int
) -> None:
    # 12h/4kv T=256 full has split_cap=32; 24h/8kv T=4096 full has split_cap=5 (memory-capped).
    for hq, hkv, max_total_q, want_cap in (
        (12, 4, 256, 32),
        (24, 8, 4096, 5),
    ):
        q_audit = _query(
            num_q_heads=hq,
            num_kv_heads=hkv,
            max_total_q=max_total_q,
            sm_count=sm_count,
            window_left=-1,
            autotune_effort="audit",
        )
        assert _split_kv_max_splits(q_audit) == want_cap
        space_audit = TUNING.parameter_space(q_audit, device)
        entries = list(TUNING.choices(q_audit, device))
        cfgs = [cfg for _, cfg in entries]
        assert len(cfgs) == len(set(cfgs))

        split_values = {cfg.max_splits for cfg in cfgs if cfg.split_kv}
        assert split_values == set(range(2, want_cap + 1))
        min_stages_values = {cfg.min_stages_per_split for cfg in cfgs if cfg.split_kv}
        assert min_stages_values == {4, 16}

        # Every default-effort candidate is strictly contained in audit.
        q_default = replace(q_audit, autotune_effort="default")
        default_cfgs = {cfg for _, cfg in TUNING.choices(q_default, device)}
        assert default_cfgs < set(cfgs)

        from b12x.attention.relative_prefill._preparation import scratch_specs

        for assignment, cfg in entries:
            space_audit.validate(assignment)
            assert TUNING.lower(q_audit, device, assignment) == cfg
            specs = scratch_specs(q_audit, cfg, torch.device("cpu"))
            assert MemoryRequirements(scratch=specs).scratch_nbytes <= 256 << 20


def test_runtime_max_splits_preserves_compile_key_while_compile_knobs_differ() -> None:
    from b12x.attention._shared._relative_prep import compile_key

    q = _query(
        num_q_heads=12,
        num_kv_heads=4,
        max_total_q=256,
        sm_count=44,
        window_left=-1,
        autotune_effort="audit",
    )
    dev = SM_DEVICES[1][0]
    space = TUNING.parameter_space(q, dev)
    by_compile_assign: dict[object, set[tuple]] = {}
    for assignment, cfg in TUNING.choices(q, dev):
        c_assign = space.compile_assignment(assignment)
        c_key = compile_key(TUNING, q, cfg)
        by_compile_assign.setdefault(c_assign, set()).add(c_key)

    # Every RUNTIME max_splits variation for a fixed compile_assignment shares one compile_key.
    assert by_compile_assign
    for c_assign, keys in by_compile_assign.items():
        assert len(keys) == 1, (
            f"compile_key drifted across runtime max_splits: {c_assign}"
        )

    # Distinct compile_assignments map to distinct compile_keys (no silent cubin aliasing).
    all_keys = [next(iter(keys)) for keys in by_compile_assign.values()]
    assert len(all_keys) == len(set(all_keys))


def test_non_sm121_low_sm_races_ungrouped_q64_in_default_without_changing_off() -> None:
    # Windowed residency-wave spill (24 <= T < 64): SM120 / SM103 / None keep legacy Q16
    # under effort="off" but can race ungrouped Q64 (with num_stages in 2,3,4) under default.
    for sm in (40, 44, 48):
        for dev in (
            DeviceIdentity("nvidia", (12, 0), sm, f"sm120-{sm}"),
            DeviceIdentity("nvidia", (10, 3), sm, f"sm103-{sm}"),
            None,
        ):
            q_off = _query(
                num_q_heads=64,
                num_kv_heads=8,
                max_total_q=32,
                max_batch=1,
                sm_count=sm,
                window_left=1023,
                autotune_effort="off",
            )
            default_cfg = TUNING.default_config(q_off, dev)
            assert default_cfg == _base_default_config(q_off)
            assert default_cfg.q_tile_tokens == 16
            assert [cfg for _, cfg in TUNING.choices(q_off, dev)] == [default_cfg]

            q_def = replace(q_off, autotune_effort="default")
            cands = [cfg for _, cfg in TUNING.choices(q_def, dev)]
            q64_stages = {
                cfg.num_stages
                for cfg in cands
                if cfg.q_tile_tokens == 64
                and not cfg.grouped
                and not cfg.q_in_smem
                and not cfg.split_kv
            }
            assert q64_stages == {2, 3, 4}


def test_default_split_ladder_adapts_to_40_44_48_170_188_sms() -> None:
    expected = {
        40: (2, {2, 4}),
        44: (2, {2, 4}),
        48: (3, {2, 3, 6}),
        170: (10, {5, 10, 20}),
        188: (11, {5, 11, 22}),
    }
    for sm, (want_base, want_ladder) in expected.items():
        q = _query(
            num_q_heads=12,
            num_kv_heads=4,
            max_total_q=256,
            sm_count=sm,
            window_left=-1,
            autotune_effort="default",
        )
        assert _default_split_count(q, q_tile_tokens=64, grouped=True) == want_base
        assert _default_split_ladder(q, q_tile_tokens=64, grouped=True) == want_ladder


def test_parameter_space_validate_rejects_illegal_and_audit_only_assignments() -> None:
    dev = SM_DEVICES[1][0]  # 44-SM GB10
    q_default = _query(
        num_q_heads=12,
        num_kv_heads=4,
        max_total_q=256,
        sm_count=44,
        window_left=-1,
        autotune_effort="default",
    )
    space_default = TUNING.parameter_space(q_default, dev)

    # Audit-only min_stages_per_split=16 (default is 4 for T=256) fails default efficiency predicate.
    audit_only = {
        "q_tile_tokens": 64,
        "grouped": True,
        "num_stages": 3,
        "q_in_smem": False,
        "split_kv": True,
        "max_splits": 2,
        "min_stages_per_split": 16,
    }
    with pytest.raises(ValueError, match="efficiency"):
        space_default.validate(audit_only)
    TUNING.parameter_space(replace(q_default, autotune_effort="audit"), dev).validate(
        audit_only
    )

    # Out-of-bounds max_splits fails eligibility.
    with pytest.raises(ValueError, match="eligible"):
        space_default.validate(
            {**audit_only, "max_splits": 33, "min_stages_per_split": 4}
        )

    # Windowed query rejects split_kv=True.
    q_win = replace(q_default, window_left=1023, autotune_effort="audit")
    space_win = TUNING.parameter_space(q_win, dev)
    with pytest.raises(ValueError, match="eligible"):
        space_win.validate({**audit_only, "min_stages_per_split": 16})

    # Windowed grouped Q64 with q_in_smem=True (ncw=12) rejects num_stages=4 (exceeds 99 KiB SMEM).
    q_win_big = _query(
        num_q_heads=24,
        num_kv_heads=8,
        max_total_q=2048,
        sm_count=44,
        window_left=1023,
        autotune_effort="audit",
    )
    space_win_big = TUNING.parameter_space(q_win_big, dev)
    smem_over = {
        "q_tile_tokens": 64,
        "grouped": True,
        "num_stages": 4,
        "q_in_smem": True,
        "split_kv": False,
        "max_splits": 1,
        "min_stages_per_split": None,
    }
    with pytest.raises(ValueError, match="correctness"):
        space_win_big.validate(smem_over)


def test_equivalence_key_folds_unused_split_fields_when_non_split() -> None:
    q = _query(num_q_heads=24, num_kv_heads=8, max_total_q=2048, sm_count=48)
    base = RelativePrefillConfig(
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
    alt = replace(base, min_stages_per_split=16)
    assert _equivalence_key(q, None, base) == _equivalence_key(q, None, alt)

    split_a = replace(base, split_kv=True, max_splits=2, min_stages_per_split=4)
    split_b = replace(base, split_kv=True, max_splits=4, min_stages_per_split=4)
    split_c = replace(base, split_kv=True, max_splits=2, min_stages_per_split=16)
    assert (
        len(
            {
                _equivalence_key(q, None, split_a),
                _equivalence_key(q, None, split_b),
                _equivalence_key(q, None, split_c),
            }
        )
        == 3
    )


def test_tuning_module_imports_without_cutlass_in_fresh_subprocess() -> None:
    code = """
import sys
sys.modules["cutlass"] = None
from b12x.attention.relative_prefill._tuning import TUNING, RelativePrefillQuery
fp = TUNING.source_fingerprint
assert isinstance(fp, str) and len(fp) == 64
q = RelativePrefillQuery(
    num_q_heads=12, num_kv_heads=4, head_dim=128, page_size=128,
    rel_extent=1024, max_batch=1, max_total_q=256, sm_count=44,
    autotune_effort="default",
)
cands = list(TUNING.choices(q, None))
assert len(cands) > 1
assert "b12x.attention.relative_prefill._preparation" not in sys.modules
assert "b12x.attention.relative_prefill._kernel" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("hq", "hkv", "max_total_q", "kv_len", "window_left"),
    [
        # Full attention chunked prefill: exercises num_stages (2,3,4) and runtime max_splits ladder.
        (12, 4, 256, 4096, -1),
        # Windowed prefill: exercises un-collapsed num_stages (2,3,4) with split_kv=False.
        (24, 8, 512, 1535, 1023),
    ],
)
@torch.inference_mode()
def test_relative_prefill_autotune_session_parity_and_cudagraph(
    tmp_path,
    hq: int,
    hkv: int,
    max_total_q: int,
    kv_len: int,
    window_left: int,
) -> None:
    from ..conftest import require_b12x
    from .test_sm121_relative_prefill_defaults import _reference_relative_prefill_fp32

    device = require_b12x()
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import (
        scratch_specs as rp_scratch_specs,
    )
    from b12x.preparation import PreparationSession, PreparedCall, detect_device

    identity = detect_device(device).identity
    if identity.compute_capability not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 hardware required")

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
    plan = rp.plan(caps)

    gen = torch.Generator(device=device).manual_seed(101 + hq + max_total_q)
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
    else:
        pages = (kv_len + 127) // 128 + 2
        k_cache = torch.randn(
            (pages, 128, hkv, 128), dtype=torch.bfloat16, device=device, generator=gen
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            (pages, 128, hkv, 128), dtype=torch.bfloat16, device=device, generator=gen
        ).to(torch.float8_e4m3fn)
        pt = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
    lengths = torch.tensor([kv_len], dtype=torch.int32, device=device)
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

    seen_configs: list[RelativePrefillConfig] = []

    def _prepare_call(state):
        seen_configs.append(state.config)
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in rp_scratch_specs(state.query, state.config, device)
        )
        out = torch.empty_like(q_t)
        binding = state.bind(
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
        return PreparedCall(
            run=lambda: state.run(binding),
            output=out,
            produce=lambda: None,
            owners=(sc, binding),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=2,
        cache_dir=tmp_path / "prep-cache",
    ) as sess:
        sess.prepare(
            (
                plan.request(
                    name=f"rel-prefill-w{window_left}",
                    prepare_call=_prepare_call,
                    benchmark_call=_prepare_call,
                ),
            )
        )
        # PreparationSession races both num_stages in (2, 3, 4) and the runtime max_splits ladder.
        assert {c.num_stages for c in seen_configs} == {2, 3, 4}
        if window_left < 0:
            assert len({c.max_splits for c in seen_configs if c.split_kv}) >= 2

        state = plan.prepared.state
        expected_specs = rp_scratch_specs(state.query, state.config, state.device)
        assert tuple(plan.scratch_specs()) == expected_specs

        scratch = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in plan.scratch_specs()
        )
        out_eager = torch.full_like(q_t, float("nan"))
        b_eager = rp.bind(
            plan,
            scratch=scratch,
            q=q_t,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt,
            lengths=lengths,
            cu_seqlens_q=cu_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_eager,
        )
        rp.run(b_eager)
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()
        torch.testing.assert_close(
            out_eager.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2
        )

        # CUDAGraph capture & replay parity against eager execution.
        out_graph = torch.full_like(q_t, float("nan"))
        b_graph = rp.bind(
            plan,
            scratch=scratch,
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
        rp.run(b_graph)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rp.run(b_graph)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)
