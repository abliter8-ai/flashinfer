# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, autotuner reachability, parity, and CUDA-graph tests for SM121 relative_decode."""

from __future__ import annotations

from dataclasses import replace

import math

import pytest
import torch

from b12x.attention import relative_decode
from b12x.attention.relative_decode._tuning import (
    MAX_SPLITS,
    TUNING,
    RelativeDecodeConfig,
    RelativeDecodeQuery,
    _default_config,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation._efficiency import AutotuneEffort

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)


def _is_sm121_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 1)


_requires_sm121 = pytest.mark.skipif(
    not _is_sm121_cuda(),
    reason="SM121 (GB10) CUDA runtime required",
)


def _make_query(
    *,
    num_q_heads: int = 32,
    num_kv_heads: int = 4,
    is_window: bool = True,
    commit_ring: bool = True,
    page_or_window: int = 1024,
    window_left: int = 1023,
    rel_extent: int = 1024,
    max_batch: int = 4,
    max_q_per_req: int = 1,
    sm_count: int = 48,
    autotune_effort: str = AutotuneEffort.DEFAULT,
) -> RelativeDecodeQuery:
    return RelativeDecodeQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        is_window=is_window,
        commit_ring=commit_ring,
        page_or_window=page_or_window,
        window_left=window_left if is_window else -1,
        rel_extent=rel_extent,
        max_batch=max_batch,
        max_q_per_req=max_q_per_req,
        max_total_q=max_batch * max_q_per_req,
        sm_count=sm_count,
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,max_q_per_req,page_or_window,window_left,commit_ring,expected_sm121_ncw,expected_other_ncw",
    [
        # Single row-group windowed shapes (group_size * max_q_per_req <= 16):
        # SM121 uses 2 consumer warps; non-SM121 preserves 1 consumer warp.
        (32, 4, 1, 512, 511, True, 2, 1),
        (32, 4, 1, 1024, 1023, True, 2, 1),
        (32, 4, 2, 1024, 1022, True, 2, 1),
        (32, 4, 2, 1024, 1023, False, 2, 1),
        (48, 8, 1, 1024, 1023, True, 2, 1),
        (48, 8, 2, 1024, 1022, True, 2, 1),
        (48, 8, 1, 2048, 2047, True, 2, 1),
        # Multi row-group windowed shapes (row_groups >= 2):
        # max(2, row_groups) == row_groups, identical across architectures.
        (32, 4, 4, 1024, 1020, True, 2, 2),
        (32, 4, 8, 1024, 1016, True, 4, 4),
        (32, 4, 16, 1024, 1008, True, 8, 8),
    ],
)
def test_sm121_windowed_default_warps_and_non_sm121_invariance(
    num_q_heads: int,
    num_kv_heads: int,
    max_q_per_req: int,
    page_or_window: int,
    window_left: int,
    commit_ring: bool,
    expected_sm121_ncw: int,
    expected_other_ncw: int,
) -> None:
    q = _make_query(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        is_window=True,
        commit_ring=commit_ring,
        page_or_window=page_or_window,
        window_left=window_left,
        max_q_per_req=max_q_per_req,
        sm_count=48,
    )
    cfg_sm121 = TUNING.default_config(q, _SM121)
    assert cfg_sm121.num_consumer_warps == expected_sm121_ncw
    assert cfg_sm121.num_stages == 4
    TUNING.validate_config(q, cfg_sm121, _SM121)

    for dev in (_SM120, _SM103, None):
        cfg_other = TUNING.default_config(q, dev)
        assert cfg_other.num_consumer_warps == expected_other_ncw
        assert cfg_other.num_stages == 4
        assert cfg_other.max_splits == cfg_sm121.max_splits
        assert cfg_other.split_kv == cfg_sm121.split_kv
        TUNING.validate_config(q, cfg_other, dev)

    # Direct helper with omitted device preserves non-SM121 default.
    assert _default_config(q) == TUNING.default_config(q, None)


def test_full_attention_default_invariance_across_architectures() -> None:
    for max_q_per_req, expected_ncw, expected_stages in (
        (1, 2, 4),
        (2, 2, 4),
        (4, 4, 6),
        (8, 4, 6),
    ):
        q = _make_query(
            num_q_heads=32,
            num_kv_heads=4,
            is_window=False,
            commit_ring=False,
            page_or_window=128,
            rel_extent=1024,
            max_batch=4,
            max_q_per_req=max_q_per_req,
            sm_count=48,
        )
        ref = TUNING.default_config(q, None)
        assert ref.num_consumer_warps == expected_ncw
        assert ref.num_stages == expected_stages
        for dev in (_SM121, _SM120, _SM103):
            assert TUNING.default_config(q, dev) == ref


@pytest.mark.parametrize("is_window", [True, False])
@pytest.mark.parametrize("max_batch", [1, 4, 16])
@pytest.mark.parametrize("max_q_per_req", [1, 2, 4])
@pytest.mark.parametrize("device", [_SM121, _SM120, _SM103, None])
def test_tuning_space_effort_nesting_validity_and_reachability(
    is_window: bool,
    max_batch: int,
    max_q_per_req: int,
    device: DeviceIdentity | None,
) -> None:
    assert TUNING.candidate_contract_version >= 2
    sm_count = 48 if device is _SM121 else 188
    q_kwargs = dict(
        num_q_heads=32,
        num_kv_heads=4,
        is_window=is_window,
        commit_ring=is_window,
        page_or_window=1024 if is_window else 128,
        window_left=1024 - max_q_per_req if is_window else -1,
        rel_extent=1024,
        max_batch=max_batch,
        max_q_per_req=max_q_per_req,
        sm_count=sm_count,
    )
    q_off = _make_query(**q_kwargs, autotune_effort=AutotuneEffort.OFF)
    q_def = _make_query(**q_kwargs, autotune_effort=AutotuneEffort.DEFAULT)
    q_aud = _make_query(**q_kwargs, autotune_effort=AutotuneEffort.AUDIT)

    from b12x.attention._shared._relative_prep import compile_key

    default_cfg = TUNING.default_config(q_def, device)
    off_cfgs = [cfg for _, cfg in TUNING.eligible_plan(q_off, device).candidates]
    def_entries = TUNING.eligible_plan(q_def, device).candidates
    def_cfgs = [cfg for _, cfg in def_entries]
    aud_space = TUNING.parameter_space(q_aud, device)

    assert off_cfgs == [default_cfg]
    assert default_cfg in def_cfgs
    assert set(off_cfgs) <= set(def_cfgs)
    # Joint (num_consumer_warps, split_kv, max_splits) with runtime-bound max_splits
    # keeps compiled cubins <= 7 and total default candidates <= 16.
    assert len({compile_key(TUNING, q_def, cfg) for cfg in def_cfgs}) <= 7
    assert len(def_cfgs) <= 16

    for assign, cfg in def_entries:
        TUNING.validate_config(q_def, cfg, device)
        assert cfg.split_kv == (cfg.max_splits > 1)
        assert 1 <= cfg.max_splits <= MAX_SPLITS
        aud_space.validate(assign)
        assert TUNING.lower(q_aud, device, assign) == cfg

    # For single-row-group queries, both 1-warp (legacy) and 2-warp (SM121 default)
    # and 4-warp configs must be reachable under DEFAULT autotuning.
    row_groups = (q_def.group_size * max_q_per_req + 15) // 16
    def_warps = {cfg.num_consumer_warps for cfg in def_cfgs}
    if row_groups == 1:
        assert {1, 2, 4} <= def_warps
    else:
        assert row_groups in def_warps

    # Both 4 and 6 pipeline stages must be reachable under DEFAULT autotuning.
    assert {4, 6} <= {cfg.num_stages for cfg in def_cfgs}

    # Unsplit (max_splits=1) and 2x split (capped at MAX_SPLITS) must be reachable.
    def_splits = {cfg.max_splits for cfg in def_cfgs}
    assert 1 in def_splits
    assert min(MAX_SPLITS, default_cfg.max_splits * 2) in def_splits


def test_audit_pins_dead_min_tiles_per_split_when_unsplit() -> None:
    """min_tiles_per_split is compile-dead at max_splits=1 and must not duplicate AUDIT compiles."""
    for is_window in (True, False):
        q = _make_query(is_window=is_window, autotune_effort="audit")
        base = TUNING.default_config(q, _SM121)
        configs = [cfg for _, cfg in TUNING.choices(q, _SM121)]
        unsplit = [cfg for cfg in configs if cfg.max_splits == 1]
        assert unsplit, "expected max_splits=1 candidates in AUDIT"
        assert all(not cfg.split_kv for cfg in unsplit)
        assert {cfg.min_tiles_per_split for cfg in unsplit} == {
            base.min_tiles_per_split
        }
        split = [cfg for cfg in configs if cfg.max_splits > 1]
        assert {cfg.min_tiles_per_split for cfg in split} == {
            1,
            base.min_tiles_per_split,
        }


def test_source_fingerprint_is_stable_hex_digest() -> None:
    """Verify contract source fingerprinting directly since relative_decode is outside TUNING_COMPONENTS."""
    fp = TUNING.source_fingerprint
    assert isinstance(fp, str) and len(fp) == 64
    int(fp, 16)
    assert replace(TUNING).source_fingerprint == fp


def _reference_window_relative_decode(
    q: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    k_cache_before: torch.Tensor,
    v_cache_before: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    *,
    window_left: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Independent FP32 reference matching relative_decode windowed ring semantics."""
    t_total, hq, d = q.shape
    hkv = new_k.shape[1]
    group = hq // hkv
    w_cap = k_cache_before.shape[1]
    rel_extent = bias.shape[-1]
    sink_2d = sink.view(1, hq) if sink.ndim == 1 else sink

    out = torch.empty((t_total, hq, d), dtype=torch.bfloat16, device=q.device)
    bsz = int(starts.shape[0])
    for b in range(bsz):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        if q1 <= q0:
            continue
        start = int(starts[b].item())
        srow = int(state_rows[b].item())
        # Read historical positions (< start) from k_cache_before/v_cache_before
        # without clobbering slots that future tokens (pos >= start) would alias
        # on uncommitted multi-token verify (window_left + q_per_req > w_cap).
        k_before = k_cache_before[srow].view(torch.float8_e4m3fn).to(torch.float32)
        v_before = v_cache_before[srow].view(torch.float8_e4m3fn).to(torch.float32)
        new_k_fp8 = new_k[q0:q1].to(torch.float8_e4m3fn).to(torch.float32)
        new_v_fp8 = new_v[q0:q1].to(torch.float8_e4m3fn).to(torch.float32)
        for off in range(q1 - q0):
            row = q0 + off
            pos = start + off
            k_lo = max(0, pos - window_left)
            positions = torch.arange(k_lo, pos + 1, device=q.device, dtype=torch.int64)
            is_hist = positions < start
            slots = positions % w_cap
            new_idx = (positions - start).clamp(min=0, max=q1 - q0 - 1)
            k_mat = torch.where(
                is_hist[:, None, None], k_before[slots], new_k_fp8[new_idx]
            )
            v_mat = torch.where(
                is_hist[:, None, None], v_before[slots], new_v_fp8[new_idx]
            )
            dist = (pos - positions).to(torch.int64)
            for h in range(hq):
                kv_h = h // group
                scores = (
                    q[row, h].to(torch.float32) @ k_mat[:, kv_h, :].T
                ) * softmax_scale
                valid_b = dist < rel_extent
                if valid_b.any():
                    scores = scores + torch.where(
                        valid_b,
                        bias[row, h, dist.clamp(max=rel_extent - 1)].to(torch.float32),
                        torch.zeros_like(scores),
                    )
                s_val = sink_2d[0 if sink_2d.shape[0] == 1 else row, h].to(
                    torch.float32
                )
                m = torch.maximum(scores.max(), s_val)
                probs = torch.exp(scores - m)
                denom = probs.sum() + torch.exp(s_val - m)
                acc = (probs / denom) @ v_mat[:, kv_h, :]
                g = torch.sigmoid(gate[row, h].to(torch.float32))
                out[row, h] = (acc * g).to(torch.bfloat16)
    return out


def _make_window_inputs(
    *,
    batch: int,
    q_per_req: int,
    num_q_heads: int,
    num_kv_heads: int,
    window: int,
    commit_ring: bool,
    seed: int,
    device: torch.device,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = batch * q_per_req
    d = 128
    q = (
        (torch.randn((t, num_q_heads, d), generator=gen) * 0.25)
        .to(torch.bfloat16)
        .to(device)
    )
    new_k = (
        (torch.randn((t, num_kv_heads, d), generator=gen) * 0.25)
        .to(torch.bfloat16)
        .to(device)
    )
    new_v = (
        (torch.randn((t, num_kv_heads, d), generator=gen) * 0.25)
        .to(torch.bfloat16)
        .to(device)
    )
    k_cache = (
        (torch.randn((batch, window, num_kv_heads, d), generator=gen) * 0.25)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .contiguous()
    )
    v_cache = (
        (torch.randn((batch, window, num_kv_heads, d), generator=gen) * 0.25)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .contiguous()
    )
    staged_k = (
        None
        if commit_ring
        else torch.empty(
            (batch, window + q_per_req, num_kv_heads, d),
            dtype=torch.uint8,
            device=device,
        )
    )
    staged_v = (
        None
        if commit_ring
        else torch.empty(
            (batch, window + q_per_req, num_kv_heads, d),
            dtype=torch.uint8,
            device=device,
        )
    )
    state_rows = torch.arange(batch, dtype=torch.int64, device=device)
    starts = torch.tensor(
        [window + 37 * i for i in range(batch)], dtype=torch.int64, device=device
    )
    cu_seqlens_q = torch.arange(0, t + 1, q_per_req, dtype=torch.int32, device=device)
    bias = (
        (torch.randn((t, num_q_heads, window), generator=gen) * 0.1)
        .to(torch.bfloat16)
        .to(device)
    )
    gate = (
        (torch.randn((t, num_q_heads, d), generator=gen) * 0.5)
        .to(torch.bfloat16)
        .to(device)
    )
    sink = (
        (torch.randn((num_q_heads,), generator=gen) * 0.1).to(torch.bfloat16).to(device)
    )
    return dict(
        q=q,
        new_k=new_k,
        new_v=new_v,
        k_cache=k_cache,
        v_cache=v_cache,
        staged_k=staged_k,
        staged_v=staged_v,
        state_rows=state_rows,
        starts=starts,
        cu_seqlens_q=cu_seqlens_q,
        bias=bias,
        gate=gate,
        sink=sink,
    )


@_requires_sm121
@pytest.mark.parametrize(
    "batch,q_per_req,num_q_heads,num_kv_heads,window,window_left,commit_ring",
    [
        (4, 1, 32, 4, 1024, 1023, True),
        (4, 1, 48, 8, 1024, 1023, True),
        (4, 2, 32, 4, 1024, 1023, False),
    ],
)
def test_sm121_windowed_default_parity_and_override(
    batch: int,
    q_per_req: int,
    num_q_heads: int,
    num_kv_heads: int,
    window: int,
    window_left: int,
    commit_ring: bool,
) -> None:
    dev = torch.device("cuda:0")
    inp = _make_window_inputs(
        batch=batch,
        q_per_req=q_per_req,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        window=window,
        commit_ring=commit_ring,
        seed=101 + batch + q_per_req + num_q_heads,
        device=dev,
    )
    scale = 1.0 / math.sqrt(128.0)
    ref = _reference_window_relative_decode(
        inp["q"],
        inp["new_k"],
        inp["new_v"],
        inp["k_cache"],
        inp["v_cache"],
        inp["state_rows"],
        inp["starts"],
        inp["cu_seqlens_q"],
        inp["bias"],
        inp["gate"],
        inp["sink"],
        window_left=window_left,
        softmax_scale=scale,
    )

    caps = relative_decode.Caps(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        is_window=True,
        commit_ring=commit_ring,
        page_or_window=window,
        window_left=window_left,
        rel_extent=window,
        max_batch=batch,
        max_q_per_req=q_per_req,
        device=dev,
    )
    plan_default = relative_decode.plan(caps)
    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan_default.request(
                    name="reldec_default",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert plan_default.selection.config.num_consumer_warps == 2
        assert plan_default.selection.config.num_stages == 4

        k_def = inp["k_cache"].clone()
        v_def = inp["v_cache"].clone()
        out_def = torch.full_like(inp["q"], float("nan"))
        scratch_def = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_default.scratch_specs()
        ]
        bind_def = relative_decode.bind(
            plan_default,
            q=inp["q"],
            new_k=inp["new_k"],
            new_v=inp["new_v"],
            k_cache=k_def,
            v_cache=v_def,
            staged_k=inp["staged_k"],
            staged_v=inp["staged_v"],
            state_rows=inp["state_rows"],
            starts=inp["starts"],
            cu_seqlens_q=inp["cu_seqlens_q"],
            bias=inp["bias"],
            gate=inp["gate"],
            sink=inp["sink"],
            gated=out_def,
            scratch=scratch_def,
            softmax_scale=scale,
        )
        relative_decode.run(bind_def)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        torch.testing.assert_close(out_def, ref, atol=2e-2, rtol=2e-2)

        # Explicit 1-warp legacy override must also remain executable and numerically match.
        legacy_cfg = RelativeDecodeConfig(
            split_kv=plan_default.selection.config.split_kv,
            max_splits=plan_default.selection.config.max_splits,
            stage_rows=16,
            num_stages=4,
            num_consumer_warps=1,
            min_tiles_per_split=2,
        )
        plan_legacy = relative_decode.plan(caps, override=legacy_cfg)
        session.prepare(
            (
                plan_legacy.request(
                    name="reldec_legacy",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )
        k_leg = inp["k_cache"].clone()
        v_leg = inp["v_cache"].clone()
        out_leg = torch.full_like(inp["q"], float("nan"))
        scratch_leg = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_legacy.scratch_specs()
        ]
        bind_leg = relative_decode.bind(
            plan_legacy,
            q=inp["q"],
            new_k=inp["new_k"],
            new_v=inp["new_v"],
            k_cache=k_leg,
            v_cache=v_leg,
            staged_k=inp["staged_k"],
            staged_v=inp["staged_v"],
            state_rows=inp["state_rows"],
            starts=inp["starts"],
            cu_seqlens_q=inp["cu_seqlens_q"],
            bias=inp["bias"],
            gate=inp["gate"],
            sink=inp["sink"],
            gated=out_leg,
            scratch=scratch_leg,
            softmax_scale=scale,
        )
        relative_decode.run(bind_leg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_leg).all()
        torch.testing.assert_close(out_def, out_leg, atol=1e-2, rtol=1e-2)
        if commit_ring:
            assert torch.equal(k_def, k_leg)
            assert torch.equal(v_def, v_leg)
        else:
            assert torch.equal(k_def, inp["k_cache"])
            assert torch.equal(v_def, inp["v_cache"])


@_requires_sm121
def test_sm121_windowed_cudagraph_replay_and_autotune(tmp_path) -> None:
    dev = torch.device("cuda:0")
    batch, q_per_req, hq, hkv, window = 4, 1, 32, 4, 1024
    scale = 1.0 / math.sqrt(128.0)
    inp1 = _make_window_inputs(
        batch=batch,
        q_per_req=q_per_req,
        num_q_heads=hq,
        num_kv_heads=hkv,
        window=window,
        commit_ring=True,
        seed=501,
        device=dev,
    )
    inp2 = _make_window_inputs(
        batch=batch,
        q_per_req=q_per_req,
        num_q_heads=hq,
        num_kv_heads=hkv,
        window=window,
        commit_ring=True,
        seed=777,
        device=dev,
    )
    caps = relative_decode.Caps(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=window,
        window_left=window - 1,
        rel_extent=window,
        max_batch=batch,
        max_q_per_req=q_per_req,
        device=dev,
    )

    # 1. CUDAGraph capture + live-mutated replay on SM121 default (ncw=2).
    plan = relative_decode.plan(caps)
    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan.request(
                    name="reldec_graph",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert plan.selection.config.num_consumer_warps == 2
        scratch = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan.scratch_specs()
        ]
        k_graph = inp1["k_cache"].clone()
        v_graph = inp1["v_cache"].clone()
        out_graph = torch.full_like(inp1["q"], float("nan"))
        bind_graph = relative_decode.bind(
            plan,
            q=inp1["q"],
            new_k=inp1["new_k"],
            new_v=inp1["new_v"],
            k_cache=k_graph,
            v_cache=v_graph,
            state_rows=inp1["state_rows"],
            starts=inp1["starts"],
            cu_seqlens_q=inp1["cu_seqlens_q"],
            bias=inp1["bias"],
            gate=inp1["gate"],
            sink=inp1["sink"],
            gated=out_graph,
            scratch=scratch,
            softmax_scale=scale,
        )
        relative_decode.run(bind_graph)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                relative_decode.run(bind_graph)
            torch.cuda.synchronize()

            inp1["q"].copy_(inp2["q"])
            inp1["new_k"].copy_(inp2["new_k"])
            inp1["new_v"].copy_(inp2["new_v"])
            k_graph.copy_(inp2["k_cache"])
            v_graph.copy_(inp2["v_cache"])
            inp1["starts"].copy_(inp2["starts"])
            inp1["bias"].copy_(inp2["bias"])
            inp1["gate"].copy_(inp2["gate"])
            inp1["sink"].copy_(inp2["sink"])
            out_graph.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()

        out_eager = torch.full_like(inp2["q"], float("nan"))
        bind_eager = relative_decode.bind(
            plan,
            q=inp2["q"],
            new_k=inp2["new_k"],
            new_v=inp2["new_v"],
            k_cache=inp2["k_cache"].clone(),
            v_cache=inp2["v_cache"].clone(),
            state_rows=inp2["state_rows"],
            starts=inp2["starts"],
            cu_seqlens_q=inp2["cu_seqlens_q"],
            bias=inp2["bias"],
            gate=inp2["gate"],
            sink=inp2["sink"],
            gated=out_eager,
            scratch=scratch,
            softmax_scale=scale,
        )
        relative_decode.run(bind_eager)
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)

    # 2. Live PreparationSession(autotune=True) selects a valid DEFAULT config and matches FP32 ref.
    plan_tune = relative_decode.plan(caps)
    k_tune = inp2["k_cache"].clone()
    v_tune = inp2["v_cache"].clone()
    out_tune = torch.full_like(inp2["q"], float("nan"))

    def _bench_call(state):
        sc = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in relative_decode._preparation.scratch_specs(
                state.query, state.config, state.device
            )
        ]
        k_tmp = inp2["k_cache"].clone()
        v_tmp = inp2["v_cache"].clone()
        out_tmp = torch.empty_like(inp2["q"])
        binding = state.bind(
            plan=plan_tune,
            q=inp2["q"],
            new_k=inp2["new_k"],
            new_v=inp2["new_v"],
            k_cache=k_tmp,
            v_cache=v_tmp,
            state_rows=inp2["state_rows"],
            starts=inp2["starts"],
            cu_seqlens_q=inp2["cu_seqlens_q"],
            bias=inp2["bias"],
            gate=inp2["gate"],
            sink=inp2["sink"],
            gated=out_tmp,
            scratch=sc,
            softmax_scale=scale,
        )
        return PreparedCall(
            run=lambda b=binding: state.run(b),
            output=out_tmp,
            produce=lambda: (
                k_tmp.copy_(inp2["k_cache"]),
                v_tmp.copy_(inp2["v_cache"]),
            ),
            owners=(k_tmp, v_tmp, out_tmp, *sc),
        )

    with PreparationSession(device=dev, autotune=True, cache_dir=tmp_path) as session:
        session.prepare(
            (
                plan_tune.request(
                    name="reldec_autotune",
                    prepare_call=_bench_call,
                    benchmark_call=_bench_call,
                ),
            )
        )
        assert plan_tune.selection.config in [
            cfg for _, cfg in TUNING.eligible_plan(plan_tune.query, _SM121).candidates
        ]
        sc_tune = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_tune.scratch_specs()
        ]
        bind_tune = relative_decode.bind(
            plan_tune,
            q=inp2["q"],
            new_k=inp2["new_k"],
            new_v=inp2["new_v"],
            k_cache=k_tune,
            v_cache=v_tune,
            state_rows=inp2["state_rows"],
            starts=inp2["starts"],
            cu_seqlens_q=inp2["cu_seqlens_q"],
            bias=inp2["bias"],
            gate=inp2["gate"],
            sink=inp2["sink"],
            gated=out_tune,
            scratch=sc_tune,
            softmax_scale=scale,
        )
        relative_decode.run(bind_tune)
        torch.cuda.synchronize()
    ref2 = _reference_window_relative_decode(
        inp2["q"],
        inp2["new_k"],
        inp2["new_v"],
        inp2["k_cache"],
        inp2["v_cache"],
        inp2["state_rows"],
        inp2["starts"],
        inp2["cu_seqlens_q"],
        inp2["bias"],
        inp2["gate"],
        inp2["sink"],
        window_left=window - 1,
        softmax_scale=scale,
    )
    torch.testing.assert_close(out_tune, ref2, atol=2e-2, rtol=2e-2)
