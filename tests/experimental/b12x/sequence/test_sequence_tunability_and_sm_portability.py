"""Contract tunability, SM-count portability, and GPU parity for sequence ops."""

from __future__ import annotations

from dataclasses import replace
import gc

import pytest
import torch

from b12x.preparation import (
    AutotuneEffort,
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    require_prepared,
)
from b12x.preparation.device import DetectedDevice
from b12x.preparation.tuning import CandidateIterator
from b12x.sequence import gdn_decode, gdp_prefill, kda_prefill
from b12x.sequence._shared.delta_prefill.workspace import (
    SM121_WINDOW_BYTES_BUDGET as DELTA_SM121_WINDOW_BYTES_BUDGET,
    WINDOW_BYTES_BUDGET as DELTA_WINDOW_BYTES_BUDGET,
    default_window_tiles as delta_default_window_tiles,
    tiles_capacity,
)
from b12x.sequence.gdn_decode._tuning import (
    GdnConfig,
    GdnQuery,
    TUNING as GDN_DECODE_TUNING,
)
from b12x.sequence.gdp_prefill._tuning import (
    SM120_WINDOW_BYTES_BUDGET as GDP_SM120_WINDOW_BYTES_BUDGET,
    SM121_WINDOW_BYTES_BUDGET as GDP_SM121_WINDOW_BYTES_BUDGET,
    SM12X_SHARED_MEMORY_LIMIT,
    V_SPLIT_CHOICES as GDP_V_SPLIT_CHOICES,
    GdpPrefillConfig,
    GdpPrefillQuery,
    TUNING as GDP_PREFILL_TUNING,
    default_window_tiles as gdp_default_window_tiles,
    recurrence_shared_bytes as gdp_recurrence_shared_bytes,
)
from b12x.sequence.kda_prefill._tuning import (
    KdaPrefillConfig,
    KdaPrefillQuery,
    TUNING as KDA_PREFILL_TUNING,
)

from ..conftest import require_b12x

_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
_SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
_SM121_GREEN_32 = DeviceIdentity("nvidia", (12, 1), 32, "NVIDIA GB10 GreenCtx 32SM")
_SM120_GREEN_32 = DeviceIdentity("nvidia", (12, 0), 32, "NVIDIA SM120 GreenCtx 32SM")
_SM120_110 = DeviceIdentity("nvidia", (12, 0), 110, "NVIDIA RTX PRO 5000")
_SM120_148 = DeviceIdentity("nvidia", (12, 0), 148, "NVIDIA SM120 148SM")
_SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
_SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")

_ALL_DEVICES: tuple[DeviceIdentity | None, ...] = (
    _SM121_40,
    _SM121_44,
    _SM121_48,
    _SM121_GREEN_32,
    _SM120_GREEN_32,
    _SM120_110,
    _SM120_148,
    _SM120_170,
    _SM120_188,
    _SM103_148,
    None,
)


def _choices_for_effort(contract, query, device, effort: str) -> set[object]:
    cfg = contract.configure(query, device=device)
    space = replace(cfg.space, autotune_effort=AutotuneEffort(effort))
    return {choice for _, choice in CandidateIterator(replace(cfg, space=space))}


def _kda_decode_query(
    *,
    heads: int = 32,
    max_seqs: int = 4,
    columns: int = 2,
    recover_speculative_state: bool = True,
) -> GdnQuery:
    return GdnQuery(
        gate_activation="sigmoid",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=heads,
        value_heads=heads,
        max_seqs=max_seqs,
        max_tokens=max_seqs * columns,
        state_index_columns=columns,
        max_state_slots=max_seqs * columns + 2,
        null_state_index=-1,
        recover_speculative_state=recover_speculative_state,
    )


def _scalar_gdn_decode_query(*, key_heads: int = 8, value_heads: int = 24) -> GdnQuery:
    return GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=key_heads,
        value_heads=value_heads,
        max_seqs=4,
        max_tokens=8,
        state_index_columns=2,
        max_state_slots=16,
    )


def _gdp_prefill_query(
    *,
    heads: int = 24,
    num_householder: int = 3,
    max_tokens: int = 2048,
    max_seqs: int = 4,
) -> GdpPrefillQuery:
    return GdpPrefillQuery(
        heads=heads,
        num_householder=num_householder,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_seqs * 2 + 2,
    )


def _kda_prefill_query(
    *,
    heads: int = 24,
    max_tokens: int = 4096,
    max_seqs: int = 1,
    autotune_effort: str = "default",
) -> KdaPrefillQuery:
    return KdaPrefillQuery(
        heads=heads,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=False,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_seqs * 2 + 1,
        null_state_index=0,
        autotune_effort=autotune_effort,
    )


# ---------------------------------------------------------------------------
# 1. sequence.gdn_decode: explicit recurrent_block_v parameter exposure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _ALL_DEVICES)
@pytest.mark.parametrize("recover", (True, False))
def test_gdn_decode_kda_exposes_recurrent_block_v_across_all_devices(
    device: DeviceIdentity | None,
    recover: bool,
) -> None:
    query = _kda_decode_query(
        heads=32, max_seqs=4, columns=2, recover_speculative_state=recover
    )
    expected_backend = "cutedsl" if recover else "triton"

    params = GDN_DECODE_TUNING.parameters(query, device)
    assert params == {
        "backend": (expected_backend,),
        "recurrent_block_v": (16, 32),
    }

    default = GDN_DECODE_TUNING.default_config(query, device)
    expected_default_bv = (
        16
        if recover and device is not None and device.compute_capability == (12, 1)
        else 32
    )
    assert default == GdnConfig(
        backend=expected_backend, recurrent_block_v=expected_default_bv
    )
    GDN_DECODE_TUNING.validate_config(query, default, device)

    for effort in ("off", "default", "audit"):
        choices = _choices_for_effort(GDN_DECODE_TUNING, query, device, effort)
        assert default in choices
        if effort == "off":
            assert choices == {default}
        else:
            assert choices == {
                GdnConfig(backend=expected_backend, recurrent_block_v=16),
                GdnConfig(backend=expected_backend, recurrent_block_v=32),
            }


@pytest.mark.parametrize("device", _ALL_DEVICES)
def test_gdn_decode_scalar_gdn_restricts_recurrent_block_v_in_parameter_space(
    device: DeviceIdentity | None,
) -> None:
    query = _scalar_gdn_decode_query()
    params = GDN_DECODE_TUNING.parameters(query, device)
    assert params == {"backend": ("cutedsl",), "recurrent_block_v": (32,)}

    plan = GDN_DECODE_TUNING.eligible_plan(query, device)
    assert plan.cartesian_count == 1
    assert plan.legal_count == 1
    assert {cfg for _, cfg in plan.candidates} == {
        GdnConfig(backend="cutedsl", recurrent_block_v=32)
    }

    with pytest.raises(ValueError, match="recurrent_block_v=32"):
        GDN_DECODE_TUNING.validate_config(
            query, GdnConfig(backend="cutedsl", recurrent_block_v=16), device
        )


def test_gdn_decode_compile_jobs_differentiate_recurrent_block_v() -> None:
    caps = gdn_decode.Caps(
        device=torch.device("cuda", 0),
        max_tokens=8,
        max_seqs=4,
        max_state_slots=16,
        key_heads=32,
        value_heads=32,
        state_index_columns=2,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        qk_l2norm=True,
        null_state_index=-1,
        recover_speculative_state=True,
    )
    plan = gdn_decode.plan(caps)
    detected = DetectedDevice(0, _SM121_48)
    jobs_16 = plan._compile_jobs(
        GdnConfig(backend="cutedsl", recurrent_block_v=16), detected
    )
    jobs_32 = plan._compile_jobs(
        GdnConfig(backend="cutedsl", recurrent_block_v=32), detected
    )
    assert jobs_16 != jobs_32
    assert jobs_16[0].args[1]["recurrent_block_v"] == 16
    assert jobs_32[0].args[1]["recurrent_block_v"] == 32


# ---------------------------------------------------------------------------
# 2. sequence.gdp_prefill: un-pinned compact window_tiles ladder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _ALL_DEVICES)
def test_gdp_prefill_window_tiles_ladder_is_unpinned_and_bounded(
    device: DeviceIdentity | None,
) -> None:
    assert GDP_PREFILL_TUNING.candidate_contract_version == 3
    query = _gdp_prefill_query(heads=24, num_householder=3, max_tokens=2048, max_seqs=4)
    capacity = tiles_capacity(query.max_tokens, query.max_seqs)
    w_sm121 = gdp_default_window_tiles(
        query.heads,
        query.num_householder,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=GDP_SM121_WINDOW_BYTES_BUDGET,
    )
    w_sm120 = gdp_default_window_tiles(
        query.heads,
        query.num_householder,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=GDP_SM120_WINDOW_BYTES_BUDGET,
    )
    expected_ladder = tuple(
        sorted({capacity, -(-capacity // 2), -(-capacity // 4), w_sm121, w_sm120})
    )
    assert len(expected_ladder) > 1
    assert len(expected_ladder) <= 5

    params = GDP_PREFILL_TUNING.parameters(query, device)
    assert params["window_tiles"] == expected_ladder

    default = GDP_PREFILL_TUNING.default_config(query, device)
    expected_wt = (
        w_sm121
        if device is not None and device.compute_capability == (12, 1)
        else w_sm120
    )
    assert default.window_tiles == expected_wt
    assert default.stages == 2
    GDP_PREFILL_TUNING.validate_config(query, default, device)

    for effort in ("off", "default", "audit"):
        choices = _choices_for_effort(GDP_PREFILL_TUNING, query, device, effort)
        assert default in choices
        if effort == "off":
            assert choices == {default}
        else:
            assert {cfg.window_tiles for cfg in choices} == set(expected_ladder)


def test_gdp_prefill_window_tiles_ladder_filters_smem_illegal_windows() -> None:
    # Defense-in-depth for direct TuningContract callers beyond Caps.__post_init__:
    # Caps caps prologue SMEM at tiles_capacity <= 6253, whereas a direct
    # GdpPrefillQuery(max_tokens=262144, num_householder=4) has capacity=16385,
    # exceeding SM12x recurrence SMEM even at (v_split=16, stages=2) and must be
    # filtered out by _window_tiles_candidates.
    query = _gdp_prefill_query(
        heads=24, num_householder=4, max_tokens=262144, max_seqs=1
    )
    capacity = tiles_capacity(query.max_tokens, query.max_seqs)
    assert (
        gdp_recurrence_shared_bytes(4, min(GDP_V_SPLIT_CHOICES), 2, capacity)
        > SM12X_SHARED_MEMORY_LIMIT
    )

    for device in (_SM121_48, _SM120_170, _SM103_148, None):
        windows = GDP_PREFILL_TUNING.parameters(query, device)["window_tiles"]
        default = GDP_PREFILL_TUNING.default_config(query, device)
        assert capacity not in windows
        assert default.window_tiles in windows
        assert 1 < len(windows) <= 5
        for w in windows:
            assert (
                gdp_recurrence_shared_bytes(4, min(GDP_V_SPLIT_CHOICES), 2, w)
                <= SM12X_SHARED_MEMORY_LIMIT
            )
        choices = {cfg for _, cfg in GDP_PREFILL_TUNING.choices(query, device)}
        assert default in choices
        assert {cfg.window_tiles for cfg in choices} == set(windows)


# ---------------------------------------------------------------------------
# 3. sequence.kda_prefill: 9 MiB L2 window candidate reachable on all devices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _ALL_DEVICES)
def test_kda_prefill_includes_9mib_window_candidate_on_all_devices(
    device: DeviceIdentity | None,
) -> None:
    assert KDA_PREFILL_TUNING.candidate_contract_version == 4
    # heads=24, max_tokens=4096, max_seqs=1 -> 9 MiB window is 27 tiles, which is
    # neither a power of two nor equal to capacity (257) or the 36 MiB default (111).
    base_query = _kda_prefill_query(heads=24, max_tokens=4096, max_seqs=1)
    w_9mib = delta_default_window_tiles(
        24, 4096, 1, window_bytes_budget=DELTA_SM121_WINDOW_BYTES_BUDGET
    )
    w_36mib = delta_default_window_tiles(
        24, 4096, 1, window_bytes_budget=DELTA_WINDOW_BYTES_BUDGET
    )
    assert w_9mib == 27
    assert w_36mib == 111

    default = KDA_PREFILL_TUNING.default_config(base_query, device)
    if device is not None and device.compute_capability == (12, 1):
        assert default.window_tiles == w_9mib
    else:
        assert default.window_tiles == w_36mib

    for effort in ("off", "default", "audit"):
        query = replace(base_query, autotune_effort=effort)
        choices = {cfg for _, cfg in KDA_PREFILL_TUNING.choices(query, device)}
        assert default in choices
        if effort == "off":
            assert choices == {default}
        else:
            w_choices = {cfg.window_tiles for cfg in choices}
            assert w_9mib in w_choices
            assert w_36mib in w_choices


# ---------------------------------------------------------------------------
# 4. GPU parity and CUDAGraph replay tests (gated with require_b12x())
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_gpu_gdp_prefill_window_ladder_candidates_cudagraph_parity() -> None:
    """Verify distinct window_tiles candidates from the GDP prefill ladder match FP32 oracle under CUDAGraph."""
    device = require_b12x()
    heads, num_householder, max_tokens, max_seqs, max_slots = 24, 3, 1024, 4, 12

    query = _gdp_prefill_query(
        heads=heads,
        num_householder=num_householder,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
    )
    windows = GDP_PREFILL_TUNING.parameters(query, _SM121_48)["window_tiles"]
    assert len(windows) >= 2
    wt_small, wt_wide = windows[0], windows[-1]
    assert wt_small < wt_wide

    caps = gdp_prefill.Caps(
        device=device,
        heads=heads,
        num_householder=num_householder,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        qk_l2norm=True,
        fused_gate=True,
        checkpoint_export=False,
        null_state_index=-1,
    )
    gen = torch.Generator(device=device).manual_seed(404)
    q = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    k = (
        torch.randn(
            (max_tokens, heads, num_householder, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.3
    )
    v = (
        torch.randn(
            (max_tokens, heads, num_householder, 64),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.3
    )
    a = (
        torch.randn(
            (max_tokens, heads), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.35
    )
    b = (
        torch.randn(
            (max_tokens, heads, num_householder),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.35
    )
    A_log = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.4
        - 2.0
    ).contiguous()
    dt_bias = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.3
        - 1.0
    ).contiguous()
    state_init = (
        torch.randn(
            (max_slots, heads, 64, 128),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 0.15
    )
    cu_seqlens = torch.tensor(
        [0, 304, 576, 816, 1024], dtype=torch.int32, device=device
    )
    init_idx = torch.tensor([0, -1, 2, 3], dtype=torch.int32, device=device)
    final_idx = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([4], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([1024], dtype=torch.int32, device=device)

    ref_state = state_init.clone()
    ref_out = gdp_prefill.reference.prefill_gdp(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        ref_state,
        cu_seqlens,
        init_idx,
        num_seqs,
        num_tokens,
        final_state_indices=final_idx,
        null_state_index=-1,
    )

    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for wt in (wt_small, wt_wide):
        state = state_init.clone()
        output = torch.full(
            (max_tokens, heads, 64), float("nan"), dtype=torch.bfloat16, device=device
        )
        tensors = {
            "q": q,
            "k": k,
            "v": v,
            "a": a,
            "b": b,
            "A_log": A_log,
            "dt_bias": dt_bias,
            "recurrent_state": state,
            "cu_seqlens": cu_seqlens,
            "initial_state_indices": init_idx,
            "final_state_indices": final_idx,
            "num_seqs": num_seqs,
            "num_tokens": num_tokens,
            "output": output,
        }
        inv = gdp_prefill.invocation_from_tensors(**tensors)
        cfg = GdpPrefillConfig(backend="cutedsl", v_split=32, stages=2, window_tiles=wt)
        decl = gdp_prefill.plan(caps, invocation=inv, override=cfg)

        def make_prepare_call(t_map):
            def prepare_call(prepared_state):
                (spec,) = prepared_state.layout.scratch_specs()
                t_map["scratch"] = torch.empty(
                    spec.shape, dtype=spec.dtype, device=spec.device
                )
                binding = prepared_state.bind(**t_map)
                return PreparedCall(
                    run=lambda: prepared_state.run(binding),
                    restore=lambda: t_map["recurrent_state"].copy_(state_init),
                )

            return prepare_call

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            req = decl.request(
                name=f"gdp_wt_{wt}", prepare_call=make_prepare_call(tensors)
            )
            with session.prepare((req,)):
                binding = gdp_prefill.bind(decl, **tensors)
                assert binding._state.window_tiles == wt

                state.copy_(state_init)
                output.fill_(float("nan"))
                gdp_prefill.run(binding)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                state.copy_(state_init)
                output.fill_(float("nan"))
                with torch.cuda.graph(graph):
                    gdp_prefill.run(binding)
                torch.cuda.synchronize()

                state.copy_(state_init)
                tensors["scratch"].fill_(0xA5)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()

                assert torch.isfinite(output).all()
                assert (output.float() - ref_out.float()).abs().max().item() < 6e-3
                assert (state - ref_state).abs().max().item() < 8e-3
                outputs[wt] = (output.clone(), state.clone())

    torch.testing.assert_close(
        outputs[wt_small][0], outputs[wt_wide][0], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        outputs[wt_small][1], outputs[wt_wide][1], atol=0.0, rtol=0.0
    )
    gc.collect()


@torch.no_grad()
def test_gpu_kda_prefill_9mib_window_candidate_cudagraph_parity() -> None:
    """Verify the 9 MiB L2-budget KDA prefill window candidate matches the FP32 oracle under CUDAGraph."""
    device = require_b12x()
    heads, max_tokens, max_seqs, max_slots = 24, 1024, 1, 4
    w_9mib = delta_default_window_tiles(
        heads, max_tokens, max_seqs, window_bytes_budget=DELTA_SM121_WINDOW_BYTES_BUDGET
    )
    w_36mib = delta_default_window_tiles(
        heads, max_tokens, max_seqs, window_bytes_budget=DELTA_WINDOW_BYTES_BUDGET
    )
    assert w_9mib == 27
    assert w_36mib > w_9mib

    gen = torch.Generator(device=device).manual_seed(505)
    q = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    k = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    v = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    raw_g = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    raw_beta = (
        torch.randn(
            (max_tokens, heads), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    A_log = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.2
        - 1.0
    ).contiguous()
    dt_bias = (
        torch.randn((heads, 128), dtype=torch.float32, device=device, generator=gen)
        * 0.2
    ).contiguous()
    state_init = (
        torch.randn(
            (max_slots, heads, 128, 128),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 0.1
    )
    cu_seqlens = torch.tensor([0, max_tokens], dtype=torch.int32, device=device)
    init_idx = torch.tensor([0], dtype=torch.int32, device=device)
    final_idx = torch.tensor([1], dtype=torch.int32, device=device)
    cp_idx = torch.tensor([0], dtype=torch.int32, device=device)
    cp_off = torch.tensor([0], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([max_tokens], dtype=torch.int32, device=device)

    ref_state = state_init.clone()
    ref_out = kda_prefill.reference.prefill_kda(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        ref_state,
        cu_seqlens,
        init_idx,
        final_idx,
        cp_idx,
        cp_off,
        num_seqs,
        num_tokens,
        lower_bound=-5.0,
        eps=1e-6,
        null_state_index=None,
    )

    caps = kda_prefill.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        heads=heads,
        null_state_index=None,
        checkpoint_export=False,
    )
    inv = kda_prefill.invocation_from_tensors(
        A_log=A_log, dt_bias=dt_bias, initial_state_indices=init_idx
    )

    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for wt in (w_9mib, w_36mib):
        state = state_init.clone()
        output = torch.full(
            (max_tokens, heads, 128), float("nan"), dtype=torch.bfloat16, device=device
        )
        cfg = KdaPrefillConfig(
            backend="cutedsl", v_split=64, k_split=1, stages=3, window_tiles=wt
        )
        decl = kda_prefill.plan(caps, invocation=inv, override=cfg)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            req = decl.request(
                name=f"kda_wt_{wt}",
                prepare_call=lambda _st: PreparedCall(run=lambda: None),
            )
            with session.prepare((req,)):
                scratch = torch.empty(
                    decl.memory_requirements().scratch[0].nbytes,
                    dtype=torch.uint8,
                    device=device,
                )
                binding = kda_prefill.bind(
                    decl,
                    q=q,
                    k=k,
                    v=v,
                    raw_g=raw_g,
                    raw_beta=raw_beta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    recurrent_state=state,
                    cu_seqlens=cu_seqlens,
                    initial_state_indices=init_idx,
                    final_state_indices=final_idx,
                    checkpoint_state_indices=cp_idx,
                    checkpoint_offsets=cp_off,
                    num_seqs=num_seqs,
                    num_tokens=num_tokens,
                    output=output,
                    scratch=scratch,
                )
                assert binding._state.window_tiles == wt

                state.copy_(state_init)
                output.fill_(float("nan"))
                kda_prefill.run(binding, lower_bound=-5.0, eps=1e-6)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                state.copy_(state_init)
                output.fill_(float("nan"))
                with torch.cuda.graph(graph):
                    kda_prefill.run(binding, lower_bound=-5.0, eps=1e-6)
                torch.cuda.synchronize()

                state.copy_(state_init)
                scratch.fill_(0x5A)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()

                assert torch.isfinite(output).all()
                assert torch.isfinite(state[1]).all()
                torch.testing.assert_close(output, ref_out, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(state[1], ref_state[1], atol=2e-2, rtol=2e-2)
                outputs[wt] = (output.clone(), state[1].clone())

    torch.testing.assert_close(
        outputs[w_9mib][0], outputs[w_36mib][0], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        outputs[w_9mib][1], outputs[w_36mib][1], atol=0.0, rtol=0.0
    )
    gc.collect()


@torch.no_grad()
def test_gpu_gdn_decode_kda_recovery_block_v_choices_cudagraph_parity() -> None:
    """Verify both recurrent_block_v choices (16 and 32) agree bit-for-bit and match the FP32 oracle under CUDAGraph."""
    device = require_b12x()
    heads, max_seqs, columns = 32, 4, 2
    max_tokens = max_seqs * columns
    slots = max_seqs * (columns + 1) + 2

    caps = gdn_decode.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=columns,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        qk_l2norm=True,
        null_state_index=-1,
        recover_speculative_state=True,
    )
    gen = torch.Generator(device=device).manual_seed(606)

    def randn(shape, dtype, scale):
        return (
            torch.randn(shape, dtype=torch.float32, device=device, generator=gen)
            .mul_(scale)
            .to(dtype)
            .contiguous()
        )

    qsl = torch.arange(0, max_tokens + 1, columns, dtype=torch.int32, device=device)
    state_indices = torch.arange(
        max_seqs * columns, dtype=torch.int32, device=device
    ).view(max_seqs, columns)
    src_idx = state_indices[:, 0].contiguous()
    dst_idx = torch.arange(
        max_seqs * columns, max_seqs * (columns + 1), dtype=torch.int32, device=device
    )

    base_args = {
        "mixed_qkv": randn((max_tokens, caps.packed_qkv_width), torch.bfloat16, 0.25),
        "raw_g": randn((max_tokens, heads, 128), torch.bfloat16, 0.25),
        "raw_beta": randn((max_tokens, heads), torch.bfloat16, 0.25),
        "z": randn((max_tokens, heads, 128), torch.bfloat16, 0.25),
        "A_log": randn((heads,), torch.float32, 0.1),
        "dt_bias": randn((heads, 128), torch.float32, 0.1),
        "norm_weight": (1.0 + randn((128,), torch.float32, 0.05)).contiguous(),
        "recurrent_state": randn((slots, heads, 128, 128), torch.float32, 0.1),
        "query_start_loc": qsl,
        "num_accepted_tokens": torch.ones(
            (max_seqs,), dtype=torch.int32, device=device
        ),
        "state_indices": state_indices,
        "num_seqs": torch.tensor([max_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([max_tokens], dtype=torch.int32, device=device),
    }

    oracle_state = base_args["recurrent_state"].clone()
    oracle_out = gdn_decode.reference.decode_kda(
        base_args["mixed_qkv"],
        base_args["raw_g"],
        base_args["raw_beta"],
        base_args["z"],
        base_args["A_log"],
        base_args["dt_bias"],
        base_args["norm_weight"],
        oracle_state,
        base_args["query_start_loc"],
        base_args["num_accepted_tokens"],
        base_args["state_indices"],
        base_args["num_seqs"],
        base_args["num_tokens"],
        heads=heads,
        lower_bound=-5.0,
        eps=1e-6,
        qk_l2norm=True,
        null_state_index=-1,
    )
    oracle_final = oracle_state[state_indices[:, columns - 1]]

    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for bv in (16, 32):
        args = {
            **base_args,
            "recurrent_state": base_args["recurrent_state"].clone(),
            "output": torch.full(
                (max_tokens, heads, 128),
                float("nan"),
                dtype=torch.bfloat16,
                device=device,
            ),
            "correction_cache": torch.full(
                (slots, heads, columns, 128),
                float("nan"),
                dtype=torch.float32,
                device=device,
            ),
            "kg_cache": torch.full(
                (slots, heads, columns, 256),
                float("nan"),
                dtype=torch.bfloat16,
                device=device,
            ),
        }
        inv_args = {
            k: v for k, v in args.items() if k not in ("correction_cache", "kg_cache")
        }
        decl = gdn_decode.plan(
            caps,
            invocation=gdn_decode.invocation_from_tensors(caps, **inv_args),
            override=GdnConfig(backend="cutedsl", recurrent_block_v=bv),
        )

        def make_prepare_call(a_map):
            def prepare_call(prepared_state):
                (spec,) = prepared_state.layout.scratch_specs()
                binding = prepared_state.bind_kda(
                    scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
                    **a_map,
                )
                return PreparedCall(
                    run=lambda: prepared_state.run(binding, lower_bound=-5.0),
                    output=binding.output,
                )

            return prepare_call

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            req = decl.request(
                name=f"kda_rec_bv_{bv}", prepare_call=make_prepare_call(args)
            )
            with session.prepare((req,)):
                state_obj = require_prepared(decl, "attention.gdn")
                assert state_obj.layout.recurrent_block_v == bv
                (spec,) = state_obj.layout.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                binding = gdn_decode.bind_kda(decl, scratch=scratch, **args)
                commit_binding = gdn_decode.bind_kda_commit(
                    decl,
                    scratch=scratch,
                    state_base_addrs=torch.tensor(
                        [args["recurrent_state"].data_ptr()],
                        dtype=torch.int64,
                        device=device,
                    ),
                    state_block_strides=torch.tensor(
                        [args["recurrent_state"].stride(0)],
                        dtype=torch.int64,
                        device=device,
                    ),
                    correction_cache_base_addrs=torch.tensor(
                        [args["correction_cache"].data_ptr()],
                        dtype=torch.int64,
                        device=device,
                    ),
                    correction_cache_block_strides=torch.tensor(
                        [args["correction_cache"].stride(0)],
                        dtype=torch.int64,
                        device=device,
                    ),
                    kg_cache_base_addrs=torch.tensor(
                        [args["kg_cache"].data_ptr()],
                        dtype=torch.int64,
                        device=device,
                    ),
                    kg_cache_block_strides=torch.tensor(
                        [args["kg_cache"].stride(0)],
                        dtype=torch.int64,
                        device=device,
                    ),
                    A_log=args["A_log"].unsqueeze(0).contiguous(),
                    dt_bias=args["dt_bias"].unsqueeze(0).contiguous(),
                    state_indices=src_idx,
                    commit_lens=torch.full(
                        (max_seqs,), columns, dtype=torch.int32, device=device
                    ),
                    final_state_indices=dst_idx,
                    boundary_state_indices=torch.full(
                        (max_seqs,), -1, dtype=torch.int32, device=device
                    ),
                    boundary_recovery_lens=torch.zeros(
                        (max_seqs,), dtype=torch.int32, device=device
                    ),
                )

                gdn_decode.run_kda(binding, lower_bound=-5.0, apply_output_norm=True)
                gdn_decode.run_kda_commit(commit_binding, lower_bound=-5.0)
                torch.cuda.synchronize()

                args["output"].fill_(float("nan"))
                args["correction_cache"].fill_(float("nan"))
                args["kg_cache"].fill_(float("nan"))
                args["recurrent_state"][dst_idx] = float("nan")

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gdn_decode.run_kda(
                        binding, lower_bound=-5.0, apply_output_norm=True
                    )
                    gdn_decode.run_kda_commit(commit_binding, lower_bound=-5.0)
                graph.replay()
                torch.cuda.synchronize()

                assert torch.isfinite(args["output"]).all()
                assert torch.isfinite(args["recurrent_state"][dst_idx]).all()
                torch.testing.assert_close(
                    args["output"], oracle_out, atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    args["recurrent_state"][dst_idx],
                    oracle_final,
                    atol=2e-3,
                    rtol=2e-3,
                )
                results[bv] = (
                    args["output"].clone(),
                    args["recurrent_state"][dst_idx].clone(),
                )

    torch.testing.assert_close(results[16][0], results[32][0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(results[16][1], results[32][1], atol=0.0, rtol=0.0)
    gc.collect()
