"""CPU contract and live CUDA tests for PRQ (NRV2/NRV3) TC-GEMV tuning search expansion."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.utils.device import limit_active_sm_count
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._a16 import _weight_parts
from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery, TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

from .test_prq_dense import _assert_close, _prq2_weights, _prq3_weights, _reference_mm


def _sm121_device(sm_count: int = 48) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        product_name=f"GB10-{sm_count}",
        compute_capability=(12, 1),
        sm_count=sm_count,
    )


def _sm120_device(sm_count: int = 170) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        product_name=f"SM120-{sm_count}",
        compute_capability=(12, 0),
        sm_count=sm_count,
    )


def _tc_tuples(
    query: BlockscaledQuery, device: DeviceIdentity | None
) -> set[tuple[int, int, int]]:
    return {
        (cfg.tile_n, cfg.split_k, cfg.mma_warps)
        for _, cfg in TUNING.choices(query, device)
        if cfg.mode == "a16" and cfg.a16_backend == "tc_gemv"
    }


def test_prq_tuning_candidate_contract_version():
    assert TUNING.candidate_contract_version == 89


@pytest.mark.parametrize("recipe", ("nrv2", "nrv2_g16", "nrv3_g128", "nrv3_g16"))
@pytest.mark.parametrize("m", (1, 4, 8))
def test_prq_small_m_exposes_warps_k_16_on_wide_shapes(recipe, m):
    dev = _sm121_device(48)
    # Wide N >= 4096 and K >= 4096 (kb_total >= 16) admit warps_k=16 at default effort.
    for k in (4096, 5120, 5376, 8192):
        q = BlockscaledQuery(
            recipe=recipe,
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=4096,
            autotune_effort="default",
        )
        cands = _tc_tuples(q, dev)
        assert (16, 1, 16) in cands

    # Narrow N < 4096 excludes warps_k=16 from default effort while keeping it reachable in audit.
    q_narrow_def = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=4096,
        padded_in_features=4096,
        out_features=2048,
        autotune_effort="default",
    )
    q_narrow_aud = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=4096,
        padded_in_features=4096,
        out_features=2048,
        autotune_effort="audit",
    )
    assert (16, 1, 16) not in _tc_tuples(q_narrow_def, dev)
    assert (16, 1, 16) in _tc_tuples(q_narrow_aud, dev)


@pytest.mark.parametrize("recipe", ("nrv2", "nrv2_g16", "nrv3_g128", "nrv3_g16"))
@pytest.mark.parametrize("m", (12, 16, 24, 28, 32))
def test_prq_mid_m_exposes_tile_n_16_and_16_warp_tiles(recipe, m):
    dev = _sm121_device(48)
    q_def = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=4096,
        padded_in_features=4096,
        out_features=8192,
        autotune_effort="default",
    )
    cands_def = _tc_tuples(q_def, dev)
    assert (16, 1, 4) in cands_def
    assert (16, 1, 8) in cands_def
    assert (16, 1, 16) not in cands_def
    assert (32, 1, 4) in cands_def
    assert (32, 1, 8) in cands_def
    assert (64, 1, 2) in cands_def
    assert (64, 1, 4) in cands_def

    q_aud = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=4096,
        padded_in_features=4096,
        out_features=8192,
        autotune_effort="audit",
    )
    cands_aud = _tc_tuples(q_aud, dev)
    assert cands_def.issubset(cands_aud)
    assert (16, 1, 16) in cands_aud
    assert (16, 1, 2) in cands_aud
    assert (32, 1, 2) in cands_aud

    # Non-multiple-of-4 kb_total (K=5376 -> 21 blocks) keeps w=3 alongside w=4 and w=8 for tile_n=32.
    q_k5376 = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=5376,
        padded_in_features=5376,
        out_features=4096,
        autotune_effort="default",
    )
    cands_5376 = _tc_tuples(q_k5376, dev)
    assert (32, 1, 3) in cands_5376
    assert (32, 1, 4) in cands_5376
    assert (32, 1, 8) in cands_5376


@pytest.mark.parametrize(
    "dev",
    (_sm121_device(48), _sm121_device(44), _sm121_device(40), _sm120_device(170)),
)
@pytest.mark.parametrize("recipe", ("nrv2", "nrv2_g16", "nrv3_g128", "nrv3_g16"))
def test_prq_defaults_valid_and_unique_across_sm_counts_and_odd_k(dev, recipe):
    for m in (1, 8, 12, 24, 32):
        for n, k in ((512, 3072), (1040, 1280), (4096, 4096), (4096, 5376)):
            for effort in ("off", "default", "audit"):
                q = BlockscaledQuery(
                    recipe=recipe,
                    num_tokens=m,
                    in_features=k,
                    padded_in_features=k,
                    out_features=n,
                    autotune_effort=effort,
                )
                default_cfg = TUNING.default_config(q, dev)
                TUNING.validate_config(q, default_cfg, dev)
                choices = [cfg for _, cfg in TUNING.choices(q, dev)]
                assert default_cfg in choices
                for cfg in choices:
                    TUNING.validate_config(q, cfg, dev)
                tc_eq = [
                    repr(TUNING.equivalence_key(q, dev, cfg))
                    for cfg in choices
                    if cfg.mode == "a16" and cfg.a16_backend == "tc_gemv"
                ]
                assert len(tc_eq) == len(set(tc_eq))


def test_prq_validate_config_rejects_out_of_range_warps():
    dev = _sm121_device(48)
    q = BlockscaledQuery(
        recipe="nrv2",
        num_tokens=16,
        in_features=4096,
        padded_in_features=4096,
        out_features=4096,
    )
    for bad_tn, bad_w in ((16, 0), (16, 17), (32, 16), (64, 8)):
        cfg = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=bad_tn,
            tile_k=256,
            split_k=1,
            mma_warps=bad_w,
            a16_backend="tc_gemv",
        )
        with pytest.raises(ValueError, match="invalid NRV2 TC-GEMV"):
            TUNING.validate_config(q, cfg, dev)


def _make_call(src, w, out, ws):
    pv, sc, gn, _ = _weight_parts(w)
    src_seed = src.clone()
    return lambda state: PreparedCall(
        run=lambda: state.run(src, pv, sc, gn, out=out, workspace=ws),
        produce=lambda: src.copy_(src_seed),
    )


@pytest.mark.parametrize(
    ("recipe", "g", "m", "n", "k", "tile_n", "split_k", "mma_warps"),
    [
        ("nrv2", 128, 4, 4096, 5120, 16, 1, 16),
        ("nrv2", 128, 24, 4096, 4096, 16, 1, 4),
        ("nrv2", 128, 16, 4096, 4096, 32, 1, 8),
        ("nrv2", 128, 28, 4096, 4096, 64, 2, 4),
        ("nrv2", 128, 4, 512, 3072, 16, 2, 6),
        ("nrv3_g16", 16, 4, 4096, 5120, 16, 1, 16),
        ("nrv3_g16", 16, 12, 4096, 4096, 16, 1, 8),
        ("nrv3_g16", 16, 16, 4096, 4096, 32, 1, 8),
        ("nrv3_g16", 16, 16, 4096, 4096, 64, 2, 4),
        ("nrv3_g128", 128, 4, 512, 3072, 16, 2, 6),
    ],
)
def test_prq_unlocked_schedules_cuda_parity(
    recipe, g, m, n, k, tile_n, split_k, mma_warps
):
    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(17)
    if recipe.startswith("nrv2"):
        seeds, scales, ref_w = _prq2_weights(n, k, g)
    else:
        seeds, scales, ref_w = _prq3_weights(n, k, g)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe=recipe)
    src = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ws = torch.zeros(16 << 20, device=device, dtype=torch.uint8)
    q = blockscaled.query_from_call(
        src, weight, activation_mode="a16", out=out, workspace=ws
    )
    override = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=256,
        split_k=split_k,
        mma_warps=mma_warps,
        a16_backend="tc_gemv",
    )
    plan = blockscaled.plan(q, override=override)
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="prq_parity", prepare_call=_make_call(src, weight, out, ws)
                ),
            )
        )
        out.fill_(float("nan"))
        blockscaled.mm(src, weight, out=out, workspace=ws, plan=plan)
        torch.cuda.synchronize(device)
    _assert_close(out, _reference_mm(src, ref_w.to(device)))


@pytest.mark.parametrize("sm_cap", (None, 40))
def test_prq_preparation_session_autotune_parity_48sm_and_40sm(sm_cap):
    from contextlib import nullcontext

    from ..conftest import require_b12x

    device = require_b12x()
    ctx = (
        limit_active_sm_count(sm_cap, device=device)
        if sm_cap is not None
        else nullcontext()
    )
    with ctx:
        for recipe, g, m, n, k in (
            ("nrv3_g16", 16, 4, 4096, 4096),
            ("nrv2", 128, 24, 4096, 4096),
        ):
            torch.manual_seed(23)
            if recipe.startswith("nrv2"):
                seeds, scales, ref_w = _prq2_weights(n, k, g)
            else:
                seeds, scales, ref_w = _prq3_weights(n, k, g)
            weight = blockscaled.pack_weight(
                seeds.to(device), scales.to(device), recipe=recipe
            )
            src = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
            out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
            ws = torch.zeros(16 << 20, device=device, dtype=torch.uint8)
            q = blockscaled.query_from_call(
                src, weight, activation_mode="a16", out=out, workspace=ws
            )
            plan = blockscaled.plan(q)
            with PreparationSession(device=device, autotune=True) as session:
                session.prepare(
                    (
                        plan.request(
                            name=f"{recipe}_m{m}",
                            prepare_call=_make_call(src, weight, out, ws),
                            benchmark_call=_make_call(src, weight, out, ws),
                        ),
                    )
                )
                out.fill_(float("nan"))
                blockscaled.mm(src, weight, out=out, workspace=ws, plan=plan)
                torch.cuda.synchronize(device)
            _assert_close(out, _reference_mm(src, ref_w.to(device)))
