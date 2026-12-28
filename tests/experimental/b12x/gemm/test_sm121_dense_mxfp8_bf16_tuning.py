# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SM121 dense evict_first, MXFP8 tc_gemv, and BF16 GEMV search tuning."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm.bf16_gemv._tuning import (
    GemvQuery,
    TUNING as BF16_TUNING,
    _PREFILL_TK128_TILES,
)
from b12x.gemm.blockscaled._tuning import (
    BlockscaledQuery,
    TUNING as BS_TUNING,
)
from b12x.preparation import DeviceIdentity


def _sm121(sm_count: int = 48) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=sm_count,
        product_name=f"GB10-{sm_count}",
    )


def _sm120() -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="RTX-5090",
    )


def _sm103() -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=(10, 3),
        sm_count=148,
        product_name="B300",
    )


def _dense_query(recipe: str, m: int, n: int, k: int) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe=recipe,
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        expected_m=m,
    )


@pytest.mark.parametrize("sm_count", (40, 44, 48))
@pytest.mark.parametrize("m", (1, 16, 32, 64, 128))
@pytest.mark.parametrize(
    ("recipe", "n", "k"),
    (
        ("nvfp4", 6656, 9984),
        ("nvfp4", 19968, 6656),
        ("mxfp8", 4352, 6656),
        ("mxfp8", 6656, 2048),
    ),
)
def test_sm121_single_m_tile_evict_first_default_and_audit(
    sm_count: int, m: int, recipe: str, n: int, k: int
):
    dev = _sm121(sm_count)
    q = _dense_query(recipe, m, n, k)
    default = DENSE_TUNING.default_config(q, dev)
    default_choices = [c for _, c in DENSE_TUNING.choices(q, dev)]
    assert default in default_choices
    single_m_tma = [
        c
        for c in default_choices
        if c.load_path == "tma" and not c.swap_ab and m <= c.tile_m
    ]
    assert single_m_tma
    assert all(c.evict_first is True for c in single_m_tma)

    # Audit effort lifts efficiency predicates and keeps evict_first=False reachable.
    audit_choices = [
        c for _, c in DENSE_TUNING.choices(replace(q, autotune_effort="audit"), dev)
    ]
    assert any(
        c.load_path == "tma"
        and not c.swap_ab
        and m <= c.tile_m
        and c.evict_first is False
        for c in audit_choices
    )


def test_sm121_evict_first_predicate_preserves_small_weights_and_other_arches():
    # Small weight (< 12 MiB) keeps evict_first=False reachable at default effort on SM121.
    q_small = _dense_query("nvfp4", 16, 2048, 2048)
    sm121_small = [c for _, c in DENSE_TUNING.choices(q_small, _sm121(48))]
    assert any(
        c.load_path == "tma"
        and not c.swap_ab
        and 16 <= c.tile_m
        and c.evict_first is False
        for c in sm121_small
    )

    # SM120, SM103, and device=None keep evict_first=False reachable for large weights.
    q_large = _dense_query("nvfp4", 16, 6656, 9984)
    for dev in (_sm120(), _sm103()):
        choices = [c for _, c in DENSE_TUNING.choices(q_large, dev)]
        assert DENSE_TUNING.default_config(q_large, dev) in choices
        assert any(
            c.load_path == "tma"
            and not c.swap_ab
            and 16 <= c.tile_m
            and c.evict_first is False
            for c in choices
        )
    # device=None parameter space also keeps evict_first=False reachable.
    none_space = DENSE_TUNING.parameter_space(q_large, None)
    assert any(
        p["load_path"] == "tma"
        and not p["swap_ab"]
        and 16 <= p["tile_m"]
        and p["evict_first"] is False
        for p in none_space.configurations()
    )


@pytest.mark.parametrize("sm_count", (40, 44, 48))
@pytest.mark.parametrize("m", (1, 16, 32))
def test_sm121_mxfp8_tc_gemv_wide_head_and_non_multiple24_warps(sm_count: int, m: int):
    dev = _sm121(sm_count)
    # Wide lm_head (N=101056, K=6656): admits sk in (2, 4) and mma_warps=24 (eff_w=13).
    q_head = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        out_features=101056,
        in_features=6656,
        padded_in_features=6656,
        activation_mode="auto",
        workspace_form="provided",
        workspace_nbytes=64 << 20,
    )
    default = BS_TUNING.default_config(q_head, dev)
    assert default.split_k == 1
    choices = [c for _, c in BS_TUNING.choices(q_head, dev)]
    assert default in choices
    tc_choices = [c for c in choices if c.mode == "a16" and c.a16_backend == "tc_gemv"]
    assert any(c.split_k == 4 and c.mma_warps == 24 for c in tc_choices)

    # qkv_gate (N=4352, K=6656) admits mma_warps=24 (eff_w=13) across M=1, 16, 32.
    q_qkv = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        out_features=4352,
        in_features=6656,
        padded_in_features=6656,
        activation_mode="auto",
        workspace_form="provided",
        workspace_nbytes=64 << 20,
    )
    qkv_choices = [c for _, c in BS_TUNING.choices(q_qkv, dev)]
    assert BS_TUNING.default_config(q_qkv, dev) in qkv_choices
    assert any(
        c.mode == "a16" and c.a16_backend == "tc_gemv" and c.mma_warps == 24
        for c in qkv_choices
    )


@pytest.mark.parametrize("sm_count", (40, 44, 48))
def test_sm121_bf16_gemv_medium_m_races_prefill_and_tc_split2(sm_count: int):
    dev = _sm121(sm_count)
    q = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=16,
        in_features=6656,
        out_features=1664,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
    )
    default = BF16_TUNING.default_config(q, dev)
    choices = [c for _, c in BF16_TUNING.choices(q, dev)]
    assert default in choices
    assert any(
        c.backend == "prefill" and c.prefill_tile == _PREFILL_TK128_TILES[0]
        for c in choices
    )
    assert any(c.backend == "tc" and c.split_k == 2 for c in choices)

    # Non-SM121 devices do not expose prefill at M=16.
    for other in (_sm120(), _sm103(), None):
        other_choices = [c for _, c in BF16_TUNING.choices(q, other)]
        assert BF16_TUNING.default_config(q, other) in other_choices
        assert not any(c.backend == "prefill" for c in other_choices)
