# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract and CUDA-graph parity tests for FP8 DSA indexer search levels
and SM-count-generalized MXFP4 multi-query q_tile tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
from b12x.attention.dsa_indexer._mxfp4_tuning import effective_device_sms
from b12x.attention.dsa_indexer._preparation import (
    _compile_indexer_context_key,
    _scratch_caps,
)
from b12x.attention.dsa_indexer._tuning import (
    FP8_ROUTE_AUTO,
    FP8_ROUTE_PACKED_CONTIGUOUS,
    FP8_ROUTE_PAGED_FUSED,
    FP8_ROUTE_PAGED_TILED,
    FP8_ROUTE_PREFILL_FUSED,
    FUSED_MERGE_AUTO,
    FUSED_MERGE_COOPERATIVE,
    FUSED_MERGE_SERIAL,
    TUNING,
    DsaIndexerConfig,
    DsaIndexerQuery,
    _equivalence,
    _resolve_fp8_effective_route,
)
from b12x.attention.dsa_indexer.fused_indexer import _FORCE_LAST_CTA
from b12x.attention.dsa_indexer.scratch import (
    B12XIndexerPagedScratchCaps,
    plan_indexer_paged_scratch,
    plan_indexer_scratch,
)
from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation.tuning import ParameterBinding

from tests.experimental.b12x.conftest import require_b12x

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _make_fp8_query(
    *,
    mode: str = "decode",
    rows: int = 8,
    heads: int = 64,
    topk: int = 512,
    max_pages: int = 512,
    page_size: int = 64,
    route: str = "auto",
    score_mode: str = "dsa",
    shared_page_table: bool | None = None,
    output_physical_slots: bool = False,
    active_sm_count: int = 0,
    reserve_sms: int = 0,
    effort: str = "default",
    operands: dict[str, object] | None = None,
) -> DsaIndexerQuery:
    if shared_page_table is None:
        shared_page_table = mode == "prefill"
    if operands is None:
        row_bytes = page_size * (128 + 4)
        operands = {
            "q_fp8": {
                "shape": (rows, heads, 128),
                "strides": (heads * 128, 128, 1),
                "dtype": "float8_e4m3fn",
                "alignment": 16,
            },
            "query_weights": {
                "shape": (rows, heads),
                "strides": (heads, 1),
                "dtype": "float32",
                "alignment": 16,
            },
            "index_k_cache": {
                "shape": (1, row_bytes),
                "strides": (row_bytes, 1),
                "dtype": "uint8",
                "alignment": 16,
            },
            "page_table": {
                "shape": (1 if shared_page_table else rows, max_pages),
                "strides": (0 if shared_page_table else max_pages, 1),
                "dtype": "int32",
                "alignment": 16,
            },
            "cache_lengths": {
                "shape": (rows,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "active_width": None,
            "output_indices": {
                "shape": (rows, topk),
                "strides": (topk, 1),
                "dtype": "int32",
                "alignment": 16,
            },
            "output_scores": {
                "shape": (rows, topk),
                "strides": (topk, 1),
                "dtype": "float32",
                "alignment": 16,
            },
        }
    return DsaIndexerQuery(
        source_layout="paged",
        mode=mode,
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=heads,
        num_idx_heads=1,
        max_q_rows=rows,
        max_k_rows=max_pages * page_size,
        top_k=topk,
        page_size=page_size,
        score_mode=score_mode,
        shared_page_table=shared_page_table,
        max_page_table_width=max_pages,
        route=route,
        output_physical_slots=output_physical_slots,
        supertile_k=0,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping(operands),
        cache_format="fp8",
        active_sm_count=active_sm_count,
        reserve_sms=reserve_sms,
        autotune_effort=effort,
    )


def _make_mxfp4_prefill_query(
    *,
    rows: int,
    width: int = 32768,
    heads: int = 32,
    active_sm_count: int = 0,
    effort: str = "default",
) -> DsaIndexerQuery:
    return DsaIndexerQuery(
        source_layout="paged",
        mode="prefill",
        dtype="bfloat16",
        kv_dtype="mxfp4",
        num_q_heads=heads,
        num_idx_heads=heads,
        max_q_rows=rows,
        max_k_rows=width,
        top_k=512,
        page_size=64,
        score_mode="dsa",
        shared_page_table=True,
        max_page_table_width=width // 64,
        route="auto",
        output_physical_slots=False,
        supertile_k=0,
        prefill_block_k=0,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping({"page_table": {"shape": (1, width // 64)}}),
        cache_format="mxfp4",
        active_sm_count=active_sm_count,
        autotune_effort=effort,
    )


def test_dsa_indexer_schema_and_knobs_contract() -> None:
    assert TUNING.query_schema_version == 26
    assert TUNING.config_schema_version == 26
    assert TUNING.candidate_contract_version == 20
    knobs_by_name = {knob.name: knob for knob in TUNING.knobs}
    assert {
        "backend",
        "fused_merge",
        "mxfp4",
        "fp8_route",
        "fp8_ctas_per_group",
    } == set(knobs_by_name)
    assert knobs_by_name["fp8_route"].binding is ParameterBinding.COMPILE
    assert knobs_by_name["fp8_ctas_per_group"].binding is ParameterBinding.COMPILE


def test_dsa_indexer_config_from_config_backward_compatibility() -> None:
    legacy = DsaIndexerConfig.from_config(
        FrozenMapping(
            {
                "backend": "native",
                "fused_merge": FUSED_MERGE_AUTO,
                "mxfp4": None,
            }
        )
    )
    assert legacy == DsaIndexerConfig(
        backend="native",
        fused_merge=FUSED_MERGE_AUTO,
        mxfp4=None,
        fp8_route=FP8_ROUTE_AUTO,
        fp8_ctas_per_group=None,
    )

    explicit = DsaIndexerConfig(
        backend="native",
        fused_merge=FUSED_MERGE_AUTO,
        mxfp4=None,
        fp8_route=FP8_ROUTE_PAGED_FUSED,
        fp8_ctas_per_group=6,
    )
    assert DsaIndexerConfig.from_config(FrozenMapping(explicit.to_dict())) == explicit
    assert TUNING.encode_config(explicit) == explicit.to_dict()

    with pytest.raises(ValueError, match="DSA indexer config"):
        DsaIndexerConfig.from_config(
            FrozenMapping({**explicit.to_dict(), "unknown_knob": 1})
        )
    with pytest.raises(ValueError, match="DSA indexer config"):
        DsaIndexerConfig.from_config(FrozenMapping({"backend": "native"}))


@pytest.mark.parametrize(
    "device,active_sm_count",
    [
        (SM121_48, 0),
        (SM121_44, 0),
        (SM121_40, 0),
        (SM121_48, 32),
        (SM120_188, 0),
    ],
)
@pytest.mark.parametrize(
    "rows,heads,topk",
    [
        (4, 32, 2048),
        (8, 64, 512),
        (14, 32, 2048),
        (24, 64, 512),
    ],
)
def test_fp8_decode_search_space_races_route_and_ctas_across_sm_variants(
    monkeypatch,
    device: DeviceIdentity,
    active_sm_count: int,
    rows: int,
    heads: int,
    topk: int,
) -> None:
    monkeypatch.delenv("B12X_FUSED_INDEXER", raising=False)
    max_pages = 512

    q_off = _make_fp8_query(
        mode="decode",
        rows=rows,
        heads=heads,
        topk=topk,
        max_pages=max_pages,
        active_sm_count=active_sm_count,
        effort="off",
    )
    default_cfg = TUNING.default_config(q_off, device)
    assert default_cfg == DsaIndexerConfig(
        backend="native",
        fused_merge=FUSED_MERGE_AUTO,
        mxfp4=None,
        fp8_route=FP8_ROUTE_AUTO,
        fp8_ctas_per_group=None,
    )
    off_plan = TUNING.eligible_plan(q_off, device)
    assert [cfg for _, cfg in off_plan.candidates] == [default_cfg]

    eff_sms = effective_device_sms(q_off, device)
    default_c = max(1, min(max_pages, eff_sms // rows))
    expected_rungs = {
        default_c,
        max(1, default_c // 2),
        min(max_pages, default_c * 2),
    }

    for effort in ("default", "audit"):
        query = replace(q_off, autotune_effort=effort)
        plan = TUNING.eligible_plan(query, device)
        cfgs = [cfg for _, cfg in plan.candidates]
        assert 2 <= len(cfgs) <= 6
        assert default_cfg in cfgs
        assert {cfg.fused_merge for cfg in cfgs} == {FUSED_MERGE_AUTO}
        for cfg in cfgs:
            TUNING.validate_config(query, cfg, device)

        resolved_routes = {
            _resolve_fp8_effective_route(query, cfg, device) for cfg in cfgs
        }
        assert resolved_routes == {FP8_ROUTE_PAGED_FUSED, FP8_ROUTE_PAGED_TILED}

        fused_ctas = {
            default_c if cfg.fp8_ctas_per_group is None else cfg.fp8_ctas_per_group
            for cfg in cfgs
            if _resolve_fp8_effective_route(query, cfg, device) == FP8_ROUTE_PAGED_FUSED
        }
        assert fused_ctas == expected_rungs
        assert len(cfgs) == 1 + len(expected_rungs)


@pytest.mark.parametrize("device", [SM121_48, SM121_44, SM121_40, SM120_188])
@pytest.mark.parametrize(
    "heads,topk", [(4, 2048), (8, 512), (14, 2048), (15, 2048), (32, 2048)]
)
def test_fp8_prefill_search_space_races_prefill_fused_without_env_var(
    monkeypatch, device: DeviceIdentity, heads: int, topk: int
) -> None:
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    q_off = _make_fp8_query(
        mode="prefill",
        rows=512,
        heads=heads,
        topk=topk,
        max_pages=512,
        shared_page_table=True,
        effort="off",
    )
    default_cfg = TUNING.default_config(q_off, device)
    assert _resolve_fp8_effective_route(q_off, default_cfg, device) == (
        FP8_ROUTE_PACKED_CONTIGUOUS
    )
    assert [cfg for _, cfg in TUNING.eligible_plan(q_off, device).candidates] == [
        default_cfg
    ]

    for effort in ("default", "audit"):
        query = replace(q_off, autotune_effort=effort)
        cfgs = [cfg for _, cfg in TUNING.eligible_plan(query, device).candidates]
        assert len(cfgs) == 2
        assert default_cfg in cfgs
        assert all(cfg.fp8_ctas_per_group is None for cfg in cfgs)
        resolved = {_resolve_fp8_effective_route(query, cfg, device) for cfg in cfgs}
        assert resolved == {FP8_ROUTE_PACKED_CONTIGUOUS, FP8_ROUTE_PREFILL_FUSED}
        for cfg in cfgs:
            TUNING.validate_config(query, cfg, device)

    # Enabling B12X_FUSED_FP8_PREFILL=1 changes off-effort default on SM121 H=4,
    # while default effort still deduplicates to exactly the same 2 routes.
    if device.compute_capability == (12, 1) and heads == 4:
        monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "1")
        assert _resolve_fp8_effective_route(q_off, default_cfg, device) == (
            FP8_ROUTE_PREFILL_FUSED
        )
        q_def = replace(q_off, autotune_effort="default")
        cfgs_env = [cfg for _, cfg in TUNING.eligible_plan(q_def, device).candidates]
        assert len(cfgs_env) == 2
        assert {
            _resolve_fp8_effective_route(q_def, cfg, device) for cfg in cfgs_env
        } == {FP8_ROUTE_PACKED_CONTIGUOUS, FP8_ROUTE_PREFILL_FUSED}


def test_fp8_prefill_ineligible_shapes_do_not_admit_prefill_fused() -> None:
    base = _make_fp8_query(
        mode="prefill",
        rows=512,
        heads=4,
        topk=2048,
        max_pages=512,
        shared_page_table=True,
        effort="default",
    )
    ineligible_queries = [
        replace(base, num_q_heads=33),
        replace(base, num_q_heads=64),
        replace(base, score_mode="msa"),
        replace(base, page_size=128),
        replace(base, shared_page_table=False),
        replace(
            base,
            operands=FrozenMapping(
                {
                    **dict(base.operands),
                    "index_k_cache": FrozenMapping(
                        {**dict(base.operands["index_k_cache"]), "strides": (8452, 1)}
                    ),
                }
            ),
        ),
        replace(
            base,
            operands=FrozenMapping(
                {
                    **dict(base.operands),
                    "q_fp8": FrozenMapping(
                        {**dict(base.operands["q_fp8"]), "alignment": 8}
                    ),
                }
            ),
        ),
    ]
    for query in ineligible_queries:
        for dev in (SM121_48, SM120_188):
            cfgs = [cfg for _, cfg in TUNING.eligible_plan(query, dev).candidates]
            assert cfgs == [TUNING.default_config(query, dev)]
            with pytest.raises(ValueError, match="prefill_fused"):
                TUNING.validate_config(
                    query,
                    DsaIndexerConfig(
                        backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED
                    ),
                    dev,
                )
    # float16 query_weights is invalid for both prefill_fused and packed_contiguous.
    q_f16 = replace(
        base,
        operands=FrozenMapping(
            {
                **dict(base.operands),
                "query_weights": FrozenMapping(
                    {**dict(base.operands["query_weights"]), "dtype": "float16"}
                ),
            }
        ),
    )
    for dev in (SM121_48, SM120_188):
        with pytest.raises(ValueError, match="prefill_fused"):
            TUNING.validate_config(
                q_f16,
                DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
                dev,
            )
        with pytest.raises(ValueError, match="float32 query_weights"):
            TUNING.validate_config(
                q_f16,
                DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_AUTO),
                dev,
            )


@pytest.mark.parametrize("device", [SM103_148, None])
@pytest.mark.parametrize(
    "mode,heads,topk", [("decode", 32, 2048), ("prefill", 4, 2048)]
)
def test_fp8_sm103_and_deviceless_preserve_singleton_defaults(
    device: DeviceIdentity | None, mode: str, heads: int, topk: int
) -> None:
    for effort in ("off", "default", "audit"):
        query = _make_fp8_query(
            mode=mode,
            rows=8 if mode == "decode" else 512,
            heads=heads,
            topk=topk,
            effort=effort,
        )
        default_cfg = TUNING.default_config(query, device)
        assert default_cfg.fp8_route == FP8_ROUTE_AUTO
        assert default_cfg.fp8_ctas_per_group is None
        cfgs = [cfg for _, cfg in TUNING.eligible_plan(query, device).candidates]
        assert cfgs == [default_cfg]


def test_fp8_explicit_route_pins_request_ids_and_kill_switch_stay_singleton(
    monkeypatch,
) -> None:
    # Explicit query.route pins remain singleton in parameter_space.
    for mode, route, heads in (
        ("decode", "paged_tiled", 32),
        ("decode", "paged_fused", 32),
        ("prefill", "packed_contiguous", 4),
        ("prefill", "prefill_fused", 4),
    ):
        query = _make_fp8_query(
            mode=mode,
            rows=8 if mode == "decode" else 512,
            heads=heads,
            topk=2048,
            route=route,
            effort="default",
        )
        assert [cfg for _, cfg in TUNING.eligible_plan(query, SM121_48).candidates] == [
            TUNING.default_config(query, SM121_48)
        ]

    # Grouped request_ids decode keeps paged_grouped singleton.
    base_dec = _make_fp8_query(
        mode="decode", rows=4, heads=4, topk=2048, effort="default"
    )
    grouped = replace(
        base_dec,
        operands=FrozenMapping(
            {
                **dict(base_dec.operands),
                "request_ids": FrozenMapping(
                    {"shape": (4,), "strides": (1,), "dtype": "int32", "alignment": 16}
                ),
            }
        ),
    )
    assert [cfg for _, cfg in TUNING.eligible_plan(grouped, SM121_48).candidates] == [
        TUNING.default_config(grouped, SM121_48)
    ]

    # B12X_FUSED_INDEXER=0 disables paged_fused candidates.
    monkeypatch.setenv("B12X_FUSED_INDEXER", "0")
    assert [cfg for _, cfg in TUNING.eligible_plan(base_dec, SM121_48).candidates] == [
        TUNING.default_config(base_dec, SM121_48)
    ]


def test_fp8_validate_config_rejects_invalid_combinations() -> None:
    dec_q = _make_fp8_query(mode="decode", rows=4, heads=32, topk=2048, max_pages=64)
    pre_q = _make_fp8_query(mode="prefill", rows=512, heads=4, topk=2048, max_pages=512)
    mxfp4_q = _make_mxfp4_prefill_query(rows=1024)

    with pytest.raises(ValueError, match="unsupported fp8_route"):
        TUNING.validate_config(
            dec_q, DsaIndexerConfig(backend="native", fp8_route="bogus"), SM121_48
        )
    for bad_ctas in (0, -2, True, False):
        with pytest.raises(ValueError, match="fp8_ctas_per_group"):
            TUNING.validate_config(
                dec_q,
                DsaIndexerConfig(
                    backend="native",
                    fp8_route=FP8_ROUTE_PAGED_FUSED,
                    fp8_ctas_per_group=bad_ctas,
                ),
                SM121_48,
            )

    # FP8 overrides rejected on MXFP4 queries.
    mxfp4_def = TUNING.default_config(mxfp4_q, SM121_48)
    with pytest.raises(ValueError, match="FP8 route and CTA overrides"):
        TUNING.validate_config(
            mxfp4_q, replace(mxfp4_def, fp8_route=FP8_ROUTE_PAGED_TILED), SM121_48
        )
    with pytest.raises(ValueError, match="FP8 route and CTA overrides"):
        TUNING.validate_config(
            mxfp4_q, replace(mxfp4_def, fp8_ctas_per_group=4), SM121_48
        )

    # Mode mismatches and explicit route conflicts.
    with pytest.raises(ValueError, match="prefill-only"):
        TUNING.validate_config(
            dec_q,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PACKED_CONTIGUOUS),
            SM121_48,
        )
    with pytest.raises(ValueError, match="decode-only"):
        TUNING.validate_config(
            pre_q,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PAGED_TILED),
            SM121_48,
        )
    with pytest.raises(ValueError, match="conflicts with declared route"):
        TUNING.validate_config(
            replace(dec_q, route="paged_tiled"),
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PAGED_FUSED),
            SM121_48,
        )

    # SM103 rejects SM12x fused FP8 routes.
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(
            dec_q,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PAGED_FUSED),
            SM103_148,
        )
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(
            pre_q,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
            SM103_148,
        )

    # fp8_ctas_per_group requires paged_fused and bounded page width.
    with pytest.raises(ValueError, match="requires the paged_fused"):
        TUNING.validate_config(
            dec_q,
            DsaIndexerConfig(
                backend="native",
                fp8_route=FP8_ROUTE_PAGED_TILED,
                fp8_ctas_per_group=4,
            ),
            SM121_48,
        )
    with pytest.raises(ValueError, match="exceeds max_page_table_width"):
        TUNING.validate_config(
            dec_q,
            DsaIndexerConfig(
                backend="native",
                fp8_route=FP8_ROUTE_PAGED_FUSED,
                fp8_ctas_per_group=65,
            ),
            SM121_48,
        )

    # Oversubscribed CTA count rejects cooperative merge but allows auto/serial merge.
    oversub_coop = DsaIndexerConfig(
        backend="native",
        fused_merge=FUSED_MERGE_COOPERATIVE,
        fp8_route=FP8_ROUTE_PAGED_FUSED,
        fp8_ctas_per_group=24,  # 4 * 24 = 96 > 48 SMs
    )
    with pytest.raises(ValueError, match="resident capacity"):
        TUNING.validate_config(dec_q, oversub_coop, SM121_48)

    oversub_auto = replace(oversub_coop, fused_merge=FUSED_MERGE_AUTO)
    TUNING.validate_config(dec_q, oversub_auto, SM121_48)
    assert _equivalence(dec_q, SM121_48, oversub_auto)["merge_threshold"] == (
        _FORCE_LAST_CTA
    )


def test_fp8_scratch_and_preparation_plumbing_cpu(monkeypatch) -> None:
    from b12x.attention.dsa_indexer import scratch as scratch_mod

    props_sm121 = type(
        "_Props",
        (),
        {"major": 12, "minor": 1, "multi_processor_count": 48, "name": "GB10"},
    )()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props_sm121)
    monkeypatch.setattr(
        scratch_mod,
        "effective_cooperative_sms",
        lambda _dev, reserve_sms=0, *, available_sms=None: max(
            1,
            (48 if available_sms is None else int(available_sms)) - int(reserve_sms),
        ),
    )

    # Decode topk=512, heads=64, rows=8: SM121 auto heuristic selects paged_tiled,
    # while explicit fp8_route="paged_fused" overrides route and CTA count cleanly.
    dec_q = _make_fp8_query(mode="decode", rows=8, heads=64, topk=512, max_pages=256)
    dev = torch.device("cuda", 0)
    cfg_auto = TUNING.default_config(dec_q, SM121_48)
    plan_auto = plan_indexer_scratch(
        _scratch_caps(dec_q, device=dev, config=cfg_auto),
        fused_merge=cfg_auto.fused_merge,
        fused_ctas_per_group=cfg_auto.fp8_ctas_per_group,
    )
    assert plan_auto.inner.layout.route == FP8_ROUTE_PAGED_TILED

    cfg_fused_3 = DsaIndexerConfig(
        backend="native", fp8_route=FP8_ROUTE_PAGED_FUSED, fp8_ctas_per_group=3
    )
    plan_3 = plan_indexer_scratch(
        _scratch_caps(dec_q, device=dev, config=cfg_fused_3),
        fused_merge=cfg_fused_3.fused_merge,
        fused_ctas_per_group=cfg_fused_3.fp8_ctas_per_group,
    )
    assert plan_3.inner.layout.route == FP8_ROUTE_PAGED_FUSED
    assert plan_3.inner.layout.fused_ctas_per_group == 3
    assert plan_3.inner.layout.fused_merge_threshold == 0
    assert plan_3.inner.layout.fused_pack_elements == 48 * 512

    # Oversubscribed CTA count (8 * 12 = 96 > 48 SMs): auto switches to serial merge
    # and sizes pack scratch to cover 96 * 512 elements.
    cfg_fused_12 = DsaIndexerConfig(
        backend="native", fp8_route=FP8_ROUTE_PAGED_FUSED, fp8_ctas_per_group=12
    )
    plan_12 = plan_indexer_scratch(
        _scratch_caps(dec_q, device=dev, config=cfg_fused_12),
        fused_merge=cfg_fused_12.fused_merge,
        fused_ctas_per_group=cfg_fused_12.fp8_ctas_per_group,
    )
    assert plan_12.inner.layout.route == FP8_ROUTE_PAGED_FUSED
    assert plan_12.inner.layout.fused_ctas_per_group == 12
    assert plan_12.inner.layout.fused_merge_threshold == _FORCE_LAST_CTA
    assert plan_12.inner.layout.fused_pack_elements == 96 * 512

    with pytest.raises(ValueError, match="resident capacity"):
        plan_indexer_scratch(
            _scratch_caps(dec_q, device=dev, config=cfg_fused_12),
            fused_merge=FUSED_MERGE_COOPERATIVE,
            fused_ctas_per_group=12,
        )

    # Prefill route="auto" with fp8_route="prefill_fused" bypasses env var and shrinks scratch.
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    pre_q = _make_fp8_query(
        mode="prefill", rows=4096, heads=4, topk=2048, max_pages=2048
    )
    cfg_packed = TUNING.default_config(pre_q, SM121_48)
    cfg_pre_fused = DsaIndexerConfig(
        backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED
    )
    plan_packed = plan_indexer_scratch(
        _scratch_caps(pre_q, device="cpu", config=cfg_packed),
        fused_merge=cfg_packed.fused_merge,
        fused_ctas_per_group=cfg_packed.fp8_ctas_per_group,
    )
    plan_pre_fused = plan_indexer_scratch(
        _scratch_caps(pre_q, device="cpu", config=cfg_pre_fused),
        fused_merge=cfg_pre_fused.fused_merge,
        fused_ctas_per_group=cfg_pre_fused.fp8_ctas_per_group,
    )
    assert plan_packed.inner.layout.route == FP8_ROUTE_PACKED_CONTIGUOUS
    assert plan_pre_fused.inner.layout.route == FP8_ROUTE_PREFILL_FUSED
    assert plan_pre_fused.inner.layout.nbytes < 30_000_000
    assert plan_packed.inner.layout.nbytes > 700_000_000

    # Context key depends on B12X_FUSED_FP8_PREFILL only when fp8_route == "auto".
    monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "1")
    q_payload = TUNING.encode_query(pre_q)
    assert _compile_indexer_context_key(q_payload, cfg_packed.to_dict(), 0) == (
        ("B12X_FUSED_FP8_PREFILL", "1"),
    )
    assert _compile_indexer_context_key(q_payload, cfg_pre_fused.to_dict(), 0) == ()

    # Scratch-level guard rejects fused_ctas_per_group on non-paged_fused routes.
    with pytest.raises(ValueError, match="fused_ctas_per_group"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cpu",
                num_q_heads=32,
                max_q_rows=8,
                max_page_table_width=64,
                topk=2048,
                route=FP8_ROUTE_PAGED_TILED,
                fused_ctas_per_group=4,
            )
        )


@pytest.mark.parametrize(
    "device,active_sm_count,eff_sms",
    [
        (SM121_48, 0, 48),
        (SM121_44, 0, 44),
        (SM121_40, 0, 40),
        (SM121_48, 32, 32),
        (SM120_188, 0, 188),
        (SM103_148, 0, 148),
    ],
)
def test_mxfp4_mq_q_tile_generalized_by_active_sm_waves(
    device: DeviceIdentity, active_sm_count: int, eff_sms: int
) -> None:
    threshold = 16 * eff_sms
    q_below = _make_mxfp4_prefill_query(
        rows=threshold, active_sm_count=active_sm_count, effort="default"
    )
    c_below = TUNING.default_config(q_below, device)
    with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
        TUNING.validate_config(
            q_below,
            replace(c_below, mxfp4=replace(c_below.mxfp4, mxfp4_mq_q_tile=10)),
            device,
        )
    below_choices = [cfg for _, cfg in TUNING.eligible_plan(q_below, device).candidates]
    assert all(cfg.mxfp4.mxfp4_mq_q_tile == 0 for cfg in below_choices)

    q_above_off = _make_mxfp4_prefill_query(
        rows=threshold + 1, active_sm_count=active_sm_count, effort="off"
    )
    c_above_def = TUNING.default_config(q_above_off, device)
    assert c_above_def.mxfp4.mxfp4_mq_q_tile == 0
    assert [cfg for _, cfg in TUNING.eligible_plan(q_above_off, device).candidates] == [
        c_above_def
    ]

    q_above = replace(q_above_off, autotune_effort="default")
    above_choices = [cfg for _, cfg in TUNING.eligible_plan(q_above, device).candidates]
    resolved_q_tiles = {
        _multiquery_dense_spec(q_above, cfg, SimpleNamespace(identity=device))[0]
        for cfg in above_choices
        if _multiquery_dense_spec(q_above, cfg, SimpleNamespace(identity=device))
        is not None
    }
    assert {8, 9, 10, 11}.issubset(resolved_q_tiles)


def _choice_configs(
    query: DsaIndexerQuery, device: DeviceIdentity | None
) -> list[DsaIndexerConfig]:
    return [
        item[-1] if isinstance(item, tuple) else item
        for item in TUNING.choices(query, device)
    ]


def test_fp8_prefill_fused_requires_contiguous_weights_and_q_fp8() -> None:
    base = _make_fp8_query(mode="prefill", rows=512, heads=4, topk=2048, max_pages=512)

    # Non-contiguous 2-D query_weights is rejected so autotuning never emits a
    # prefill_fused candidate that would fail at prepared launch time.
    ops_strided_2d = dict(base.operands)
    ops_strided_2d["query_weights"] = {
        "shape": (512, 4),
        "strides": (8, 1),
        "dtype": "float32",
        "alignment": 16,
    }
    q_strided_2d = replace(base, operands=FrozenMapping(ops_strided_2d))
    assert _choice_configs(q_strided_2d, SM121_48) == [
        TUNING.default_config(q_strided_2d, SM121_48)
    ]
    with pytest.raises(ValueError, match="prefill_fused fp8_route is unavailable"):
        TUNING.validate_config(
            q_strided_2d,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
            SM121_48,
        )

    # Non-contiguous 3-D (M, H, 1) query_weights and wrong-rank (M, H, 2) are rejected.
    for bad_w in (
        {
            "shape": (512, 4, 1),
            "strides": (8, 1, 1),
            "dtype": "float32",
            "alignment": 16,
        },
        {
            "shape": (512, 4, 2),
            "strides": (8, 2, 1),
            "dtype": "float32",
            "alignment": 16,
        },
    ):
        ops_bad_w = dict(base.operands)
        ops_bad_w["query_weights"] = bad_w
        q_bad_w = replace(base, operands=FrozenMapping(ops_bad_w))
        assert _choice_configs(q_bad_w, SM121_48) == [
            TUNING.default_config(q_bad_w, SM121_48)
        ]
        with pytest.raises(ValueError, match="prefill_fused fp8_route is unavailable"):
            TUNING.validate_config(
                q_bad_w,
                DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
                SM121_48,
            )

    # Contiguous 3-D (M, H, 1) float32 query_weights matches weights.squeeze(-1).is_contiguous().
    ops_3d_ok = dict(base.operands)
    ops_3d_ok["query_weights"] = {
        "shape": (512, 4, 1),
        "strides": (4, 1, 1),
        "dtype": "float32",
        "alignment": 16,
    }
    q_3d_ok = replace(base, operands=FrozenMapping(ops_3d_ok))
    assert {
        _resolve_fp8_effective_route(q_3d_ok, c, SM121_48)
        for c in _choice_configs(q_3d_ok, SM121_48)
    } == {
        FP8_ROUTE_PACKED_CONTIGUOUS,
        FP8_ROUTE_PREFILL_FUSED,
    }
    TUNING.validate_config(
        q_3d_ok,
        DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
        SM121_48,
    )

    # Non-contiguous q_fp8 is rejected.
    ops_strided_q = dict(base.operands)
    ops_strided_q["q_fp8"] = {
        "shape": (512, 4, 128),
        "strides": (1024, 128, 1),
        "dtype": "float8_e4m3fn",
        "alignment": 16,
    }
    q_strided_q = replace(base, operands=FrozenMapping(ops_strided_q))
    assert _choice_configs(q_strided_q, SM121_48) == [
        TUNING.default_config(q_strided_q, SM121_48)
    ]
    with pytest.raises(ValueError, match="prefill_fused fp8_route is unavailable"):
        TUNING.validate_config(
            q_strided_q,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
            SM121_48,
        )

    # Synthetic partial descriptors missing shape/strides fail closed.
    for key, partial in (
        ("query_weights", {"dtype": "float32", "alignment": 16}),
        ("q_fp8", {"dtype": "float8_e4m3fn", "alignment": 16}),
    ):
        ops_partial = dict(base.operands)
        ops_partial[key] = partial
        q_partial = replace(base, operands=FrozenMapping(ops_partial))
        assert _choice_configs(q_partial, SM121_48) == [
            TUNING.default_config(q_partial, SM121_48)
        ]
        with pytest.raises(ValueError, match="prefill_fused fp8_route is unavailable"):
            TUNING.validate_config(
                q_partial,
                DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PREFILL_FUSED),
                SM121_48,
            )


def test_fp8_prefill_bfloat16_weights_guard_packed_contiguous(monkeypatch) -> None:
    base = _make_fp8_query(mode="prefill", rows=512, heads=4, topk=2048, max_pages=512)
    ops_bf16 = dict(base.operands)
    ops_bf16["query_weights"] = {
        "shape": (512, 4),
        "strides": (4, 1),
        "dtype": "bfloat16",
        "alignment": 16,
    }
    q_bf16 = replace(base, operands=FrozenMapping(ops_bf16))

    # Both with B12X_FUSED_FP8_PREFILL unset and set to "1", bfloat16 prefill
    # defaults to and emits only prefill_fused on SM121 and SM120 across all efforts.
    for env_val in (None, "1"):
        if env_val is None:
            monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
        else:
            monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", env_val)
        for dev in (SM121_48, SM120_188):
            for effort in ("off", "default", "audit"):
                q_eff = replace(q_bf16, autotune_effort=effort)
                default_cfg = TUNING.default_config(q_eff, dev)
                assert default_cfg.fp8_route == FP8_ROUTE_PREFILL_FUSED
                TUNING.validate_config(q_eff, default_cfg, dev)
                choices = _choice_configs(q_eff, dev)
                assert choices == [default_cfg]
                assert len(choices) == 1
                assert {
                    _resolve_fp8_effective_route(q_eff, c, dev) for c in choices
                } == {FP8_ROUTE_PREFILL_FUSED}
            with pytest.raises(ValueError, match="float32 query_weights"):
                TUNING.validate_config(
                    q_bf16,
                    DsaIndexerConfig(
                        backend="native", fp8_route=FP8_ROUTE_PACKED_CONTIGUOUS
                    ),
                    dev,
                )

    # FP8_ROUTE_AUTO resolving to packed_contiguous on bfloat16 weights is rejected
    # symmetrically (both with env unset on SM121 and regardless of env on SM120).
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    for dev in (SM121_48, SM120_188):
        with pytest.raises(ValueError, match="float32 query_weights"):
            TUNING.validate_config(
                q_bf16,
                DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_AUTO),
                dev,
            )
    monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "1")
    TUNING.validate_config(
        q_bf16,
        DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_AUTO),
        SM121_48,
    )
    with pytest.raises(ValueError, match="float32 query_weights"):
        TUNING.validate_config(
            q_bf16,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_AUTO),
            SM120_188,
        )


def test_fp8_compile_context_key_tracks_fused_indexer_kill_switch(monkeypatch) -> None:
    dec_q = _make_fp8_query(mode="decode", rows=4, heads=64, topk=512, max_pages=256)
    q_payload = TUNING.encode_query(dec_q)
    auto_cfg = TUNING.encode_config(DsaIndexerConfig(backend="native"))
    fused_cfg = TUNING.encode_config(
        DsaIndexerConfig(
            backend="native", fp8_route=FP8_ROUTE_PAGED_FUSED, fp8_ctas_per_group=6
        )
    )
    tiled_cfg = TUNING.encode_config(
        DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PAGED_TILED)
    )

    monkeypatch.delenv("B12X_FUSED_INDEXER", raising=False)
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    assert _compile_indexer_context_key(q_payload, auto_cfg, 0) == ()
    assert _compile_indexer_context_key(q_payload, fused_cfg, 0) == ()
    assert _compile_indexer_context_key(q_payload, tiled_cfg, 0) == ()

    monkeypatch.setenv("B12X_FUSED_INDEXER", "0")
    assert _compile_indexer_context_key(q_payload, auto_cfg, 0) == (
        ("B12X_FUSED_INDEXER", "0"),
    )
    assert _compile_indexer_context_key(q_payload, fused_cfg, 0) == (
        ("B12X_FUSED_INDEXER", "0"),
    )
    assert _compile_indexer_context_key(q_payload, tiled_cfg, 0) == ()


def test_fp8_pack_extent_and_sm103_consistency_across_tuning_and_scratch(
    monkeypatch,
) -> None:
    # Total 1-D pack extent: rows * ctas * topk = 4096 * 512 * 2048 > 2**31 - 1,
    # even though rows * ctas and ctas * topk are each < 2**31.
    big_q = _make_fp8_query(
        mode="decode", rows=4096, heads=32, topk=2048, max_pages=1024
    )
    with pytest.raises(ValueError, match="CUDA launch or pack bounds"):
        TUNING.validate_config(
            big_q,
            DsaIndexerConfig(
                backend="native",
                fp8_route=FP8_ROUTE_PAGED_FUSED,
                fp8_ctas_per_group=512,
            ),
            SM121_48,
        )
    with pytest.raises(ValueError, match="CUDA launch or pack bounds"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cpu",
                num_q_heads=32,
                max_q_rows=4096,
                max_page_table_width=1024,
                topk=2048,
                page_size=64,
                mode="decode",
                route=FP8_ROUTE_PAGED_FUSED,
                fused_ctas_per_group=512,
            )
        )
    # Single-CTA fused decode does not allocate cross-CTA pack entries for all rows.
    TUNING.validate_config(
        big_q,
        DsaIndexerConfig(
            backend="native",
            fp8_route=FP8_ROUTE_PAGED_FUSED,
            fp8_ctas_per_group=1,
        ),
        SM121_48,
    )
    plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=4096,
            max_page_table_width=1024,
            topk=2048,
            page_size=64,
            mode="decode",
            route=FP8_ROUTE_PAGED_FUSED,
            fused_ctas_per_group=1,
        )
    )

    # SM103 rejects fp8_ctas_per_group even under fp8_route="auto" on topk=2048,
    # and rejects explicit SM12x query.route pins early in _validate_config.
    q_sm103_2048 = _make_fp8_query(
        mode="decode", rows=4, heads=32, topk=2048, max_pages=256
    )
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(
            q_sm103_2048,
            DsaIndexerConfig(
                backend="native", fp8_route=FP8_ROUTE_AUTO, fp8_ctas_per_group=4
            ),
            SM103_148,
        )
    for bad_q in (
        _make_fp8_query(
            mode="decode",
            rows=4,
            heads=32,
            topk=2048,
            max_pages=256,
            route=FP8_ROUTE_PAGED_FUSED,
        ),
        _make_fp8_query(
            mode="prefill",
            rows=512,
            heads=4,
            topk=2048,
            max_pages=512,
            route=FP8_ROUTE_PREFILL_FUSED,
        ),
    ):
        with pytest.raises(ValueError, match="SM120 or SM121"):
            TUNING.validate_config(
                bad_q,
                DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_AUTO),
                SM103_148,
            )

    # scratch.py matches _tuning.py by rejecting explicit SM12x fused routes and
    # fused_ctas_per_group overrides on SM103 CUDA devices while keeping CPU planning valid.
    from b12x.attention.dsa_indexer import scratch as scratch_mod

    sm103_props = SimpleNamespace(
        major=10, minor=3, multi_processor_count=148, name="mock SM103"
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: sm103_props)
    monkeypatch.setattr(
        scratch_mod,
        "effective_cooperative_sms",
        lambda _dev, reserve_sms=0, *, available_sms=None: max(
            1, (148 if available_sms is None else int(available_sms)) - int(reserve_sms)
        ),
    )

    with pytest.raises(ValueError, match="SM120 or SM121"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cuda:0",
                num_q_heads=32,
                max_q_rows=4,
                max_page_table_width=256,
                topk=2048,
                page_size=64,
                mode="decode",
                route=FP8_ROUTE_PAGED_FUSED,
            )
        )
    with pytest.raises(ValueError, match="SM120 or SM121"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cuda:0",
                num_q_heads=4,
                max_q_rows=512,
                max_page_table_width=512,
                topk=2048,
                page_size=64,
                mode="prefill",
                shared_page_table=True,
                route=FP8_ROUTE_PREFILL_FUSED,
            )
        )
    with pytest.raises(ValueError, match="SM120 or SM121"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cuda:0",
                num_q_heads=32,
                max_q_rows=4,
                max_page_table_width=256,
                topk=2048,
                page_size=64,
                mode="decode",
                route=FP8_ROUTE_AUTO,
                fused_ctas_per_group=4,
            )
        )
    # Default route="auto" with fused_ctas_per_group=None remains valid on SM103.
    plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cuda:0",
            num_q_heads=32,
            max_q_rows=4,
            max_page_table_width=256,
            topk=2048,
            page_size=64,
            mode="decode",
            route=FP8_ROUTE_AUTO,
        )
    )


@pytest.mark.parametrize(
    "device,active_sm_count,rows",
    [
        (SM121_48, 0, 48),
        (SM121_48, 0, 64),
        (SM121_40, 0, 40),
        (SM121_48, 32, 32),
    ],
)
def test_fp8_decode_large_batch_caps_cta_rungs_at_one(
    device: DeviceIdentity, active_sm_count: int, rows: int
) -> None:
    q = _make_fp8_query(
        mode="decode",
        rows=rows,
        heads=64,
        topk=512,
        max_pages=256,
        active_sm_count=active_sm_count,
        effort="default",
    )
    choices = _choice_configs(q, device)
    assert len(choices) == 2
    assert {_resolve_fp8_effective_route(q, c, device) for c in choices} == {
        FP8_ROUTE_PAGED_FUSED,
        FP8_ROUTE_PAGED_TILED,
    }
    fused_ctas = {
        c.fp8_ctas_per_group for c in choices if c.fp8_route == FP8_ROUTE_PAGED_FUSED
    }
    assert fused_ctas == {1}


# --- CUDA parity and CUDA-graph replay tests (require SM120/SM121 GPU) -------


def _make_cuda_fp8_pool(
    num_pages: int, page_size: int, device: torch.device, seed: int
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k_fp8 = (
        (torch.randn((num_pages, page_size, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    k_scales = (
        torch.rand((num_pages, page_size), generator=g, dtype=torch.float32) + 0.2
    ).to(device)
    cache = torch.empty(
        (num_pages, page_size * (128 + 4)), dtype=torch.uint8, device=device
    )
    cache[:, : page_size * 128].copy_(k_fp8.view(torch.uint8).reshape(num_pages, -1))
    cache[:, page_size * 128 :].copy_(k_scales.view(torch.uint8).reshape(num_pages, -1))
    return cache, k_fp8, k_scales


def _fp32_topk_reference(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    page_table: torch.Tensor,
    seqlens: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    q_f = q_fp8.float()
    k_f = k_fp8.float()
    w_f = weights.float()
    page_size = k_fp8.shape[1]
    rows = q_fp8.shape[0]
    ref_scores = torch.full(
        (rows, topk), float("-inf"), dtype=torch.float32, device=q_fp8.device
    )
    for r in range(rows):
        sl = int(seqlens[r].item())
        npages = (sl + page_size - 1) // page_size
        pids = page_table[r, :npages].long()
        k_seq = k_f[pids].reshape(-1, 128)[:sl]
        ks_seq = k_scales[pids].reshape(-1)[:sl]
        dots = torch.einsum("hd,td->ht", q_f[r], k_seq).relu_()
        scores = (dots * w_f[r, :, None]).sum(dim=0) * ks_seq
        k = min(topk, sl)
        ref_scores[r, :k] = torch.topk(scores, k).values
    return ref_scores


def _run_cuda_graph_replay(fn, *, poison) -> None:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    poison()
    graph.replay()
    torch.cuda.synchronize()


@pytest.mark.parametrize("rows,heads,topk", [(8, 64, 512), (4, 32, 2048)])
@torch.no_grad()
def test_fp8_decode_tunable_routes_and_ctas_cuda_graph_parity(
    rows: int, heads: int, topk: int
) -> None:
    device = require_b12x()
    from b12x._lib.utils.device import get_active_sm_count
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    page_size = 64
    max_pages = 128
    kv_len = 4096
    cache, k_fp8, k_scales = _make_cuda_fp8_pool(
        max_pages + 8, page_size, device, seed=11 + rows
    )
    g = torch.Generator(device="cpu").manual_seed(101 + rows + heads)
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = (torch.rand((rows, heads), generator=g, dtype=torch.float32) + 0.1).to(
        device
    )
    base = torch.arange(max_pages, dtype=torch.int32, device=device)
    page_table = torch.stack(
        [torch.roll(base, shifts=int((i * 7) % max_pages)) for i in range(rows)]
    ).contiguous()
    seqlens = torch.full((rows,), kv_len, dtype=torch.int32, device=device)
    ref_scores = _fp32_topk_reference(
        q_fp8, weights, k_fp8, k_scales, page_table, seqlens, topk
    )

    sms = int(get_active_sm_count(device))
    default_c = max(1, min(max_pages, sms // rows))
    rungs = sorted({default_c, max(1, default_c // 2), min(max_pages, default_c * 2)})
    configs = [
        DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PAGED_TILED),
        *(
            DsaIndexerConfig(
                backend="native",
                fp8_route=FP8_ROUTE_PAGED_FUSED,
                fp8_ctas_per_group=c,
            )
            for c in rungs
        ),
    ]

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="decode",
        route="auto",
    )
    for cfg in configs:
        out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
        out_s = torch.empty((rows, topk), dtype=torch.float32, device=device)
        inputs = dict(
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=cache,
            page_table=page_table,
            cache_lengths=seqlens,
            active_width=None,
            output_indices=out_i,
            output_scores=out_s,
        )
        plan = dsa_indexer.plan(
            caps,
            invocation=dsa_indexer.invocation_from_tensors(caps, **inputs),
            override=cfg,
        )
        scratch_buf = None
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:

            def _prep(state):
                nonlocal scratch_buf
                (spec,) = state.layout.scratch_specs()
                scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                runtime = state.bind(
                    scratch=scratch_buf,
                    real_page_table=page_table,
                    cache_seqlens_int32=seqlens,
                    expected_num_q_heads=heads,
                    shared_page_table=False,
                )
                return PreparedCall(
                    run=lambda: state.run(
                        runtime,
                        q_fp8=q_fp8,
                        query_weights=weights,
                        index_k_cache=cache,
                        output_indices=out_i,
                        output_scores=out_s,
                    ),
                    owners=(scratch_buf, runtime),
                )

            session.prepare((plan.request(name="fp8_decode", prepare_call=_prep),))
            binding = dsa_indexer.bind(plan, scratch=scratch_buf, **inputs)
            assert binding.runtime.route == cfg.fp8_route
            if cfg.fp8_route == FP8_ROUTE_PAGED_FUSED:
                assert (
                    binding.runtime.scratch.fused_ctas_per_group
                    == cfg.fp8_ctas_per_group
                )

            _run_cuda_graph_replay(
                lambda: dsa_indexer.run(binding),
                poison=lambda: (out_i.fill_(-1), out_s.fill_(float("nan"))),
            )
            got = torch.sort(out_s, dim=-1, descending=True).values
            torch.testing.assert_close(got, ref_scores, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "fp8_route", [FP8_ROUTE_PACKED_CONTIGUOUS, FP8_ROUTE_PREFILL_FUSED]
)
@torch.no_grad()
def test_fp8_prefill_tunable_routes_cuda_graph_parity(
    monkeypatch, fp8_route: str
) -> None:
    device = require_b12x()
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    rows, heads, topk, page_size, max_pages = 512, 4, 2048, 64, 128
    kv_len = 4096
    cache, k_fp8, k_scales = _make_cuda_fp8_pool(
        max_pages + 8, page_size, device, seed=303
    )
    g = torch.Generator(device="cpu").manual_seed(304)
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = (torch.rand((rows, heads), generator=g, dtype=torch.float32) + 0.1).to(
        device
    )
    page_table = (
        torch.arange(max_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, max_pages)
    )
    seqlens = torch.arange(
        kv_len - rows + 1, kv_len + 1, dtype=torch.int32, device=device
    )
    ref_scores = _fp32_topk_reference(
        q_fp8[:16], weights[:16], k_fp8, k_scales, page_table[:16], seqlens[:16], topk
    )

    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_s = torch.empty((rows, topk), dtype=torch.float32, device=device)
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="prefill",
        route="auto",
    )
    inputs = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=None,
        output_indices=out_i,
        output_scores=out_s,
    )
    override = DsaIndexerConfig(backend="native", fp8_route=fp8_route)
    plan = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs),
        override=override,
    )
    scratch_buf = None
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def _prep(state):
            nonlocal scratch_buf
            (spec,) = state.layout.scratch_specs()
            scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=scratch_buf,
                real_page_table=page_table,
                cache_seqlens_int32=seqlens,
                expected_num_q_heads=heads,
                shared_page_table=True,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=cache,
                    output_indices=out_i,
                    output_scores=out_s,
                ),
                owners=(scratch_buf, runtime),
            )

        session.prepare((plan.request(name="fp8_prefill", prepare_call=_prep),))
        binding = dsa_indexer.bind(plan, scratch=scratch_buf, **inputs)
        assert binding.runtime.route == fp8_route

        _run_cuda_graph_replay(
            lambda: dsa_indexer.run(binding),
            poison=lambda: (out_i.fill_(-1), out_s.fill_(float("nan"))),
        )
        got = torch.sort(out_s[:16], dim=-1, descending=True).values
        torch.testing.assert_close(got, ref_scores, atol=2e-2, rtol=2e-2)


@torch.no_grad()
def test_fp8_decode_autotune_default_selects_and_replays_cuda(
    monkeypatch, tmp_path
) -> None:
    device = require_b12x()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    rows, heads, topk, page_size, max_pages = 8, 64, 512, 64, 128
    kv_len = 4096
    cache, k_fp8, k_scales = _make_cuda_fp8_pool(
        max_pages + 8, page_size, device, seed=505
    )
    g = torch.Generator(device="cpu").manual_seed(506)
    q_fp8_src = (
        (torch.randn((rows, heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    q_fp8 = q_fp8_src.clone()
    weights = (torch.rand((rows, heads), generator=g, dtype=torch.float32) + 0.1).to(
        device
    )
    base = torch.arange(max_pages, dtype=torch.int32, device=device)
    page_table = torch.stack(
        [torch.roll(base, shifts=int((i * 5) % max_pages)) for i in range(rows)]
    ).contiguous()
    seqlens = torch.full((rows,), kv_len, dtype=torch.int32, device=device)
    ref_scores = _fp32_topk_reference(
        q_fp8, weights, k_fp8, k_scales, page_table, seqlens, topk
    )

    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_s = torch.empty((rows, topk), dtype=torch.float32, device=device)
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="decode",
        route="auto",
    )
    inputs = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=None,
        output_indices=out_i,
        output_scores=out_s,
    )
    plan = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs),
    )
    raced_routes: set[str] = set()
    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as session:

        def _prep(state):
            raced_routes.add(str(state.layout.layout.route))
            (spec,) = state.layout.scratch_specs()
            cand_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=cand_scratch,
                real_page_table=page_table,
                cache_seqlens_int32=seqlens,
                expected_num_q_heads=heads,
                shared_page_table=False,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=cache,
                    output_indices=out_i,
                    output_scores=out_s,
                ),
                produce=lambda: q_fp8.copy_(q_fp8_src),
                owners=(cand_scratch, runtime),
            )

        session.prepare(
            (
                plan.request(
                    name="fp8_autotune", prepare_call=_prep, benchmark_call=_prep
                ),
            )
        )
        assert raced_routes == {FP8_ROUTE_PAGED_FUSED, FP8_ROUTE_PAGED_TILED}
        (win_spec,) = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        win_scratch = torch.empty(win_spec.shape, dtype=win_spec.dtype, device=device)
        binding = dsa_indexer.bind(plan, scratch=win_scratch, **inputs)
        assert binding.runtime.route in {FP8_ROUTE_PAGED_FUSED, FP8_ROUTE_PAGED_TILED}

        _run_cuda_graph_replay(
            lambda: dsa_indexer.run(binding),
            poison=lambda: (out_i.fill_(-1), out_s.fill_(float("nan"))),
        )
        got = torch.sort(out_s, dim=-1, descending=True).values
        torch.testing.assert_close(got, ref_scores, atol=2e-2, rtol=2e-2)


@torch.no_grad()
def test_fp8_prefill_autotune_default_races_without_env_and_replays_cuda(
    monkeypatch, tmp_path
) -> None:
    device = require_b12x()
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    rows, heads, topk, page_size, max_pages = 512, 4, 2048, 64, 128
    kv_len = 4096
    cache, k_fp8, k_scales = _make_cuda_fp8_pool(
        max_pages + 8, page_size, device, seed=605
    )
    g = torch.Generator(device="cpu").manual_seed(606)
    q_fp8_src = (
        (torch.randn((rows, heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    q_fp8 = q_fp8_src.clone()
    weights = (torch.rand((rows, heads), generator=g, dtype=torch.float32) + 0.1).to(
        device
    )
    page_table = (
        torch.arange(max_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, max_pages)
    )
    seqlens = torch.arange(
        kv_len - rows + 1, kv_len + 1, dtype=torch.int32, device=device
    )
    ref_scores = _fp32_topk_reference(
        q_fp8[:16], weights[:16], k_fp8, k_scales, page_table[:16], seqlens[:16], topk
    )

    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_s = torch.empty((rows, topk), dtype=torch.float32, device=device)
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="prefill",
        route="auto",
    )
    inputs = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=None,
        output_indices=out_i,
        output_scores=out_s,
    )
    plan = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs),
    )
    raced_routes: set[str] = set()
    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as session:

        def _prep(state):
            raced_routes.add(str(state.layout.layout.route))
            (spec,) = state.layout.scratch_specs()
            cand_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=cand_scratch,
                real_page_table=page_table,
                cache_seqlens_int32=seqlens,
                expected_num_q_heads=heads,
                shared_page_table=True,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=cache,
                    output_indices=out_i,
                    output_scores=out_s,
                ),
                produce=lambda: q_fp8.copy_(q_fp8_src),
                owners=(cand_scratch, runtime),
            )

        session.prepare(
            (
                plan.request(
                    name="fp8_prefill_autotune",
                    prepare_call=_prep,
                    benchmark_call=_prep,
                ),
            )
        )
        assert raced_routes == {FP8_ROUTE_PACKED_CONTIGUOUS, FP8_ROUTE_PREFILL_FUSED}
        (win_spec,) = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        win_scratch = torch.empty(win_spec.shape, dtype=win_spec.dtype, device=device)
        binding = dsa_indexer.bind(plan, scratch=win_scratch, **inputs)
        assert binding.runtime.route in {
            FP8_ROUTE_PACKED_CONTIGUOUS,
            FP8_ROUTE_PREFILL_FUSED,
        }

        _run_cuda_graph_replay(
            lambda: dsa_indexer.run(binding),
            poison=lambda: (out_i.fill_(-1), out_s.fill_(float("nan"))),
        )
        got = torch.sort(out_s[:16], dim=-1, descending=True).values
        torch.testing.assert_close(got, ref_scores, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("env_flag", [None, "1"])
@torch.no_grad()
def test_fp8_prefill_bfloat16_autotune_default_replays_cuda(
    tmp_path, monkeypatch, env_flag: str | None
) -> None:
    device = require_b12x()
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    if env_flag is None:
        monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    else:
        monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", env_flag)
    rows, heads, topk, page_size, max_pages, kv_len = 512, 4, 2048, 64, 512, 32768
    cache, k_fp8, k_scales = _make_cuda_fp8_pool(max_pages + 4, page_size, device, 521)
    g = torch.Generator(device="cpu").manual_seed(522)
    q_fp8_src = (
        torch.randn((rows, heads, 128), generator=g)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    q_fp8 = q_fp8_src.clone()
    weights = (
        (torch.rand((rows, heads), generator=g, dtype=torch.float32) + 0.1)
        .to(torch.bfloat16)
        .to(device)
    )
    page_table = (
        torch.arange(max_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, max_pages)
    )
    seqlens = torch.arange(
        kv_len - rows + 1, kv_len + 1, dtype=torch.int32, device=device
    )
    ref_scores = _fp32_topk_reference(
        q_fp8[:16],
        weights[:16],
        k_fp8,
        k_scales,
        page_table[:16],
        seqlens[:16],
        topk,
    )

    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_s = torch.empty((rows, topk), dtype=torch.float32, device=device)
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="prefill",
        route="auto",
    )
    inputs = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=None,
        output_indices=out_i,
        output_scores=out_s,
    )
    plan = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs),
    )
    raced_routes: set[str] = set()
    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as session:

        def _prep(state):
            raced_routes.add(str(state.layout.layout.route))
            (spec,) = state.layout.scratch_specs()
            cand_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=cand_scratch,
                real_page_table=page_table,
                cache_seqlens_int32=seqlens,
                expected_num_q_heads=heads,
                shared_page_table=True,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=cache,
                    output_indices=out_i,
                    output_scores=out_s,
                ),
                produce=lambda: q_fp8.copy_(q_fp8_src),
                owners=(cand_scratch, runtime),
            )

        session.prepare(
            (
                plan.request(
                    name="fp8_prefill_bf16_autotune",
                    prepare_call=_prep,
                    benchmark_call=_prep,
                ),
            )
        )
        assert raced_routes == {FP8_ROUTE_PREFILL_FUSED}
        (win_spec,) = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        win_scratch = torch.empty(win_spec.shape, dtype=win_spec.dtype, device=device)
        binding = dsa_indexer.bind(plan, scratch=win_scratch, **inputs)
        assert binding.runtime.route == FP8_ROUTE_PREFILL_FUSED

        _run_cuda_graph_replay(
            lambda: dsa_indexer.run(binding),
            poison=lambda: (out_i.fill_(-1), out_s.fill_(float("nan"))),
        )
        got = torch.sort(out_s[:16], dim=-1, descending=True).values
        torch.testing.assert_close(got, ref_scores, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", [SM120_188, SM121_48, SM121_44, SM121_40])
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_fp8_decode_64h_topk2048_rejects_smem_overflowing_fused_route(
    monkeypatch, device: DeviceIdentity, rows: int
) -> None:
    """64-head topk=2048 FP8 fused kernel needs 106,496 B > 101,376 B on SM120/SM121."""
    from b12x.attention.dsa_indexer.fused_indexer import (
        DSAFusedIndexerKernel,
        resolve_fused_indexer_path,
        supports_fused_indexer,
    )

    monkeypatch.delenv("B12X_FUSED_INDEXER", raising=False)
    assert not supports_fused_indexer(
        topk=2048, num_rows=rows, width=4096, num_heads=64
    )
    assert supports_fused_indexer(topk=2048, num_rows=rows, width=4096, num_heads=32)
    assert not resolve_fused_indexer_path(
        topk=2048,
        num_rows=rows,
        width=4096,
        num_heads=64,
        compute_capability=device.compute_capability,
    )

    with pytest.raises(ValueError, match=r"106496.*101376"):
        DSAFusedIndexerKernel(num_heads_static=64, topk=2048, mxfp4=False)

    q_auto = _make_fp8_query(
        mode="decode", rows=rows, heads=64, topk=2048, max_pages=128, effort="default"
    )
    default_cfg = TUNING.default_config(q_auto, device)
    assert default_cfg.fp8_route == FP8_ROUTE_AUTO
    assert TUNING.equivalence_key(q_auto, device, default_cfg) == FrozenMapping(
        {"fp8_route": FP8_ROUTE_PAGED_TILED}
    )

    choices = TUNING.choices(q_auto, device)
    assert all(cfg.fp8_route != FP8_ROUTE_PAGED_FUSED for _name, cfg in choices)

    with pytest.raises(ValueError, match="paged_fused"):
        TUNING.validate_config(
            q_auto,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_PAGED_FUSED),
            device,
        )
    q_explicit_fused = replace(q_auto, route=FP8_ROUTE_PAGED_FUSED)
    with pytest.raises(ValueError, match="paged_fused"):
        TUNING.validate_config(
            q_explicit_fused,
            DsaIndexerConfig(backend="native", fp8_route=FP8_ROUTE_AUTO),
            device,
        )


@torch.no_grad()
def test_fp8_decode_64h_topk2048_auto_executes_tiled_cuda() -> None:
    """On SM120/SM121 CUDA, 64-head topk=2048 FP8 auto routes to paged_tiled and matches reference."""
    device = require_b12x()
    cap = torch.cuda.get_device_capability(device)
    if cap not in {(12, 0), (12, 1)}:
        pytest.skip("SM120/SM121 required")

    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer.scratch import (
        INDEXER_PAGED_ROUTE_FUSED,
        INDEXER_PAGED_ROUTE_TILED,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    rows, heads, topk, page_size, max_pages, kv_len = 2, 64, 2048, 64, 128, 4096
    cache, k_fp8, k_scales = _make_cuda_fp8_pool(
        max_pages + 8, page_size, device, seed=41
    )
    g = torch.Generator(device="cpu").manual_seed(141)
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = (torch.rand((rows, heads), generator=g, dtype=torch.float32) + 0.1).to(
        device
    )
    base = torch.arange(max_pages, dtype=torch.int32, device=device)
    page_table = torch.stack(
        [torch.roll(base, shifts=int((i * 7) % max_pages)) for i in range(rows)]
    ).contiguous()
    seqlens = torch.full((rows,), kv_len, dtype=torch.int32, device=device)
    ref_scores = _fp32_topk_reference(
        q_fp8, weights, k_fp8, k_scales, page_table, seqlens, topk
    )

    out_i = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    out_s = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
    inputs = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=None,
        output_indices=out_i,
        output_scores=out_s,
    )

    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerScratchCaps,
        INDEXER_SOURCE_LAYOUT_PAGED,
        plan_indexer_scratch,
    )

    with pytest.raises(ValueError, match="fused paged indexer route is not available"):
        plan_indexer_scratch(
            B12XIndexerScratchCaps(
                device=device,
                source_layout=INDEXER_SOURCE_LAYOUT_PAGED,
                num_q_heads=heads,
                max_q_rows=rows,
                max_page_table_width=max_pages,
                topk=topk,
                page_size=page_size,
                mode="decode",
                route=INDEXER_PAGED_ROUTE_FUSED,
            )
        )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="decode",
        route="auto",
    )
    plan = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def _prep(state):
            (spec,) = state.layout.scratch_specs()
            cand_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=cand_scratch,
                real_page_table=page_table,
                cache_seqlens_int32=seqlens,
                expected_num_q_heads=heads,
                shared_page_table=False,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=cache,
                    output_indices=out_i,
                    output_scores=out_s,
                ),
                owners=(cand_scratch, runtime),
            )

        session.prepare(
            (
                plan.request(
                    name="fp8_64h_2048_auto", prepare_call=_prep, benchmark_call=_prep
                ),
            )
        )
        (win_spec,) = dsa_indexer.scratch_specs(plan, device=q_fp8.device)
        win_scratch = torch.empty(win_spec.shape, dtype=win_spec.dtype, device=device)
        binding = dsa_indexer.bind(plan, scratch=win_scratch, **inputs)
        assert binding.runtime.route == INDEXER_PAGED_ROUTE_TILED

        _run_cuda_graph_replay(
            lambda: dsa_indexer.run(binding),
            poison=lambda: (out_i.fill_(-1), out_s.fill_(float("nan"))),
        )
        got = torch.sort(out_s, dim=-1, descending=True).values
        torch.testing.assert_close(got, ref_scores, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("num_heads", [4, 16, 32, 64])
def test_supports_fused_indexer_matches_smem_constructibility_matrix(
    topk: int, num_heads: int
):
    """Pin supports_fused_indexer against actual SharedStorage <= 101,376 B across (topk, heads)."""
    from b12x.attention.dsa_indexer.fused_indexer import (
        DSAFusedIndexerKernel,
        supports_fused_indexer,
    )

    expected_ok = not (topk == 2048 and num_heads > 32)
    assert (
        supports_fused_indexer(topk=topk, num_rows=4, width=8192, num_heads=num_heads)
        is expected_ok
    )
    if expected_ok:
        kernel = DSAFusedIndexerKernel(
            num_heads_static=num_heads, topk=topk, mxfp4=False
        )
        assert kernel._get_shared_storage_cls().size_in_bytes() <= 101376
    else:
        with pytest.raises(ValueError, match=r"106496.*101376"):
            DSAFusedIndexerKernel(num_heads_static=num_heads, topk=topk, mxfp4=False)


@pytest.mark.parametrize(
    "overrides",
    [
        {"score_mode": "msa"},
        {"source_layout": "contiguous"},
        {"page_size": 128},
    ],
)
def test_fp8_auto_decode_structural_exclusions_fall_back_to_paged_tiled(
    overrides: dict,
):
    """Valid route='auto' decode queries excluded from paged_fused must keep default_config legal."""
    from dataclasses import replace

    from b12x.attention.dsa_indexer._tuning import (
        FP8_ROUTE_PAGED_TILED,
        TUNING,
        _resolve_fp8_effective_route,
    )
    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerPagedScratchCaps,
        INDEXER_PAGED_ROUTE_TILED,
        _resolve_indexer_paged_route,
    )

    device = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )
    base_query = _make_fp8_query(
        mode="decode",
        rows=4,
        heads=32,
        topk=512,
        max_pages=128,
        effort="off",
    )
    query = replace(base_query, **overrides)
    default_cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, default_cfg, device)
    assert (
        _resolve_fp8_effective_route(query, default_cfg, device)
        == FP8_ROUTE_PAGED_TILED
    )
    plan = TUNING.eligible_plan(query, device)
    assert plan is not None
    assert any(cfg == default_cfg for _name, cfg in TUNING.choices(query, device))

    if overrides.get("source_layout") is None:
        caps = B12XIndexerPagedScratchCaps(
            device=torch.device("cuda:0"),
            mode="decode",
            num_q_heads=32,
            topk=512,
            max_q_rows=4,
            max_page_table_width=128,
            page_size=int(query.page_size),
            score_mode=str(query.score_mode),
            route="auto",
        )
        route, _ = _resolve_indexer_paged_route(
            caps, supertile_tokens=16384, compute_capability=(12, 1)
        )
        assert route == INDEXER_PAGED_ROUTE_TILED
