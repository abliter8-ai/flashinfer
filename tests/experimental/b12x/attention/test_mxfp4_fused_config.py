"""Typed constructor choices and their explicit compilation facts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config, default_ctas
from b12x.attention.dsa_indexer.fused_indexer import DSAFusedIndexerKernel
from b12x.preparation import FrozenMapping


@pytest.mark.parametrize("keyword", ["request_ids", "query_start_loc"])
@pytest.mark.parametrize("cache_format", ["fp8", "mxfp4"])
def test_public_bind_request_metadata(keyword, cache_format, monkeypatch):
    from b12x.attention.dsa_indexer import api

    tensor = torch.zeros(1, dtype=torch.int32)
    metadata = torch.tensor([0, 1], dtype=torch.int32)
    plan = Mock(spec=api.Plan)
    state = Mock(spec=api.MXFP4PreparedState) if cache_format == "mxfp4" else Mock()
    monkeypatch.setattr(api, "require_prepared", Mock(return_value=state))

    args = dict(
        scratch=tensor,
        query_weights=tensor,
        index_k_cache=tensor,
        page_table=tensor,
        cache_lengths=tensor,
        active_width=tensor,
        output_indices=tensor,
    )
    if cache_format == "fp8":
        if keyword == "query_start_loc":
            with pytest.raises(ValueError, match="query_start_loc requires an MXFP4"):
                api.bind(plan, q_fp8=tensor, **args, query_start_loc=metadata)
            state.bind.assert_not_called()
        else:
            plan.query = SimpleNamespace(
                operands={"active_width": object(), "request_ids": None},
                shared_page_table=False,
                output_physical_slots=False,
                num_q_heads=4,
            )
            with pytest.raises(ValueError, match="request_ids presence must match"):
                api.bind(plan, q_fp8=tensor, **args, request_ids=metadata)
            state.bind.assert_not_called()

            q_fp8 = torch.zeros((2, 4, 128), dtype=torch.float8_e4m3fn)
            plan.query = SimpleNamespace(
                operands={"active_width": object(), "request_ids": object()},
                shared_page_table=False,
                output_physical_slots=False,
                num_q_heads=4,
            )
            state.layout = SimpleNamespace(
                layout=SimpleNamespace(route="paged_grouped"),
                caps=SimpleNamespace(
                    max_q_rows=2,
                    device=q_fp8.device,
                    num_q_heads=4,
                    shared_page_table=False,
                    output_physical_slots=False,
                ),
            )
            binding = api.bind(plan, q_fp8=q_fp8, **args, request_ids=metadata)
            assert state.bind.call_args.kwargs["request_ids"] is metadata
            assert binding.runtime is state.bind.return_value
    else:
        binding = api.bind(
            plan, q_mxfp4=tensor, q_scales=tensor, **args, **{keyword: metadata}
        )
        assert state.bind.call_args.kwargs[keyword] is metadata
        assert binding.runtime is state.bind.return_value


def test_config_codec_preserves_each_concrete_choice():
    config = FusedMXFP4Config(
        ctas_per_row=8,
        tile_schedule="cyclic",
        grid_layout="slice_major",
        state_reset_pdl=True,
        mxfp4_warp_weights=True,
        mxfp4_aligned_q=True,
        mxfp4_query_offset_mode=2,
        mxfp4_unsigned_candidate_pages=True,
        mxfp4_merge_bits=16,
        mxfp4_histogram_count_bits=32,
        mxfp4_threads=512,
        mxfp4_score_passes=4,
        mxfp4_coop_residency=2,
        mxfp4_compact_shared=True,
    )
    assert FusedMXFP4Config.from_config(FrozenMapping(config.to_dict())) == config
    with pytest.raises(ValueError, match="fields"):
        FusedMXFP4Config.from_config({**config.to_dict(), "unknown": True})


@pytest.mark.parametrize(
    "field,value",
    (
        ("ctas_per_row", False),
        ("grid_layout", "unknown"),
        ("tile_schedule", "unknown"),
        ("ordered_output", 1),
        ("mxfp4_query_offset_mode", True),
        ("mxfp4_merge_bits", 12),
    ),
)
def test_invalid_constructor_choices_are_rejected(field, value):
    with pytest.raises((TypeError, ValueError)):
        FusedMXFP4Config(**{**dict(ctas_per_row=1), field: value})


def test_constructor_facts_include_resolved_geometry_and_load_policy():
    base = FusedMXFP4Config(ctas_per_row=2)
    values = []
    for config in (
        base,
        replace(base, mxfp4_warp_weights=True),
        replace(base, grid_layout="slice_major"),
        replace(
            base, mxfp4_threads=512, mxfp4_score_passes=4, mxfp4_compact_shared=True
        ),
        replace(
            base,
            mxfp4_partition_count=4,
            mxfp4_score_batch_tiles=2,
            mxfp4_cutoff_strategy="shared_compact",
        ),
    ):
        kernel = DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            num_sms=188,
            max_seq_capacity=32768,
            mxfp4=True,
            page_size=128,
            score_width=32768,
            **config.constructor_options(),
        )
        facts = dict(kernel.constructor_config)
        for name, value in config.constructor_options().items():
            assert facts[name] == value
        values.append(kernel.constructor_config)
    assert len(set(values)) == 5


def test_wave_backup_preserves_four_and_eight_tile_partitions():
    assert default_ctas(64, 32768, 188) == 8
    assert default_ctas(128, 32768, 188) == 16
    assert default_ctas(128, 16384, 188) == 4


@pytest.mark.parametrize("pt_rows,uses_multiquery", [(1, False), (2, True), (8, False)])
def test_speculative_decode_multiquery_requires_compact_request_rows(
    pt_rows, uses_multiquery
):
    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=8,
        max_page_table_width=512,
        page_size=128,
        num_q_heads=64,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (pt_rows, 512)}}),
    )
    config = TUNING.default_config(query, device)
    spec = _multiquery_dense_spec(query, config, SimpleNamespace(identity=device))
    assert (spec is not None) is uses_multiquery


def test_multiquery_q_tile_requires_shared_pages_32_heads_and_wave_neutrality():
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    dev188 = SimpleNamespace(sm_count=188)
    dev170 = SimpleNamespace(sm_count=170)
    dev48 = SimpleNamespace(sm_count=48)

    def make_query(rows, heads, pt_rows, width=57344, hier=False):
        return SimpleNamespace(
            max_q_rows=rows,
            max_page_table_width=width // 64,
            page_size=64,
            num_q_heads=heads,
            cache_format="mxfp4",
            candidate_topk_blocks=2048 if hier else 0,
            max_candidates=0,
            operands=FrozenMapping({"page_table": {"shape": (pt_rows, width // 64)}}),
        )

    # Prefill q_tile clamps to >= 8 on SM120, unlocks q_tile=11 for 1-wave
    # rows <= 11*sms (and deep-context dense prefill), and caps H=64 at 8.
    for rows, expected in [
        (1024, (8, 1)),
        (1536, (10, 1)),
        (2048, (8, 1)),
        (4096, (9, 1)),
    ]:
        q = make_query(rows, heads=32, pt_rows=2)
        cfg = TUNING.default_config(q, dev170)
        assert (
            _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev170)) == expected
        )
        qh = make_query(rows, heads=32, pt_rows=2, hier=True)
        cfgh = TUNING.default_config(qh, dev170)
        assert (
            _multiquery_hierarchical_spec(qh, cfgh, SimpleNamespace(identity=dev170))[
                :2
            ]
            == expected
        )

    # On 188-SM SM120, M=2048 (<= 11*188) uses 1-wave q_tile=11, ctas=1;
    # M=3072 (> 11*188) stays on q_tile=9, ctas=1 at mid-context (64K) to avoid
    # ctas=2 merge overhead, and unlocks (11, 2) at deep context (320K >= 276K).
    for rows, expected in [(2048, (11, 1)), (3072, (9, 1))]:
        q = make_query(rows, heads=32, pt_rows=1)
        cfg = TUNING.default_config(q, dev188)
        assert (
            _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev188)) == expected
        )

    # Deep-context (320K) wave-neutrality on 188-SM SM120:
    # - R=3072 (> 11*188) unlocks (11, 2) for deep-context throughput.
    # - R=1408 fits 1 wave at (8, 1) (176 <= 188) and must not spill to 2 waves via (11, 2) (256 > 188).
    # - R=1024 compresses 2 waves at (8, 2) (256 CTAs) down to 1 wave at (11, 2) (188 <= 188).
    for rows, expected in [
        (3072, (11, 2)),
        (1408, (8, 1)),
        (1024, (11, 2)),
    ]:
        q_deep = make_query(rows, heads=32, width=327680, pt_rows=1)
        cfg_deep = TUNING.default_config(q_deep, dev188)
        assert (
            _multiquery_dense_spec(q_deep, cfg_deep, SimpleNamespace(identity=dev188))
            == expected
        )

    # H=64 caps max_q at 8.
    q_h64 = make_query(4096, heads=64, pt_rows=2)
    assert _multiquery_dense_spec(
        q_h64, TUNING.default_config(q_h64, dev188), SimpleNamespace(identity=dev188)
    ) == (8, 1)

    # Broadcast (pt_rows=1), per-row (pt_rows=2048), thinly shared (pt_rows=512),
    # and 48-SM SM121 queries all follow wave-aware _single_wave_prefill_q_tile
    # without assuming shared pages or 188 SMs.
    q_bcast = make_query(2048, heads=32, pt_rows=1)
    assert _multiquery_dense_spec(
        q_bcast,
        TUNING.default_config(q_bcast, dev170),
        SimpleNamespace(identity=dev170),
    ) == (8, 1)
    q_per_row = make_query(2048, heads=32, pt_rows=2048)
    assert _multiquery_dense_spec(
        q_per_row,
        TUNING.default_config(q_per_row, dev170),
        SimpleNamespace(identity=dev170),
    ) == (8, 1)
    q_thin = make_query(1024, heads=32, pt_rows=512)
    assert _multiquery_dense_spec(
        q_thin, TUNING.default_config(q_thin, dev170), SimpleNamespace(identity=dev170)
    ) == (8, 1)
    q_sm121 = make_query(1024, heads=32, pt_rows=2)
    assert _multiquery_dense_spec(
        q_sm121, TUNING.default_config(q_sm121, dev48), SimpleNamespace(identity=dev48)
    ) == (9, 1)


def test_multiquery_ctas_depth_rounding_and_wave_splitting():
    from b12x.attention.dsa_indexer._mxfp4_tuning import multiquery_ctas

    # Small groups (groups <= 4) utilize full SM120 wave up to width tiles.
    assert multiquery_ctas(16, 32768, 170, 4) == 42
    assert multiquery_ctas(8, 32768, 170, 4) == 64
    assert multiquery_ctas(8, 131072, 188, 4) == 94
    assert multiquery_ctas(4, 131072, 188, 4) == 188

    # Near-full 1-wave ([0.75*sms, sms]) and 2-wave ([1.5*sms, 2*sms]) stay ctas=1 to skip merge.
    assert multiquery_ctas(1024, 57344, 188, 6) == 1
    assert multiquery_ctas(2048, 57344, 188, 6) == 1
    assert multiquery_ctas(4096, 57344, 188, 9) == 1
    # Mid-wave (0.5*sms < groups < 0.75*sms or sms < groups < 1.5*sms) splits ctas=2.
    assert multiquery_ctas(960, 57344, 188, 8) == 2
    assert multiquery_ctas(1800, 57344, 188, 8) == 2


def test_dense_multiquery_search_retains_four_ctas_at_512_rows():
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=512,
        max_page_table_width=128,
        page_size=128,
        num_q_heads=32,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (4, 128)}}),
        autotune_effort="default",
    )
    space = TUNING.parameters(query, device)
    fused = next(knob for knob in space.knobs if knob.name == "mxfp4")
    assert {choice["ctas_per_row"] for choice in fused.values} == {1, 4}


def test_hierarchical_multiquery_ctas_respects_wave_cap_on_small_sm_devices():
    from b12x.attention.dsa_indexer._mxfp4_tuning import multiquery_ctas

    # On a 48-SM device (e.g. GB10/SM121), 4 query groups have wave=12;
    # hierarchical CTA splitting must stay bounded by wave rather than 32/48.
    assert multiquery_ctas(8, 131072, 48, 2, hierarchical=True) == 12
    assert multiquery_ctas(8, 65536, 48, 2, hierarchical=True) == 12
    assert multiquery_ctas(2, 131072, 48, 2, hierarchical=True) == 48
    assert multiquery_ctas(2, 65536, 48, 2, hierarchical=True) == 32
    # On 188-SM devices, small groups fill SM120 wave up to cap.
    assert multiquery_ctas(8, 131072, 188, 2, hierarchical=True) == 47
    assert multiquery_ctas(2, 131072, 188, 2, hierarchical=True) == 188


def test_pinned_cta_backup_resolves_state_for_the_same_geometry():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config

    query = SimpleNamespace(
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=64,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    serial = default_fused_config(query, device, ctas_per_row=8)
    resident = default_fused_config(query, device, ctas_per_row=2)
    assert serial.mxfp4_serial_state_words == 2
    assert resident.mxfp4_serial_state_words == 8968
    assert not resident.mxfp4_aligned_q


def test_large_row_capacity_uses_an_eligible_grid_dimension():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, _validate_config

    query = SimpleNamespace(
        num_q_heads=32,
        cache_format="mxfp4",
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=65536,
        max_k_rows=32768,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    fused = default_fused_config(query, device)
    assert fused.grid_layout == "slice_major"
    _validate_config(query, DsaIndexerConfig(backend="native", mxfp4=fused), device)
    with pytest.raises(ValueError, match="dimension"):
        _validate_config(
            query,
            DsaIndexerConfig(
                backend="native", mxfp4=replace(fused, grid_layout="row_major")
            ),
            device,
        )


def test_inactive_cooperative_histogram_pins_are_rejected():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, _validate_config

    query = SimpleNamespace(
        num_q_heads=32,
        cache_format="mxfp4",
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=4,
        max_k_rows=32768,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    for fused in (
        FusedMXFP4Config(ctas_per_row=1, mxfp4_merge_bits=16),
        FusedMXFP4Config(ctas_per_row=2, mxfp4_histogram_count_bits=32),
    ):
        with pytest.raises(ValueError, match="requires|require"):
            _validate_config(
                query, DsaIndexerConfig(backend="native", mxfp4=fused), device
            )


@pytest.mark.parametrize("invocation_page_size", (64, 128))
def test_mxfp4_page_geometry_matches_the_binding_capacity(invocation_page_size):
    from b12x.attention import dsa_indexer

    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=1,
        max_page_table_width=4,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
    )
    invocation = FrozenMapping({"page_size": invocation_page_size})
    if invocation_page_size != caps.page_size:
        with pytest.raises(ValueError, match="page_size must match Caps.page_size"):
            dsa_indexer.plan(caps, invocation=invocation)
    else:
        assert (
            dsa_indexer.plan(caps, invocation=invocation).query.page_size
            == caps.page_size
        )


@pytest.mark.parametrize("width", (256, 512))
def test_small_output_candidates_record_only_executed_options(width):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_tuning import small_output_config
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    query = dsa_indexer.plan(
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=4,
            max_page_table_width=width // 64,
            topk=512,
            page_size=64,
            cache_format="mxfp4",
        )
    ).query
    device = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    small = [
        config
        for _, config in TUNING.eligible_plan(query, device).candidates
        if config.mxfp4.mxfp4_small_output
    ]
    assert len(small) == 1
    assert small[0].mxfp4 == small_output_config(width)
    assert small[0].mxfp4.mxfp4_threads == (512 if width == 512 else 1024)
    for name, value in (
        ("mxfp4_threads", 1024 if width == 512 else 512),
        ("grid_layout", "row_major"),
        ("vector_output_pairs", True),
        ("mxfp4_warp_weights", True),
        ("mxfp4_query_offset_mode", 1),
        ("mxfp4_unsigned_candidate_pages", True),
        ("state_reset_pdl", True),
        ("mxfp4_score_passes", 2),
        ("mxfp4_compact_shared", True),
    ):
        invalid = replace(small[0], mxfp4=replace(small[0].mxfp4, **{name: value}))
        with pytest.raises(ValueError, match="canonical fixed geometry"):
            TUNING.configure(query, device=device, override=invalid)
    sorted_composition = replace(
        small[0], mxfp4=replace(small[0].mxfp4, ordered_output=False)
    )
    assert (
        TUNING.configure(query, device=device, override=sorted_composition).pinned
        == sorted_composition
    )


@pytest.mark.parametrize(
    "route", ("auto", "paged_fused", "paged_tiled", "packed_contiguous")
)
def test_mxfp4_plan_rejects_split_routes_and_preserves_fp8_routes(route):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._tuning import _validate_query

    capacities = dict(
        device="cpu",
        num_q_heads=32,
        max_q_rows=1,
        max_page_table_width=4,
        topk=512,
        page_size=64,
    )
    caps = dsa_indexer.Caps(**capacities, cache_format="mxfp4")
    query = dsa_indexer.plan(caps).query
    if route in ("auto", "paged_fused"):
        declared = dsa_indexer.plan(
            dsa_indexer.Caps(**capacities, cache_format="mxfp4", route=route)
        )
        assert declared.query.route == route
        invoked = dsa_indexer.plan(caps, invocation=FrozenMapping({"route": route}))
        assert invoked.query.route == route
        _validate_query(replace(query, route=route), None)
    else:
        with pytest.raises(ValueError, match="MXFP4 route"):
            dsa_indexer.Caps(**capacities, cache_format="mxfp4", route=route)
        with pytest.raises(ValueError, match="MXFP4 route"):
            dsa_indexer.plan(caps, invocation=FrozenMapping({"route": route}))
        with pytest.raises(ValueError, match="MXFP4 route"):
            _validate_query(replace(query, route=route), None)
    assert (
        dsa_indexer.Caps(**capacities, cache_format="fp8", route=route).route == route
    )
    _validate_query(replace(query, cache_format="fp8", route=route), None)


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize(
    "pt_shape,pt_strides,uses_multiquery",
    [
        ((1, 512), (512, 1), False),
        ((1, 512), None, False),
        ((8, 512), (0, 1), False),
        ((2, 512), (0, 1), False),
        ((2, 512), (512, 1), True),
    ],
)
def test_one_row_and_broadcast_page_tables_stay_on_fused_decode_path(
    hierarchical, pt_shape, pt_strides, uses_multiquery
):
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    pt_desc = {"shape": pt_shape}
    if pt_strides is not None:
        pt_desc["strides"] = pt_strides
    query = SimpleNamespace(
        max_q_rows=8,
        max_page_table_width=512,
        page_size=128,
        num_q_heads=64,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": pt_desc}),
    )
    config = TUNING.default_config(query, device)
    spec = (
        _multiquery_hierarchical_spec(query, config, SimpleNamespace(identity=device))
        if hierarchical
        else _multiquery_dense_spec(query, config, SimpleNamespace(identity=device))
    )
    assert (spec is not None) is uses_multiquery


def test_prefill_one_row_page_table_retains_multiquery_for_large_rows():
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    for sm_count, expected_q_tile in ((170, 8), (188, 11)):
        device = SimpleNamespace(sm_count=sm_count)
        for pt_desc in (
            {"shape": (1, 512), "strides": (512, 1)},
            {"shape": (2048, 512), "strides": (0, 1)},
        ):
            for hierarchical, expected in (
                (False, (expected_q_tile, 1)),
                (True, (expected_q_tile, 1, 8192)),
            ):
                query = SimpleNamespace(
                    max_q_rows=2048,
                    max_page_table_width=512,
                    page_size=128,
                    num_q_heads=32,
                    cache_format="mxfp4",
                    candidate_topk_blocks=2048 if hierarchical else 0,
                    max_candidates=0,
                    operands=FrozenMapping({"page_table": pt_desc}),
                )
                config = TUNING.default_config(query, device)
                spec = (
                    _multiquery_hierarchical_spec(
                        query, config, SimpleNamespace(identity=device)
                    )
                    if hierarchical
                    else _multiquery_dense_spec(
                        query, config, SimpleNamespace(identity=device)
                    )
                )
                assert spec == expected


@pytest.mark.parametrize("width_k", [256, 1024])
@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("pt_rows", [1, 2048])
@pytest.mark.parametrize("effort", ["default", "audit"])
def test_m2048_prefill_tuning_bounds_scratch_at_256k_and_1m_context(
    width_k, hierarchical, pt_rows, effort
):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import workspace_layout
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    pages = (width_k * 1024) // 128
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2048,
        max_page_table_width=pages,
        topk=512,
        mode="prefill",
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    inv = dsa_indexer.invocation_from_descriptors(
        caps,
        operands={
            "page_table": {
                "shape": (pt_rows, pages),
                "strides": (pages, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        },
    )
    query = replace(
        dsa_indexer.plan(caps, invocation=inv).query, autotune_effort=effort
    )
    device = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    candidates = [
        config for _, config in TUNING.eligible_plan(query, device).candidates
    ]
    ctas_set = {config.mxfp4.ctas_per_row for config in candidates}
    # Wave 32.1 ctas=1 lock: M=2048 on 188 SMs fits in 1 wave at q_tile=11
    # (187 groups <= 188 -> mq_cap == 1), keeping autotuning strictly on ctas=1.
    assert ctas_set == {1}

    max_scratch = max(
        workspace_layout(caps, query, config, SimpleNamespace(identity=device)).nbytes
        for config in candidates
    )
    if not hierarchical:
        # Dense M=2048 at ctas=8: 4 MiB outputs + 64 MiB pack + align <= 70 MiB.
        assert max_scratch <= 70 * 1024 * 1024
    elif width_k == 256:
        # MultiQueryHierarchical M=2048 at 256K: 132 MiB fixed + 48 MiB partial <= 185 MiB.
        assert max_scratch <= 185 * 1024 * 1024
    else:
        # HierarchicalFused M=2048 at 1M: 36 MiB fixed + 80 MiB partial (ctas=2) <= 120 MiB.
        assert max_scratch <= 120 * 1024 * 1024


def test_multiquery_prefilter_and_merge_split_policy(monkeypatch):
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
    )
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        dsa_hier_prefilter_enabled,
        dsa_mq_merge_split_enabled,
        multiquery_merge_splits,
        multiquery_scratch_shapes,
    )

    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)
    monkeypatch.delenv("B12X_DSA_MQ_MERGE_SPLIT", raising=False)
    assert dsa_hier_prefilter_enabled() is True
    assert dsa_mq_merge_split_enabled() is True

    assert multiquery_merge_splits(47, 16, 188) == 4
    # Wave 30.10 S3.3: 1-pass merge threshold is ctas > 16 for split=2.
    assert multiquery_merge_splits(48, 17, 188) == 2
    assert multiquery_merge_splits(64, 17, 188) == 2
    assert multiquery_merge_splits(48, 16, 188) == 1
    assert multiquery_merge_splits(64, 16, 188) == 1
    assert multiquery_merge_splits(65, 17, 188) == 1
    assert multiquery_merge_splits(8, 3, 188) == 1

    shapes_s1 = multiquery_scratch_shapes(32, 16, merge_splits=1)
    assert shapes_s1["partial_indices"][1] == (32, 16, 512)
    assert shapes_s1["partial_counts"][1] == (32, 16)

    shapes_s4 = multiquery_scratch_shapes(32, 16, merge_splits=4)
    assert shapes_s4["partial_indices"][1] == (32, 20, 512)
    assert shapes_s4["partial_counts"][1] == (32, 21)

    mq_dense = MultiQueryFusedMXFP4(64, 64, ctas=16, q_tile=8, merge_splits=4)
    assert mq_dense.prefilter is True
    assert mq_dense.merge_splits_active == 4
    assert mq_dense.partial_stride == 20
    assert mq_dense.count_stride == 21

    mq_hier = MultiQueryHierarchicalMXFP4(64, 64, ctas=16, q_tile=8)
    assert mq_hier.prefilter is True

    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "0")
    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    assert dsa_hier_prefilter_enabled() is False
    assert dsa_mq_merge_split_enabled() is False
    assert multiquery_merge_splits(47, 16, 188) == 1
    assert MultiQueryFusedMXFP4(64, 64, ctas=16, q_tile=8).prefilter is False
    assert MultiQueryHierarchicalMXFP4(64, 64, ctas=16, q_tile=8).prefilter is False

    with pytest.raises(ValueError, match="merge_splits"):
        multiquery_scratch_shapes(32, 16, merge_splits=3)

    with pytest.raises(TypeError):
        multiquery_merge_splits(32, 16)  # sms is required, no SM120 default

    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "maybe")
    with pytest.raises(ValueError, match="B12X_DSA_HIER_PREFILTER"):
        dsa_hier_prefilter_enabled()
    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)

    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "invalid")
    with pytest.raises(ValueError, match="B12X_DSA_MQ_MERGE_SPLIT"):
        dsa_mq_merge_split_enabled()


def test_compile_indexer_context_key_and_merge_splits_mismatch_guard(monkeypatch):
    from types import SimpleNamespace

    from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep
    from b12x.attention.dsa_indexer import _preparation as dsa_prep
    from b12x.preparation import FrozenMapping

    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)
    monkeypatch.delenv("B12X_DSA_MQ_MERGE_SPLIT", raising=False)
    monkeypatch.delenv("B12X_DSA_INDEXER_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    mxfp4_payload = (("cache_format", "mxfp4"),)
    fp8_payload = (("cache_format", "fp8"),)
    assert dsa_prep._compile_indexer_context_key(fp8_payload, (), 0) == ()
    assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
        True,
        True,
        False,
    )

    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
        True,
        False,
        False,
    )
    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "0")
    assert dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0) == (
        False,
        False,
        False,
    )

    # Verify MXFP4PreparedState rejects stale merge_splits facts rather than sizing
    # a smaller scratch buffer than the compiled kernel expects.
    caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_q_rows=32,
        candidate_topk_blocks=0,
    )
    query = SimpleNamespace(max_q_rows=32, reserve_sms=0, active_sm_count=188)
    device = SimpleNamespace(identity=SimpleNamespace(sm_count=188))
    stale_programs = SimpleNamespace(
        facts=FrozenMapping(
            {
                "effective_sms": 188,
                "multiquery_dense": (8, 16),
                "multiquery_hierarchical": None,
                "multiquery_merge_splits": 4,
            }
        )
    )
    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    with pytest.raises(ValueError, match="merge_splits"):
        mxfp4_prep.MXFP4PreparedState(caps, query, None, device, stale_programs)


def test_sm121_multiwave_prefill_q_tile_defaults_and_invariance():
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING, DsaIndexerQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping

    dev121 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )
    dev120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )
    dev103 = DeviceIdentity(
        vendor="nvidia",
        product_name="B300",
        compute_capability=(10, 3),
        sm_count=160,
    )
    dev48_unknown = SimpleNamespace(sm_count=48)

    def make_query(
        rows: int,
        heads: int = 32,
        width: int = 32768,
        pt_rows: int = 1,
        hier: bool = False,
        active_sm_count: int = 0,
        autotune_effort: str = "default",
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
            score_mode="relu",
            shared_page_table=pt_rows == 1,
            max_page_table_width=width // 64,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=0,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping({"page_table": {"shape": (pt_rows, width // 64)}}),
            cache_format="mxfp4",
            max_candidates=0,
            candidate_topk_blocks=2048 if hier else 0,
            reserve_sms=0,
            active_sm_count=active_sm_count,
            autotune_effort=autotune_effort,
        )

    # Default heuristic controls (<= 18 * 48 = 864) stay unchanged on SM121.
    for rows, expected_qt in [(256, 6), (384, 8), (512, 11), (640, 7), (768, 8)]:
        q = make_query(rows, width=32768)
        cfg = TUNING.default_config(q, dev121)
        assert (
            _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev121))[0]
            == expected_qt
        )

    # Multi-wave short/medium width (< 32768): only low-wave cliffs move off q_tile=9.
    for width in (4096, 8192, 16384):
        for rows, expected_qt in [
            (896, 10),
            (1024, 11),
            (1152, 9),
            (1280, 9),
            (1536, 9),
            (1792, 10),
            (2048, 9),
            (3072, 9),
            (4096, 9),
            (6144, 9),
        ]:
            q = make_query(rows, width=width)
            cfg = TUNING.default_config(q, dev121)
            assert _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev121)) == (
                expected_qt,
                1,
            )

    # Multi-wave pack4b regime (32768 <= width <= 65536) on 48-SM SM121.
    for width in (32768, 65536):
        for rows, expected_qt in [
            (896, 10),
            (1024, 11),
            (1152, 9),
            (1280, 9),
            (1536, 9),
            (1792, 10),
            (2048, 9),
            (3072, 10),
            (4096, 10),
            (6144, 10),
            (8192, 10),
        ]:
            q = make_query(rows, width=width)
            cfg = TUNING.default_config(q, dev121)
            assert _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev121)) == (
                expected_qt,
                1,
            )

    # Hierarchical defaults stay at q_tile=9 (no pack4b in hierarchical kernel).
    for rows in (896, 1024, 3072, 4096):
        qh = make_query(rows, width=65536, hier=True)
        cfgh = TUNING.default_config(qh, dev121)
        assert _multiquery_hierarchical_spec(
            qh, cfgh, SimpleNamespace(identity=dev121)
        )[:2] == (9, 1)

    # Multi-wave carry5b regime (width > 65536) on 48-SM SM121.
    for rows, expected_qt in [
        (896, 10),
        (1024, 11),
        (1152, 9),
        (1280, 9),
        (1536, 11),
        (1792, 10),
        (2048, 11),
        (3072, 11),
        (4096, 11),
        (6144, 11),
        (8192, 11),
    ]:
        q = make_query(rows, width=131072)
        cfg = TUNING.default_config(q, dev121)
        assert _multiquery_dense_spec(q, cfg, SimpleNamespace(identity=dev121)) == (
            expected_qt,
            1,
        )

    # H=64 stays capped at q_tile=8 on SM121.
    q_h64 = make_query(1024, heads=64, width=32768)
    assert _multiquery_dense_spec(
        q_h64, TUNING.default_config(q_h64, dev121), SimpleNamespace(identity=dev121)
    ) == (8, 1)

    # active_sm_count scales the SM121 default heuristic's 18 * eff_sms threshold.
    q_24 = make_query(512, width=32768, active_sm_count=24)
    assert _multiquery_dense_spec(
        q_24, TUNING.default_config(q_24, dev121), SimpleNamespace(identity=dev121)
    ) == (11, 1)

    # SM120, SM103, and capability-less 48-SM identities remain unchanged.
    for rows, expected in [(2048, (11, 1)), (3072, (9, 1)), (6144, (9, 1))]:
        q = make_query(rows, width=131072)
        assert (
            _multiquery_dense_spec(
                q, TUNING.default_config(q, dev120), SimpleNamespace(identity=dev120)
            )
            == expected
        )
    q103 = make_query(4096, width=32768)
    assert _multiquery_dense_spec(
        q103, TUNING.default_config(q103, dev103), SimpleNamespace(identity=dev103)
    ) == (9, 1)
    q_unk = make_query(1024, width=32768)
    assert _multiquery_dense_spec(
        q_unk,
        TUNING.default_config(q_unk, dev48_unknown),
        SimpleNamespace(identity=dev48_unknown),
    ) == (9, 1)


def test_sm121_multiwave_q_tile_autotuner_reachability_and_validation():
    from dataclasses import replace

    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING, DsaIndexerQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping

    dev121 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )
    dev120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )

    def make_query(
        rows: int,
        *,
        width: int = 32768,
        pt_rows: int = 1,
        hier: bool = False,
        effort: str = "default",
    ) -> DsaIndexerQuery:
        return DsaIndexerQuery(
            source_layout="paged",
            mode="prefill",
            dtype="bfloat16",
            kv_dtype="mxfp4",
            num_q_heads=32,
            num_idx_heads=32,
            max_q_rows=rows,
            max_k_rows=width,
            top_k=512,
            page_size=64,
            score_mode="relu",
            shared_page_table=pt_rows == 1,
            max_page_table_width=width // 64,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=0,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping({"page_table": {"shape": (pt_rows, width // 64)}}),
            cache_format="mxfp4",
            max_candidates=0,
            candidate_topk_blocks=2048 if hier else 0,
            reserve_sms=0,
            active_sm_count=0,
            autotune_effort=effort,
        )

    for rows, width, pt_rows, hier in [
        (896, 32768, 1, False),
        (1024, 32768, 1, False),
        (1024, 32768, 2, False),
        (1024, 65536, 1, True),
        (3072, 131072, 1, False),
        (4096, 32768, 1, False),
    ]:
        q_off = make_query(rows, width=width, pt_rows=pt_rows, hier=hier, effort="off")
        q_def = make_query(
            rows, width=width, pt_rows=pt_rows, hier=hier, effort="default"
        )
        q_aud = make_query(
            rows, width=width, pt_rows=pt_rows, hier=hier, effort="audit"
        )
        default_cfg = TUNING.default_config(q_def, dev121)
        off_choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_off, dev121)
        ]
        def_choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_def, dev121)
        ]
        aud_choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_aud, dev121)
        ]
        assert off_choices == [default_cfg]
        assert default_cfg in def_choices
        assert set(def_choices) <= set(aud_choices)
        for cfg in aud_choices:
            TUNING.validate_config(q_aud, cfg, dev121)

        spec_fn = _multiquery_hierarchical_spec if hier else _multiquery_dense_spec
        resolved_def = {
            spec_fn(q_def, cfg, SimpleNamespace(identity=dev121))[0]
            for cfg in def_choices
            if spec_fn(q_def, cfg, SimpleNamespace(identity=dev121)) is not None
        }
        assert {8, 9, 10, 11}.issubset(resolved_def)

    # Validation boundary scales with effective SMs: 16 * eff_sms rejects, +1 accepts.
    q_768 = make_query(768, width=32768)
    c_768 = TUNING.default_config(q_768, dev121)
    with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
        TUNING.validate_config(
            q_768,
            replace(c_768, mxfp4=replace(c_768.mxfp4, mxfp4_mq_q_tile=10)),
            dev121,
        )
    q_769 = make_query(769, width=32768)
    c_769 = TUNING.default_config(q_769, dev121)
    TUNING.validate_config(
        q_769,
        replace(c_769, mxfp4=replace(c_769.mxfp4, mxfp4_mq_q_tile=10)),
        dev121,
    )
    # Higher overrides (12..14) keep the 3072-row floor.
    for q_hi in (12, 13, 14):
        with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
            TUNING.validate_config(
                q_769,
                replace(c_769, mxfp4=replace(c_769.mxfp4, mxfp4_mq_q_tile=q_hi)),
                dev121,
            )
    q_3072 = make_query(3072, width=32768)
    c_3072 = TUNING.default_config(q_3072, dev121)
    TUNING.validate_config(
        q_3072,
        replace(c_3072, mxfp4=replace(c_3072.mxfp4, mxfp4_mq_q_tile=12)),
        dev121,
    )

    # SM120 uses the same active-SM wave gate (16 * 188 = 3008): 3008 rejects,
    # 3009 and 4096 race q_tile in (8, 9, 10, 11) while default_config stays unchanged.
    q_120_3008 = make_query(3008, width=32768)
    c_120_3008 = TUNING.default_config(q_120_3008, dev120)
    with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
        TUNING.validate_config(
            q_120_3008,
            replace(c_120_3008, mxfp4=replace(c_120_3008.mxfp4, mxfp4_mq_q_tile=10)),
            dev120,
        )
    q_120_4096_off = make_query(4096, width=32768, effort="off")
    c_120_4096_def = TUNING.default_config(q_120_4096_off, dev120)
    assert c_120_4096_def.mxfp4.mxfp4_mq_q_tile == 0
    assert [
        item[-1] if isinstance(item, tuple) else item
        for item in TUNING.choices(q_120_4096_off, dev120)
    ] == [c_120_4096_def]
    q_120_4096 = make_query(4096, width=32768)
    c_120_choices = [
        item[-1] if isinstance(item, tuple) else item
        for item in TUNING.choices(q_120_4096, dev120)
    ]
    resolved_120 = {
        _multiquery_dense_spec(q_120_4096, cfg, SimpleNamespace(identity=dev120))[0]
        for cfg in c_120_choices
        if _multiquery_dense_spec(q_120_4096, cfg, SimpleNamespace(identity=dev120))
        is not None
    }
    assert {8, 9, 10, 11}.issubset(resolved_120)

    # Non-32 head counts (e.g. H=16) keep default q_tile=9 on SM121 while staying autotunable.
    from b12x.attention.dsa_indexer._mxfp4_tuning import multiquery_q_tile

    assert (
        multiquery_q_tile(4096, 16, width=32768, sms=48, compute_capability=(12, 1))
        == 9
    )

    # Streaming-fallback hierarchical queries (> 134,217,728 elements) omit dead q_tile overrides.
    q_huge_hier = make_query(16384, width=131072, hier=True)
    huge_choices = [
        item[-1] if isinstance(item, tuple) else item
        for item in TUNING.choices(q_huge_hier, dev121)
    ]
    assert all(cfg.mxfp4.mxfp4_mq_q_tile == 0 for cfg in huge_choices)

    # Explicit mxfp4_mq_q_tile overrides are rejected when hierarchical dispatch
    # exceeds the 67,108,864-element direct block-max cap and falls back to
    # HierarchicalFusedMXFP4.
    q_fallback_hier = make_query(2048, width=524288, hier=True)
    c_fallback_hier = TUNING.default_config(q_fallback_hier, dev121)
    assert (
        _multiquery_hierarchical_spec(
            q_fallback_hier, c_fallback_hier, SimpleNamespace(identity=dev121)
        )
        is None
    )
    with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
        TUNING.validate_config(
            q_fallback_hier,
            replace(
                c_fallback_hier,
                mxfp4=replace(c_fallback_hier.mxfp4, mxfp4_mq_q_tile=10),
            ),
            dev121,
        )
    with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
        TUNING.configure(
            q_fallback_hier,
            device=dev121,
            override=replace(
                c_fallback_hier,
                mxfp4=replace(c_fallback_hier.mxfp4, mxfp4_mq_q_tile=10),
            ),
        )


def test_sm121_fused_coop2_defaults_and_invariance():
    from types import SimpleNamespace

    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        default_ctas,
        default_fused_config,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING, DsaIndexerQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping

    dev121 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )
    dev121_64 = DeviceIdentity(
        vendor="nvidia",
        product_name="Hypothetical SM121",
        compute_capability=(12, 1),
        sm_count=64,
    )
    dev120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )
    dev103 = DeviceIdentity(
        vendor="nvidia",
        product_name="B300",
        compute_capability=(10, 3),
        sm_count=160,
    )
    dev48_unknown = SimpleNamespace(sm_count=48)

    def make_query(
        rows: int,
        *,
        width: int = 65536,
        page_size: int = 128,
        heads: int = 32,
        max_candidates: int = 0,
        hier: bool = False,
        pt_rows: int | None = None,
        request_ids: bool = False,
        query_start_loc: bool = False,
        reserve_sms: int = 0,
        active_sm_count: int = 0,
    ) -> DsaIndexerQuery:
        pages = width // page_size
        resolved_pt_rows = rows if pt_rows is None else pt_rows
        ops = {
            "q_mxfp4": {"alignment": 16},
            "q_scales": {"alignment": 16},
            "page_table": {"shape": (resolved_pt_rows, pages)},
        }
        if request_ids:
            ops["request_ids"] = {"shape": (rows,)}
        if query_start_loc:
            ops["query_start_loc"] = {"shape": (2,)}
        return DsaIndexerQuery(
            source_layout="paged",
            mode="decode" if rows <= 64 else "prefill",
            dtype="bfloat16",
            kv_dtype="mxfp4",
            num_q_heads=heads,
            num_idx_heads=heads,
            max_q_rows=rows,
            max_k_rows=width,
            top_k=512,
            page_size=page_size,
            score_mode="relu",
            shared_page_table=resolved_pt_rows == 1,
            max_page_table_width=pages,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=0,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping(ops),
            cache_format="mxfp4",
            max_candidates=max_candidates,
            candidate_topk_blocks=2048 if hier else 0,
            reserve_sms=reserve_sms,
            active_sm_count=active_sm_count,
        )

    assert TUNING.candidate_contract_version == 20

    # Case A: candidate-restricted single-CTA rows (sms < rows <= 2048, width in [1024, 16384]).
    for mc in (1024, 2048, 4096, 8192, 16384):
        for rows in (49, 64, 96, 97, 128, 256, 512, 1024, 2048):
            q = make_query(rows, max_candidates=mc)
            cfg = TUNING.default_config(q, dev121).mxfp4
            assert cfg.ctas_per_row == 1
            assert cfg.mxfp4_threads == 512
            assert cfg.mxfp4_compact_shared is True
            assert cfg.mxfp4_coop_residency == 2
            assert cfg.mxfp4_score_passes == 2
            assert cfg.tile_schedule == "contiguous"
            assert cfg.state_reset_pdl is False
            assert cfg.mxfp4_serial_state_words == (8968 if rows <= 96 else 2)

    # Case A boundaries: rows=48, rows=2049, max_candidates=512 stay 1024-thread.
    for q in (
        make_query(48, max_candidates=16384),
        make_query(2049, max_candidates=16384),
        make_query(64, max_candidates=512),
    ):
        cfg = TUNING.default_config(q, dev121).mxfp4
        assert cfg.mxfp4_threads == 1024
        assert cfg.mxfp4_coop_residency == 1
        assert cfg.mxfp4_compact_shared is False

    # Case A under reserve_sms / active_sm_count (eff_sms=32).
    q_res48 = make_query(48, max_candidates=16384, reserve_sms=16)
    cfg_res48 = TUNING.default_config(q_res48, dev121).mxfp4
    assert (
        cfg_res48.ctas_per_row,
        cfg_res48.mxfp4_threads,
        cfg_res48.mxfp4_coop_residency,
        cfg_res48.mxfp4_score_passes,
        cfg_res48.mxfp4_serial_state_words,
    ) == (1, 512, 2, 2, 8968)
    q_act65 = make_query(65, max_candidates=16384, active_sm_count=32)
    cfg_act65 = TUNING.default_config(q_act65, dev121).mxfp4
    assert (
        cfg_act65.ctas_per_row,
        cfg_act65.mxfp4_threads,
        cfg_act65.mxfp4_coop_residency,
        cfg_act65.mxfp4_score_passes,
        cfg_act65.mxfp4_serial_state_words,
    ) == (1, 512, 2, 2, 2)

    # Case B: multi-CTA cooperative fused decode/verify (2 <= rows <= sms, base_c > 1, 4096 <= width <= 131072).
    for rows, expected_c in (
        (2, 32),
        (4, 24),
        (8, 12),
        (12, 8),
        (16, 6),
        (17, 5),
        (24, 4),
        (32, 3),
        (35, 2),
    ):
        q = make_query(rows, max_candidates=16384)
        cfg = TUNING.default_config(q, dev121).mxfp4
        assert cfg.ctas_per_row == expected_c
        assert cfg.mxfp4_threads == 512
        assert cfg.mxfp4_compact_shared is True
        assert cfg.mxfp4_coop_residency == 2
        assert cfg.mxfp4_score_passes == 1
        assert cfg.tile_schedule == "cyclic"
        assert cfg.state_reset_pdl is True
        assert cfg.mxfp4_serial_state_words == 8968

    # Case B boundaries: rows=1, rows=36 (base_c==1), max_candidates=2048 (<4096) stay 1024-thread.
    for q in (
        make_query(1, max_candidates=16384),
        make_query(36, max_candidates=16384),
        make_query(16, max_candidates=2048),
        make_query(32, max_candidates=2048),
    ):
        cfg = TUNING.default_config(q, dev121).mxfp4
        assert cfg.mxfp4_threads == 1024
        assert cfg.mxfp4_coop_residency == 1

    # Case B dense decode (rows < 16, non-explicit request page table).
    for width, rows, expect_coop2, expected_c in (
        (2048, 8, False, 4),
        (4096, 2, False, 8),
        (4096, 4, False, 8),
        (4096, 8, True, 8),
        (4096, 12, True, 8),
        (8192, 4, True, 16),
        (16384, 2, True, 32),
        (32768, 4, True, 24),
        (65536, 12, True, 8),
        (131072, 15, True, 6),
        (262144, 8, False, 6),
    ):
        q = make_query(rows, width=width, page_size=64, max_candidates=0, pt_rows=1)
        cfg = TUNING.default_config(q, dev121).mxfp4
        assert cfg.ctas_per_row == expected_c
        assert cfg.mxfp4_coop_residency == (2 if expect_coop2 else 1)
        assert cfg.mxfp4_threads == (512 if expect_coop2 else 1024)
        assert cfg.mxfp4_compact_shared is expect_coop2

    # Exclusions: MultiQuery dense (rows>=16 or explicit request_ids/query_start_loc/compact pt),
    # hierarchical, non-32 heads, pinned ctas_per_row, and non-SM121 / >48-SM devices.
    for q in (
        make_query(16, width=65536, page_size=64, pt_rows=1),
        make_query(64, width=65536, page_size=64, pt_rows=1),
        make_query(8, width=65536, page_size=64, pt_rows=2),
        make_query(8, width=65536, page_size=64, pt_rows=1, request_ids=True),
        make_query(8, width=65536, page_size=64, pt_rows=1, query_start_loc=True),
    ):
        full_cfg = TUNING.default_config(q, dev121)
        assert full_cfg.mxfp4.mxfp4_threads == 1024
        assert full_cfg.mxfp4.mxfp4_coop_residency == 1
        assert _multiquery_dense_spec(q, full_cfg, dev121) is not None

    q_hier = make_query(32, width=65536, page_size=128, hier=True)
    assert TUNING.default_config(q_hier, dev121).mxfp4.mxfp4_threads == 1024

    for heads in (8, 16, 64):
        for q in (
            make_query(32, heads=heads, max_candidates=16384),
            make_query(96, heads=heads, max_candidates=16384),
            make_query(8, width=32768, page_size=64, heads=heads, pt_rows=1),
        ):
            cfg = TUNING.default_config(q, dev121).mxfp4
            assert cfg.mxfp4_threads == 1024
            assert cfg.mxfp4_coop_residency == 1

    # Explicit ctas_per_row pin stays canonical 1024-thread even on SM121.
    q_pin = make_query(64, max_candidates=16384)
    pinned = default_fused_config(q_pin, dev121, ctas_per_row=1)
    assert pinned.mxfp4_threads == 1024
    assert pinned.mxfp4_coop_residency == 1

    # Architecture invariance: SM120, SM103, unknown capability (48 SMs), and >48-SM SM121 unchanged.
    for other_dev in (dev120, dev103, dev48_unknown, dev121_64):
        for q in (
            make_query(32, max_candidates=16384),
            make_query(64, max_candidates=16384),
            make_query(256, max_candidates=16384),
            make_query(8, width=32768, page_size=64, pt_rows=1),
        ):
            w = q.max_candidates or q.max_page_table_width * q.page_size
            c_def = default_ctas(q.max_q_rows, w, other_dev.sm_count)
            got = default_fused_config(q, other_dev)
            canonical = default_fused_config(q, other_dev, ctas_per_row=c_def)
            assert got == canonical
            assert got.mxfp4_threads == 1024
            assert got.mxfp4_coop_residency == 1


def test_sm121_fused_coop2_autotuner_reachability_and_validation():
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        default_ctas,
        default_fused_config,
        effective_device_sms,
    )
    from b12x.attention.dsa_indexer._tuning import (
        TUNING,
        DsaIndexerConfig,
        DsaIndexerQuery,
    )
    from b12x.preparation import DeviceIdentity, FrozenMapping

    dev121 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )
    dev120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )

    def make_query(
        rows: int,
        *,
        width: int = 65536,
        page_size: int = 128,
        heads: int = 32,
        max_candidates: int = 0,
        reserve_sms: int = 0,
        effort: str = "default",
    ) -> DsaIndexerQuery:
        pages = width // page_size
        return DsaIndexerQuery(
            source_layout="paged",
            mode="decode" if rows <= 64 else "prefill",
            dtype="bfloat16",
            kv_dtype="mxfp4",
            num_q_heads=heads,
            num_idx_heads=heads,
            max_q_rows=rows,
            max_k_rows=width,
            top_k=512,
            page_size=page_size,
            score_mode="relu",
            shared_page_table=True,
            max_page_table_width=pages,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=0,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping(
                {
                    "q_mxfp4": {"alignment": 16},
                    "q_scales": {"alignment": 16},
                    "page_table": {"shape": (1, pages)},
                }
            ),
            cache_format="mxfp4",
            max_candidates=max_candidates,
            reserve_sms=reserve_sms,
            autotune_effort=effort,
        )

    cases = [
        (4, 65536, 128, 32, 16384, 0, True),
        (16, 65536, 128, 32, 16384, 0, True),
        (32, 65536, 128, 32, 16384, 0, True),
        (64, 65536, 128, 32, 16384, 0, True),
        (96, 65536, 128, 32, 16384, 0, True),
        (256, 65536, 128, 32, 16384, 0, True),
        (1024, 65536, 128, 32, 16384, 0, True),
        (64, 65536, 128, 32, 1024, 0, True),
        (8, 4096, 64, 32, 0, 0, True),
        (2, 65536, 64, 32, 0, 0, True),
        (12, 65536, 64, 32, 0, 0, True),
        (16, 65536, 128, 32, 16384, 16, True),
        (64, 65536, 128, 32, 16384, 16, True),
        (48, 65536, 128, 32, 16384, 0, False),
        (32, 65536, 128, 16, 16384, 0, False),
        (32, 65536, 64, 32, 0, 0, False),
    ]
    for rows, width, ps, heads, mc, rsms, expect_coop2 in cases:
        q_off = make_query(
            rows,
            width=width,
            page_size=ps,
            heads=heads,
            max_candidates=mc,
            reserve_sms=rsms,
            effort="off",
        )
        q_def = make_query(
            rows,
            width=width,
            page_size=ps,
            heads=heads,
            max_candidates=mc,
            reserve_sms=rsms,
            effort="default",
        )
        q_aud = make_query(
            rows,
            width=width,
            page_size=ps,
            heads=heads,
            max_candidates=mc,
            reserve_sms=rsms,
            effort="audit",
        )
        def_cfg = TUNING.default_config(q_def, dev121)
        assert (def_cfg.mxfp4.mxfp4_coop_residency == 2) is expect_coop2
        TUNING.validate_config(q_def, def_cfg, dev121)

        off_choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_off, dev121)
        ]
        def_choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_def, dev121)
        ]
        aud_choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_aud, dev121)
        ]

        assert off_choices == [def_cfg]
        assert def_cfg in def_choices
        assert def_cfg in aud_choices

        # Canonical 1024-thread default remains reachable in default and audit (zero pruning).
        eff_sms = effective_device_sms(q_def, dev121)
        w = mc or width
        base_1024 = DsaIndexerConfig(
            backend="native",
            mxfp4=default_fused_config(
                q_def, dev121, ctas_per_row=default_ctas(rows, w, eff_sms), sms=eff_sms
            ),
        )
        assert base_1024 in def_choices
        assert base_1024 in aud_choices
        for choice in def_choices:
            TUNING.validate_config(q_def, choice, dev121)

    # SM120 default remains 1024-thread and autotune_effort="off" yields singleton.
    for rows, mc in ((32, 16384), (256, 16384), (8, 0)):
        q_120_off = make_query(rows, max_candidates=mc, effort="off")
        q_120_def = make_query(rows, max_candidates=mc, effort="default")
        def_120 = TUNING.default_config(q_120_def, dev120)
        assert def_120.mxfp4.mxfp4_threads == 1024
        assert def_120.mxfp4.mxfp4_coop_residency == 1
        assert [
            item[-1] if isinstance(item, tuple) else item
            for item in TUNING.choices(q_120_off, dev120)
        ] == [def_120]


def test_sm120_hierarchical_multiquery_q1_to_15_gating_and_contracts():
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_eligible,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        is_sm120_device,
        multiquery_q_tile,
    )
    from b12x.attention.dsa_indexer._tuning import (
        TUNING,
        DsaIndexerQuery,
        _partial_bytes_per_cta,
    )
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        _MULTIQUERY_VALID_Q_TILES,
        MultiQueryHierarchicalMXFP4,
    )
    from b12x.preparation import DeviceIdentity, FrozenMapping

    dev120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    dev121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    dev103 = DeviceIdentity("nvidia", (10, 3), 160, "B300")
    dev188_unknown = SimpleNamespace(sm_count=188)

    assert is_sm120_device(dev120) is True
    assert is_sm120_device(SimpleNamespace(identity=dev120)) is True
    assert is_sm120_device(dev121) is False
    assert is_sm120_device(dev103) is False
    assert is_sm120_device(dev188_unknown) is False
    assert is_sm120_device(None) is False

    assert 1 in _MULTIQUERY_VALID_Q_TILES
    assert (
        multiquery_q_tile(
            1, 32, hierarchical=True, num_requests=1, compute_capability=(12, 0)
        )
        == 1
    )
    assert (
        multiquery_q_tile(
            1, 32, hierarchical=True, num_requests=1, compute_capability=(12, 1)
        )
        == 2
    )
    assert (
        multiquery_q_tile(
            1, 32, hierarchical=True, num_requests=1, compute_capability=None
        )
        == 2
    )

    for heads in (32, 64):
        for qt in (1, 2, 4, 5, 6):
            k_on = MultiQueryHierarchicalMXFP4(heads=heads, page_size=128, q_tile=qt)
            assert k_on.q_tile == qt
            assert k_on.hier_port_w309 is True
            assert k_on.cut_f32 is True
            k_off = MultiQueryHierarchicalMXFP4(
                heads=heads, page_size=128, q_tile=qt, hier_port_w309=False
            )
            assert k_off.hier_port_w309 is False
            assert k_off.cut_f32 is False

    def make_query(rows: int, pt_desc: dict, *, hier: bool, heads: int = 32):
        return DsaIndexerQuery(
            source_layout="paged",
            mode="decode",
            dtype="bfloat16",
            kv_dtype="mxfp4",
            num_q_heads=heads,
            num_idx_heads=heads,
            max_q_rows=rows,
            max_k_rows=65536,
            top_k=512,
            page_size=128,
            score_mode="relu",
            shared_page_table=True,
            max_page_table_width=512,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=0,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping({"page_table": pt_desc}),
            cache_format="mxfp4",
            max_candidates=0,
            candidate_topk_blocks=2048 if hier else 0,
        )

    expected_qt = {1: 1, 2: 2, 4: 4, 8: 8, 15: 4}
    for rows, want_qt in expected_qt.items():
        for pt_desc in (
            {"shape": (1, 512), "strides": (512, 1)},
            {"shape": (rows, 512), "strides": (0, 1)},
        ):
            qh = make_query(rows, pt_desc, hier=True)
            cfg120 = TUNING.default_config(qh, dev120)
            choices120 = [
                c[-1] if isinstance(c, tuple) else c for c in TUNING.choices(qh, dev120)
            ]
            assert cfg120 in choices120
            for choice in choices120:
                TUNING.validate_config(qh, choice, dev120)
            assert _multiquery_hierarchical_eligible(qh, dev120) is True
            spec120 = _multiquery_hierarchical_spec(
                qh, cfg120, SimpleNamespace(identity=dev120)
            )
            assert spec120 is not None
            assert spec120[0] == want_qt
            assert spec120[2] == 8192
            assert _partial_bytes_per_cta(qh, dev120) == rows * (512 * 6 + 4)

            # Dense single-row/broadcast Q < 16 stays on single-query fused path on SM120.
            qd = make_query(rows, pt_desc, hier=False)
            assert _multiquery_hierarchical_eligible(qd, dev120) is False
            assert (
                _multiquery_dense_spec(
                    qd,
                    TUNING.default_config(qd, dev120),
                    SimpleNamespace(identity=dev120),
                )
                is None
            )

            # Non-SM120 architectures remain strictly unchanged.
            for non_sm120 in (dev121, dev103, dev188_unknown):
                assert _multiquery_hierarchical_eligible(qh, non_sm120) is False
                cfg_other = TUNING.default_config(qh, non_sm120)
                assert (
                    _multiquery_hierarchical_spec(
                        qh, cfg_other, SimpleNamespace(identity=non_sm120)
                    )
                    is None
                )
                assert _partial_bytes_per_cta(qh, non_sm120) == rows * (2560 * 8 + 8)
