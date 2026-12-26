"""Tests for SM121 streaming HierarchicalFusedMXFP4 CTA-count capping."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.utils.device import limit_active_sm_count
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer._mxfp4_tuning import (
    configuration_values,
    default_ctas,
    default_fused_config,
)
from b12x.attention.dsa_indexer._tuning import TUNING as DSA_TUNING
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)
from b12x.preparation._efficiency import AutotuneEffort

from ..conftest import require_b12x


def _hier_query(
    *,
    rows: int,
    width: int,
    single_row_page_table: bool = True,
    broadcast_page_table: bool = False,
    explicit_request_pt: bool = False,
    effort: AutotuneEffort = AutotuneEffort.DEFAULT,
):
    num_pages = width // 64
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        mode="decode" if rows <= 16 else "prefill",
        page_size=64,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        max_candidates=0,
    )
    base_q = dsa_indexer.plan(caps).query
    operands = dict(base_q.operands)
    if broadcast_page_table:
        operands["page_table"] = FrozenMapping(
            {
                "shape": (rows, num_pages),
                "strides": (0, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        )
    else:
        pt_rows = 1 if single_row_page_table else rows
        operands["page_table"] = FrozenMapping(
            {
                "shape": (pt_rows, num_pages),
                "strides": (num_pages, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        )
    if explicit_request_pt:
        operands["request_ids"] = FrozenMapping(
            {"shape": (rows,), "dtype": "int32", "alignment": 16}
        )
    return replace(
        base_q,
        operands=FrozenMapping(operands),
        autotune_effort=effort,
        active_sm_count=0,
    )


@pytest.mark.parametrize("sm_count", (32, 40, 44, 48))
@pytest.mark.parametrize(
    ("width", "expected_cap"),
    [
        (8192, 8),
        (16384, 8),
        (32768, 8),
        (65536, 16),
        (131072, 16),
        (262144, 16),
    ],
)
@pytest.mark.parametrize("rows", (1, 2, 4, 8))
def test_sm121_streaming_hier_ctas_cap_and_tuning_reachability(
    sm_count: int, width: int, expected_cap: int, rows: int
) -> None:
    """SM121 streaming HierarchicalFusedMXFP4 caps CTAs/row and stays in TUNING.choices."""
    dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=sm_count,
        product_name="nvidia gb10",
    )
    expected = min(default_ctas(rows, width, sm_count), expected_cap)
    for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        query = _hier_query(
            rows=rows, width=width, single_row_page_table=True, effort=effort
        )
        cfg = DSA_TUNING.default_config(query, dev)
        assert cfg.mxfp4 is not None
        assert cfg.mxfp4.ctas_per_row == expected
        assert expected in configuration_values(query, dev, sms=sm_count)
        DSA_TUNING.validate_config(query, cfg, dev)
        choices = [choice for _, choice in DSA_TUNING.choices(query, dev)]
        if effort == AutotuneEffort.OFF:
            assert choices == [cfg]
        else:
            assert cfg in choices


def test_non_sm121_and_multiquery_hier_regimes_unchanged() -> None:
    """SM120/SM103, multi-row page_table, explicit request tables, and width < 8192 stay unchanged."""
    for cap, sm_count in [((12, 0), 170), ((12, 0), 188), ((10, 3), 148)]:
        dev = DeviceIdentity(
            vendor="nvidia",
            compute_capability=cap,
            sm_count=sm_count,
            product_name="mock",
        )
        for rows in (1, 2, 4):
            for width in (8192, 16384, 65536, 131072):
                query = _hier_query(rows=rows, width=width, single_row_page_table=True)
                cfg = default_fused_config(query, dev)
                assert cfg.ctas_per_row == default_ctas(rows, width, sm_count)

    sm121 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="nvidia gb10",
    )
    # Multi-row page_table (rows >= 2) uses direct multi-query Layer-20 and stays unchanged.
    for rows in (2, 4, 16):
        query = _hier_query(rows=rows, width=65536, single_row_page_table=False)
        assert default_fused_config(query, sm121).ctas_per_row == default_ctas(
            rows, 65536, 48
        )
    # Explicit request page_table (rows >= 2) uses direct multi-query Layer-20 and stays unchanged.
    query_req = _hier_query(
        rows=2, width=65536, single_row_page_table=True, explicit_request_pt=True
    )
    assert default_fused_config(query_req, sm121).ctas_per_row == default_ctas(
        2, 65536, 48
    )
    # Explicit ctas_per_row override is always honored.
    query_r1 = _hier_query(rows=1, width=65536, single_row_page_table=True)
    assert default_fused_config(query_r1, sm121, ctas_per_row=32).ctas_per_row == 32
    # Width < 8192 stays on default_ctas.
    query_4k = _hier_query(rows=1, width=4096, single_row_page_table=True)
    assert default_fused_config(query_4k, sm121).ctas_per_row == default_ctas(
        1, 4096, 48
    )


@pytest.mark.parametrize("active_sms", (None, 40))
@pytest.mark.parametrize(("rows", "width"), [(1, 16384), (1, 65536), (2, 32768)])
@torch.inference_mode()
def test_sm121_streaming_hier_default_cuda_parity(
    active_sms: int | None, rows: int, width: int
) -> None:
    """Default capped streaming HierarchicalFusedMXFP4 matches uncapped reference on CUDA."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-specific streaming hierarchical CTA cap test")
    page_size = 64
    num_pages = width // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)
    gen = torch.Generator(device="cpu").manual_seed(9000 + rows * 100 + width)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    keys = torch.randn((width, 128), generator=gen, dtype=torch.bfloat16).to(device)
    slots = torch.arange(width, dtype=torch.int64, device=device)
    q = torch.randn((rows, 32, 128), generator=gen, dtype=torch.bfloat16).to(device)
    packed = torch.empty((rows, 32, 64), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, 32, 4), dtype=torch.uint8, device=device)
    weights = (torch.randn((rows, 32), generator=gen, dtype=torch.bfloat16) / 64).to(
        device
    )
    out_def = torch.empty((rows, 512), dtype=torch.int32, device=device)
    val_def = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_def = torch.full((rows, 16384), -1, dtype=torch.int32, device=device)
    clen_def = torch.zeros((rows,), dtype=torch.int32, device=device)
    out_ref = torch.empty((rows, 512), dtype=torch.int32, device=device)
    val_ref = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_ref = torch.full((rows, 16384), -1, dtype=torch.int32, device=device)
    clen_ref = torch.zeros((rows,), dtype=torch.int32, device=device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device)[None]
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    with limit_active_sm_count(active_sms, device=device):
        dev_id = detect_device(device).identity
        caps = dsa_indexer.Caps(
            device=device,
            num_q_heads=32,
            max_q_rows=rows,
            max_page_table_width=num_pages,
            topk=512,
            mode="decode",
            page_size=page_size,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
            max_candidates=0,
        )
        inv = dsa_indexer.invocation_from_tensors(
            caps,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=out_def,
            output_scores=val_def,
            candidate_output=cand_def,
            candidate_output_lengths=clen_def,
        )
        decl_def = dsa_indexer.plan(caps, invocation=inv)
        def_cfg = DSA_TUNING.default_config(decl_def.query, dev_id)
        expected_cap = 8 if width <= 32768 else 16
        assert def_cfg.mxfp4.ctas_per_row == min(
            default_ctas(rows, width, dev_id.sm_count), expected_cap
        )
        ref_cfg = replace(
            def_cfg,
            mxfp4=replace(
                def_cfg.mxfp4,
                ctas_per_row=default_ctas(rows, width, dev_id.sm_count),
            ),
        )
        decl_ref = dsa_indexer.plan(caps, invocation=inv, override=ref_cfg)

        states = {}

        def _make_prime(tag, o, v, co, cl):
            def _prime(state):
                states[tag] = state
                state.write_index_keys(keys, index_k_cache=pool, slot_mapping=slots)
                state.quantize_query(q, q_mxfp4=packed, q_scales=scales)
                (spec,) = state.layout.scratch_specs()
                sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                b = state.bind(
                    scratch=sc,
                    q_mxfp4=packed,
                    q_scales=scales,
                    query_weights=weights,
                    index_k_cache=pool,
                    page_table=page_table,
                    cache_lengths=lengths,
                    active_width=active_width,
                    output_indices=o,
                    output_scores=v,
                    candidate_output=co,
                    candidate_output_lengths=cl,
                )
                return PreparedCall(run=lambda: state.run(b), owners=())

            return _prime

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                (
                    decl_def.request(
                        name="def",
                        prepare_call=_make_prime(
                            "def", out_def, val_def, cand_def, clen_def
                        ),
                    ),
                    decl_ref.request(
                        name="ref",
                        prepare_call=_make_prime(
                            "ref", out_ref, val_ref, cand_ref, clen_ref
                        ),
                    ),
                )
            )
            for tag, o, v, co, cl in (
                ("def", out_def, val_def, cand_def, clen_def),
                ("ref", out_ref, val_ref, cand_ref, clen_ref),
            ):
                st = states[tag]
                (spec,) = st.layout.scratch_specs()
                sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                b = st.bind(
                    scratch=sc,
                    q_mxfp4=packed,
                    q_scales=scales,
                    query_weights=weights,
                    index_k_cache=pool,
                    page_table=page_table,
                    cache_lengths=lengths,
                    active_width=active_width,
                    output_indices=o,
                    output_scores=v,
                    candidate_output=co,
                    candidate_output_lengths=cl,
                )
                st.run(b)
            torch.cuda.synchronize(device)

    assert torch.equal(clen_def, clen_ref)
    assert torch.equal(
        torch.sort(val_def, dim=-1).values,
        torch.sort(val_ref, dim=-1).values,
    )
    for row in range(rows):
        n = int(clen_def[row].item())
        assert n > 0
        s_def = set(cand_def[row, :n].tolist())
        s_ref = set(cand_ref[row, :n].tolist())
        if width == 16384:
            assert s_def == s_ref
        else:
            assert len(s_def & s_ref) / n >= 0.99


@pytest.mark.parametrize(
    ("rows", "width", "expected_cap"),
    [
        (2, 8192, 8),
        (2, 16384, 8),
        (2, 32768, 8),
        (2, 131072, 16),
        (4, 32768, 8),
        (4, 131072, 16),
    ],
)
def test_sm121_broadcast_stride0_page_table_matches_single_row_cap(
    rows: int, width: int, expected_cap: int
) -> None:
    dev = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )
    q_single = _hier_query(rows=rows, width=width, single_row_page_table=True)
    q_bcast = _hier_query(
        rows=rows, width=width, single_row_page_table=False, broadcast_page_table=True
    )
    cfg_single = default_fused_config(q_single, dev)
    cfg_bcast = default_fused_config(q_bcast, dev)
    assert cfg_bcast == cfg_single
    assert cfg_bcast.ctas_per_row == min(default_ctas(rows, width, 48), expected_cap)
    assert cfg_bcast.ctas_per_row in configuration_values(q_bcast, dev)
    choices = {c.mxfp4.ctas_per_row for _, c in DSA_TUNING.choices(q_bcast, dev)}
    assert cfg_bcast.ctas_per_row in choices


def test_sm121_over_64_sms_remains_uncapped() -> None:
    dev_96 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10-96",
        compute_capability=(12, 1),
        sm_count=96,
    )
    for rows in (1, 2):
        for width in (8192, 16384, 65536, 131072):
            q = _hier_query(rows=rows, width=width, single_row_page_table=True)
            cfg = default_fused_config(q, dev_96)
            assert cfg.ctas_per_row == default_ctas(rows, width, 96)
