"""CPU contract and GB10 CUDA-graph parity tests for SM121 paged GQA defaults."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged
from b12x.attention.paged import _tuning
from b12x.attention.paged._controls import paged_controls
from b12x.attention.paged.planner import _plan_decode_graph_capacity_heuristic
from b12x.attention.paged.reference import paged_attention_reference
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
    require_prepared,
)

from ..conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "RTX 4090")


def _mock_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity | None,
) -> None:
    capability = (12, 0) if device is None else device.compute_capability
    sm_count = 188 if device is None else device.sm_count
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=sm_count),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: capability,
    )


def _query(**changes) -> _tuning.GqaQuery:
    return replace(
        _tuning.GqaQuery(
            device="cuda:0",
            mode="decode",
            q_dtype="bfloat16",
            kv_dtype="bfloat16",
            q_heads=16,
            kv_heads=2,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=64,
            kv_cache_layout="separate",
            batch_size=4,
            query_len=1,
            cache_tokens=32768,
            window_left=511,
            requested_graph_ctas_per_sm=None,
            requested_max_work_items=None,
            requested_max_partial_rows=None,
            force_split_kv=None,
            abi=FrozenMapping(),
            controls=FrozenMapping(),
            autotune_effort="default",
        ),
        **changes,
    )


def _baseline_config(query: _tuning.GqaQuery) -> _tuning.GqaConfig:
    with paged_controls(query.controls):
        capacity = _plan_decode_graph_capacity_heuristic(
            device=query.device,
            q_dtype=getattr(torch, query.q_dtype),
            kv_dtype=getattr(torch, query.kv_dtype),
            num_q_heads=query.q_heads,
            num_kv_heads=query.kv_heads,
            head_dim_qk=query.head_dim_qk,
            head_dim_vo=query.head_dim_vo,
            page_size=query.page_size,
            batch=query.batch_size * (query.query_len if query.selected_verify else 1),
            max_cache_page_count=min(
                (query.cache_tokens + query.page_size - 1) // query.page_size,
                16 * (128 // query.page_size),
            )
            if query.selected_verify
            else (query.cache_tokens + query.page_size - 1) // query.page_size,
            window_left=query.window_left,
            graph_ctas_per_sm=query.requested_graph_ctas_per_sm,
            max_work_items=query.requested_max_work_items,
            max_partial_rows=query.requested_max_partial_rows,
            force_split_kv=query.force_split_kv,
            apply_chunk_efficiency_policy=True,
        )
    cfg = _tuning.GqaConfig.from_capacity(capacity)
    return (
        replace(cfg, query_tiles_per_request=query.query_len)
        if query.selected_verify
        else cfg
    )


def _assert_contract_and_direct(
    query: _tuning.GqaQuery,
    device: DeviceIdentity,
) -> _tuning.GqaConfig:
    _tuning.TUNING.validate_query(query, device)
    cfg = _tuning.TUNING.default_config(query, device)
    _tuning.TUNING.validate_config(query, cfg, device)
    assert cfg.graph_ctas_per_sm == 1
    assert cfg.max_chunks_per_request == 1
    assert cfg.max_partial_rows == 0
    assert cfg.max_work_items == query.batch_size * cfg.query_tiles_per_request

    space = _tuning.TUNING.parameter_space(query, device)
    direct_assignment = {
        "graph_ctas_per_sm": 1,
        "force_split_kv": False,
        "apply_chunk_efficiency_policy": True,
        "extend_bf16_wide_tile": None,
        "extend_fp8_pv_repack": None,
    }
    space.validate(direct_assignment)
    assert _tuning.TUNING.lower(query, device, direct_assignment) == cfg

    # Verify effort="off" yields the singleton default and effort="default"
    # keeps both direct and split candidates reachable without pruning.
    off_query = replace(query, autotune_effort="off")
    off_plan = _tuning.TUNING.eligible_plan(off_query, device)
    assert [cand for _, cand in off_plan.candidates] == [cfg]
    assert _tuning.TUNING.configure(off_query, device=device).default == cfg

    default_choices = [cand for _, cand in _tuning.TUNING.choices(query, device)]
    assert cfg in default_choices
    assert any(cand.max_partial_rows > 0 for cand in default_choices)
    return cfg


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    (
        "kv_dtype",
        "q_heads",
        "kv_heads",
        "head_dim_qk",
        "head_dim_vo",
        "page_size",
        "batch_size",
        "cache_tokens",
        "window_left",
        "layout",
    ),
    [
        ("bfloat16", 16, 2, 256, 256, 64, 1, 32768, 511, "separate"),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 32768, 511, "separate"),
        ("bfloat16", 16, 2, 256, 256, 64, 8, 32768, 511, "combined"),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 32768, 255, "separate"),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 32768, 127, "separate"),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 512, -1, "separate"),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 256, -1, "separate"),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 128, -1, "separate"),
        ("bfloat16", 24, 4, 256, 256, 64, 4, 32768, 511, "separate"),
        ("bfloat16", 24, 4, 256, 256, 128, 4, 32768, 511, "separate"),
        ("bfloat16", 24, 4, 128, 128, 64, 4, 32768, 511, "combined"),
        ("bfloat16", 24, 4, 128, 128, 128, 4, 32768, 511, "separate"),
        ("bfloat16", 36, 4, 128, 128, 128, 4, 32768, 511, "separate"),
        ("bfloat16", 32, 8, 128, 128, 64, 2, 32768, 511, "separate"),
        ("bfloat16", 64, 16, 128, 128, 64, 2, 32768, 511, "separate"),
        ("bfloat16", 16, 4, 192, 128, 64, 4, 32768, 511, "separate"),
        ("bfloat16", 64, 2, 128, 128, 64, 4, 32768, 511, "separate"),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 1, 32768, 255, "separate"),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 4, 32768, 255, "combined"),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 8, 32768, 255, "separate"),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 4, 256, -1, "separate"),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 4, 128, -1, "separate"),
        ("float8_e4m3fn", 24, 4, 128, 128, 128, 4, 32768, 255, "separate"),
        ("float8_e4m3fn", 36, 4, 128, 128, 128, 1, 32768, 255, "separate"),
        ("float8_e4m3fn", 36, 4, 128, 128, 128, 4, 32768, 255, "separate"),
        ("float8_e4m3fn", 36, 4, 128, 128, 128, 4, 256, -1, "separate"),
        ("float8_e4m3fn", 24, 4, 256, 256, 128, 4, 32768, 255, "separate"),
        ("float8_e4m3fn", 16, 4, 192, 128, 64, 4, 32768, 255, "separate"),
        ("float8_e4m3fn", 32, 8, 128, 128, 64, 2, 32768, 255, "separate"),
    ],
)
def test_sm121_short_span_decode_selects_direct_and_keeps_split_reachable(
    monkeypatch: pytest.MonkeyPatch,
    kv_dtype: str,
    q_heads: int,
    kv_heads: int,
    head_dim_qk: int,
    head_dim_vo: int,
    page_size: int,
    batch_size: int,
    cache_tokens: int,
    window_left: int,
    layout: str,
) -> None:
    _mock_cuda_device(monkeypatch, SM121)
    q = _query(
        kv_dtype=kv_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
        page_size=page_size,
        batch_size=batch_size,
        cache_tokens=cache_tokens,
        window_left=window_left,
        kv_cache_layout=layout,
    )
    baseline = _baseline_config(q)
    assert baseline.max_chunks_per_request > 1
    assert baseline.max_partial_rows > 0
    _assert_contract_and_direct(q, SM121)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("bf16_window_above_511", {"kv_dtype": "bfloat16", "window_left": 512}),
        ("bf16_window_1023", {"kv_dtype": "bfloat16", "window_left": 1023}),
        (
            "bf16_cache_513",
            {"kv_dtype": "bfloat16", "window_left": -1, "cache_tokens": 513},
        ),
        (
            "bf16_cache_1024",
            {"kv_dtype": "bfloat16", "window_left": -1, "cache_tokens": 1024},
        ),
        (
            "bf16_long_context",
            {"kv_dtype": "bfloat16", "window_left": -1, "cache_tokens": 16384},
        ),
        ("fp8_window_above_255", {"kv_dtype": "float8_e4m3fn", "window_left": 256}),
        ("fp8_window_511", {"kv_dtype": "float8_e4m3fn", "window_left": 511}),
        (
            "fp8_cache_257",
            {"kv_dtype": "float8_e4m3fn", "window_left": -1, "cache_tokens": 257},
        ),
        (
            "fp8_cache_512",
            {"kv_dtype": "float8_e4m3fn", "window_left": -1, "cache_tokens": 512},
        ),
        (
            "hkv_1_bf16",
            {"kv_dtype": "bfloat16", "q_heads": 8, "kv_heads": 1, "window_left": 511},
        ),
        (
            "hkv_1_fp8",
            {
                "kv_dtype": "float8_e4m3fn",
                "q_heads": 8,
                "kv_heads": 1,
                "window_left": 255,
            },
        ),
        ("head_dim_64", {"head_dim_qk": 64, "head_dim_vo": 64, "window_left": 511}),
        ("mode_verify", {"mode": "verify", "query_len": 4, "window_left": 511}),
        ("mode_extend", {"mode": "extend", "query_len": 64, "window_left": 511}),
        ("explicit_force_split_true", {"force_split_kv": True, "window_left": 511}),
        (
            "explicit_graph_ctas_2",
            {"requested_graph_ctas_per_sm": 2, "window_left": 511},
        ),
        (
            "msa_block_sparse",
            {
                "abi": FrozenMapping(
                    {"q2k_indices": FrozenMapping({"shape": (2, 4, 16)})}
                ),
                "window_left": 511,
            },
        ),
        (
            "explicit_chunk_pages_control",
            {
                "controls": FrozenMapping({"B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES": "2"}),
                "window_left": 511,
            },
        ),
        (
            "explicit_min_chunk_pages_control",
            {
                "controls": FrozenMapping(
                    {"B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES": "2"}
                ),
                "window_left": 511,
            },
        ),
        (
            "laguna_gqa6_p128_fp8_analytic_b2",
            {
                "kv_dtype": "float8_e4m3fn",
                "q_heads": 24,
                "kv_heads": 4,
                "head_dim_qk": 128,
                "head_dim_vo": 128,
                "page_size": 128,
                "batch_size": 2,
                "cache_tokens": 256,
                "window_left": -1,
            },
        ),
        (
            "laguna_gqa6_p128_fp8_analytic_b8",
            {
                "kv_dtype": "float8_e4m3fn",
                "q_heads": 24,
                "kv_heads": 4,
                "head_dim_qk": 128,
                "head_dim_vo": 128,
                "page_size": 128,
                "batch_size": 8,
                "cache_tokens": 256,
                "window_left": -1,
            },
        ),
    ],
)
def test_sm121_boundaries_and_explicit_overrides_stay_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    overrides: dict[str, object],
) -> None:
    _mock_cuda_device(monkeypatch, SM121)
    q = _query(**overrides)
    expected = _baseline_config(q)
    actual = _tuning.TUNING.default_config(q, SM121)
    assert actual == expected, label


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", [SM120, SM103, SM89, None])
@pytest.mark.parametrize(
    (
        "kv_dtype",
        "q_heads",
        "kv_heads",
        "head_dim",
        "page_size",
        "batch_size",
        "cache_tokens",
        "window_left",
    ),
    [
        ("bfloat16", 16, 2, 256, 64, 4, 32768, 511),
        ("bfloat16", 24, 4, 128, 64, 4, 512, -1),
        ("bfloat16", 36, 4, 128, 128, 4, 32768, 511),
        ("float8_e4m3fn", 16, 2, 256, 64, 4, 32768, 255),
        ("float8_e4m3fn", 24, 4, 128, 128, 4, 256, -1),
    ],
)
def test_non_sm121_and_none_device_remain_byte_for_byte_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity | None,
    kv_dtype: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    page_size: int,
    batch_size: int,
    cache_tokens: int,
    window_left: int,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    q = _query(
        kv_dtype=kv_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        batch_size=batch_size,
        cache_tokens=cache_tokens,
        window_left=window_left,
    )
    expected = _baseline_config(q)
    actual = _tuning.TUNING.default_config(q, device)
    assert actual == expected
    assert actual.max_chunks_per_request > 1
    assert actual.max_partial_rows > 0


@pytest.mark.cpu_only
def test_sm121_parameter_space_validate_and_off_singleton_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121)
    for kv_dtype, max_tok in (("bfloat16", 512), ("float8_e4m3fn", 256)):
        for head_dim_qk, head_dim_vo in ((128, 128), (192, 128), (256, 256)):
            for page_size in (64, 128):
                for kv_heads in (2, 4, 8):
                    for batch_size in (1, 2, 4, 8):
                        for window_left, cache_tokens in (
                            (0, 32768),
                            (max_tok - 1, 32768),
                            (-1, max_tok),
                        ):
                            q = _query(
                                kv_dtype=kv_dtype,
                                q_heads=kv_heads * 4,
                                kv_heads=kv_heads,
                                head_dim_qk=head_dim_qk,
                                head_dim_vo=head_dim_vo,
                                page_size=page_size,
                                batch_size=batch_size,
                                cache_tokens=cache_tokens,
                                window_left=window_left,
                            )
                            cfg = _tuning.TUNING.default_config(q, SM121)
                            _tuning.TUNING.validate_config(q, cfg, SM121)
                            assert cfg.graph_ctas_per_sm == 1
                            assert cfg.max_chunks_per_request == 1
                            assert cfg.max_partial_rows == 0
                            space = _tuning.TUNING.parameter_space(q, SM121)
                            space.validate(
                                {
                                    "graph_ctas_per_sm": 1,
                                    "force_split_kv": False,
                                    "apply_chunk_efficiency_policy": True,
                                    "extend_bf16_wide_tile": None,
                                    "extend_fp8_pv_repack": None,
                                }
                            )
                            off_q = replace(q, autotune_effort="off")
                            off_plan = _tuning.TUNING.eligible_plan(off_q, SM121)
                            assert [c for _, c in off_plan.candidates] == [cfg]


@pytest.mark.cpu_only
def test_direct_decode_uses_plan_owned_graph_metadata_and_live_flag() -> None:
    from types import SimpleNamespace

    from b12x.attention.paged._scratch import (
        B12XPagedAttentionScratchCaps,
        _B12XPagedPlanMetadataCache,
        _REPLAY_METADATA_FIELDS,
        _materialize_paged_attention_scratch,
        plan_paged_attention_scratch,
    )

    caps = B12XPagedAttentionScratchCaps(
        device="cpu",
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        max_total_q=4,
        max_batch=4,
        max_page_table_width=8,
        max_work_items=512,
        max_partial_rows=0,
        num_cache_pages=32,
        use_cuda_graph=True,
    )
    plan = plan_paged_attention_scratch(caps)
    plan._plan = SimpleNamespace(
        enable_cuda_graph=True,
        split_kv=False,
        msa_block_sparse=False,
        padded_batch_size=4,
        total_num_partial_rows=0,
        kv_chunk_size=512,
        total_q=4,
    )
    plan._plan_metadata_cache = _B12XPagedPlanMetadataCache(
        request_indices=torch.arange(4, dtype=torch.int32),
        qo_tile_indices=torch.zeros(4, dtype=torch.int32),
        kv_tile_indices=torch.zeros(4, dtype=torch.int32),
        merge_indptr=torch.arange(5, dtype=torch.int32),
        o_indptr=torch.arange(5, dtype=torch.int32),
        block_valid_mask=torch.ones(4, dtype=torch.int32),
        kv_window_start_tokens=torch.zeros(4, dtype=torch.int32),
        kv_chunk_size_ptr=torch.tensor([512], dtype=torch.int32),
        total_num_rows_ptr=torch.tensor([4], dtype=torch.int32),
        kv_chunk_size=512,
        total_q=4,
    )
    plan._decode_graph_chunk_pages_lut = torch.ones(8, dtype=torch.int32)

    assert paged.replay_metadata(plan).live is True

    shared_scratch = torch.full(plan.scratch_specs()[0].shape, 0x5A, dtype=torch.uint8)
    scratch = _materialize_paged_attention_scratch(
        plan.caps,
        shared_scratch,
        plan.layout,
        plan=plan._plan,
        plan_q=plan._plan_q,
        plan_output=plan._plan_output,
        plan_k_cache=plan._plan_k_cache,
        plan_v_cache=plan._plan_v_cache,
        planner_budget=plan._planner_budget,
        plan_metadata_cache=plan._plan_metadata_cache,
        decode_graph_chunk_pages_lut=plan._decode_graph_chunk_pages_lut,
        decode_graph_max_chunks_per_req=1,
        use_regular_decode_graph_replay=True,
        owner_scratch_plan=plan,
    )
    assert scratch._uses_plan_owned_decode_graph_metadata is True
    assert scratch.block_valid_mask.shape == (4,)
    scratch_start = int(shared_scratch.data_ptr())
    scratch_end = scratch_start + int(shared_scratch.numel())
    for field_name in _REPLAY_METADATA_FIELDS:
        bound = getattr(scratch, field_name)
        persistent = getattr(plan._plan_metadata_cache, field_name)
        assert bound is persistent
        assert not (scratch_start <= int(bound.data_ptr()) < scratch_end)
    scratch._copy_cached_plan_metadata(plan._plan_metadata_cache)
    assert (shared_scratch == 0x5A).all()

    plan._plan = SimpleNamespace(**{**vars(plan._plan), "msa_block_sparse": True})
    assert paged.replay_metadata(plan).live is False


@pytest.mark.parametrize(
    (
        "kv_dtype_str",
        "q_heads",
        "kv_heads",
        "head_dim_qk",
        "head_dim_vo",
        "page_size",
        "batch_size",
        "cache_tokens",
        "window_left",
        "combined",
    ),
    [
        ("bfloat16", 16, 2, 256, 256, 64, 4, 4096, 511, False),
        ("bfloat16", 16, 2, 256, 256, 64, 4, 4096, 511, True),
        ("bfloat16", 24, 4, 128, 128, 64, 4, 512, -1, False),
        ("bfloat16", 36, 4, 128, 128, 128, 4, 4096, 511, False),
        ("bfloat16", 16, 4, 192, 128, 64, 4, 4096, 511, False),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 4, 4096, 255, False),
        ("float8_e4m3fn", 16, 2, 256, 256, 64, 4, 256, -1, True),
        ("float8_e4m3fn", 24, 4, 128, 128, 128, 4, 4096, 255, False),
        ("float8_e4m3fn", 36, 4, 128, 128, 128, 4, 4096, 255, False),
    ],
)
@torch.no_grad()
def test_sm121_short_span_decode_cuda_graph_parity(
    kv_dtype_str: str,
    q_heads: int,
    kv_heads: int,
    head_dim_qk: int,
    head_dim_vo: int,
    page_size: int,
    batch_size: int,
    cache_tokens: int,
    window_left: int,
    combined: bool,
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121-specific paged GQA default parity test")

    kv_dtype = getattr(torch, kv_dtype_str)
    max_pages = (cache_tokens + page_size - 1) // page_size
    pool_pages = batch_size * max_pages
    torch.manual_seed(121)

    q = (
        torch.randn(
            (batch_size, q_heads, head_dim_qk), device=device, dtype=torch.bfloat16
        )
        * 0.2
    )
    if combined:
        assert head_dim_qk == head_dim_vo
        if kv_dtype == torch.float8_e4m3fn:
            kv = (
                torch.randn(
                    (pool_pages, 2, page_size, kv_heads, head_dim_qk),
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.2
            ).to(kv_dtype)
            k_descale = torch.ones((1,), device=device, dtype=torch.float32)
            v_descale = torch.ones((1,), device=device, dtype=torch.float32)
        else:
            kv = (
                torch.randn(
                    (pool_pages, 2, page_size, kv_heads, head_dim_qk),
                    device=device,
                    dtype=kv_dtype,
                )
                * 0.2
            )
            k_descale = None
            v_descale = None
        k_cache, v_cache = kv[:, 0], kv[:, 1]
    else:
        if kv_dtype == torch.float8_e4m3fn:
            k_cache = (
                torch.randn(
                    (pool_pages, page_size, kv_heads, head_dim_qk),
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.2
            ).to(kv_dtype)
            v_cache = (
                torch.randn(
                    (pool_pages, page_size, kv_heads, head_dim_vo),
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.2
            ).to(kv_dtype)
            k_descale = torch.ones((1,), device=device, dtype=torch.float32)
            v_descale = torch.ones((1,), device=device, dtype=torch.float32)
        else:
            k_cache = (
                torch.randn(
                    (pool_pages, page_size, kv_heads, head_dim_qk),
                    device=device,
                    dtype=kv_dtype,
                )
                * 0.2
            )
            v_cache = (
                torch.randn(
                    (pool_pages, page_size, kv_heads, head_dim_vo),
                    device=device,
                    dtype=kv_dtype,
                )
                * 0.2
            )
            k_descale = None
            v_descale = None

    table = torch.arange(pool_pages, dtype=torch.int32, device=device).reshape(
        batch_size, max_pages
    )
    full_len = min(
        cache_tokens, max(1024, window_left + 128) if window_left >= 0 else cache_tokens
    )
    lengths = torch.full((batch_size,), full_len, dtype=torch.int32, device=device)
    cu = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
    out_default = torch.full(
        (batch_size, q_heads, head_dim_vo),
        float("nan"),
        device=device,
        dtype=torch.bfloat16,
    )
    out_split = torch.full_like(out_default, float("nan"))

    args_default = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        output=out_default,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    args_split = dict(args_default, output=out_split)

    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=q.dtype,
        kv_dtype=kv_dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
        page_size=page_size,
        max_total_q=batch_size,
        max_batch=batch_size,
        max_page_table_width=max_pages,
        num_cache_pages=pool_pages,
        max_work_items=512,
        max_partial_rows=0,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    layout_name = "combined" if combined else "separate"
    inv_default = dict(
        paged.invocation_from_tensors(caps, **args_default),
        window_left=window_left,
        kv_cache_layout=layout_name,
    )
    inv_split = dict(
        paged.invocation_from_tensors(caps, **args_split),
        window_left=window_left,
        kv_cache_layout=layout_name,
        force_split_kv=True,
    )

    plan_default = paged.plan(caps, invocation=inv_default)
    plan_split = paged.plan(caps, invocation=inv_split)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def make_prepare(arguments):
            def prepare(state):
                scratch = [
                    torch.empty(s.shape, dtype=s.dtype, device=device)
                    for s in state.scratch_plan.scratch_specs()
                ]
                binding = state.bind(
                    scratch=scratch, **arguments, window_left=window_left
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    owners=(scratch, binding),
                )

            return prepare

        session.prepare(
            (
                plan_default.request(
                    name="sm121.default", prepare_call=make_prepare(args_default)
                ),
                plan_split.request(
                    name="sm121.split", prepare_call=make_prepare(args_split)
                ),
            )
        )
        default_state = require_prepared(plan_default, "attention.gqa", device)
        split_state = require_prepared(plan_split, "attention.gqa", device)
        assert default_state.config.graph_ctas_per_sm == 1
        assert default_state.config.max_chunks_per_request == 1
        assert default_state.config.max_partial_rows == 0
        assert split_state.config.max_chunks_per_request > 1
        assert split_state.config.max_partial_rows > 0

        from b12x.attention.paged._scratch import _REPLAY_METADATA_FIELDS

        default_spec = plan_default.scratch_specs()[0]
        split_spec = plan_split.scratch_specs()[0]
        assert default_spec.dtype == torch.uint8 and split_spec.dtype == torch.uint8
        shared_scratch = torch.empty(
            (max(int(default_spec.shape[0]), int(split_spec.shape[0])),),
            dtype=torch.uint8,
            device=device,
        )
        scratch_default = shared_scratch[: int(default_spec.shape[0])]
        scratch_split = shared_scratch[: int(split_spec.shape[0])]

        g_default = torch.cuda.CUDAGraph()
        g_split = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_default):
            binding_default = paged.bind(
                plan_default,
                scratch=scratch_default,
                **args_default,
                window_left=window_left,
            )
            paged.run(plan=plan_default, binding=binding_default)
        with session.capture(), torch.cuda.graph(g_split):
            binding_split = paged.bind(
                plan_split,
                scratch=scratch_split,
                **args_split,
                window_left=window_left,
            )
            paged.run(plan=plan_split, binding=binding_split)
        torch.cuda.synchronize()

        assert binding_default.scratch._uses_plan_owned_decode_graph_metadata is True
        assert paged.replay_metadata(plan_default).live is True
        expected_direct_grid = batch_size * default_state.config.query_tiles_per_request
        assert binding_default.scratch.block_valid_mask.shape == (expected_direct_grid,)
        scratch_start = int(shared_scratch.data_ptr())
        scratch_end = scratch_start + int(shared_scratch.numel())
        for field_name in _REPLAY_METADATA_FIELDS:
            ptr = int(getattr(binding_default.scratch, field_name).data_ptr())
            assert not (scratch_start <= ptr < scratch_end), (
                f"{field_name} aliased shared_scratch"
            )

        replay_cases = (
            [full_len] * batch_size,
            [min(97, full_len)] * batch_size,
            [full_len, 0, min(131, full_len), 0],
            [full_len, 0, 0, 0],
        )
        for live in replay_cases:
            lengths.copy_(torch.tensor(live, dtype=torch.int32, device=device))
            out_default.fill_(float("nan"))
            shared_scratch.fill_(0x5A)
            g_default.replay()
            torch.cuda.synchronize()
            out_split.fill_(float("nan"))
            shared_scratch.fill_(0x5A)
            g_split.replay()
            torch.cuda.synchronize()

            ref_k = k_cache.float() if kv_dtype == torch.float8_e4m3fn else k_cache
            ref_v = v_cache.float() if kv_dtype == torch.float8_e4m3fn else v_cache
            for row, seqlen in enumerate(live):
                if seqlen == 0:
                    continue
                assert torch.isfinite(out_default[row]).all(), (
                    f"NaN/Inf in active row {row} for live={live}"
                )
                split_diff = (
                    (out_default[row].float() - out_split[row].float())
                    .abs()
                    .max()
                    .item()
                )
                assert split_diff <= 1e-3, (
                    f"default vs split diff={split_diff} for live={live}"
                )
                ref_out = paged_attention_reference(
                    q[row : row + 1],
                    ref_k,
                    ref_v,
                    table[row : row + 1],
                    lengths[row : row + 1],
                    torch.tensor([0, 1], dtype=torch.int32, device=device),
                    causal=True,
                    window_left=window_left,
                )[0]
                ref_diff = (
                    (out_default[row].float() - ref_out[0].float()).abs().max().item()
                )
                tol = 5e-3 if kv_dtype == torch.float8_e4m3fn else 2e-3
                assert ref_diff <= tol, (
                    f"default vs FP32 ref diff={ref_diff} > {tol} for live={live}"
                )
