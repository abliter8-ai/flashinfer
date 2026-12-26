"""CPU contract and GB10 CUDA parity tests for SM-relative QSA and varlen tuning."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import qsa, varlen
from b12x.attention.qsa import _score_cute, _score_grouped_cute
from b12x.attention.qsa._tuning import QsaConfig, QsaQuery, TUNING as QSA_TUNING
from b12x.attention.varlen._tuning import (
    TUNING as VARLEN_TUNING,
    VarlenAttentionQuery,
)
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
    require_prepared,
)

from ..conftest import require_b12x


SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_32 = DeviceIdentity("nvidia", (12, 1), 32, "NVIDIA GB10 32SM GreenCtx")
SM121_24 = DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10 24SM GreenCtx")
SM120_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
SM120_6000 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
SM103_B300 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
SM89_L40S = DeviceIdentity("nvidia", (8, 9), 142, "NVIDIA L40S")


def _qsa_query(
    *,
    kv_dtype: str = "float8_e4m3fn",
    q_heads: int = 24,
    kv_heads: int = 2,
    max_q_rows: int = 4,
    max_batch: int = 1,
    attention_splits: int = 0,
    autotune_effort: str = "default",
) -> QsaQuery:
    ranks: dict[str, tuple[str, int]] = {
        "request_ids": ("int32", 1),
        "rope_positions": ("int64", 2),
        "index_query": ("bfloat16", 3),
        "raw_index_key": ("bfloat16", 2),
        "main_k_cache": (kv_dtype, 4),
        "main_v_cache": (kv_dtype, 4),
        "main_block_table": ("int32", 2),
        "compressed_k_cache": ("bfloat16", 3),
        "compressed_block_table": ("int32", 2),
        "raw_k_ring": ("bfloat16", 3),
        "raw_logical_positions": ("int64", 2),
        "raw_rope_positions": ("int64", 3),
        "raw_interval_start_positions": ("int64", 1),
        "raw_state_slot_ids": ("int32", 1),
        "index_q_norm_weight": ("float32", 1),
        "index_k_norm_weight": ("float32", 1),
        "rope_cos": ("float32", 2),
        "rope_sin": ("float32", 2),
    }
    return QsaQuery(
        q_dtype="bfloat16",
        kv_dtype=kv_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=256,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=64,
        main_page_size=64,
        max_batch=max_batch,
        max_q_rows=max_q_rows,
        max_seq_len=8192,
        max_speculative_tokens=0,
        compress_ratio=4,
        budget=2048,
        position_axes=1,
        mrope_interleaved=False,
        max_raw_state_slots=max_batch,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        compressed_page_size=16,
        mrope_sections=None,
        rms_norm_eps=1e-6,
        attention_splits=attention_splits,
        abi={
            "operands": {
                name: {"dtype": dtype, "strides": (1,) * rank}
                for name, (dtype, rank) in ranks.items()
            }
        },
        autotune_effort=autotune_effort,
    )


def _varlen_query(
    *,
    dtype: str = "bfloat16",
    causal: bool = True,
    batch_size: int = 1,
    q_heads: int = 16,
    kv_heads: int = 4,
    q_head_dim: int = 128,
    v_head_dim: int = 128,
    max_seqlen_q: int = 192,
    max_seqlen_k: int = 2048,
    autotune_effort: str = "default",
) -> VarlenAttentionQuery:
    return VarlenAttentionQuery(
        variant="varlen",
        dtype=dtype,
        causal=causal,
        batch_size=batch_size,
        q_heads=q_heads,
        kv_heads=kv_heads,
        q_head_dim=q_head_dim,
        v_head_dim=v_head_dim,
        query_rows=batch_size * max_seqlen_q,
        kv_rows=batch_size * max_seqlen_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        autotune_effort=autotune_effort,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("device", "expected_two_wave", "expected_four_wave"),
    [
        (SM121_48, 96, 192),
        (SM121_44, 88, 176),
        (SM121_40, 80, 160),
        (SM121_32, 64, 128),
    ],
)
def test_qsa_sm121_split_cta_cap_scales_with_active_sm_count(
    device: DeviceIdentity,
    expected_two_wave: int,
    expected_four_wave: int,
) -> None:
    small_q = _qsa_query(q_heads=24, kv_heads=2, max_q_rows=4)
    default_cfg = QSA_TUNING.default_config(small_q, device)
    assert default_cfg.sparse_gqa_split_cta_cap == expected_two_wave
    QSA_TUNING.validate_config(small_q, default_cfg, device)

    default_choices = {cfg for _, cfg in QSA_TUNING.choices(small_q, device)}
    assert default_cfg in default_choices
    assert {cfg.sparse_gqa_split_cta_cap for cfg in default_choices} == {
        0,
        expected_two_wave,
        expected_four_wave,
    }

    off_q = replace(small_q, autotune_effort="off")
    off_choices = {cfg for _, cfg in QSA_TUNING.choices(off_q, device)}
    assert off_choices == {default_cfg}

    # Larger max_q_rows retains the conservative 256 default on SM121 while
    # racing uncapped (0) and the SM-relative four-wave cap.
    prefill_q = _qsa_query(q_heads=24, kv_heads=2, max_q_rows=65)
    prefill_default = QSA_TUNING.default_config(prefill_q, device)
    assert prefill_default.sparse_gqa_split_cta_cap == 256
    prefill_choices = {cfg for _, cfg in QSA_TUNING.choices(prefill_q, device)}
    assert prefill_default in prefill_choices
    assert {cfg.sparse_gqa_split_cta_cap for cfg in prefill_choices} == {
        0,
        expected_four_wave,
        256,
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", [SM120_5080, SM120_5090, SM120_6000, SM103_B300])
def test_qsa_sm120_and_sm103_race_sm_relative_caps_with_zero_default(
    device: DeviceIdentity,
) -> None:
    q = _qsa_query(q_heads=24, kv_heads=2, max_q_rows=65)
    default_cfg = QSA_TUNING.default_config(q, device)
    assert default_cfg.sparse_gqa_split_cta_cap == 0

    off_choices = {
        cfg for _, cfg in QSA_TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    assert off_choices == {default_cfg}

    default_choices = {cfg for _, cfg in QSA_TUNING.choices(q, device)}
    assert default_cfg in default_choices
    assert {cfg.sparse_gqa_split_cta_cap for cfg in default_choices} == {
        0,
        2 * device.sm_count,
        4 * device.sm_count,
    }

    # Explicit attention_splits disables automatic split-CTA-cap racing.
    fixed_q = replace(q, attention_splits=16)
    fixed_choices = {cfg for _, cfg in QSA_TUNING.choices(fixed_q, device)}
    assert {cfg.sparse_gqa_split_cta_cap for cfg in fixed_choices} == {0}


@pytest.mark.cpu_only
def test_qsa_contract_invariants_and_explicit_pins_across_devices() -> None:
    devices = (
        SM121_48,
        SM121_44,
        SM121_40,
        SM121_32,
        SM120_5080,
        SM120_5090,
        SM103_B300,
        SM89_L40S,
        None,
    )
    for kv_heads in (1, 2, 4):
        for max_q_rows in (1, 3, 4, 16, 64, 65):
            for effort in ("off", "default", "audit"):
                q = _qsa_query(
                    q_heads=12 * kv_heads,
                    kv_heads=kv_heads,
                    max_q_rows=max_q_rows,
                    autotune_effort=effort,
                )
                for dev in devices:
                    QSA_TUNING.validate_query(q, dev)
                    default_cfg = QSA_TUNING.default_config(q, dev)
                    QSA_TUNING.validate_config(q, default_cfg, dev)
                    QSA_TUNING.parameter_space(q, dev).validate(
                        QSA_TUNING.encode_config(default_cfg)
                    )
                    choices = {cfg for _, cfg in QSA_TUNING.choices(q, dev)}
                    assert default_cfg in choices
                    if effort == "off":
                        assert choices == {default_cfg}
                    caps_seen = {cfg.sparse_gqa_split_cta_cap for cfg in choices}
                    assert len(caps_seen) <= 3
                    for cfg in choices:
                        QSA_TUNING.validate_config(q, cfg, dev)

    # Backward-compatible explicit pins (0, 80, 88, 96, 256, 340) remain accepted.
    q_pin = _qsa_query(max_q_rows=4, autotune_effort="off")
    for cap in (0, 64, 80, 88, 96, 160, 192, 256, 340):
        pinned = QsaConfig(
            backend="cutedsl",
            sparse_gqa_direct_kv_warps=2,
            sparse_gqa_split_cta_cap=cap,
        )
        assert (
            QSA_TUNING.configure(q_pin, device=SM120_5090, override=pinned).pinned
            == pinned
        )
        assert (
            QSA_TUNING.configure(q_pin, device=SM121_40, override=pinned).pinned
            == pinned
        )

    for bad in (-1, -16, True, False):
        with pytest.raises((TypeError, ValueError), match="sparse_gqa_split_cta_cap"):
            QSA_TUNING.validate_config(
                q_pin,
                QsaConfig(
                    backend="cutedsl",
                    sparse_gqa_direct_kv_warps=2,
                    sparse_gqa_split_cta_cap=bad,
                ),
                SM121_40,
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize("active_sms", [40, 44, 32])
def test_qsa_score_kernels_use_active_sm_count_instead_of_physical_props(
    monkeypatch: pytest.MonkeyPatch,
    active_sms: int,
) -> None:
    def _fail_physical_props(*_args, **_kwargs):
        raise AssertionError(
            "score kernel preparation must query get_active_sm_count, not "
            "torch.cuda.get_device_properties"
        )

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_physical_props)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=512,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
    )
    shared = dict(
        prepared_query=torch.empty((4, 4, 128), dtype=torch.bfloat16, device="meta"),
        query_positions=torch.empty((4,), dtype=torch.int64, device="meta"),
        sequence_lengths=torch.empty((1,), dtype=torch.int32, device="meta"),
        compressed_cache=torch.empty(
            (64, 16, 128), dtype=torch.bfloat16, device="meta"
        ),
        compressed_block_table=torch.empty((1, 64), dtype=torch.int32, device="meta"),
        scores=torch.empty((4, 1024), dtype=torch.float32, device="meta"),
        eligible_counts=torch.empty((4,), dtype=torch.int32, device="meta"),
        merge_lengths=torch.empty((4,), dtype=torch.int32, device="meta"),
        caps=caps,
    )
    single_kwargs = {
        **shared,
        "request_ids": torch.empty((4,), dtype=torch.int32, device="meta"),
    }
    grouped_kwargs = {
        **shared,
        "group_request_ids": torch.empty((1,), dtype=torch.int32, device="meta"),
        "group_row_starts": torch.empty((1,), dtype=torch.int32, device="meta"),
        "group_row_counts": torch.empty((1,), dtype=torch.int32, device="meta"),
    }

    seen_single: list[int] = []
    monkeypatch.setattr(_score_cute, "planning", lambda: True)
    monkeypatch.setattr(_score_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _score_cute,
        "get_active_sm_count",
        lambda idx: active_sms if idx == 0 else -1,
    )
    monkeypatch.setattr(
        _score_cute,
        "b12x_compile",
        lambda kernel, *_a, **_kw: (seen_single.append(kernel.workers), kernel)[1],
    )
    _score_cute.compile_score_representatives(**single_kwargs, bounded=True)
    _score_cute.compile_score_representatives(**single_kwargs, bounded=False)
    assert seen_single == [2 * active_sms, 0]

    seen_grouped: list[int] = []
    monkeypatch.setattr(_score_grouped_cute, "planning", lambda: True)
    monkeypatch.setattr(_score_grouped_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _score_grouped_cute,
        "get_active_sm_count",
        lambda idx: active_sms if idx == 0 else -1,
    )
    monkeypatch.setattr(
        _score_grouped_cute,
        "b12x_compile",
        lambda kernel, *_a, **_kw: (seen_grouped.append(kernel.workers), kernel)[1],
    )
    _score_grouped_cute.compile_score_representatives_grouped(
        **grouped_kwargs, max_group_queries=4, bounded=True
    )
    _score_grouped_cute.compile_score_representatives_grouped(
        **grouped_kwargs, max_group_queries=4, bounded=False
    )
    assert seen_grouped == [2 * active_sms, 0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("q_heads", "max_seqlen_q", "device", "want_tile"),
    [
        # 16 heads * ceil(192 / 64) = 48 CTAs: single wave on 48-SM, spills on 44/40/32-SM.
        (16, 192, SM121_48, (64, 80)),
        (16, 192, SM121_44, (128, 64)),
        (16, 192, SM121_40, (128, 64)),
        (16, 192, SM121_32, (128, 64)),
        # 22 heads * ceil(128 / 64) = 44 CTAs: single wave on 48/44-SM, spills on 40/32-SM.
        (22, 128, SM121_48, (64, 80)),
        (22, 128, SM121_44, (64, 80)),
        (22, 128, SM121_40, (128, 64)),
        (22, 128, SM121_32, (128, 64)),
        # 20 heads * ceil(128 / 64) = 40 CTAs: single wave on 48/44/40-SM, spills on 32-SM.
        (20, 128, SM121_48, (64, 80)),
        (20, 128, SM121_44, (64, 80)),
        (20, 128, SM121_40, (64, 80)),
        (20, 128, SM121_32, (128, 64)),
        # 16 heads * ceil(128 / 64) = 32 CTAs: single wave on 32-SM Green Context, spills on 24-SM.
        (16, 128, SM121_32, (64, 80)),
        (16, 128, SM121_24, (128, 64)),
        # SM120, SM103, and None retain (128, 64).
        (16, 192, SM120_5090, (128, 64)),
        (16, 192, SM103_B300, (128, 64)),
        (16, 192, None, (128, 64)),
    ],
)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_varlen_single_wave_cta_target_scales_with_active_sm_count(
    q_heads: int,
    max_seqlen_q: int,
    device: DeviceIdentity | None,
    want_tile: tuple[int, int],
    head_dim: int,
) -> None:
    if device in (SM120_5090, SM103_B300, None) and head_dim == 64:
        want_tile = (128, 128)
    q = _varlen_query(
        q_heads=q_heads,
        kv_heads=2,
        q_head_dim=head_dim,
        v_head_dim=head_dim,
        max_seqlen_q=max_seqlen_q,
    )
    VARLEN_TUNING.validate_query(q, device)
    cfg = VARLEN_TUNING.default_config(q, device)
    assert (cfg.tile_m, cfg.tile_n) == want_tile
    VARLEN_TUNING.validate_config(q, cfg, device)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        choices = {cand for _, cand in VARLEN_TUNING.choices(active, device)}
        assert cfg in choices
        if effort == "off":
            assert choices == {cfg}


@pytest.mark.cpu_only
def test_varlen_parameter_space_stays_aligned_with_sm120_smem_across_devices() -> None:
    q = _varlen_query(q_head_dim=128, v_head_dim=128)
    sm120_space = VARLEN_TUNING.parameter_space(q, SM120_5090)
    sm103_space = VARLEN_TUNING.parameter_space(q, SM103_B300)
    sm120_knobs = {knob.name: knob.values for knob in sm120_space.knobs}
    sm103_knobs = {knob.name: knob.values for knob in sm103_space.knobs}
    assert sm103_knobs == sm120_knobs
    for dev in (SM121_48, SM121_44, SM121_40, SM121_32, SM120_5090, SM103_B300, None):
        cfg = VARLEN_TUNING.default_config(q, dev)
        VARLEN_TUNING.validate_config(q, cfg, dev)
        assert cfg in {c for _, c in VARLEN_TUNING.choices(q, dev)}


def _contig_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    return tuple(reversed(strides))


def _qsa_invocation(caps: qsa.Caps):
    req = caps.cache_requirements
    pages = caps.num_main_cache_pages
    cpage = caps.compressed_page_size
    ops: dict[str, dict[str, object]] = {
        "request_ids": {"dtype": "int32", "strides": (1,)},
        "rope_positions": {"dtype": "int64", "strides": (1, 1)},
        "index_query": {
            "dtype": "bfloat16",
            "strides": (
                caps.index_heads * caps.index_head_dim,
                caps.index_head_dim,
                1,
            ),
        },
        "raw_index_key": {"dtype": "bfloat16", "strides": (caps.index_head_dim, 1)},
        "main_k_cache": {
            "dtype": "bfloat16",
            "strides": _contig_strides((pages, *req.main_k_page_shape)),
        },
        "main_v_cache": {
            "dtype": "bfloat16",
            "strides": _contig_strides((pages, *req.main_v_page_shape)),
        },
        "main_block_table": {"dtype": "int32", "strides": (pages, 1)},
        "compressed_k_cache": {
            "dtype": "bfloat16",
            "strides": _contig_strides((pages, cpage, caps.index_head_dim)),
        },
        "compressed_block_table": {"dtype": "int32", "strides": (pages, 1)},
        "raw_k_ring": {
            "dtype": "bfloat16",
            "strides": _contig_strides((1, *req.raw_k_ring_shape)),
        },
        "raw_logical_positions": {
            "dtype": "int64",
            "strides": _contig_strides((1, *req.raw_logical_positions_shape)),
        },
        "raw_rope_positions": {
            "dtype": "int64",
            "strides": _contig_strides((1, *req.raw_rope_positions_shape)),
        },
        "raw_interval_start_positions": {"dtype": "int64", "strides": (1,)},
        "raw_state_slot_ids": {"dtype": "int32", "strides": (1,)},
        "index_q_norm_weight": {"dtype": "float32", "strides": (1,)},
        "index_k_norm_weight": {"dtype": "float32", "strides": (1,)},
        "rope_cos": {
            "dtype": "float32",
            "strides": (caps.index_rotary_dim // 2, 1),
        },
        "rope_sin": {
            "dtype": "float32",
            "strides": (caps.index_rotary_dim // 2, 1),
        },
    }
    return qsa.invocation_from_descriptors(caps, operands=ops)


@pytest.mark.parametrize("split_cta_cap", [0, 80, 96])
def test_gpu_qsa_sm_relative_split_cta_cap_parity(split_cta_cap: int) -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention.qsa.reference import sparse_paged_gqa_reference

    device = require_b12x()
    rows = 4
    q_heads = 24
    kv_heads = 2
    page_size = 64
    context = 4096
    pages = context // page_size
    cpage = page_size // 4
    caps = qsa.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        main_page_size=page_size,
        compressed_page_size=cpage,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=256,
        index_heads=4,
        kv_dtype=torch.bfloat16,
        attention_splits=0,
        max_speculative_tokens=0,
    )
    inv = _qsa_invocation(caps)
    override = QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=2,
        sparse_gqa_split_cta_cap=split_cta_cap,
    )
    plan = qsa.plan(caps, invocation=inv, override=override)

    with PreparationSession(
        device=device, autotune=False, prime=False, reclaim_programs=False
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"qsa_cap_{split_cta_cap}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        req = caps.cache_requirements
        gen = torch.Generator(device="cpu").manual_seed(20261221 + split_cta_cap)
        main_k = (
            torch.randn((pages, *req.main_k_page_shape), generator=gen)
            .to(torch.bfloat16)
            .to(device)
        )
        main_v = (
            torch.randn((pages, *req.main_v_page_shape), generator=gen)
            .to(torch.bfloat16)
            .to(device)
        )
        main_table = torch.arange(
            pages - 1, -1, -1, device=device, dtype=torch.int32
        ).unsqueeze(0)
        compressed = (
            torch.randn((pages, *req.compressed_page_shape), generator=gen)
            .to(torch.bfloat16)
            .to(device)
        )
        compressed_table = torch.arange(
            pages - 1, -1, -1, device=device, dtype=torch.int32
        ).unsqueeze(0)
        raw_ring = torch.zeros(
            (1, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=device
        )
        raw_logical = torch.full(
            (1, *req.raw_logical_positions_shape), -1, dtype=torch.int64, device=device
        )
        raw_rope = torch.full(
            (1, *req.raw_rope_positions_shape), -1, dtype=torch.int64, device=device
        )
        raw_interval = torch.zeros((1,), dtype=torch.int64, device=device)
        raw_slots = torch.zeros((1,), dtype=torch.int32, device=device)
        q_norm = torch.ones((caps.index_head_dim,), dtype=torch.float32, device=device)
        k_norm = torch.ones((caps.index_head_dim,), dtype=torch.float32, device=device)
        rope_cos = torch.ones(
            (context, caps.index_rotary_dim // 2), dtype=torch.float32, device=device
        )
        rope_sin = torch.zeros(
            (context, caps.index_rotary_dim // 2), dtype=torch.float32, device=device
        )
        (scratch_spec,) = require_prepared(plan, "attention.qsa").scratch_specs()
        scratch = torch.empty(
            scratch_spec.shape, dtype=scratch_spec.dtype, device=device
        )
        scratch.view(torch.uint8).fill_(0x5A)
        output = torch.full(
            (rows, q_heads, 256), float("nan"), dtype=torch.bfloat16, device=device
        )
        selected = torch.full(
            (rows, caps.selection_width), -1, dtype=torch.int32, device=device
        )

        binding = qsa.bind(
            plan,
            scratch=scratch,
            main_k_cache=main_k,
            main_v_cache=main_v,
            main_block_table=main_table,
            compressed_k_cache=compressed,
            compressed_block_table=compressed_table,
            raw_k_ring=raw_ring,
            raw_logical_positions=raw_logical,
            raw_rope_positions=raw_rope,
            raw_interval_start_positions=raw_interval,
            raw_state_slot_ids=raw_slots,
            index_q_norm_weight=q_norm,
            index_k_norm_weight=k_norm,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            output=output,
            selected_positions=selected,
        )
        start_pos = context - rows
        positions = torch.arange(
            start_pos, start_pos + rows, dtype=torch.int64, device=device
        )
        dyn = dict(
            query=torch.randn((rows, q_heads, 256), generator=gen)
            .to(torch.bfloat16)
            .to(device),
            index_query=torch.randn((rows, 4, 128), generator=gen)
            .to(torch.bfloat16)
            .to(device),
            raw_index_key=torch.randn((rows, 128), generator=gen)
            .to(torch.bfloat16)
            .to(device),
            request_ids=torch.zeros((rows,), dtype=torch.int32, device=device),
            query_positions=positions,
            rope_positions=positions[:, None].contiguous(),
            sequence_lengths=torch.tensor([context], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=device),
            num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
            is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
        )
        qsa.run(binding, **dyn)
        torch.cuda.synchronize()
        eager_out = binding.output.clone()
        assert torch.isfinite(eager_out).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qsa.run(binding, **dyn)
        torch.cuda.synchronize()

        binding.output.fill_(float("nan"))
        binding.scratch.view(torch.uint8).fill_(0x5A)
        with kernel_resolution_guard():
            graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(binding.output).all()
        torch.testing.assert_close(binding.output, eager_out, atol=0.0, rtol=0.0)

        ref_out = sparse_paged_gqa_reference(
            dyn["query"],
            binding.main_k_cache.to(torch.bfloat16),
            binding.main_v_cache.to(torch.bfloat16),
            binding.main_block_table,
            dyn["request_ids"],
            binding.selected_positions,
            dyn["query_positions"],
        )
        torch.testing.assert_close(binding.output, ref_out, rtol=0.0, atol=2e-2)


def _fp32_causal_varlen_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    q_f = q.float().transpose(0, 1)
    repeat = q.shape[1] // k.shape[1]
    k_f = k.float().repeat_interleave(repeat, dim=1).transpose(0, 1)
    v_f = v.float().repeat_interleave(repeat, dim=1).transpose(0, 1)
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
    seq_q, seq_k = q.shape[0], k.shape[0]
    offset = seq_k - seq_q
    q_idx = torch.arange(seq_q, device=q.device)[:, None] + offset
    k_idx = torch.arange(seq_k, device=q.device)[None, :]
    scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_f).transpose(0, 1).to(q.dtype)


@pytest.mark.parametrize(("q_heads", "seq_q"), [(16, 128), (16, 192)])
def test_gpu_varlen_sm_relative_single_wave_parity(
    q_heads: int,
    seq_q: int,
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    identity = detect_device(device).identity
    seq_k = 512
    kv_heads = 4
    head_dim = 128
    gen = torch.Generator(device=device).manual_seed(20261221 + seq_q)
    q = (
        torch.randn((seq_q, q_heads, head_dim), device=device, generator=gen) * 0.25
    ).to(torch.bfloat16)
    k = (
        torch.randn((seq_k, kv_heads, head_dim), device=device, generator=gen) * 0.25
    ).to(torch.bfloat16)
    v = (
        torch.randn((seq_k, kv_heads, head_dim), device=device, generator=gen) * 0.25
    ).to(torch.bfloat16)
    cu_q = torch.tensor([0, seq_q], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, seq_k], device=device, dtype=torch.int32)
    out = torch.full(
        (seq_q, q_heads, head_dim), float("nan"), device=device, dtype=torch.bfloat16
    )
    out_graph = torch.full_like(out, float("nan"))

    plan = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=seq_q,
        max_seqlen_k=seq_k,
        causal=True,
    )
    default_cfg = VARLEN_TUNING.default_config(plan.query, identity)
    if identity.compute_capability == (12, 1):
        want = (
            (64, 80)
            if q_heads * ((seq_q + 63) // 64) <= identity.sm_count
            else (128, 64)
        )
        assert (default_cfg.tile_m, default_cfg.tile_n) == want

    def _prep(st):
        (spec,) = st.scratch_plan.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(
            scratch=sc,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out,
            max_seqlen_q=seq_q,
            max_seqlen_k=seq_k,
        )
        return PreparedCall(
            run=lambda: st.run(b), owners=(q, k, v, cu_q, cu_k, out, sc)
        )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare((plan.request(name="varlen_sm_rel", prepare_call=_prep),))
        state = require_prepared(plan, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            plan,
            scratch=sc,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out,
            max_seqlen_q=seq_q,
            max_seqlen_k=seq_k,
        )
        varlen.run(binding)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()

        graph_binding = varlen.bind(
            plan,
            scratch=sc,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out_graph,
            max_seqlen_q=seq_q,
            max_seqlen_k=seq_k,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            varlen.run(graph_binding)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out, atol=0.0, rtol=0.0)

    ref = _fp32_causal_varlen_reference(q, k, v)
    torch.testing.assert_close(out, ref, atol=1.5e-2, rtol=1.5e-2)


def test_gpu_qsa_autotune_session_selects_sm_relative_cap(tmp_path) -> None:
    from b12x.attention.qsa.reference import sparse_paged_gqa_reference

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    identity = detect_device(device).identity
    rows = 4
    q_heads = 24
    kv_heads = 2
    page_size = 64
    context = 4096
    pages = context // page_size
    cpage = page_size // 4
    caps = qsa.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        main_page_size=page_size,
        compressed_page_size=cpage,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=256,
        index_heads=4,
        kv_dtype=torch.bfloat16,
        attention_splits=0,
        max_speculative_tokens=0,
    )
    inv = _qsa_invocation(caps)
    plan = qsa.plan(caps, invocation=inv)

    req = caps.cache_requirements
    gen = torch.Generator(device="cpu").manual_seed(20261221)
    main_k = (
        torch.randn((pages, *req.main_k_page_shape), generator=gen)
        .to(torch.bfloat16)
        .to(device)
    )
    main_v = (
        torch.randn((pages, *req.main_v_page_shape), generator=gen)
        .to(torch.bfloat16)
        .to(device)
    )
    main_table = torch.arange(
        pages - 1, -1, -1, device=device, dtype=torch.int32
    ).unsqueeze(0)
    compressed = (
        torch.randn((pages, *req.compressed_page_shape), generator=gen)
        .to(torch.bfloat16)
        .to(device)
    )
    compressed_table = torch.arange(
        pages - 1, -1, -1, device=device, dtype=torch.int32
    ).unsqueeze(0)
    raw_ring = torch.zeros(
        (1, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=device
    )
    raw_logical = torch.full(
        (1, *req.raw_logical_positions_shape), -1, dtype=torch.int64, device=device
    )
    raw_rope = torch.full(
        (1, *req.raw_rope_positions_shape), -1, dtype=torch.int64, device=device
    )
    raw_interval = torch.zeros((1,), dtype=torch.int64, device=device)
    raw_slots = torch.zeros((1,), dtype=torch.int32, device=device)
    q_norm = torch.ones((caps.index_head_dim,), dtype=torch.float32, device=device)
    k_norm = torch.ones((caps.index_head_dim,), dtype=torch.float32, device=device)
    rope_cos = torch.ones(
        (context, caps.index_rotary_dim // 2), dtype=torch.float32, device=device
    )
    rope_sin = torch.zeros(
        (context, caps.index_rotary_dim // 2), dtype=torch.float32, device=device
    )
    start_pos = context - rows
    positions = torch.arange(
        start_pos, start_pos + rows, dtype=torch.int64, device=device
    )
    dyn = dict(
        query=torch.randn((rows, q_heads, 256), generator=gen)
        .to(torch.bfloat16)
        .to(device),
        index_query=torch.randn((rows, 4, 128), generator=gen)
        .to(torch.bfloat16)
        .to(device),
        raw_index_key=torch.randn((rows, 128), generator=gen)
        .to(torch.bfloat16)
        .to(device),
        request_ids=torch.zeros((rows,), dtype=torch.int32, device=device),
        query_positions=positions,
        rope_positions=positions[:, None].contiguous(),
        sequence_lengths=torch.tensor([context], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
        is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
    )

    def _prepare_call(state):
        (spec,) = state.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        out_buf = torch.full(
            (rows, q_heads, 256), float("nan"), dtype=torch.bfloat16, device=device
        )
        sel_buf = torch.full(
            (rows, caps.selection_width), -1, dtype=torch.int32, device=device
        )
        b = state.bind_for_preparation(
            scratch=sc,
            main_k_cache=main_k,
            main_v_cache=main_v,
            main_block_table=main_table,
            compressed_k_cache=compressed,
            compressed_block_table=compressed_table,
            raw_k_ring=raw_ring,
            raw_logical_positions=raw_logical,
            raw_rope_positions=raw_rope,
            raw_interval_start_positions=raw_interval,
            raw_state_slot_ids=raw_slots,
            index_q_norm_weight=q_norm,
            index_k_norm_weight=k_norm,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            output=out_buf,
            selected_positions=sel_buf,
        )
        return PreparedCall(
            run=lambda b=b: state.run_for_preparation(b, **dyn),
            output=out_buf,
            produce=lambda: (
                out_buf.fill_(float("nan")),
                sc.view(torch.uint8).fill_(0x5A),
            ),
            owners=(sc, out_buf, sel_buf),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=tmp_path,
        rounds=2,
        samples=3,
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="qsa_sm_relative_autotune",
                    prepare_call=_prepare_call,
                    benchmark_call=_prepare_call,
                ),
            )
        )
        eligible_configs = {
            cfg for _, cfg in QSA_TUNING.eligible_plan(plan.query, identity).candidates
        }
        assert plan.selection.config in eligible_configs
        assert plan.selection.config.sparse_gqa_split_cta_cap in {
            0,
            2 * identity.sm_count,
            4 * identity.sm_count,
        }

        (spec,) = require_prepared(plan, "attention.qsa", device).scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        out = torch.full(
            (rows, q_heads, 256), float("nan"), dtype=torch.bfloat16, device=device
        )
        sel = torch.full(
            (rows, caps.selection_width), -1, dtype=torch.int32, device=device
        )
        binding = qsa.bind(
            plan,
            scratch=sc,
            main_k_cache=main_k,
            main_v_cache=main_v,
            main_block_table=main_table,
            compressed_k_cache=compressed,
            compressed_block_table=compressed_table,
            raw_k_ring=raw_ring,
            raw_logical_positions=raw_logical,
            raw_rope_positions=raw_rope,
            raw_interval_start_positions=raw_interval,
            raw_state_slot_ids=raw_slots,
            index_q_norm_weight=q_norm,
            index_k_norm_weight=k_norm,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            output=out,
            selected_positions=sel,
        )
        qsa.run(binding, **dyn)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        ref = sparse_paged_gqa_reference(
            dyn["query"],
            main_k,
            main_v,
            main_table,
            dyn["request_ids"],
            sel,
            dyn["query_positions"],
        )
        torch.testing.assert_close(out, ref, rtol=0.0, atol=2e-2)
