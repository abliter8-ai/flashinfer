"""CPU contract and GPU parity tests for SM121 QSA direct KV warp defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import qsa
from b12x.attention.qsa._tuning import QsaConfig, QsaQuery, TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared

from ..conftest import require_b12x


SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
SM120_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
SM89 = DeviceIdentity("nvidia", (8, 9), 142, "NVIDIA L40S")


def _make_query(
    *,
    kv_dtype: str = "float8_e4m3fn",
    q_heads: int = 24,
    kv_heads: int = 2,
    head_dim: int = 256,
    max_q_rows: int = 128,
    max_batch: int = 1,
    attention_splits: int = 0,
    max_speculative_tokens: int = 0,
    dcp_size: int = 1,
    autotune_effort: str = "default",
) -> QsaQuery:
    kv_is_nvfp4 = kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv")
    cache_dtype = "uint8" if kv_is_nvfp4 else kv_dtype
    ranks: dict[str, tuple[str, int]] = {
        "request_ids": ("int32", 1),
        "rope_positions": ("int64", 2),
        "index_query": ("bfloat16", 3),
        "raw_index_key": ("bfloat16", 2),
        "main_k_cache": (cache_dtype, 4),
        "main_v_cache": (cache_dtype, 4),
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
    if kv_is_nvfp4:
        ranks["main_k_scales"] = ("uint8", 4)
        ranks["main_v_scales"] = ("uint8", 4)
    return QsaQuery(
        q_dtype="bfloat16",
        kv_dtype=kv_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=64,
        main_page_size=64,
        max_batch=max_batch,
        max_q_rows=max_q_rows,
        max_seq_len=8192,
        max_speculative_tokens=max_speculative_tokens,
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
        dcp_size=dcp_size,
        dcp_rank=0,
        cp_kv_cache_interleave_size=4 if dcp_size > 1 else 1,
        attention_splits=attention_splits,
        abi={
            "operands": {
                name: {"dtype": dtype, "strides": (1,) * rank}
                for name, (dtype, rank) in ranks.items()
            }
        },
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize(
    (
        "kv_dtype",
        "q_heads",
        "kv_heads",
        "head_dim",
        "max_q_rows",
        "attention_splits",
        "expected_warps",
        "expected_cap",
    ),
    [
        # Admitted SM121 BF16 and FP8 direct sparse-GQA prefill plans.
        ("bfloat16", 24, 2, 256, 65, 0, 4, 256),
        ("bfloat16", 24, 2, 256, 128, 0, 4, 256),
        ("bfloat16", 24, 2, 256, 512, 0, 4, 256),
        ("bfloat16", 24, 2, 256, 4096, 0, 4, 256),
        ("float8_e4m3fn", 24, 2, 256, 65, 0, 4, 256),
        ("float8_e4m3fn", 24, 2, 256, 256, 0, 4, 256),
        ("float8_e4m3fn", 24, 2, 256, 2048, 0, 4, 256),
        ("float8_e4m3fn", 12, 1, 256, 129, 0, 4, 256),
        ("bfloat16", 12, 1, 256, 129, 0, 4, 256),
        ("float8_e4m3fn", 6, 1, 256, 256, 0, 4, 256),
        ("float8_e4m3fn", 32, 4, 256, 65, 0, 4, 256),
        ("bfloat16", 32, 4, 256, 128, 0, 4, 256),
        # Exact lower-boundary split-only plans stay on 2 warps.
        ("bfloat16", 24, 2, 256, 64, 0, 2, 256),
        ("float8_e4m3fn", 24, 2, 256, 64, 0, 2, 256),
        ("float8_e4m3fn", 24, 2, 256, 4, 0, 2, 96),
        ("float8_e4m3fn", 12, 1, 256, 128, 0, 2, 256),
        ("bfloat16", 12, 1, 256, 128, 0, 2, 256),
        ("float8_e4m3fn", 32, 4, 256, 64, 0, 2, 256),
        # NVFP4 KV remains on 2 warps (kv_warps=4 regresses on NVFP4).
        ("nvfp4_4o6kv", 24, 2, 256, 65, 0, 2, 256),
        ("nvfp4_4o6kv", 24, 2, 256, 256, 0, 2, 256),
        ("nvfp4_4o6kv", 12, 1, 256, 256, 0, 2, 256),
        ("nvfp4_4o6k", 24, 2, 256, 128, 0, 2, 256),
        # Wider GQA ratios (heads_per_kv > 16, qk_warps == 2) exceed 48 KiB SMEM
        # at kv_warps=4 (dropping occupancy to 1 CTA/SM) and remain on 2 warps.
        ("float8_e4m3fn", 24, 1, 256, 256, 0, 2, 256),
        ("bfloat16", 24, 1, 256, 256, 0, 2, 256),
        # Exact heads_per_kv == 16 upper boundary still uses qk_warps == 1 -> 4 warps.
        ("float8_e4m3fn", 16, 1, 256, 256, 0, 4, 256),
        ("bfloat16", 16, 1, 256, 256, 0, 4, 256),
        # Fixed attention_splits never launches direct sparse GQA.
        ("float8_e4m3fn", 24, 2, 256, 256, 1, 2, 256),
        ("float8_e4m3fn", 24, 2, 256, 256, 16, 2, 256),
        ("bfloat16", 12, 1, 256, 256, 8, 2, 256),
    ],
)
def test_sm121_direct_kv_warps_default_policy(
    kv_dtype: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    max_q_rows: int,
    attention_splits: int,
    expected_warps: int,
    expected_cap: int,
) -> None:
    q = _make_query(
        kv_dtype=kv_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        max_q_rows=max_q_rows,
        attention_splits=attention_splits,
    )
    TUNING.validate_query(q, SM121)
    cfg = TUNING.default_config(q, SM121)
    assert cfg == QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=expected_warps,
        sparse_gqa_split_cta_cap=expected_cap,
    )
    TUNING.validate_config(q, cfg, SM121)


@pytest.mark.parametrize("device", [SM120_5090, SM120_5080, SM103, SM89, None])
@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn", "nvfp4_4o6kv"])
@pytest.mark.parametrize("max_q_rows", [4, 64, 65, 256, 1024])
def test_non_sm121_defaults_and_sm_relative_choices(
    device: DeviceIdentity | None,
    kv_dtype: str,
    max_q_rows: int,
) -> None:
    q = _make_query(kv_dtype=kv_dtype, max_q_rows=max_q_rows)
    forces_4warps = (
        getattr(device, "compute_capability", None) == (12, 0)
        and kv_dtype in ("bfloat16", "float8_e4m3fn")
        and max_q_rows > 64
    )
    expected_warps = 4 if forces_4warps else 2
    expected = QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=expected_warps,
        sparse_gqa_split_cta_cap=0,
    )
    assert TUNING.default_config(q, device) == expected
    default_choices = {cfg for _, cfg in TUNING.choices(q, device)}
    expected_choice_warps = {4} if forces_4warps else {1, 2, 4}
    assert {cfg.sparse_gqa_direct_kv_warps for cfg in default_choices} == (
        expected_choice_warps
    )
    caps_seen = {cfg.sparse_gqa_split_cta_cap for cfg in default_choices}
    if device is not None:
        assert 0 in caps_seen
        assert caps_seen <= {0, 2 * device.sm_count, 4 * device.sm_count}
        if max_q_rows >= 64:
            assert caps_seen == {0, 2 * device.sm_count, 4 * device.sm_count}
    else:
        assert caps_seen == {0}
    off_choices = {
        cfg for _, cfg in TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    assert off_choices == {expected}


@pytest.mark.parametrize("device", [SM121, SM120_5090])
@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn", "nvfp4_4o6kv"])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm121_autotuner_reachability_and_override(
    device: DeviceIdentity,
    kv_dtype: str,
    effort: str,
) -> None:
    q = _make_query(kv_dtype=kv_dtype, max_q_rows=256, autotune_effort=effort)
    forces_4warps = kv_dtype in ("bfloat16", "float8_e4m3fn")
    expected_default_warps = 4 if forces_4warps else 2
    expected_cap = 256 if device.compute_capability == (12, 1) else 0
    default_cfg = TUNING.default_config(q, device)
    assert default_cfg.sparse_gqa_direct_kv_warps == expected_default_warps

    choices = {cfg for _, cfg in TUNING.choices(q, device)}
    assert default_cfg in choices
    warps_seen = {cfg.sparse_gqa_direct_kv_warps for cfg in choices}
    if effort == "off" or forces_4warps:
        assert warps_seen == {expected_default_warps}
    else:
        assert warps_seen == {1, 2, 4}

    # Explicit pins remain accepted for selection-only plans and diagnostic overrides.
    for warps in (1, 2, 4):
        override = QsaConfig(
            backend="cutedsl",
            sparse_gqa_direct_kv_warps=warps,
            sparse_gqa_split_cta_cap=expected_cap,
        )
        configured = TUNING.configure(q, device=device, override=override)
        assert configured.pinned == override


def test_sm121_contract_fuzz_sweep_across_boundaries() -> None:
    devices = (SM121, SM120_5090, SM103, None)
    for kv_dtype in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6k", "nvfp4_4o6kv"):
        for q_heads, kv_heads in ((6, 1), (12, 1), (24, 2), (32, 4)):
            for max_spec in (0, 3):
                for max_q_rows in (1, 4, 64, 65, 128, 129, 256):
                    for attention_splits in (0, 16):
                        for effort in ("off", "default", "audit"):
                            q = _make_query(
                                kv_dtype=kv_dtype,
                                q_heads=q_heads,
                                kv_heads=kv_heads,
                                head_dim=256,
                                max_q_rows=max_q_rows,
                                attention_splits=attention_splits,
                                max_speculative_tokens=max_spec,
                                autotune_effort=effort,
                            )
                            for dev in devices:
                                TUNING.validate_query(q, dev)
                                cfg = TUNING.default_config(q, dev)
                                TUNING.validate_config(q, cfg, dev)
                                configured = TUNING.configure(q, device=dev)
                                space = TUNING.parameters(q, dev)
                                space.validate(TUNING.encode_config(cfg))
                                choices = {c for _, c in TUNING.choices(q, dev)}
                                assert cfg in choices
                                if effort == "off":
                                    assert choices == {cfg}
                                    assert configured.pinned is None
                                for choice in choices:
                                    TUNING.validate_config(q, choice, dev)


def test_real_qsa_plan_wiring_selects_sm121_default() -> None:
    caps = qsa.Caps(
        device="cuda:0",
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=128,
        max_seq_len=8192,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        main_page_size=64,
        compressed_page_size=16,
        q_heads=24,
        kv_heads=2,
        head_dim=256,
        kv_dtype=torch.float8_e4m3fn,
    )
    decl = qsa.plan(caps)
    assert decl.contract is TUNING
    assert decl.contract.default_config(decl.query, SM121) == QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=4,
        sparse_gqa_split_cta_cap=256,
    )
    assert decl.contract.default_config(decl.query, SM120_5090) == QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=4,
        sparse_gqa_split_cta_cap=0,
    )


def _contig_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    return tuple(reversed(strides))


def _make_invocation(caps: qsa.Caps, kv_format: str):
    req = caps.cache_requirements
    pages = caps.num_main_cache_pages
    cpage = caps.compressed_page_size
    kv_dt = "uint8" if kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv") else kv_format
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
            "dtype": kv_dt,
            "strides": _contig_strides((pages, *req.main_k_page_shape)),
        },
        "main_v_cache": {
            "dtype": kv_dt,
            "strides": _contig_strides((pages, *req.main_v_page_shape)),
        },
        "main_block_table": {"dtype": "int32", "strides": (caps.main_table_width, 1)},
        "compressed_k_cache": {
            "dtype": "bfloat16",
            "strides": (cpage * caps.index_head_dim, caps.index_head_dim, 1),
        },
        "compressed_block_table": {
            "dtype": "int32",
            "strides": (caps.compressed_table_width, 1),
        },
        "raw_k_ring": {
            "dtype": "bfloat16",
            "strides": (
                caps.raw_ring_capacity * caps.index_head_dim,
                caps.index_head_dim,
                1,
            ),
        },
        "raw_logical_positions": {
            "dtype": "int64",
            "strides": (caps.raw_ring_capacity, 1),
        },
        "raw_rope_positions": {
            "dtype": "int64",
            "strides": (
                caps.raw_ring_capacity * caps.position_axes,
                caps.position_axes,
                1,
            ),
        },
        "raw_interval_start_positions": {"dtype": "int64", "strides": (1,)},
        "raw_state_slot_ids": {"dtype": "int32", "strides": (1,)},
        "index_q_norm_weight": {"dtype": "float32", "strides": (1,)},
        "index_k_norm_weight": {"dtype": "float32", "strides": (1,)},
        "rope_cos": {"dtype": "float32", "strides": (caps.index_rotary_dim // 2, 1)},
        "rope_sin": {"dtype": "float32", "strides": (caps.index_rotary_dim // 2, 1)},
    }
    if kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        ops["main_k_scales"] = {
            "dtype": "uint8",
            "strides": _contig_strides((pages, *req.main_k_scale_page_shape)),
        }
        ops["main_v_scales"] = {
            "dtype": "uint8",
            "strides": _contig_strides((pages, *req.main_v_scale_page_shape)),
        }
    return qsa.invocation_from_descriptors(caps, operands=ops)


@pytest.mark.parametrize(
    ("kv_format", "q_heads", "kv_heads", "rows", "expected_sm121_warps"),
    [
        ("bfloat16", 24, 2, 65, 4),
        ("bfloat16", 24, 2, 128, 4),
        ("float8_e4m3fn", 24, 2, 65, 4),
        ("float8_e4m3fn", 24, 2, 128, 4),
        ("float8_e4m3fn", 12, 1, 129, 4),
        ("float8_e4m3fn", 24, 2, 64, 2),
        ("nvfp4_4o6kv", 24, 2, 128, 2),
    ],
)
def test_gpu_sm121_default_direct_warps_graph_replay_parity(
    kv_format: str,
    q_heads: int,
    kv_heads: int,
    rows: int,
    expected_sm121_warps: int,
) -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention.qsa.reference import sparse_paged_gqa_reference

    device = require_b12x()
    is_sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    page_size = 64
    context = 4096
    pages = context // page_size
    cpage = page_size // 4
    kwargs: dict[str, object] = dict(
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
        attention_splits=0,
        max_speculative_tokens=0,
    )
    if kv_format == "nvfp4_4o6kv":
        kwargs["kv_format"] = kv_format
    elif kv_format == "float8_e4m3fn":
        kwargs["kv_dtype"] = torch.float8_e4m3fn
    else:
        kwargs["kv_dtype"] = torch.bfloat16
    caps = qsa.Caps(**kwargs)
    inv = _make_invocation(caps, kv_format)

    # Default path stays unmocked on SM121; on SM120/SM103 explicitly exercise the target config.
    default_override = (
        None
        if is_sm121
        else QsaConfig(
            backend="cutedsl",
            sparse_gqa_direct_kv_warps=expected_sm121_warps,
            sparse_gqa_split_cta_cap=0,
        )
    )
    baseline_override = QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=2,
        sparse_gqa_split_cta_cap=256 if is_sm121 else 0,
    )
    plan_default = qsa.plan(caps, invocation=inv, override=default_override)
    plan_baseline = qsa.plan(caps, invocation=inv, override=baseline_override)

    with PreparationSession(
        device=device, autotune=False, prime=False, reclaim_programs=False
    ) as session:
        session.prepare(
            (
                plan_default.request(
                    name="default",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                plan_baseline.request(
                    name="baseline",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )

        def _bind_and_run(plan):
            req = caps.cache_requirements
            g = torch.Generator(device="cpu").manual_seed(701)
            if kv_format == "nvfp4_4o6kv":
                main_k = torch.randint(
                    0,
                    256,
                    (pages, *req.main_k_page_shape),
                    generator=g,
                    dtype=torch.uint8,
                ).to(device)
                main_v = torch.randint(
                    0,
                    256,
                    (pages, *req.main_v_page_shape),
                    generator=g,
                    dtype=torch.uint8,
                ).to(device)
                main_k_scales = torch.full(
                    (pages, *req.main_k_scale_page_shape),
                    0x28,
                    dtype=torch.uint8,
                    device=device,
                )
                main_v_scales = torch.full(
                    (pages, *req.main_v_scale_page_shape),
                    0x28,
                    dtype=torch.uint8,
                    device=device,
                )
                k_descale = v_descale = None
            elif kv_format == "float8_e4m3fn":
                main_k = (
                    torch.randn((pages, *req.main_k_page_shape), generator=g)
                    .clamp(-4, 4)
                    .to(torch.float8_e4m3fn)
                    .to(device)
                )
                main_v = (
                    torch.randn((pages, *req.main_v_page_shape), generator=g)
                    .clamp(-4, 4)
                    .to(torch.float8_e4m3fn)
                    .to(device)
                )
                main_k_scales = main_v_scales = None
                k_descale = torch.ones((1,), dtype=torch.float32, device=device)
                v_descale = torch.ones((1,), dtype=torch.float32, device=device)
            else:
                main_k = (
                    torch.randn((pages, *req.main_k_page_shape), generator=g)
                    .to(torch.bfloat16)
                    .to(device)
                )
                main_v = (
                    torch.randn((pages, *req.main_v_page_shape), generator=g)
                    .to(torch.bfloat16)
                    .to(device)
                )
                main_k_scales = main_v_scales = None
                k_descale = v_descale = None

            main_table = torch.arange(
                pages - 1, -1, -1, device=device, dtype=torch.int32
            ).unsqueeze(0)
            compressed = (
                torch.randn((pages, *req.compressed_page_shape), generator=g)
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
                (1, *req.raw_logical_positions_shape),
                -1,
                dtype=torch.int64,
                device=device,
            )
            raw_rope = torch.full(
                (1, *req.raw_rope_positions_shape),
                -1,
                dtype=torch.int64,
                device=device,
            )
            raw_interval = torch.zeros((1,), dtype=torch.int64, device=device)
            raw_slots = torch.zeros((1,), dtype=torch.int32, device=device)
            q_norm = torch.ones(
                (caps.index_head_dim,), dtype=torch.float32, device=device
            )
            k_norm = torch.ones(
                (caps.index_head_dim,), dtype=torch.float32, device=device
            )
            rope_cos = torch.ones(
                (context, caps.index_rotary_dim // 2),
                dtype=torch.float32,
                device=device,
            )
            rope_sin = torch.zeros(
                (context, caps.index_rotary_dim // 2),
                dtype=torch.float32,
                device=device,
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
                main_k_scales=main_k_scales,
                main_v_scales=main_v_scales,
                k_descale=k_descale,
                v_descale=v_descale,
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
            g2 = torch.Generator(device="cpu").manual_seed(702)
            start_pos = context - rows
            positions = torch.arange(
                start_pos, start_pos + rows, dtype=torch.int64, device=device
            )
            dyn = dict(
                query=torch.randn((rows, q_heads, 256), generator=g2)
                .to(torch.bfloat16)
                .to(device),
                index_query=torch.randn((rows, 4, 128), generator=g2)
                .to(torch.bfloat16)
                .to(device),
                raw_index_key=torch.randn((rows, 128), generator=g2)
                .to(torch.bfloat16)
                .to(device),
                request_ids=torch.zeros((rows,), dtype=torch.int32, device=device),
                query_positions=positions,
                rope_positions=positions[:, None].contiguous(),
                sequence_lengths=torch.tensor(
                    [context], dtype=torch.int32, device=device
                ),
                query_start_loc=torch.tensor(
                    [0, rows], dtype=torch.int32, device=device
                ),
                num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=device),
                is_prefilling=torch.tensor([True], dtype=torch.bool, device=device),
            )
            qsa.run(binding, **dyn)
            torch.cuda.synchronize()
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
            return binding, dyn

        default_binding, dyn = _bind_and_run(plan_default)
        baseline_binding, _ = _bind_and_run(plan_baseline)

        assert (
            default_binding.state.config.sparse_gqa_direct_kv_warps
            == expected_sm121_warps
        )
        torch.testing.assert_close(
            default_binding.output, baseline_binding.output, rtol=0.0, atol=2e-2
        )

        # Also check BF16 and FP8 outputs against the independent FP32 reference.
        if kv_format in ("bfloat16", "float8_e4m3fn"):
            sample_rows = slice(0, min(rows, 16))
            ref_out = sparse_paged_gqa_reference(
                dyn["query"][sample_rows],
                default_binding.main_k_cache.to(torch.bfloat16),
                default_binding.main_v_cache.to(torch.bfloat16),
                default_binding.main_block_table,
                dyn["request_ids"][sample_rows],
                default_binding.selected_positions[sample_rows],
                dyn["query_positions"][sample_rows],
            )
            torch.testing.assert_close(
                default_binding.output[sample_rows], ref_out, rtol=0.0, atol=2e-2
            )
