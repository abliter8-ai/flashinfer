"""Contract tests for attention.sparse_mla tuning (num_splits, dsv4_heads_per_block)."""

from __future__ import annotations

from dataclasses import replace
import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import sparse_mla
from b12x.attention._shared.mla.traits import (
    NVFP4_LATENT_SCALE_OFFSET,
    ModelType,
    ScaleFormat,
)
from b12x.attention.sparse_mla._preparation import (
    _sparse_mla_pdl_key,
    state as sparse_mla_state,
)
from b12x.attention.sparse_mla._tuning import (
    TUNING,
    SparseMlaConfig,
    SparseMlaQuery,
)
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    autotune_effort,
)

from ..conftest import require_b12x

SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "GB10-40SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "GB10-44SM")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "GB10-48SM")
SM121_GC32 = DeviceIdentity("nvidia", (12, 1), 32, "GB10-GreenCtx-32SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "B300-148SM")

ALL_DEVICES = (
    SM121_40,
    SM121_44,
    SM121_48,
    SM121_GC32,
    SM120_170,
    SM120_188,
    SM103_148,
    None,
)


def _decode_query(
    *,
    model_type: int = int(ModelType.DSV4),
    num_q_heads: int = 32,
    max_q_rows: int = 4,
    max_width: int = 2048,
    max_chunks_per_row: int = 64,
    budget_max_splits: int | None = None,
    budget_max_partial_rows: int | None = None,
    mode: str = "decode",
    operation: str = "attention",
    effort: str = "default",
) -> SparseMlaQuery:
    if model_type == int(ModelType.DSV4):
        qk_dim, v_dim, scale_fmt, record_bytes = (
            512,
            512,
            int(ScaleFormat.UE8M0_BYTE),
            584,
        )
    elif model_type == int(ModelType.GLM_NSA):
        qk_dim, v_dim, scale_fmt, record_bytes = (
            576,
            512,
            int(ScaleFormat.ARBITRARY_FP32),
            656,
        )
    elif model_type == int(ModelType.GLM_NEXT):
        qk_dim, v_dim, scale_fmt, record_bytes = (
            512,
            512,
            int(ScaleFormat.ARBITRARY_FP32),
            528,
        )
    else:
        qk_dim, v_dim, scale_fmt, record_bytes = (
            512,
            512,
            int(ScaleFormat.NVFP4_E4M3),
            528,
        )
    return SparseMlaQuery(
        mode=mode,
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=num_q_heads,
        qk_head_dim=qk_dim,
        v_head_dim=v_dim,
        max_q_rows=max_q_rows,
        max_width=max_width,
        page_size=64,
        model_type=model_type,
        head_major_output=False,
        scale_format=scale_fmt,
        cache_record_bytes=record_bytes,
        fp8_rope=False,
        latent_scale_per_token=False,
        has_attention_sink=False,
        cache_layout="paged",
        operation=operation,
        slot_dtype=None,
        prefill_mg_enabled=False,
        max_batch=max_q_rows,
        max_kv_rows=max_width,
        max_page_table_width=max_width,
        max_chunks_per_row=max_chunks_per_row,
        physical_block_size=64,
        physical_record_width=record_bytes,
        budget_max_splits=budget_max_splits,
        budget_max_partial_rows=budget_max_partial_rows,
        autotune_effort=effort,
    )


def test_contract_declares_compile_bound_knobs_and_schema() -> None:
    assert TUNING.component_id == "attention.sparse_mla"
    assert TUNING.config_fields == frozenset(
        {"num_splits", "dsv4_heads_per_block", "use_prefill_mg"}
    )
    assert [knob.name for knob in TUNING.knobs] == [
        "num_splits",
        "dsv4_heads_per_block",
        "use_prefill_mg",
    ]
    assert all(knob.binding is ParameterBinding.COMPILE for knob in TUNING.knobs)
    assert TUNING.parameters is not None
    # Pool-sizing fields stay out of the selection key.
    for pool_field in (
        "num_cache_blocks",
        "max_page_table_width",
        "max_physical_records",
    ):
        assert pool_field not in TUNING.query_fields


@pytest.mark.parametrize("device", ALL_DEVICES)
@pytest.mark.parametrize(
    ("model_type", "heads", "rows", "width", "max_chunks"),
    [
        (int(ModelType.DSV4), 32, 1, 2048, 64),
        (int(ModelType.DSV4), 32, 4, 2048, 64),
        (int(ModelType.DSV4), 32, 7, 640, 64),
        (int(ModelType.DSV4), 32, 13, 128, 64),
        (int(ModelType.DSV4), 32, 14, 640, 64),
        (int(ModelType.DSV4), 32, 1, 8320, 130),
        (int(ModelType.DSV4), 32, 4, 8384, 131),
        (int(ModelType.DSV4), 8, 4, 2048, 64),
        (int(ModelType.DSV4), 64, 2, 2048, 64),
        (int(ModelType.GLM_NSA), 8, 4, 2048, 64),
        (int(ModelType.GLM_NSA), 16, 4, 2048, 64),
        (int(ModelType.GLM_NEXT), 16, 1, 2048, 64),
        (int(ModelType.GLM_NEXT), 32, 4, 2048, 64),
        (int(ModelType.GLM_NEXT), 32, 16, 512, 64),
        (int(ModelType.DSV41), 16, 4, 512, 64),
    ],
)
def test_default_config_matches_kernel_heuristic_exactly(
    monkeypatch,
    device: DeviceIdentity | None,
    model_type: int,
    heads: int,
    rows: int,
    width: int,
    max_chunks: int,
) -> None:
    from b12x.attention._shared.mla.kernel import prepare_unified_decode_launch

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_DSV4_H16_NATIVE", raising=False)

    query = _decode_query(
        model_type=model_type,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        max_chunks_per_row=max_chunks,
    )
    default = TUNING.configure(query, device=device).default

    h16_eligible = (
        model_type == int(ModelType.DSV4)
        and heads % 16 == 0
        and ((width + 63) // 64) <= 130
    )
    if device is None:
        from b12x.attention._shared.mla.kernel import (
            _dsv4_h16_auto,
            plan_unified_decode_splits,
        )

        nc, ns, _ = plan_unified_decode_splits(
            topk=width,
            max_chunks=max_chunks,
            num_tokens=rows,
            h_blocks=max(1, heads // 8),
            sm_count=None,
        )
        assert default.num_splits == ns == 1
        if h16_eligible:
            expected_hpb = (
                16
                if _dsv4_h16_auto(
                    rows=rows,
                    heads=heads,
                    num_chunks=nc,
                    h8_num_splits=ns,
                    sm_count=None,
                )
                else 8
            )
            assert default.dsv4_heads_per_block == expected_hpb
        else:
            assert default.dsv4_heads_per_block is None
        return

    # Compare directly against prepare_unified_decode_launch on CPU tensors.
    q = torch.empty((rows, heads, query.qk_head_dim), dtype=torch.bfloat16)
    kv = torch.empty((1, 64, query.cache_record_bytes), dtype=torch.uint8)
    idx = torch.empty((rows, width), dtype=torch.int32)
    ws = SimpleNamespace(max_chunks_per_row=max_chunks)
    sm_count = device.sm_count

    unforced = prepare_unified_decode_launch(
        q_all=q,
        swa_k_cache=kv,
        swa_indices=idx,
        workspace=ws,
        swa_page_size=64,
        sm_count=sm_count,
        scale_format_override=query.scale_format,
        model_type_override=model_type,
        fp8_rope_override=False,
        latent_scale_per_token=False,
        controls=FrozenMapping(),
    )
    assert default.num_splits == unforced.num_splits
    if h16_eligible:
        expected_hpb = 16 if unforced.native_dsv4_h16 else 8
        assert default.dsv4_heads_per_block == expected_hpb
    else:
        assert default.dsv4_heads_per_block is None

    # Passing the default config back into prepare_unified_decode_launch
    # reproduces the identical launch plan.
    forced = prepare_unified_decode_launch(
        q_all=q,
        swa_k_cache=kv,
        swa_indices=idx,
        workspace=ws,
        swa_page_size=64,
        sm_count=sm_count,
        forced_num_splits=default.num_splits,
        dsv4_heads_per_block=default.dsv4_heads_per_block,
        scale_format_override=query.scale_format,
        model_type_override=model_type,
        fp8_rope_override=False,
        latent_scale_per_token=False,
        controls=FrozenMapping(),
    )
    assert forced.num_splits == unforced.num_splits
    assert forced.native_dsv4_h16 == unforced.native_dsv4_h16
    assert forced.native_dsv4_h8 == unforced.native_dsv4_h8
    assert forced.hpb == unforced.hpb
    assert forced.direct_output == (default.num_splits == 1)


@pytest.mark.parametrize("device", ALL_DEVICES)
def test_effort_tiers_and_compact_default_ladder_across_architectures(
    device: DeviceIdentity | None,
) -> None:
    # 1. DSV4 H16-eligible: races both h8 and h16 with compact <= 8 total candidates.
    dsv4_q = _decode_query(
        model_type=int(ModelType.DSV4),
        num_q_heads=32,
        max_q_rows=4,
        max_width=2048,
        max_chunks_per_row=64,
        effort="default",
    )
    default_cfg = TUNING.configure(dsv4_q, device=device).default
    off_choices = [
        cfg for _, cfg in TUNING.choices(replace(dsv4_q, autotune_effort="off"), device)
    ]
    def_choices = [cfg for _, cfg in TUNING.choices(dsv4_q, device)]
    audit_choices = [
        cfg
        for _, cfg in TUNING.choices(replace(dsv4_q, autotune_effort="audit"), device)
    ]

    assert off_choices == [default_cfg]
    assert default_cfg in def_choices
    assert 2 <= len(def_choices) <= 8
    assert {cfg.dsv4_heads_per_block for cfg in def_choices} == {8, 16}
    for hpb in (8, 16):
        hpb_splits = {
            cfg.num_splits for cfg in def_choices if cfg.dsv4_heads_per_block == hpb
        }
        assert 1 <= len(hpb_splits) <= 4
        assert 1 in hpb_splits
    assert len(audit_choices) == 32 * 2
    assert set(def_choices) < set(audit_choices)
    for cfg in audit_choices:
        TUNING.validate_config(dsv4_q, cfg, device)

    # 2. GLM_NEXT (h16 ineligible): singleton dsv4_heads_per_block=None, <= 5 splits.
    glm_q = _decode_query(
        model_type=int(ModelType.GLM_NEXT),
        num_q_heads=32,
        max_q_rows=4,
        max_width=2048,
        max_chunks_per_row=64,
        effort="default",
    )
    glm_default = TUNING.configure(glm_q, device=device).default
    glm_off = [
        cfg for _, cfg in TUNING.choices(replace(glm_q, autotune_effort="off"), device)
    ]
    glm_def = [cfg for _, cfg in TUNING.choices(glm_q, device)]
    glm_audit = [
        cfg
        for _, cfg in TUNING.choices(replace(glm_q, autotune_effort="audit"), device)
    ]

    assert glm_off == [glm_default]
    assert glm_default in glm_def
    assert 2 <= len(glm_def) <= 5
    assert {cfg.dsv4_heads_per_block for cfg in glm_def} == {None}
    assert 1 in {cfg.num_splits for cfg in glm_def}
    assert 32 in {cfg.num_splits for cfg in glm_def}
    assert len(glm_audit) == 32
    assert set(glm_def) < set(glm_audit)


def test_sm121_40_44_48_and_green_context_get_tailored_defaults_and_candidates() -> (
    None
):
    # Batch=4, heads=32 -> GLM_NEXT h_blocks=2 -> per_token_head=8, 32 chunks.
    # Different SM counts yield distinct wave-fit heuristic anchors, and all
    # remain inside each target device compact <= 5 default search ladder.
    glm_q = _decode_query(
        model_type=int(ModelType.GLM_NEXT),
        num_q_heads=32,
        max_q_rows=4,
        max_width=2048,
        max_chunks_per_row=64,
    )
    devices = (
        SM121_GC32,
        SM121_40,
        SM121_44,
        SM121_48,
        SM103_148,
        SM120_170,
        SM120_188,
    )
    defaults = {
        dev: TUNING.configure(glm_q, device=dev).default.num_splits for dev in devices
    }
    assert defaults[SM121_GC32] == 4
    assert defaults[SM121_40] == 5
    assert defaults[SM121_44] == 11
    assert defaults[SM121_48] == 6
    assert defaults[SM120_188] == 16
    for dev in devices:
        choices = [cfg for _, cfg in TUNING.choices(glm_q, dev)]
        assert len(choices) <= 5
        assert TUNING.configure(glm_q, device=dev).default in choices


@pytest.mark.parametrize(
    ("label", "query"),
    [
        (
            "extend",
            _decode_query(mode="extend", model_type=int(ModelType.DSV4)),
        ),
        (
            "verify",
            _decode_query(mode="verify", model_type=int(ModelType.GLM_NEXT)),
        ),
        (
            "draft_extend",
            _decode_query(mode="draft_extend", model_type=int(ModelType.GLM_NSA)),
        ),
        (
            "cache_writer",
            _decode_query(
                mode="writer",
                operation="cache_writer",
                model_type=int(ModelType.GLM_NEXT),
                num_q_heads=0,
                max_width=0,
            ),
        ),
        (
            "pooled_selection",
            _decode_query(
                mode="selection",
                operation="pooled_selection",
                model_type=None,
                num_q_heads=0,
                max_width=2051,
            ),
        ),
        (
            "strided_attention",
            _decode_query(
                mode="decode",
                operation="strided_attention",
                model_type=None,
                num_q_heads=16,
                max_width=2048,
            ),
        ),
    ],
)
def test_non_decode_attention_operations_are_singleton(
    label: str, query: SparseMlaQuery
) -> None:
    expected = SparseMlaConfig(num_splits=None, dsv4_heads_per_block=None)
    for effort in ("off", "default", "audit"):
        q = replace(query, autotune_effort=effort)
        assert TUNING.configure(q, device=SM121_48).default == expected
        assert [cfg for _, cfg in TUNING.choices(q, SM121_48)] == [expected]
    with pytest.raises(ValueError, match="non-decode"):
        TUNING.validate_config(
            query, SparseMlaConfig(num_splits=1, dsv4_heads_per_block=None), SM121_48
        )


def test_dsv4_h16_legality_boundaries() -> None:
    # Legal: DSV4, heads % 16 == 0, num_chunks <= 130 (8320 tokens).
    legal = _decode_query(
        model_type=int(ModelType.DSV4),
        num_q_heads=32,
        max_width=8320,
        max_chunks_per_row=130,
    )
    assert {cfg.dsv4_heads_per_block for _, cfg in TUNING.choices(legal, SM121_48)} == {
        8,
        16,
    }

    # Illegal: heads=8 (not divisible by 16).
    odd_heads = _decode_query(
        model_type=int(ModelType.DSV4),
        num_q_heads=8,
        max_width=2048,
        max_chunks_per_row=64,
    )
    assert {
        cfg.dsv4_heads_per_block for _, cfg in TUNING.choices(odd_heads, SM121_48)
    } == {None}

    # Illegal: 131 chunks (8384 tokens > _DSV4_H8_MAX_CHUNKS=130).
    too_wide = _decode_query(
        model_type=int(ModelType.DSV4),
        num_q_heads=32,
        max_width=8384,
        max_chunks_per_row=131,
    )
    assert {
        cfg.dsv4_heads_per_block for _, cfg in TUNING.choices(too_wide, SM121_48)
    } == {None}


@pytest.mark.parametrize(
    ("max_width", "max_chunks_per_row", "expected_cap"),
    [
        (2048, 6, 6),
        (2048, 8, 8),
        (2048, 64, 32),  # capped by num_chunks = ceil(2048 / 64) = 32
        (64, 64, 1),  # single chunk -> direct output only
        (512, 0, 8),  # max_chunks_per_row=0 defers to num_chunks
    ],
)
def test_scratch_and_chunk_capacity_caps_default_and_choices(
    max_width: int,
    max_chunks_per_row: int,
    expected_cap: int,
) -> None:
    query = _decode_query(
        model_type=int(ModelType.GLM_NEXT),
        num_q_heads=16,
        max_q_rows=4,
        max_width=max_width,
        max_chunks_per_row=max_chunks_per_row,
    )
    default = TUNING.configure(query, device=SM120_188).default
    assert 1 <= default.num_splits <= expected_cap
    for effort in ("off", "default", "audit"):
        choices = [
            cfg
            for _, cfg in TUNING.choices(
                replace(query, autotune_effort=effort), SM120_188
            )
        ]
        assert max(cfg.num_splits for cfg in choices) <= expected_cap
    audit_splits = {
        cfg.num_splits
        for _, cfg in TUNING.choices(replace(query, autotune_effort="audit"), SM120_188)
    }
    assert audit_splits == set(range(1, expected_cap + 1))
    with pytest.raises(ValueError, match="exceeds capacity"):
        TUNING.validate_config(
            query,
            SparseMlaConfig(num_splits=expected_cap + 1, dsv4_heads_per_block=None),
            SM120_188,
        )


def test_invalid_configs_and_queries_are_rejected() -> None:
    dsv4_q = _decode_query(
        model_type=int(ModelType.DSV4),
        num_q_heads=32,
        max_width=512,
        max_chunks_per_row=8,
    )
    for bad_cfg in (
        SparseMlaConfig(num_splits=0, dsv4_heads_per_block=16),
        SparseMlaConfig(num_splits=-2, dsv4_heads_per_block=16),
        SparseMlaConfig(num_splits=None, dsv4_heads_per_block=16),
        SparseMlaConfig(num_splits=True, dsv4_heads_per_block=16),
        SparseMlaConfig(num_splits=9, dsv4_heads_per_block=16),
        SparseMlaConfig(num_splits=1, dsv4_heads_per_block=None),
        SparseMlaConfig(num_splits=1, dsv4_heads_per_block=4),
        SparseMlaConfig(num_splits=1, dsv4_heads_per_block=32),
        SparseMlaConfig(num_splits=1, dsv4_heads_per_block=True),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_config(dsv4_q, bad_cfg, SM121_48)

    glm_q = _decode_query(
        model_type=int(ModelType.GLM_NEXT),
        num_q_heads=32,
        max_width=512,
        max_chunks_per_row=8,
    )
    for bad_hpb in (8, 16):
        with pytest.raises(ValueError, match="only supported for DSV4"):
            TUNING.validate_config(
                glm_q,
                SparseMlaConfig(num_splits=1, dsv4_heads_per_block=bad_hpb),
                SM121_48,
            )

    with pytest.raises(TypeError):
        TUNING.validate_config(glm_q, {"num_splits": 1}, SM121_48)  # type: ignore[arg-type]

    for bad_q in (
        _decode_query(max_chunks_per_row=-1),
        _decode_query(max_chunks_per_row=True),
        replace(_decode_query(), forced_num_splits_env=0),
        replace(_decode_query(), forced_num_splits_env=-2),
        replace(_decode_query(), forced_num_splits_env=True),
        replace(_decode_query(), dsv4_h16_native_env=1),  # type: ignore[arg-type]
        replace(_decode_query(), glm_h8_native_env=1),  # type: ignore[arg-type]
        _decode_query(max_width=0),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_query(bad_q, SM121_48)


def test_from_config_roundtrip_and_rejects_legacy_backend() -> None:
    for cfg in (
        SparseMlaConfig(num_splits=4, dsv4_heads_per_block=16),
        SparseMlaConfig(num_splits=1, dsv4_heads_per_block=None),
        SparseMlaConfig(num_splits=None, dsv4_heads_per_block=None),
        SparseMlaConfig(
            num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=True
        ),
    ):
        encoded = FrozenMapping(TUNING.encode_config(cfg))
        assert SparseMlaConfig.from_config(encoded) == cfg

    # Legacy fixed-contract BackendConfig payloads are rejected cleanly.
    for legacy_backend in ("native", "triton"):
        with pytest.raises(ValueError, match="exact num_splits"):
            SparseMlaConfig.from_config(FrozenMapping({"backend": legacy_backend}))
    with pytest.raises(ValueError):
        SparseMlaConfig.from_config(FrozenMapping({"num_splits": 4}))
    with pytest.raises(ValueError):
        SparseMlaConfig.from_config(
            FrozenMapping(
                {
                    "num_splits": 4,
                    "dsv4_heads_per_block": 8,
                    "use_prefill_mg": False,
                    "extra": 1,
                }
            )
        )
    with pytest.raises(TypeError):
        SparseMlaConfig.from_config(
            FrozenMapping(
                {
                    "num_splits": True,
                    "dsv4_heads_per_block": None,
                    "use_prefill_mg": False,
                }
            )
        )
    with pytest.raises(TypeError):
        SparseMlaConfig.from_config(
            FrozenMapping(
                {
                    "num_splits": 4,
                    "dsv4_heads_per_block": "16",
                    "use_prefill_mg": False,
                }
            )
        )
    with pytest.raises(TypeError):
        SparseMlaConfig.from_config(
            FrozenMapping(
                {
                    "num_splits": None,
                    "dsv4_heads_per_block": None,
                    "use_prefill_mg": 1,
                }
            )
        )


def test_autotune_effort_capture_and_selection_key(monkeypatch) -> None:
    with autotune_effort("default"):
        q_default = _decode_query(effort="default")
    with autotune_effort("audit"):
        q_audit = _decode_query(effort="audit")
    assert TUNING.encode_query(q_default) != TUNING.encode_query(q_audit)

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=4,
        max_width=512,
        softmax_scale=512**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        model_type=ModelType.DSV4,
        mode="decode",
    )
    decl = sparse_mla.plan(caps)
    assert decl.query.autotune_effort == "off"
    assert len(list(TUNING.choices(decl.query, SM121_48))) == 1

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError, match="B12X_AUTOTUNE_EFFORT"):
        sparse_mla.plan(caps)


def test_env_num_splits_and_dsv4_h16_overrides_take_effect_on_prepared_decode(
    monkeypatch,
) -> None:
    from b12x.attention._shared.mla.kernel import prepare_unified_decode_launch

    dsv4_caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=4,
        max_width=2048,
        softmax_scale=512**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        model_type=ModelType.DSV4,
        mode="decode",
    )

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_DSV4_H16_NATIVE", raising=False)
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)

    base_decl = sparse_mla.plan(dsv4_caps)
    base_key = TUNING.encode_query(base_decl.query)
    base_default = TUNING.configure(base_decl.query, device=SM121_48).default
    assert base_default == SparseMlaConfig(num_splits=6, dsv4_heads_per_block=16)

    # Pin num_splits=1 via B12X_MLA_SM120_NUM_SPLITS=1 under autotune_effort="off" and "default".
    monkeypatch.setenv("B12X_MLA_SM120_NUM_SPLITS", "1")
    with autotune_effort("off"):
        off_decl = sparse_mla.plan(dsv4_caps)
    assert off_decl.query.forced_num_splits_env == 1
    assert TUNING.encode_query(off_decl.query) != base_key
    off_cfg = TUNING.configure(off_decl.query, device=SM121_48).default
    assert off_cfg.num_splits == 1
    assert [c for _, c in TUNING.choices(off_decl.query, SM121_48)] == [off_cfg]

    with autotune_effort("default"):
        splits_decl = sparse_mla.plan(dsv4_caps)
    splits_choices = [c for _, c in TUNING.choices(splits_decl.query, SM121_48)]
    assert {c.num_splits for c in splits_choices} == {1}
    assert {c.dsv4_heads_per_block for c in splits_choices} == {8, 16}

    # Pin DSV4 H8 via B12X_MLA_SM120_DSV4_H16_NATIVE=0 (with num_splits unset).
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.setenv("B12X_MLA_SM120_DSV4_H16_NATIVE", "0")
    h8_decl = sparse_mla.plan(dsv4_caps)
    assert h8_decl.query.dsv4_h16_native_env is False
    assert TUNING.encode_query(h8_decl.query) != base_key
    h8_default = TUNING.configure(h8_decl.query, device=SM121_48).default
    assert h8_default.dsv4_heads_per_block == 8
    h8_choices = [c for _, c in TUNING.choices(h8_decl.query, SM121_48)]
    assert {c.dsv4_heads_per_block for c in h8_choices} == {8}
    assert 2 <= len(h8_choices) <= 5
    assert h8_default in h8_choices

    # Matches prepare_unified_decode_launch under the same env vars.
    q = torch.empty((4, 32, 512), dtype=torch.bfloat16)
    kv = torch.empty((1, 64, 584), dtype=torch.uint8)
    idx = torch.empty((4, 2048), dtype=torch.int32)
    ws = SimpleNamespace(max_chunks_per_row=64)
    unforced = prepare_unified_decode_launch(
        q_all=q,
        swa_k_cache=kv,
        swa_indices=idx,
        workspace=ws,
        swa_page_size=64,
        sm_count=48,
        scale_format_override=int(ScaleFormat.UE8M0_BYTE),
        model_type_override=int(ModelType.DSV4),
        fp8_rope_override=False,
        latent_scale_per_token=False,
        controls=FrozenMapping(),
    )
    assert h8_default.num_splits == unforced.num_splits
    assert unforced.native_dsv4_h8 is True
    assert unforced.native_dsv4_h16 is False

    # Pin BOTH env vars -> singleton across off/default/audit, distinct selection key.
    monkeypatch.setenv("B12X_MLA_SM120_NUM_SPLITS", "1")
    monkeypatch.setenv("B12X_MLA_SM120_DSV4_H16_NATIVE", "1")
    both_decl = sparse_mla.plan(dsv4_caps)
    assert TUNING.encode_query(both_decl.query) != TUNING.encode_query(h8_decl.query)
    expected_both = SparseMlaConfig(num_splits=1, dsv4_heads_per_block=16)
    for effort in ("off", "default", "audit"):
        q_eff = replace(both_decl.query, autotune_effort=effort)
        assert TUNING.configure(q_eff, device=SM121_48).default == expected_both
        assert [c for _, c in TUNING.choices(q_eff, SM121_48)] == [expected_both]

    # Explicit override= still takes precedence over env vars.
    explicit = SparseMlaConfig(num_splits=4, dsv4_heads_per_block=8)
    assert (
        TUNING.configure(both_decl.query, device=SM121_48, override=explicit).pinned
        == explicit
    )

    # Env override exceeding capacity is clamped to capacity cleanly.
    monkeypatch.setenv("B12X_MLA_SM120_NUM_SPLITS", "999")
    clamped_decl = sparse_mla.plan(dsv4_caps)
    assert (
        TUNING.configure(clamped_decl.query, device=SM121_48).default.num_splits == 32
    )

    # Non-decode extend ignores decode env vars cleanly.
    extend_decl = sparse_mla.plan(replace(dsv4_caps, mode="extend"))
    assert extend_decl.query.forced_num_splits_env is None
    assert extend_decl.query.dsv4_h16_native_env is None
    assert TUNING.configure(extend_decl.query, device=SM121_48).default == (
        SparseMlaConfig(num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=True)
    )


def test_dsv4_h16_native_env_gated_on_h16_eligibility(monkeypatch) -> None:
    ineligible_caps = [
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=256**-0.5,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            model_type=ModelType.GLM_NEXT,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=528,
            mode="decode",
        ),
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=576**-0.5,
            kv_dtype=torch.uint8,
            head_dim=576,
            v_head_dim=512,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            mode="decode",
        ),
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=512**-0.5,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            model_type=ModelType.DSV4,
            mode="decode",
        ),
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=4,
            max_width=8384,  # 131 chunks > DSV4_H8_MAX_CHUNKS (130)
            softmax_scale=512**-0.5,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            model_type=ModelType.DSV4,
            mode="decode",
        ),
    ]
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    for caps in ineligible_caps:
        monkeypatch.delenv("B12X_MLA_SM120_DSV4_H16_NATIVE", raising=False)
        q_unset = sparse_mla.plan(caps).query
        monkeypatch.setenv("B12X_MLA_SM120_DSV4_H16_NATIVE", "0")
        q_off = sparse_mla.plan(caps).query
        monkeypatch.setenv("B12X_MLA_SM120_DSV4_H16_NATIVE", "1")
        q_on = sparse_mla.plan(caps).query
        assert q_unset.dsv4_h16_native_env is None
        assert q_off.dsv4_h16_native_env is None
        assert q_on.dsv4_h16_native_env is None
        assert TUNING.encode_query(q_unset) == TUNING.encode_query(q_off)
        assert TUNING.encode_query(q_unset) == TUNING.encode_query(q_on)


def test_glm_h8_native_env_keying_and_compile_job_isolation(monkeypatch) -> None:
    from b12x.attention._shared.mla.kernel import prepare_unified_decode_launch

    glm_h8_caps = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=8,
        max_q_rows=4,
        max_width=2048,
        softmax_scale=576**-0.5,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        mode="decode",
    )
    detected = DetectedDevice(0, SM121_48)
    cfg = SparseMlaConfig(num_splits=4, dsv4_heads_per_block=None)

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_GLM_H8_NATIVE", raising=False)
    decl_default = sparse_mla.plan(glm_h8_caps)
    monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "1")
    decl_on = sparse_mla.plan(glm_h8_caps)
    monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "0")
    decl_off = sparse_mla.plan(glm_h8_caps)

    assert decl_default.query.glm_h8_native_env is True
    assert decl_on.query.glm_h8_native_env is True
    assert decl_off.query.glm_h8_native_env is False
    assert TUNING.encode_query(decl_default.query) == TUNING.encode_query(decl_on.query)
    assert TUNING.encode_query(decl_on.query) != TUNING.encode_query(decl_off.query)

    (job_on,) = decl_on._compile_jobs(cfg, detected)
    (job_off,) = decl_off._compile_jobs(cfg, detected)
    assert job_on != job_off
    assert pickle.dumps(job_on) != pickle.dumps(job_off)
    assert job_on.args[-4:] == (4, None, True, False)
    assert job_off.args[-4:] == (4, None, False, False)

    # prepare_unified_decode_launch respects explicit native_glm_h8_override
    # regardless of current environment variable state.
    q = torch.empty((4, 8, 576), dtype=torch.bfloat16)
    kv = torch.empty((1, 64, glm_h8_caps.cache_record_bytes), dtype=torch.uint8)
    idx = torch.empty((4, 2048), dtype=torch.int32)
    ws = SimpleNamespace(max_chunks_per_row=64)

    monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "1")
    launch_forced_off = prepare_unified_decode_launch(
        q_all=q,
        swa_k_cache=kv,
        swa_indices=idx,
        workspace=ws,
        swa_page_size=64,
        sm_count=48,
        forced_num_splits=4,
        scale_format_override=int(ScaleFormat.ARBITRARY_FP32),
        model_type_override=int(ModelType.GLM_NSA),
        fp8_rope_override=False,
        latent_scale_per_token=False,
        controls=FrozenMapping(),
        native_glm_h8_override=False,
    )
    assert launch_forced_off.native_glm_h8 is False

    monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "0")
    launch_forced_on = prepare_unified_decode_launch(
        q_all=q,
        swa_k_cache=kv,
        swa_indices=idx,
        workspace=ws,
        swa_page_size=64,
        sm_count=48,
        forced_num_splits=4,
        scale_format_override=int(ScaleFormat.ARBITRARY_FP32),
        model_type_override=int(ModelType.GLM_NSA),
        fp8_rope_override=False,
        latent_scale_per_token=False,
        controls=FrozenMapping(),
        native_glm_h8_override=True,
    )
    assert launch_forced_on.native_glm_h8 is True

    # Invalid native_glm_h8_override=True on non-H8 / non-GLM shapes raises.
    q_h16 = torch.empty((4, 16, 576), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="native_glm_h8_override=True"):
        prepare_unified_decode_launch(
            q_all=q_h16,
            swa_k_cache=kv,
            swa_indices=idx,
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            forced_num_splits=4,
            scale_format_override=int(ScaleFormat.ARBITRARY_FP32),
            model_type_override=int(ModelType.GLM_NSA),
            fp8_rope_override=False,
            latent_scale_per_token=False,
            controls=FrozenMapping(),
            native_glm_h8_override=True,
        )

    # Ineligible shapes ignore B12X_MLA_SM120_GLM_H8_NATIVE (query field is None
    # and selection keys / CompileJobs remain invariant).
    ineligible = [
        sparse_mla.Caps(
            device="cuda:0",
            num_q_heads=32,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=512**-0.5,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            model_type=ModelType.DSV4,
            mode="decode",
        ),
        sparse_mla.Caps(
            device="cuda:0",
            num_q_heads=16,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=576**-0.5,
            kv_dtype=torch.uint8,
            head_dim=576,
            v_head_dim=512,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            mode="decode",
        ),
        sparse_mla.Caps(
            device="cuda:0",
            num_q_heads=8,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=576**-0.5,
            kv_dtype=torch.uint8,
            head_dim=576,
            v_head_dim=512,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.NVFP4_E4M3,
            mode="decode",
        ),
        replace(glm_h8_caps, mode="extend"),
    ]
    for caps in ineligible:
        monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "1")
        d1 = sparse_mla.plan(caps)
        monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "0")
        d0 = sparse_mla.plan(caps)
        assert d1.query.glm_h8_native_env is None
        assert d0.query.glm_h8_native_env is None
        assert TUNING.encode_query(d1.query) == TUNING.encode_query(d0.query)
        cfg_i = TUNING.configure(d1.query, device=SM121_48).default
        assert d1._compile_jobs(cfg_i, detected) == d0._compile_jobs(cfg_i, detected)


def test_tuning_import_is_host_only_without_cutlass_and_clean_fingerprint() -> None:
    import ast
    import os
    import subprocess
    import sys
    from pathlib import Path

    import b12x.attention._shared.mla.decode_policy as decode_policy
    import b12x.attention.sparse_mla._tuning as sparse_tuning

    # Static AST guard: _tuning.py and decode_policy.py must not import CuTe/CUDA/torch.
    forbidden_roots = {
        "cutlass",
        "cuda",
        "torch",
        "kernel",
        "api",
        "compressed_api",
        "merge",
        "prefill",
    }
    for mod_obj in (sparse_tuning, decode_policy):
        tree = ast.parse(Path(mod_obj.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod.split(".")[0] not in forbidden_roots
                for alias in node.names:
                    assert alias.name not in forbidden_roots

    # Fresh-subprocess guard: block cutlass and cuda entirely and assert
    # importing b12x.attention.sparse_mla._tuning pulls in none of torch/cutlass/cuda
    # or _shared.mla runtime/kernel modules, and SourceDependencies closure stays clean.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "class _BlockGpu:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root in ('cutlass', 'cuda'):\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockGpu())\n"
        "import b12x.preparation\n"
        "before = set(sys.modules)\n"
        "import b12x.attention.sparse_mla._tuning as t\n"
        "added = sorted(set(sys.modules) - before)\n"
        "from b12x._lib.source_dependencies import SourceDependencies\n"
        "from b12x.preparation import DeviceIdentity\n"
        "bad_prefixes = (\n"
        "    'cutlass', 'cuda', 'torch',\n"
        "    'b12x.attention._shared.mla.api',\n"
        "    'b12x.attention._shared.mla.compressed_api',\n"
        "    'b12x.attention._shared.mla.compressed_config',\n"
        "    'b12x.attention._shared.mla.merge',\n"
        "    'b12x.attention._shared.mla.prefill',\n"
        "    'b12x.attention._shared.mla.kernel',\n"
        ")\n"
        "loaded_bad = [\n"
        "    m for m in added\n"
        "    if m in bad_prefixes or any(m.startswith(p + '.') for p in bad_prefixes)\n"
        "]\n"
        "assert not loaded_bad, f'unexpected runtime imports: {loaded_bad}'\n"
        "sm121 = DeviceIdentity('nvidia', (12, 1), 48, 'GB10-48SM')\n"
        "q = t.SparseMlaQuery(\n"
        "    mode='decode', dtype='bfloat16', kv_dtype='uint8', num_q_heads=32,\n"
        "    qk_head_dim=512, v_head_dim=512, max_q_rows=4, max_width=2048,\n"
        "    page_size=64, model_type=0, head_major_output=False, scale_format=0,\n"
        "    cache_record_bytes=584, fp8_rope=False, latent_scale_per_token=False,\n"
        "    has_attention_sink=False, cache_layout='paged', operation='attention',\n"
        "    slot_dtype=None, prefill_mg_enabled=True, max_chunks_per_row=64,\n"
        ")\n"
        "assert t.TUNING.default_config(q, sm121) == t.SparseMlaConfig(\n"
        "    num_splits=6, dsv4_heads_per_block=16\n"
        ")\n"
        "assert t.TUNING.source_fingerprint\n"
        "b12x_root = Path(t.__file__).resolve().parents[2]\n"
        "closure = SourceDependencies(b12x_root).closure(\n"
        "    'b12x.attention.sparse_mla._tuning', Path(t.__file__)\n"
        ")\n"
        "forbidden_closure = {\n"
        "    'b12x.attention._shared.mla.api',\n"
        "    'b12x.attention._shared.mla.compressed_api',\n"
        "    'b12x.attention._shared.mla.compressed_config',\n"
        "    'b12x.attention._shared.mla.merge',\n"
        "    'b12x.attention._shared.mla.prefill',\n"
        "    'b12x.attention._shared.mla.kernel',\n"
        "    'b12x.attention._shared.mla.decode_math',\n"
        "    'b12x.attention._shared.mla.reference',\n"
        "}\n"
        "leaked = sorted(forbidden_closure.intersection(closure))\n"
        "assert not leaked, f'closure leaked runtime modules: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"host-only import failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    # Lazy __getattr__ / __dir__ on _shared.mla still preserves public exports.
    import b12x.attention._shared.mla as shared_mla

    assert "sparse_mla_decode_forward" in dir(shared_mla)
    assert callable(shared_mla.clear_mla_caches)
    with pytest.raises(AttributeError):
        _ = shared_mla.nonexistent_mla_export


def test_compile_jobs_pdl_key_and_offline_pickle_safety(monkeypatch) -> None:
    import b12x._lib.utils.pdl as pdl_utils

    caps = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=32,
        max_q_rows=4,
        max_width=512,
        softmax_scale=512**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        model_type=ModelType.DSV4,
        mode="decode",
    )
    decl = sparse_mla.plan(caps)
    detected = DetectedDevice(0, SM121_44)
    cfg_a = SparseMlaConfig(num_splits=2, dsv4_heads_per_block=8)
    cfg_b = SparseMlaConfig(num_splits=4, dsv4_heads_per_block=16)

    (job_a,) = decl._compile_jobs(cfg_a, detected)
    (job_b,) = decl._compile_jobs(cfg_b, detected)
    assert job_a != job_b
    assert job_a.args[-4:] == (2, 8, None, False)
    assert job_b.args[-4:] == (4, 16, None, False)
    assert pickle.loads(pickle.dumps(job_a)) == job_a
    assert decl._memory_requirements(cfg_a, detected) == decl._memory_requirements(
        cfg_b, detected
    )

    # _sparse_mla_pdl_key accepts both legacy 2-arg and 6-arg call shapes.
    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)
    monkeypatch.delenv("B12X_MLA_DECODE_PDL", raising=False)
    monkeypatch.delenv("B12X_MLA_MERGE_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert _sparse_mla_pdl_key(caps, 0) == _sparse_mla_pdl_key(caps, 0, True, 44, 4, 16)


def test_prepare_unified_decode_launch_rejects_illegal_dsv4_hpb() -> None:
    from b12x.attention._shared.mla.kernel import prepare_unified_decode_launch

    ws = SimpleNamespace(max_chunks_per_row=131)

    # GLM_NEXT rejects dsv4_heads_per_block.
    with pytest.raises(ValueError, match="requires ModelType.DSV4"):
        prepare_unified_decode_launch(
            q_all=torch.empty((2, 32, 512), dtype=torch.bfloat16),
            swa_k_cache=torch.empty((1, 64, 528), dtype=torch.uint8),
            swa_indices=torch.empty((2, 128), dtype=torch.int32),
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            model_type_override=int(ModelType.GLM_NEXT),
            scale_format_override=int(ScaleFormat.ARBITRARY_FP32),
            dsv4_heads_per_block=16,
        )

    # DSV4 heads=8 rejects dsv4_heads_per_block=16.
    with pytest.raises(ValueError, match="heads_per_block=16"):
        prepare_unified_decode_launch(
            q_all=torch.empty((2, 8, 512), dtype=torch.bfloat16),
            swa_k_cache=torch.empty((1, 64, 584), dtype=torch.uint8),
            swa_indices=torch.empty((2, 128), dtype=torch.int32),
            workspace=ws,
            swa_page_size=64,
            sm_count=48,
            model_type_override=int(ModelType.DSV4),
            scale_format_override=int(ScaleFormat.UE8M0_BYTE),
            dsv4_heads_per_block=16,
        )

    # DSV4 >130 chunks rejects both 8 and 16.
    for hpb in (8, 16):
        with pytest.raises(ValueError, match="total chunks"):
            prepare_unified_decode_launch(
                q_all=torch.empty((2, 32, 512), dtype=torch.bfloat16),
                swa_k_cache=torch.empty((1, 64, 584), dtype=torch.uint8),
                swa_indices=torch.empty((2, 8384), dtype=torch.int32),
                workspace=ws,
                swa_page_size=64,
                sm_count=48,
                model_type_override=int(ModelType.DSV4),
                scale_format_override=int(ScaleFormat.UE8M0_BYTE),
                dsv4_heads_per_block=hpb,
            )


def test_pooled_selection_compile_payload_preserves_pool_dims() -> None:
    decl = sparse_mla.plan_pooled_selection(
        device="cuda:0",
        max_rows=16,
        page_size=64,
        max_page_table_width=32,
        num_cache_blocks=128,
        pool_size=4,
        pool_topk=512,
    )
    detected = DetectedDevice(0, SM121_48)
    cfg = SparseMlaConfig(num_splits=None, dsv4_heads_per_block=None)
    (job,) = decl._compile_jobs(cfg, detected)
    payload = job.args[0]
    assert payload["num_cache_blocks"] == 128
    assert payload["max_page_table_width"] == 32
    assert "autotune_effort" not in payload
    # Selection key still excludes pool geometry.
    encoded = TUNING.encode_query(decl.query)
    assert "num_cache_blocks" not in encoded
    assert "max_page_table_width" not in encoded


def test_plan_benchmark_call_request_default_and_override() -> None:
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=4,
        max_width=512,
        softmax_scale=512**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NEXT,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=528,
        mode="decode",
    )
    decl = sparse_mla.plan(caps)
    assert decl._benchmark_call is not None

    noop = lambda _state: PreparedCall(run=lambda: None)
    custom = lambda _state: PreparedCall(run=lambda: None)
    default_req = decl.request(name="default-bench", prepare_call=noop)
    override_req = decl.request(
        name="custom-bench", prepare_call=noop, benchmark_call=custom
    )
    assert default_req.benchmark_call is decl._benchmark_call
    assert override_req.benchmark_call is custom


def test_plan_benchmark_call_shares_fixture_and_releases_on_close_or_gc() -> None:
    import gc
    import weakref

    from b12x.attention.sparse_mla._scratch import plan_sparse_mla_scratch

    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=16,
        max_q_rows=4,
        max_width=130,
        softmax_scale=256**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NEXT,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=528,
        has_attention_sink=True,
        mode="decode",
    )
    decl = sparse_mla.plan(caps)
    layout = plan_sparse_mla_scratch(caps)
    assert decl._benchmark_call is not None

    seen_runs: list[tuple[object, torch.Tensor, torch.Tensor | None]] = []
    seen_binds: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _FakeState:
        def __init__(self) -> None:
            self.caps = caps

        def scratch_specs(self):
            return layout.scratch_specs()

        def bind(self, **kwargs):
            seen_binds.append((kwargs["q"], kwargs["scratch"]))
            return layout.bind(**kwargs)

        def run(self, runtime, *, kv_cache, attention_sink=None):
            seen_runs.append((runtime, kv_cache, attention_sink))
            runtime.q.fill_(float("nan"))
            return runtime.scratch.output_buffer[: caps.max_q_rows, : caps.num_q_heads]

    fake_state = _FakeState()
    calls = [decl._benchmark_call(fake_state) for _ in range(3)]
    for call in calls:
        assert call.owners == ()
        assert call.produce is not None
        assert call.close is not None
        assert call.output is not None
        call.produce()
        call.invoke()
        assert call.output is not None

    rt0, kv0, sink0 = seen_runs[0]
    q0, scratch0 = seen_binds[0]
    assert torch.equal(
        rt0.nsa_cache_seqlens_int32,
        torch.full((4,), 130, dtype=torch.int32),
    )
    assert torch.equal(
        rt0.cache_seqlens_int32,
        torch.full((4,), 192, dtype=torch.int32),
    )
    assert torch.equal(
        rt0.selected_indices,
        torch.arange(130, dtype=torch.int32).unsqueeze(0).expand(4, 130),
    )
    assert kv0.shape == (3, 64, 528)
    assert kv0.count_nonzero().item() > 0
    assert sink0 is not None and sink0.shape == (16,) and torch.isfinite(sink0).all()

    # Subsequent produce() restores q from q_seed after in-place NaN mutation.
    assert rt0.q.isnan().all()
    calls[0].produce()
    assert torch.isfinite(rt0.q).all() and rt0.q.abs().max().item() > 0

    # All concurrent trials share the exact same underlying fixture tensors.
    for q_i, scratch_i in seen_binds[1:]:
        assert q_i is q0
        assert scratch_i is scratch0
    for rt_i, kv_i, sink_i in seen_runs[1:]:
        assert rt_i.q.untyped_storage().data_ptr() == rt0.q.untyped_storage().data_ptr()
        assert kv_i is kv0
        assert rt_i.selected_indices is rt0.selected_indices
        assert rt_i.nsa_cache_seqlens_int32 is rt0.nsa_cache_seqlens_int32
        assert (
            rt_i.scratch.shared_scratch.untyped_storage().data_ptr()
            == rt0.scratch.shared_scratch.untyped_storage().data_ptr()
        )
        assert sink_i is sink0

    out_refs = [weakref.ref(c.output) for c in calls]
    refs = [
        weakref.ref(t)
        for t in (
            q0,
            scratch0,
            kv0,
            rt0.selected_indices,
            rt0.cache_seqlens_int32,
            rt0.nsa_cache_seqlens_int32,
            sink0,
        )
    ]
    seen_runs.clear()
    seen_binds.clear()
    del call, q0, scratch0, q_i, scratch_i, rt0, kv0, sink0, rt_i, kv_i, sink_i

    # Closing trial 0 twice is idempotent and keeps the shared fixture alive for trials 1 and 2.
    calls[0].close()
    calls[0].close()
    assert calls[0].output is None
    assert calls[1].output is not None and calls[2].output is not None
    with pytest.raises(RuntimeError, match="closed"):
        calls[0].run()
    with pytest.raises(RuntimeError, match="closed"):
        calls[0].produce()
    gc.collect()
    assert out_refs[0]() is None
    assert all(ref() is not None for ref in refs)

    calls[1].produce()
    calls[1].invoke()
    out_refs[1] = weakref.ref(calls[1].output)
    seen_runs.clear()
    calls[1].close()
    assert calls[1].output is None
    gc.collect()
    assert out_refs[1]() is None
    assert all(ref() is not None for ref in refs)

    calls[2].close()
    calls[2].close()
    assert calls[2].output is None
    # Closing the final call releases the fixture and split-K scratch output even
    # while closed PreparedCall wrappers remain referenced (e.g. PreparationResult.benchmark_calls).
    gc.collect()
    assert all(ref() is None for ref in (*refs, *out_refs))
    del calls

    # Dropping an unclosed PreparedCall reclaims the fixture without a reference cycle.
    unclosed = decl._benchmark_call(fake_state)
    unclosed.produce()
    unclosed.invoke()
    q_u, scratch_u = seen_binds[-1]
    rt_u, kv_u, sink_u = seen_runs[-1]
    unclosed_refs = [
        weakref.ref(q_u),
        weakref.ref(scratch_u),
        weakref.ref(kv_u),
        weakref.ref(sink_u),
        weakref.ref(unclosed.output),
    ]
    seen_runs.clear()
    seen_binds.clear()
    del q_u, scratch_u, rt_u, kv_u, sink_u, unclosed
    assert all(ref() is None for ref in unclosed_refs)


@pytest.mark.parametrize(
    (
        "model_type",
        "scale_format",
        "head_dim",
        "record_bytes",
        "fp8_rope",
        "latent_scale_per_token",
        "has_attention_sink",
    ),
    [
        (
            int(ModelType.DSV4),
            int(ScaleFormat.UE8M0_BYTE),
            512,
            584,
            False,
            False,
            False,
        ),
        (
            int(ModelType.DSV41),
            int(ScaleFormat.NVFP4_E4M3),
            512,
            528,
            False,
            False,
            False,
        ),
        (
            int(ModelType.GLM_NSA),
            int(ScaleFormat.ARBITRARY_FP32),
            576,
            656,
            False,
            False,
            False,
        ),
        (
            int(ModelType.GLM_NSA),
            int(ScaleFormat.NVFP4_E4M3),
            576,
            432,
            False,
            False,
            False,
        ),
        (
            int(ModelType.GLM_NSA),
            int(ScaleFormat.NVFP4_E4M3),
            576,
            368,
            True,
            False,
            False,
        ),
        (
            int(ModelType.GLM_NSA),
            int(ScaleFormat.NVFP4_E4M3),
            576,
            368,
            True,
            True,
            False,
        ),
        (
            int(ModelType.GLM_NEXT),
            int(ScaleFormat.ARBITRARY_FP32),
            512,
            528,
            False,
            False,
            True,
        ),
        (
            int(ModelType.GLM_NEXT),
            int(ScaleFormat.NVFP4_E4M3),
            512,
            304,
            False,
            True,
            False,
        ),
    ],
)
def test_plan_benchmark_call_valid_packed_fixtures_all_formats(
    model_type: int,
    scale_format: int,
    head_dim: int,
    record_bytes: int,
    fp8_rope: bool,
    latent_scale_per_token: bool,
    has_attention_sink: bool,
) -> None:
    from b12x.attention.sparse_mla._scratch import plan_sparse_mla_scratch

    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=16,
        max_q_rows=2,
        max_width=130,
        softmax_scale=head_dim**-0.5,
        kv_dtype=torch.uint8,
        head_dim=head_dim,
        v_head_dim=512,
        page_size=64,
        model_type=model_type,
        scale_format=scale_format,
        cache_record_bytes=record_bytes,
        fp8_rope=fp8_rope,
        latent_scale_per_token=latent_scale_per_token,
        has_attention_sink=has_attention_sink,
        mode="decode",
    )
    decl = sparse_mla.plan(caps)
    layout = plan_sparse_mla_scratch(caps)
    captured = {}

    class _FakeState:
        def __init__(self) -> None:
            self.caps = caps

        def scratch_specs(self):
            return layout.scratch_specs()

        def bind(self, **kwargs):
            return layout.bind(**kwargs)

        def run(self, runtime, *, kv_cache, attention_sink=None):
            captured["runtime"] = runtime
            captured["kv_cache"] = kv_cache
            captured["attention_sink"] = attention_sink
            return runtime.scratch.output_buffer[: caps.max_q_rows, : caps.num_q_heads]

    call = decl._benchmark_call(_FakeState())
    try:
        call.produce()
        call.invoke()
        rt = captured["runtime"]
        kv = captured["kv_cache"]
        assert kv.shape == (3, 64, record_bytes)
        assert kv.dtype == torch.uint8
        assert kv.count_nonzero().item() > 0
        assert torch.isfinite(rt.q.float()).all() and rt.q.abs().max().item() > 0
        assert (rt.nsa_cache_seqlens_int32 == 130).all()
        assert (rt.cache_seqlens_int32 == 192).all()
        assert (rt.selected_indices >= 0).all() and (rt.selected_indices < 192).all()
        assert (captured["attention_sink"] is not None) == has_attention_sink
        if scale_format == int(ScaleFormat.NVFP4_E4M3) and model_type != int(
            ModelType.DSV41
        ):
            traits = caps.cache_traits
            assert traits is not None
            nope_bytes = int(traits.d_nope) // 2
            scale_end = int(traits.kv_smem_stride)
            flat = kv.reshape(-1, record_bytes)
            scales = (
                flat[:, nope_bytes:scale_end]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .float()
            )
            assert torch.isfinite(scales).all() and (scales > 0).all()
            lscale_bytes = flat[
                :, NVFP4_LATENT_SCALE_OFFSET : NVFP4_LATENT_SCALE_OFFSET + 4
            ]
            if latent_scale_per_token:
                lscale = lscale_bytes.contiguous().view(torch.float32)
                assert torch.isfinite(lscale).all() and (lscale > 0).all()
            else:
                assert lscale_bytes.count_nonzero().item() == 0
            if int(traits.rope_scale_offset) >= 0:
                rscale_start = int(traits.rope_scale_offset)
                rscale = (
                    flat[:, rscale_start : rscale_start + 4]
                    .contiguous()
                    .view(torch.float32)
                )
                assert torch.isfinite(rscale).all() and (rscale > 0).all()
            else:
                assert flat[:, scale_end : scale_end + 4].count_nonzero().item() == 0
            if int(traits.rope_payload_bytes) > 0:
                rope_start = int(traits.rope_gmem_offset)
                rope_end = rope_start + int(traits.rope_payload_bytes)
                assert flat[:, rope_start:rope_end].count_nonzero().item() > 0
    finally:
        call.close()
        assert call.output is None


def test_dual_bank_decode_tuning_contract_and_env_isolation(monkeypatch) -> None:
    from b12x.attention._shared.mla.kernel import prepare_unified_decode_launch

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_DSV4_H16_NATIVE", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_GLM_H8_NATIVE", raising=False)
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)

    assert "max_extra_width" in TUNING.query_fields

    # Distinct max_extra_width values produce distinct selection keys even when
    # both share default max_chunks_per_row=64.
    caps_128 = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=16,
        max_q_rows=4,
        max_width=128,
        softmax_scale=576**-0.5,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=656,
        has_extra_cache=True,
        max_extra_width=128,
        extra_page_size=64,
        mode="decode",
    )
    caps_256 = replace(caps_128, max_extra_width=256)
    decl_128 = sparse_mla.plan(caps_128)
    decl_256 = sparse_mla.plan(caps_256)
    assert decl_128.query.operation == "dual_attention"
    assert decl_128.query.max_extra_width == 128
    assert decl_256.query.max_extra_width == 256
    assert TUNING.encode_query(decl_128.query) != TUNING.encode_query(decl_256.query)

    # Default config matches prepare_unified_decode_launch across devices and widths,
    # and default/audit efforts enumerate multi-split ladders.
    for heads, width, extra_width in ((16, 128, 128), (16, 2048, 128), (8, 2048, 128)):
        caps = replace(
            caps_128,
            num_q_heads=heads,
            max_width=width,
            max_extra_width=extra_width,
        )
        decl = sparse_mla.plan(caps)
        expected_chunks = (width + 63) // 64 + (extra_width + 63) // 64
        for dev in ALL_DEVICES:
            default = TUNING.configure(decl.query, device=dev).default
            assert (
                type(default.num_splits) is int
                and 1 <= default.num_splits <= expected_chunks
            )
            assert default.dsv4_heads_per_block is None
            off_choices = [
                cfg
                for _, cfg in TUNING.choices(
                    replace(decl.query, autotune_effort="off"), dev
                )
            ]
            def_choices = [cfg for _, cfg in TUNING.choices(decl.query, dev)]
            audit_choices = [
                cfg
                for _, cfg in TUNING.choices(
                    replace(decl.query, autotune_effort="audit"), dev
                )
            ]
            assert off_choices == [default]
            assert default in def_choices
            assert 2 <= len(def_choices) <= 5
            assert len(audit_choices) == expected_chunks
            assert {cfg.dsv4_heads_per_block for cfg in audit_choices} == {None}
            if dev is not None:
                q = torch.empty((4, heads, 576), dtype=torch.bfloat16)
                kv = torch.empty((1, 64, 656), dtype=torch.uint8)
                idx = torch.empty((4, width), dtype=torch.int32)
                extra_idx = torch.empty((4, extra_width), dtype=torch.int32)
                ws = SimpleNamespace(max_chunks_per_row=caps.max_chunks_per_row)
                unforced = prepare_unified_decode_launch(
                    q_all=q,
                    swa_k_cache=kv,
                    swa_indices=idx,
                    indexed_k_cache=kv,
                    indexed_indices=extra_idx,
                    indexed_page_size=64,
                    workspace=ws,
                    swa_page_size=64,
                    sm_count=dev.sm_count,
                    scale_format_override=int(ScaleFormat.ARBITRARY_FP32),
                    model_type_override=int(ModelType.GLM_NSA),
                    fp8_rope_override=False,
                    latent_scale_per_token=False,
                    controls=FrozenMapping(),
                )
                assert unforced.num_chunks == expected_chunks
                assert default.num_splits == unforced.num_splits

    # Explicit overrides work within combined chunk capacity and reject invalid splits/hpb.
    override = SparseMlaConfig(num_splits=4, dsv4_heads_per_block=None)
    assert (
        TUNING.configure(decl_128.query, device=SM120_188, override=override).pinned
        == override
    )
    with pytest.raises(ValueError, match="exceeds capacity"):
        TUNING.validate_config(
            decl_128.query,
            SparseMlaConfig(num_splits=5, dsv4_heads_per_block=None),
            SM120_188,
        )
    with pytest.raises(ValueError, match="only supported for DSV4"):
        TUNING.validate_config(
            decl_128.query,
            SparseMlaConfig(num_splits=2, dsv4_heads_per_block=8),
            SM120_188,
        )

    # B12X_MLA_SM120_NUM_SPLITS is captured in the query, keys selection, and lowers to
    # an explicit integer num_splits in CompileJob (never None behind compile_sparse_mla).
    detected = DetectedDevice(0, SM120_188)
    monkeypatch.setenv("B12X_MLA_SM120_NUM_SPLITS", "3")
    decl_env = sparse_mla.plan(caps_128)
    assert decl_env.query.forced_num_splits_env == 3
    assert TUNING.encode_query(decl_env.query) != TUNING.encode_query(decl_128.query)
    cfg_env = TUNING.configure(decl_env.query, device=SM120_188).default
    assert cfg_env == SparseMlaConfig(num_splits=3, dsv4_heads_per_block=None)
    assert [cfg for _, cfg in TUNING.choices(decl_env.query, SM120_188)] == [cfg_env]
    (job_env,) = decl_env._compile_jobs(cfg_env, detected)
    assert job_env.args[-4:] == (3, None, None, False)

    # Dual-bank GLM_NSA heads=8 captures B12X_MLA_SM120_GLM_H8_NATIVE in query and CompileJob.
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    caps_h8 = replace(caps_128, num_q_heads=8)
    monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "1")
    decl_h8_on = sparse_mla.plan(caps_h8)
    monkeypatch.setenv("B12X_MLA_SM120_GLM_H8_NATIVE", "0")
    decl_h8_off = sparse_mla.plan(caps_h8)
    assert decl_h8_on.query.glm_h8_native_env is True
    assert decl_h8_off.query.glm_h8_native_env is False
    assert TUNING.encode_query(decl_h8_on.query) != TUNING.encode_query(
        decl_h8_off.query
    )
    cfg_h8 = TUNING.configure(decl_h8_on.query, device=SM120_188).default
    (job_h8_on,) = decl_h8_on._compile_jobs(cfg_h8, detected)
    (job_h8_off,) = decl_h8_off._compile_jobs(cfg_h8, detected)
    assert job_h8_on.args[-4:] == (cfg_h8.num_splits, None, True, False)
    assert job_h8_off.args[-4:] == (cfg_h8.num_splits, None, False, False)

    # Dual-bank extend with heads=16 remains a non-decode singleton while distinguishing max_extra_width.
    extend_128 = sparse_mla.plan(replace(caps_128, mode="extend"))
    extend_256 = sparse_mla.plan(replace(caps_256, mode="extend"))
    assert TUNING.encode_query(extend_128.query) != TUNING.encode_query(
        extend_256.query
    )
    singleton = SparseMlaConfig(
        num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=True
    )
    assert TUNING.configure(extend_128.query, device=SM120_188).default == singleton
    assert [cfg for _, cfg in TUNING.choices(extend_128.query, SM120_188)] == [
        singleton
    ]

    # Invalid max_extra_width combinations are rejected.
    for bad_q in (
        replace(decl_128.query, max_extra_width=-1),
        replace(decl_128.query, max_extra_width=True),
        replace(decl_128.query, max_extra_width=0),
        replace(_decode_query(model_type=int(ModelType.GLM_NSA)), max_extra_width=128),
    ):
        with pytest.raises(ValueError, match="max_extra_width"):
            TUNING.validate_query(bad_q, SM120_188)


# ---------------------------------------------------------------------------
# GPU parity, CUDAGraph replay, and live PreparationSession(autotune=True)
# ---------------------------------------------------------------------------


def _make_dsv4_inputs(device: torch.device, *, rows: int, heads: int, width: int):
    from b12x.attention._shared.mla.compressed_reference import (
        compressed_sparse_mla_reference,
        pack_compressed_sparse_mla_kv_cache_reference,
    )

    page_size = 64
    cache_tokens = max(512, ((width + page_size - 1) // page_size) * page_size)
    gen = torch.Generator(device=device).manual_seed(20261221)
    k_nope = (
        torch.randn(
            (cache_tokens, 448), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    k_rope = (
        torch.randn(
            (cache_tokens, 64), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    kv_cache_flat = pack_compressed_sparse_mla_kv_cache_reference(
        k_nope, k_rope, page_size=page_size
    )
    kv_cache = (
        kv_cache_flat[:, : page_size * 584]
        .reshape(cache_tokens // page_size, page_size, 584)
        .contiguous()
    )
    q = (
        torch.randn(
            (rows, heads, 512), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    selected = torch.stack(
        [
            torch.randperm(cache_tokens, generator=gen, device=device)[:width]
            .sort()
            .values
            for _ in range(rows)
        ]
    ).to(torch.int32)
    cache_lens = torch.full((rows,), cache_tokens, dtype=torch.int32, device=device)
    active_lens = torch.full((rows,), width, dtype=torch.int32, device=device)
    sm_scale = 512**-0.5
    ref = compressed_sparse_mla_reference(
        q=q,
        swa_k_cache=kv_cache_flat,
        swa_indices=selected,
        swa_topk_lengths=active_lens,
        sm_scale=sm_scale,
        swa_page_size=page_size,
        cache_format="deepseek_v4",
    )
    return q, kv_cache, selected, cache_lens, active_lens, sm_scale, ref


def _make_glm_next_inputs(device: torch.device, *, rows: int, heads: int, width: int):
    from b12x.attention._shared.mla.reference import (
        pack_mla_kv_cache_reference,
        sparse_mla_reference,
    )

    page_size = 64
    cache_tokens = max(512, ((width + page_size - 1) // page_size) * page_size)
    gen = torch.Generator(device=device).manual_seed(20261222)
    k_nope = (
        torch.randn(
            (cache_tokens, 512), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    packed = pack_mla_kv_cache_reference(k_nope)
    kv_cache = packed.view(cache_tokens // page_size, page_size, 528).contiguous()
    q = (
        torch.randn(
            (rows, heads, 512), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    selected = torch.stack(
        [
            torch.randperm(cache_tokens, generator=gen, device=device)[:width]
            .sort()
            .values
            for _ in range(rows)
        ]
    ).to(torch.int32)
    cache_lens = torch.full((rows,), cache_tokens, dtype=torch.int32, device=device)
    active_lens = torch.full((rows,), width, dtype=torch.int32, device=device)
    sm_scale = 256**-0.5
    ref = sparse_mla_reference(
        q_all=q,
        kv_cache=packed,
        page_table_1=selected,
        active_token_counts=active_lens,
        sm_scale=sm_scale,
        v_head_dim=512,
    )
    return q, kv_cache, selected, cache_lens, active_lens, sm_scale, ref


def _assert_close_to_reference(out: torch.Tensor, ref: torch.Tensor) -> None:
    torch.cuda.synchronize(out.device)
    assert torch.isfinite(out.float()).all()
    cosine = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cosine > 0.995, f"cosine={cosine:.6f}"
    torch.testing.assert_close(
        out.float(), ref.to(out.dtype).float(), rtol=5e-2, atol=5e-2
    )


@pytest.mark.parametrize(
    ("num_splits", "dsv4_hpb"),
    [(1, 8), (4, 8), (1, 16), (4, 16)],
)
@torch.inference_mode()
def test_dsv4_decode_h8_h16_and_splits_parity_cuda(
    num_splits: int, dsv4_hpb: int
) -> None:
    device = require_b12x()
    rows, heads, width = 4, 32, 512
    q, kv_cache, selected, cache_lens, active_lens, sm_scale, ref = _make_dsv4_inputs(
        device, rows=rows, heads=heads, width=width
    )
    override = SparseMlaConfig(num_splits=num_splits, dsv4_heads_per_block=dsv4_hpb)
    decl = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=sm_scale,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.DSV4,
            scale_format=ScaleFormat.UE8M0_BYTE,
            cache_record_bytes=584,
            mode="decode",
        ),
        override=override,
    )
    (spec,) = decl.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    def prepare_call(st):
        rt = st.bind(
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_seqlens_int32=cache_lens,
            nsa_cache_seqlens_int32=active_lens,
        )
        st.prime(rt, kv_cache=kv_cache)
        return PreparedCall(run=lambda: st.run(rt, kv_cache=kv_cache))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (decl.request(name="dsv4-override", prepare_call=prepare_call),)
        )
        prepared_state = sparse_mla_state(decl, device=q.device)
        assert prepared_state.config == override
        assert prepared_state.prepared is not None
        assert prepared_state.prepared.num_splits == num_splits
        assert prepared_state.prepared.native_dsv4_h16 == (dsv4_hpb == 16)
        assert prepared_state.prepared.native_dsv4_h8 == (dsv4_hpb == 8)

        binding = sparse_mla.bind(
            decl,
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_lengths=cache_lens,
            selected_lengths=active_lens,
        )
        binding.runtime.scratch.output_buffer.fill_(float("nan"))
        out = sparse_mla.run(binding)
        _assert_close_to_reference(out, ref)


@pytest.mark.parametrize("num_splits", [1, 4])
@torch.inference_mode()
def test_glm_next_decode_splits_parity_and_cudagraph_cuda(num_splits: int) -> None:
    device = require_b12x()
    rows, heads, width = 4, 16, 512
    q, kv_cache, selected, cache_lens, active_lens, sm_scale, ref = (
        _make_glm_next_inputs(device, rows=rows, heads=heads, width=width)
    )
    override = SparseMlaConfig(num_splits=num_splits, dsv4_heads_per_block=None)
    decl = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=sm_scale,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NEXT,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=528,
            mode="decode",
        ),
        override=override,
    )
    (spec,) = decl.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    def prepare_call(st):
        rt = st.bind(
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_seqlens_int32=cache_lens,
            nsa_cache_seqlens_int32=active_lens,
        )
        st.prime(rt, kv_cache=kv_cache)
        return PreparedCall(run=lambda: st.run(rt, kv_cache=kv_cache))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (decl.request(name="glm-next-override", prepare_call=prepare_call),)
        )
        prepared_state = sparse_mla_state(decl, device=q.device)
        assert prepared_state.prepared is not None
        assert prepared_state.prepared.num_splits == num_splits
        assert prepared_state.prepared.direct_output == (num_splits == 1)

        binding = sparse_mla.bind(
            decl,
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_lengths=cache_lens,
            selected_lengths=active_lens,
        )
        output_copy = torch.full_like(ref, float("nan"), dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                res = sparse_mla.run(binding)
                output_copy.copy_(res)
            session.freeze()
            output_copy.fill_(float("nan"))
            graph.replay()
            _assert_close_to_reference(output_copy, ref)
        finally:
            graph.reset()


@pytest.mark.parametrize("recipe", ["dsv4", "glm_next"])
@torch.inference_mode()
def test_live_preparation_session_autotune_cuda(tmp_path, recipe: str) -> None:
    device = require_b12x()
    rows, width = 4, 512
    if recipe == "dsv4":
        heads = 32
        q, kv_cache, selected, cache_lens, active_lens, sm_scale, ref = (
            _make_dsv4_inputs(device, rows=rows, heads=heads, width=width)
        )
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=sm_scale,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.DSV4,
            scale_format=ScaleFormat.UE8M0_BYTE,
            cache_record_bytes=584,
            mode="decode",
        )
    else:
        heads = 16
        q, kv_cache, selected, cache_lens, active_lens, sm_scale, ref = (
            _make_glm_next_inputs(device, rows=rows, heads=heads, width=width)
        )
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=sm_scale,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NEXT,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=528,
            mode="decode",
        )

    decl = sparse_mla.plan(caps)
    (spec,) = decl.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    def make_call(st):
        cand_scratch = torch.empty(
            st.scratch_specs()[0].shape,
            dtype=st.scratch_specs()[0].dtype,
            device=device,
        )
        rt = st.bind(
            scratch=cand_scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_seqlens_int32=cache_lens,
            nsa_cache_seqlens_int32=active_lens,
        )
        st.prime(rt, kv_cache=kv_cache)
        return PreparedCall(
            run=lambda: st.run(rt, kv_cache=kv_cache),
            produce=lambda: None,
            owners=(cand_scratch, rt),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path,
        rounds=2,
    ) as session:
        session.prepare(
            (
                decl.request(
                    name=f"autotune-{recipe}",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        assert decl.selection.source == "tuned"
        assert isinstance(decl.selection.config, SparseMlaConfig)
        assert decl.selection.config.num_splits is not None
        if recipe == "dsv4":
            assert decl.selection.config.dsv4_heads_per_block in (8, 16)
        else:
            assert decl.selection.config.dsv4_heads_per_block is None

        binding = sparse_mla.bind(
            decl,
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_lengths=cache_lens,
            selected_lengths=active_lens,
        )
        binding.runtime.scratch.output_buffer.fill_(float("nan"))
        out = sparse_mla.run(binding)
        _assert_close_to_reference(out, ref)


@pytest.mark.parametrize(
    "recipe",
    [
        "dsv4",
        "dsv41",
        "glm_next_fp8",
        "glm_next_nvfp4",
        "glm_nsa_fp8",
        "glm_nsa_nvfp4_bf16_rope",
        "glm_nsa_nvfp4_fp8_rope",
    ],
)
@torch.inference_mode()
def test_live_preparation_session_autotune_default_benchmark_call_cuda(
    tmp_path, recipe: str
) -> None:
    """Omitting benchmark_call uses Plan._benchmark_call with non-zero lengths, never zeroed prepare_call."""
    import weakref

    device = require_b12x()
    rows, width = 2, 512
    ref_inputs = None
    if recipe == "dsv4":
        heads, head_dim, record_bytes = 32, 512, 584
        ref_inputs = _make_dsv4_inputs(device, rows=rows, heads=heads, width=width)
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=512**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.DSV4,
            scale_format=ScaleFormat.UE8M0_BYTE,
            cache_record_bytes=record_bytes,
            mode="decode",
        )
    elif recipe == "dsv41":
        heads, head_dim, record_bytes = 16, 512, 528
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=512**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.DSV41,
            scale_format=ScaleFormat.NVFP4_E4M3,
            cache_record_bytes=record_bytes,
            fp8_rope=False,
            mode="decode",
        )
    elif recipe == "glm_next_fp8":
        heads, head_dim, record_bytes = 16, 512, 528
        ref_inputs = _make_glm_next_inputs(device, rows=rows, heads=heads, width=width)
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=256**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NEXT,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=record_bytes,
            mode="decode",
        )
    elif recipe == "glm_next_nvfp4":
        heads, head_dim, record_bytes = 16, 512, 304
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=256**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NEXT,
            scale_format=ScaleFormat.NVFP4_E4M3,
            cache_record_bytes=record_bytes,
            latent_scale_per_token=True,
            mode="decode",
        )
    elif recipe == "glm_nsa_nvfp4_bf16_rope":
        heads, head_dim, record_bytes = 16, 576, 432
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=576**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.NVFP4_E4M3,
            cache_record_bytes=record_bytes,
            fp8_rope=False,
            latent_scale_per_token=False,
            mode="decode",
        )
    elif recipe == "glm_nsa_nvfp4_fp8_rope":
        heads, head_dim, record_bytes = 16, 576, 368
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=576**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.NVFP4_E4M3,
            cache_record_bytes=record_bytes,
            fp8_rope=True,
            latent_scale_per_token=True,
            mode="decode",
        )
    else:
        heads, head_dim, record_bytes = 16, 576, 656
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=576**-0.5,
            kv_dtype=torch.uint8,
            head_dim=head_dim,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=record_bytes,
            mode="decode",
        )

    decl = sparse_mla.plan(caps)
    (spec,) = decl.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    # Mirror export-time zeroed scratch tensors in prepare_call.
    zero_q = torch.zeros((rows, heads, head_dim), dtype=torch.bfloat16, device=device)
    zero_kv = torch.zeros((1, 64, record_bytes), dtype=torch.uint8, device=device)
    zero_selected = torch.zeros((rows, width), dtype=torch.int32, device=device)
    zero_cache_lens = torch.zeros((rows,), dtype=torch.int32, device=device)
    zero_active_lens = torch.zeros((rows,), dtype=torch.int32, device=device)

    def zero_prepare_call(st):
        rt = st.bind(
            scratch=scratch,
            q=zero_q,
            kv_cache=zero_kv,
            selected_indices=zero_selected,
            cache_seqlens_int32=zero_cache_lens,
            nsa_cache_seqlens_int32=zero_active_lens,
        )
        return PreparedCall(
            run=lambda: st.run(rt, kv_cache=zero_kv),
            owners=(),
        )

    req_name = f"default-bench-{recipe}"
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path,
        rounds=2,
    ) as session:
        result = session.prepare(
            (
                decl.request(
                    name=req_name,
                    prepare_call=zero_prepare_call,
                    retain_benchmark_call=True,
                ),
            )
        )
        assert decl.selection.source == "tuned"
        assert decl.prepared.owners == ()
        assert not zero_q.count_nonzero()
        assert not zero_kv.count_nonzero()
        assert not zero_active_lens.count_nonzero()

        # Verify retained default benchmark call executes non-zero finite
        # attention work and clears its scratch-backed output on result.close().
        bench = result.benchmark_calls[req_name]
        try:
            bench.produce()
            bench_out = bench.invoke()
            if isinstance(bench_out, tuple):
                bench_out = bench_out[0]
            torch.cuda.synchronize(device)
            assert torch.isfinite(bench_out.float()).all()
            assert bench_out.abs().max().item() > 0
            out_ref = weakref.ref(bench_out)
            del bench_out
        finally:
            result.close()
        assert bench.output is None
        assert out_ref() is None
        with pytest.raises(RuntimeError, match="closed"):
            bench.run()

        if ref_inputs is not None:
            q, kv_cache, selected, cache_lens, active_lens, _, ref = ref_inputs
            binding = sparse_mla.bind(
                decl,
                scratch=scratch,
                q=q,
                kv_cache=kv_cache,
                selected_indices=selected,
                cache_lengths=cache_lens,
                selected_lengths=active_lens,
            )
            binding.runtime.scratch.output_buffer.fill_(float("nan"))
            out = sparse_mla.run(binding)
            _assert_close_to_reference(out, ref)
