"""CPU contract and CUDA parity/autotune tests for GLM_NSA use_prefill_mg tuning."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import gc
import math
import pickle
import weakref

import pytest
import torch

from b12x.attention import sparse_mla
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference
from b12x.attention._shared.mla.traits import ModelType, ScaleFormat
from b12x.attention.sparse_mla._preparation import (
    _SparseMlaState,
    _sparse_mla_pdl_key,
    state as sparse_mla_state,
)
from b12x.attention.sparse_mla._scratch import plan_sparse_mla_scratch
from b12x.attention.sparse_mla._tuning import (
    TUNING,
    SparseMlaConfig,
    SparseMlaQuery,
    _EXTEND_DECODE_MAX_ROWS,
)
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    limit_active_sm_count,
)

from ..conftest import require_b12x

_GLM_SM_SCALE = 576**-0.5
_LN2 = math.log(2.0)

SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "GB10-40SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "GB10-44SM")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "GB10-48SM")
SM121_GC32 = DeviceIdentity("nvidia", (12, 1), 32, "GB10-GreenCtx-32SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "B300-148SM")

SM12X_DEVICES = (
    SM121_40,
    SM121_44,
    SM121_48,
    SM121_GC32,
    SM120_170,
    SM120_188,
)


def _glm_query(
    *,
    mode: str = "decode",
    num_q_heads: int = 64,
    max_q_rows: int = 16,
    max_width: int = 2048,
    has_extra_cache: bool = False,
    max_extra_width: int = 128,
    prefill_mg_enabled: bool = True,
    scale_format: int = int(ScaleFormat.ARBITRARY_FP32),
    dtype: str = "bfloat16",
    kv_dtype: str = "uint8",
    model_type: int | None = int(ModelType.GLM_NSA),
    effort: str = "default",
    forced_num_splits_env: int | None = None,
) -> SparseMlaQuery:
    operation = "dual_attention" if has_extra_cache else "attention"
    extra_w = max_extra_width if has_extra_cache else 0
    record_bytes = 656 if scale_format == int(ScaleFormat.ARBITRARY_FP32) else 432
    return SparseMlaQuery(
        mode=mode,
        dtype=dtype,
        kv_dtype=kv_dtype,
        num_q_heads=num_q_heads,
        qk_head_dim=576,
        v_head_dim=512,
        max_q_rows=max_q_rows,
        max_width=max_width,
        page_size=64,
        model_type=model_type,
        head_major_output=False,
        scale_format=scale_format,
        cache_record_bytes=record_bytes,
        fp8_rope=False,
        latent_scale_per_token=False,
        has_attention_sink=False,
        cache_layout="paged_dual_p64" if has_extra_cache else "paged",
        operation=operation,
        slot_dtype=None,
        prefill_mg_enabled=prefill_mg_enabled,
        max_extra_width=extra_w,
        max_batch=max_q_rows,
        max_kv_rows=max_width,
        max_page_table_width=max_width + extra_w,
        max_chunks_per_row=64,
        physical_block_size=64,
        physical_record_width=record_bytes,
        forced_num_splits_env=forced_num_splits_env,
        autotune_effort=effort,
    )


# ---------------------------------------------------------------------------
# CPU contract tests (no GPU required)
# ---------------------------------------------------------------------------


def test_contract_schema_knobs_and_equivalence_key() -> None:
    assert TUNING.config_schema_version == 24
    assert TUNING.candidate_contract_version == 6
    assert TUNING.config_fields == frozenset(
        {"num_splits", "dsv4_heads_per_block", "use_prefill_mg"}
    )
    assert [k.name for k in TUNING.knobs] == [
        "num_splits",
        "dsv4_heads_per_block",
        "use_prefill_mg",
    ]
    assert all(k.binding is ParameterBinding.COMPILE for k in TUNING.knobs)
    assert TUNING.equivalence_key is not None

    q = _glm_query(mode="decode", num_q_heads=64, max_q_rows=16)
    mg_cfg = SparseMlaConfig(
        num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=True
    )
    dec_cfg_1 = SparseMlaConfig(
        num_splits=1, dsv4_heads_per_block=None, use_prefill_mg=False
    )
    dec_cfg_4 = SparseMlaConfig(
        num_splits=4, dsv4_heads_per_block=None, use_prefill_mg=False
    )
    assert TUNING.equivalence_key(q, SM121_48, mg_cfg) == (True, None, None)
    assert TUNING.equivalence_key(q, SM121_48, dec_cfg_1) == (False, 1, None)
    assert TUNING.equivalence_key(q, SM121_48, dec_cfg_4) == (False, 4, None)
    assert TUNING.equivalence_key(q, SM121_48, mg_cfg) != TUNING.equivalence_key(
        q, SM121_48, dec_cfg_1
    )


@pytest.mark.parametrize("device", SM12X_DEVICES)
@pytest.mark.parametrize("has_extra_cache", [False, True])
@pytest.mark.parametrize("heads", [32, 64])
def test_decode_prefill_mg_effort_tiers_and_zero_duplicates(
    device: DeviceIdentity,
    has_extra_cache: bool,
    heads: int,
) -> None:
    scale_format = int(ScaleFormat.ARBITRARY_FP32)
    width = 2048
    extra_width = 128 if has_extra_cache else 0
    expected_chunks = width // 64 + extra_width // 64
    q = _glm_query(
        mode="decode",
        num_q_heads=heads,
        max_q_rows=16,
        max_width=width,
        has_extra_cache=has_extra_cache,
        max_extra_width=extra_width,
        scale_format=scale_format,
    )
    default = TUNING.configure(q, device=device).default
    assert default.use_prefill_mg is False
    assert (
        type(default.num_splits) is int and 1 <= default.num_splits <= expected_chunks
    )
    assert default.dsv4_heads_per_block is None
    TUNING.validate_config(q, default, device)

    mg_cfg = SparseMlaConfig(
        num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=True
    )
    TUNING.validate_config(q, mg_cfg, device)

    # effort="off" stays singleton at the conservative split-decode default.
    off_choices = [
        cfg for _, cfg in TUNING.choices(replace(q, autotune_effort="off"), device)
    ]
    assert off_choices == [default]

    # effort="default" includes both decode ladder and exactly one prefill_mg candidate.
    def_choices = [cfg for _, cfg in TUNING.choices(q, device)]
    assert default in def_choices
    mg_in_def = [cfg for cfg in def_choices if cfg.use_prefill_mg]
    dec_in_def = [cfg for cfg in def_choices if not cfg.use_prefill_mg]
    assert mg_in_def == [mg_cfg]
    assert 2 <= len(dec_in_def) <= 5
    assert len(def_choices) <= 6

    # effort="audit" covers every legal split count plus exactly one prefill_mg trial.
    audit_choices = [
        cfg for _, cfg in TUNING.choices(replace(q, autotune_effort="audit"), device)
    ]
    mg_in_audit = [cfg for cfg in audit_choices if cfg.use_prefill_mg]
    dec_in_audit = [cfg for cfg in audit_choices if not cfg.use_prefill_mg]
    assert mg_in_audit == [mg_cfg]
    assert {cfg.num_splits for cfg in dec_in_audit} == set(
        range(1, expected_chunks + 1)
    )
    assert len(audit_choices) == expected_chunks + 1
    assert TUNING.equivalence_key is not None
    eq_keys = [TUNING.equivalence_key(q, device, cfg) for cfg in audit_choices]
    assert len(eq_keys) == len(set(eq_keys))


@pytest.mark.parametrize("device", (SM121_40, SM121_48, SM120_188))
@pytest.mark.parametrize("has_extra_cache", [False, True])
@pytest.mark.parametrize("mode", ["extend", "verify", "draft_extend"])
def test_extend_prefill_mg_default_and_underoccupied_decode_racing(
    device: DeviceIdentity,
    has_extra_cache: bool,
    mode: str,
) -> None:
    # Under-occupied extend (M=8, H=32 -> 8 CTAs < 2 * sm_count): races decode splits.
    q_small = _glm_query(
        mode=mode,
        num_q_heads=32,
        max_q_rows=8,
        max_width=2048,
        has_extra_cache=has_extra_cache,
    )
    mg_cfg = SparseMlaConfig(
        num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=True
    )
    assert TUNING.configure(q_small, device=device).default == mg_cfg
    assert [
        cfg
        for _, cfg in TUNING.choices(replace(q_small, autotune_effort="off"), device)
    ] == [mg_cfg]

    def_choices = [cfg for _, cfg in TUNING.choices(q_small, device)]
    assert def_choices[0] == mg_cfg
    assert [cfg for cfg in def_choices if cfg.use_prefill_mg] == [mg_cfg]
    assert 2 <= sum(not cfg.use_prefill_mg for cfg in def_choices) <= 5

    audit_choices = [
        cfg
        for _, cfg in TUNING.choices(replace(q_small, autotune_effort="audit"), device)
    ]
    expected_chunks = 32 + (2 if has_extra_cache else 0)
    assert len(audit_choices) == expected_chunks + 1
    assert [cfg for cfg in audit_choices if cfg.use_prefill_mg] == [mg_cfg]

    # Wave-saturated extend within _EXTEND_DECODE_MAX_ROWS (M=192, H=64 -> 384 >= 2*188):
    # default keeps singleton prefill_mg, while audit still reaches all decode splits.
    q_sat = _glm_query(
        mode=mode,
        num_q_heads=64,
        max_q_rows=192,
        max_width=2048,
        has_extra_cache=has_extra_cache,
    )
    assert [cfg for _, cfg in TUNING.choices(q_sat, device)] == [mg_cfg]
    sat_audit = [
        cfg
        for _, cfg in TUNING.choices(replace(q_sat, autotune_effort="audit"), device)
    ]
    assert len(sat_audit) == expected_chunks + 1

    # Above _EXTEND_DECODE_MAX_ROWS: decode is ineligible across all efforts.
    q_large = _glm_query(
        mode=mode,
        num_q_heads=64,
        max_q_rows=_EXTEND_DECODE_MAX_ROWS + 1,
        max_width=2048,
        has_extra_cache=has_extra_cache,
    )
    for effort in ("off", "default", "audit"):
        assert [
            cfg
            for _, cfg in TUNING.choices(
                replace(q_large, autotune_effort=effort), device
            )
        ] == [mg_cfg]
    with pytest.raises(ValueError, match="non-decode"):
        TUNING.validate_config(
            q_large, SparseMlaConfig(num_splits=2, use_prefill_mg=False), device
        )


def test_ineligible_queries_and_env_pins_reject_use_prefill_mg(monkeypatch) -> None:
    mg_cfg = SparseMlaConfig(use_prefill_mg=True)

    # Architecture isolation: SM103 and device=None never expose use_prefill_mg=True on decode.
    q_glm = _glm_query(mode="decode", num_q_heads=64, max_q_rows=16)
    for dev in (SM103_148, None):
        for effort in ("off", "default", "audit"):
            choices = [
                cfg
                for _, cfg in TUNING.choices(
                    replace(q_glm, autotune_effort=effort), dev
                )
            ]
            assert all(not cfg.use_prefill_mg for cfg in choices)
        with pytest.raises(ValueError, match="use_prefill_mg=True"):
            TUNING.validate_config(q_glm, mg_cfg, dev)

    # Non-32-aligned heads, disabled prefill_mg, non-bf16 dtype, non-uint8 kv_dtype,
    # forced_num_splits_env, and non-GLM_NSA models all reject use_prefill_mg=True on decode.
    ineligible_queries = [
        _glm_query(num_q_heads=8),
        _glm_query(num_q_heads=16),
        _glm_query(num_q_heads=24),
        _glm_query(num_q_heads=48),
        _glm_query(prefill_mg_enabled=False),
        _glm_query(dtype="float16"),
        _glm_query(kv_dtype="bfloat16"),
        _glm_query(forced_num_splits_env=4),
        _glm_query(scale_format=int(ScaleFormat.NVFP4_E4M3)),
        _glm_query(scale_format=int(ScaleFormat.NVFP4_E4M3), has_extra_cache=True),
        replace(
            _glm_query(num_q_heads=64),
            model_type=int(ModelType.DSV4),
            qk_head_dim=512,
            scale_format=int(ScaleFormat.UE8M0_BYTE),
        ),
        replace(
            _glm_query(num_q_heads=64),
            model_type=int(ModelType.GLM_NEXT),
            qk_head_dim=512,
        ),
        replace(
            _glm_query(num_q_heads=64),
            model_type=int(ModelType.DSV41),
            qk_head_dim=512,
            scale_format=int(ScaleFormat.NVFP4_E4M3),
        ),
    ]
    for bad_q in ineligible_queries:
        for effort in ("off", "default", "audit"):
            choices = [
                cfg
                for _, cfg in TUNING.choices(
                    replace(bad_q, autotune_effort=effort), SM121_48
                )
            ]
            assert all(not cfg.use_prefill_mg for cfg in choices)
        with pytest.raises(ValueError, match="use_prefill_mg=True"):
            TUNING.validate_config(bad_q, mg_cfg, SM121_48)

    # NVFP4_E4M3 extend keeps its existing prefill_mg singleton without racing decode.
    for dual in (False, True):
        q_nvfp4_ext = _glm_query(
            mode="extend",
            num_q_heads=64,
            max_q_rows=8,
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            has_extra_cache=dual,
        )
        for effort in ("off", "default", "audit"):
            assert [
                cfg
                for _, cfg in TUNING.choices(
                    replace(q_nvfp4_ext, autotune_effort=effort), SM121_48
                )
            ] == [mg_cfg]
        with pytest.raises(ValueError, match="non-decode"):
            TUNING.validate_config(
                q_nvfp4_ext,
                SparseMlaConfig(num_splits=2, use_prefill_mg=False),
                SM121_48,
            )

    # Invalid split/hpb paired with use_prefill_mg=True is always rejected.
    for bad_cfg in (
        SparseMlaConfig(num_splits=1, use_prefill_mg=True),
        SparseMlaConfig(num_splits=4, use_prefill_mg=True),
        SparseMlaConfig(dsv4_heads_per_block=16, use_prefill_mg=True),
        SparseMlaConfig(use_prefill_mg=1),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            TUNING.validate_config(q_glm, bad_cfg, SM121_48)

    # B12X_MLA_SM120_PREFILL_MG=0 disables prefill_mg through sparse_mla.plan().
    monkeypatch.setenv("B12X_MLA_SM120_PREFILL_MG", "0")
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=64,
        max_q_rows=16,
        max_width=2048,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        mode="decode",
    )
    decl_disabled = sparse_mla.plan(caps)
    assert decl_disabled.query.prefill_mg_enabled is False
    assert all(
        not cfg.use_prefill_mg
        for _, cfg in TUNING.choices(decl_disabled.query, SM121_48)
    )


def test_scratch_requirements_and_compile_job_pdl_key_for_use_prefill_mg(
    monkeypatch,
) -> None:
    import b12x._lib.utils.pdl as pdl_utils

    caps_decode = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=64,
        max_q_rows=16,
        max_width=2048,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        has_extra_cache=True,
        max_extra_width=128,
        mode="decode",
    )
    decl_dec = sparse_mla.plan(caps_decode)
    detected = DetectedDevice(0, SM121_48)
    cfg_dec = SparseMlaConfig(num_splits=2, use_prefill_mg=False)
    cfg_mg = SparseMlaConfig(use_prefill_mg=True)

    # use_prefill_mg=True eliminates Split-KV tmp_output/tmp_lse scratch (~64x smaller).
    mem_dec = decl_dec._memory_requirements(cfg_dec, detected).scratch[0].nbytes
    mem_mg = decl_dec._memory_requirements(cfg_mg, detected).scratch[0].nbytes
    assert mem_mg < mem_dec // 16
    assert mem_mg == plan_sparse_mla_scratch(caps_decode, split=False).layout.nbytes

    # Extend mode sizes split scratch tightly to num_splits (1 -> split=False, 2 -> 2 splits).
    caps_ext = replace(caps_decode, mode="extend")
    decl_ext = sparse_mla.plan(caps_ext)
    mem_ext_mg = decl_ext._memory_requirements(cfg_mg, detected).scratch[0].nbytes
    mem_ext_s1 = (
        decl_ext._memory_requirements(
            SparseMlaConfig(num_splits=1, use_prefill_mg=False), detected
        )
        .scratch[0]
        .nbytes
    )
    mem_ext_s2 = (
        decl_ext._memory_requirements(
            SparseMlaConfig(num_splits=2, use_prefill_mg=False), detected
        )
        .scratch[0]
        .nbytes
    )
    assert mem_ext_s1 == mem_ext_mg
    assert mem_ext_mg < mem_ext_s2 < mem_dec

    # CompileJob args distinguish use_prefill_mg and remain pickle-safe.
    (job_dec,) = decl_dec._compile_jobs(cfg_dec, detected)
    (job_mg,) = decl_dec._compile_jobs(cfg_mg, detected)
    assert job_dec != job_mg
    assert job_dec.args[-1] is False
    assert job_mg.args[-1] is True
    assert pickle.loads(pickle.dumps(job_mg)) == job_mg

    # _sparse_mla_pdl_key tracks B12X_MLA_PREFILL_PDL when use_prefill_mg=True.
    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)
    monkeypatch.delenv("B12X_MLA_DECODE_PDL", raising=False)
    monkeypatch.delenv("B12X_MLA_MERGE_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.setenv("B12X_MLA_PREFILL_PDL", "1")
    k_mg_on = _sparse_mla_pdl_key(caps_decode, 0, True, 48, None, None, None, True)
    k_dec_on = _sparse_mla_pdl_key(caps_decode, 0, True, 48, 2, None, None, False)
    monkeypatch.setenv("B12X_MLA_PREFILL_PDL", "0")
    k_mg_off = _sparse_mla_pdl_key(caps_decode, 0, True, 48, None, None, None, True)
    k_dec_off = _sparse_mla_pdl_key(caps_decode, 0, True, 48, 2, None, None, False)
    assert k_mg_on != k_mg_off
    assert k_dec_on == k_dec_off


def test_benchmark_call_shares_fixture_across_split_and_prefill_mg_and_releases() -> (
    None
):
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=4,
        max_width=128,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        has_extra_cache=True,
        max_extra_width=128,
        has_attention_sink=True,
        mode="extend",
    )
    decl = sparse_mla.plan(caps)
    layout_small = plan_sparse_mla_scratch(caps, split=False)
    layout_large = plan_sparse_mla_scratch(caps, split=True, split_chunks=2)
    seen: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    class _FakeState:
        def __init__(self, layout) -> None:
            self.caps = caps
            self._layout = layout

        def scratch_specs(self):
            return self._layout.scratch_specs()

        def bind(self, **kwargs):
            return self._layout.bind(**kwargs)

        def run(self, runtime, *, kv_cache, extra_kv_cache=None, attention_sink=None):
            seen.append((runtime.q, kv_cache, attention_sink))
            return runtime.scratch.output_buffer[: caps.max_q_rows, : caps.num_q_heads]

    # Small scratch state first, then larger split state: q/kv_cache stay shared,
    # attention_sink is populated in extend mode, and close() releases all owners.
    c_small = decl._benchmark_call(_FakeState(layout_small))
    c_large = decl._benchmark_call(_FakeState(layout_large))
    assert c_small.owners == ()
    assert c_large.owners == ()
    c_small.produce()
    c_small.invoke()
    c_large.produce()
    c_large.invoke()
    assert (
        seen[0][0].untyped_storage().data_ptr()
        == seen[1][0].untyped_storage().data_ptr()
    )
    assert seen[0][1] is seen[1][1]
    assert seen[0][2] is not None and seen[0][2].shape == (32,)
    assert seen[1][2] is seen[0][2]

    q_ref = weakref.ref(seen[0][1])
    seen.clear()
    c_small.close()
    c_large.close()
    del c_small, c_large
    gc.collect()
    assert q_ref() is None


def test_state_run_scopes_cuda_device_for_non_current_ordinal(monkeypatch) -> None:
    import b12x.attention.sparse_mla._preparation as prep_mod

    entered_devices: list[object] = []

    @contextmanager
    def _fake_cuda_device(dev):
        entered_devices.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)

    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2,
        max_width=128,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        mode="decode",
    )
    layout = plan_sparse_mla_scratch(caps, split=False)
    fake_out = torch.zeros((2, 32, 512), dtype=torch.bfloat16)
    fake_lse = torch.ones((2, 32), dtype=torch.float32)

    class _FakeCudaQ:
        is_cuda = True
        device = torch.device("cuda:1")
        shape = (2, 32, 576)

    fake_binding = type(
        "_Binding",
        (),
        {
            "q": _FakeCudaQ(),
            "extra_kv_cache": None,
            "extra_selected_indices": None,
            "extra_selected_lengths": None,
        },
    )()
    monkeypatch.setattr(
        prep_mod,
        "_run_glm_prefill_mg",
        lambda *a, **kw: (fake_out, fake_lse),
    )
    st = _SparseMlaState(
        caps=caps,
        layout=layout,
        query=_glm_query(mode="decode", num_q_heads=32, max_q_rows=2, max_width=128),
        sm_count=48,
        config=SparseMlaConfig(use_prefill_mg=True),
        prepared=("sentinel",),
    )
    out = st.run(fake_binding, kv_cache=object())
    assert out is fake_out
    assert entered_devices == [torch.device("cuda:1")]


# ---------------------------------------------------------------------------
# GB10 / SM120+ CUDA parity, CUDAGraph, and PreparationSession autotune tests
# ---------------------------------------------------------------------------


def _make_glm_inputs(
    device: torch.device,
    *,
    rows: int,
    heads: int,
    width: int,
    dual: bool,
    extra_width: int = 128,
    zero_len_row0: bool = True,
    seed: int = 20261225,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    k_nope = (
        torch.randn((width, 512), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.25
    )
    k_rope = (
        torch.randn((width, 64), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.25
    )
    kv_cache = (
        pack_mla_kv_cache_reference(k_nope, k_rope)
        .reshape(width // 64, 64, 656)
        .contiguous()
    )
    q = (
        torch.randn(
            (rows, heads, 576), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.25
    )
    selected = (
        torch.arange(width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, width)
        .contiguous()
    )
    cache_seqlens = torch.full((rows,), width, dtype=torch.int32, device=device)
    selected_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    if zero_len_row0 and rows >= 2:
        selected_lengths[0] = 0
        selected_lengths[1] = min(37, width)
    if dual:
        ek_nope = (
            torch.randn(
                (extra_width, 512), dtype=torch.bfloat16, device=device, generator=gen
            )
            * 0.25
        )
        ek_rope = (
            torch.randn(
                (extra_width, 64), dtype=torch.bfloat16, device=device, generator=gen
            )
            * 0.25
        )
        extra_kv = (
            pack_mla_kv_cache_reference(ek_nope, ek_rope)
            .reshape(extra_width // 64, 64, 656)
            .contiguous()
        )
        extra_selected = (
            torch.arange(extra_width, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, extra_width)
            .contiguous()
        )
        extra_lengths = torch.full(
            (rows,), extra_width, dtype=torch.int32, device=device
        )
        if zero_len_row0 and rows >= 2:
            extra_lengths[0] = 0
            extra_lengths[1] = min(19, extra_width)
    else:
        extra_kv = None
        extra_selected = None
        extra_lengths = None
    return (
        q,
        kv_cache,
        selected,
        cache_seqlens,
        selected_lengths,
        extra_kv,
        extra_selected,
        extra_lengths,
    )


@pytest.mark.parametrize(
    ("dual", "heads", "mode", "lse_scale", "head_major"),
    [
        (False, 64, "decode", "base2", False),
        (False, 32, "decode", "natural", True),
        (True, 64, "decode", "natural", False),
        (True, 32, "decode", "base2", True),
        (False, 64, "extend", "base2", False),
        (True, 32, "extend", "natural", False),
    ],
)
@torch.no_grad()
def test_glm_nsa_use_prefill_mg_parity_and_lse_scale_cuda(
    tmp_path,
    dual: bool,
    heads: int,
    mode: str,
    lse_scale: str,
    head_major: bool,
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    rows, width, extra_width = 4, 512, 128
    (
        q,
        kv_cache,
        selected,
        cache_seqlens,
        selected_lengths,
        extra_kv,
        extra_selected,
        extra_lengths,
    ) = _make_glm_inputs(
        device, rows=rows, heads=heads, width=width, dual=dual, extra_width=extra_width
    )
    caps = sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=656,
        has_extra_cache=dual,
        max_extra_width=extra_width if dual else 0,
        extra_page_size=64,
        mode=mode,
        head_major_output=head_major,
        return_lse=True,
        lse_scale=lse_scale,
    )
    plan_dec = sparse_mla.plan(
        caps, override=SparseMlaConfig(num_splits=2, use_prefill_mg=False)
    )
    plan_mg = sparse_mla.plan(caps, override=SparseMlaConfig(use_prefill_mg=True))

    def _make_prime_call(st):
        (spec,) = st.scratch_specs()
        tmp_scratch = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
        bind_kw = dict(
            scratch=tmp_scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_seqlens_int32=cache_seqlens,
            nsa_cache_seqlens_int32=selected_lengths,
        )
        if dual:
            bind_kw.update(
                extra_kv_cache=extra_kv,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_lengths,
            )
        rt = st.bind(**bind_kw)
        return PreparedCall(
            run=lambda: st.run(rt, kv_cache=kv_cache, extra_kv_cache=extra_kv),
            owners=(),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0, cache_dir=tmp_path
    ) as session:
        session.prepare(
            (
                plan_dec.request(name="dec", prepare_call=_make_prime_call),
                plan_mg.request(name="mg", prepare_call=_make_prime_call),
            )
        )
        assert plan_dec.selection.config.use_prefill_mg is False
        assert plan_mg.selection.config.use_prefill_mg is True

        def _exec(p):
            (spec,) = p.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch.view(torch.uint8).fill_(0xFF)
            bind_kw = dict(
                scratch=scratch,
                q=q,
                kv_cache=kv_cache,
                selected_indices=selected,
                cache_lengths=cache_seqlens,
                selected_lengths=selected_lengths,
            )
            if dual:
                bind_kw.update(
                    extra_kv_cache=extra_kv,
                    extra_selected_indices=extra_selected,
                    extra_selected_lengths=extra_lengths,
                )
            binding = sparse_mla.bind(p, **bind_kw)
            binding.runtime.scratch.output_buffer.fill_(float("nan"))
            binding.runtime.scratch.final_lse.fill_(float("nan"))
            out, lse = sparse_mla.run(binding)
            torch.cuda.synchronize(device)
            return out.clone(), lse.clone()

        out_dec, lse_dec = _exec(plan_dec)
        out_mg, lse_mg = _exec(plan_mg)

    # Zero-length row 0 produces exact zeros in output and matching -inf in LSE.
    assert torch.equal(out_dec[0], torch.zeros_like(out_dec[0]))
    assert torch.equal(out_mg[0], torch.zeros_like(out_mg[0]))
    assert torch.isneginf(lse_dec[0]).all() and torch.isneginf(lse_mg[0]).all()

    # Non-zero rows match tightly across both BF16 output and FP32 LSE.
    assert torch.isfinite(out_dec[1:]).all() and torch.isfinite(out_mg[1:]).all()
    assert torch.isfinite(lse_dec[1:]).all() and torch.isfinite(lse_mg[1:]).all()
    assert (out_dec[1:].float() - out_mg[1:].float()).abs().max().item() < 5e-3
    assert (lse_dec[1:] - lse_mg[1:]).abs().max().item() < 5e-3


@pytest.mark.parametrize("sm_limit", [None, 40])
@pytest.mark.parametrize(
    ("dual", "mode", "heads", "rows", "return_lse", "lse_scale", "expect_prefill_mg"),
    [
        (False, "decode", 64, 24, False, "base2", True),
        (True, "decode", 64, 24, True, "natural", True),
        (False, "extend", 32, 8, True, "base2", False),
        (True, "extend", 32, 8, True, "natural", False),
    ],
)
@torch.no_grad()
def test_glm_nsa_live_autotune_cudagraph_and_zero_owners_cuda(
    tmp_path,
    monkeypatch,
    sm_limit: int | None,
    dual: bool,
    mode: str,
    heads: int,
    rows: int,
    return_lse: bool,
    lse_scale: str,
    expect_prefill_mg: bool,
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_PREFILL_MG", raising=False)
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)

    width, extra_width = 2048, 128
    (
        q,
        kv_cache,
        selected,
        cache_seqlens,
        selected_lengths,
        extra_kv,
        extra_selected,
        extra_lengths,
    ) = _make_glm_inputs(
        device,
        rows=rows,
        heads=heads,
        width=width,
        dual=dual,
        extra_width=extra_width,
        zero_len_row0=True,
    )
    caps = sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=656,
        has_extra_cache=dual,
        max_extra_width=extra_width if dual else 0,
        extra_page_size=64,
        mode=mode,
        return_lse=return_lse,
        lse_scale=lse_scale,
    )
    sm_ctx = (
        limit_active_sm_count(sm_limit) if sm_limit is not None else torch.no_grad()
    )
    with sm_ctx:
        attn_plan = sparse_mla.plan(caps)

        def _make_prime_call(st):
            (spec,) = st.scratch_specs()
            tmp_scratch = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
            bind_kw = dict(
                scratch=tmp_scratch,
                q=q,
                kv_cache=kv_cache,
                selected_indices=selected,
                cache_seqlens_int32=cache_seqlens,
                nsa_cache_seqlens_int32=selected_lengths,
            )
            if dual:
                bind_kw.update(
                    extra_kv_cache=extra_kv,
                    extra_selected_indices=extra_selected,
                    extra_selected_lengths=extra_lengths,
                )
            rt = st.bind(**bind_kw)
            return PreparedCall(
                run=lambda: st.run(rt, kv_cache=kv_cache, extra_kv_cache=extra_kv),
                owners=(),
            )

        import b12x.attention.sparse_mla._preparation as sparse_mla_prep

        fixture_refs: list[weakref.ReferenceType[object]] = []
        orig_make_fixture = sparse_mla_prep._make_sparse_mla_benchmark_fixture

        def _tracking_make_fixture(*args, **kwargs):
            fx = orig_make_fixture(*args, **kwargs)
            fixture_refs.append(weakref.ref(fx))
            return fx

        monkeypatch.setattr(
            sparse_mla_prep,
            "_make_sparse_mla_benchmark_fixture",
            _tracking_make_fixture,
        )
        with PreparationSession(
            device=device,
            autotune=True,
            compile_workers=0,
            cache_dir=tmp_path,
            rounds=2,
        ) as session:
            session.prepare(
                (attn_plan.request(name="glm-autotune", prepare_call=_make_prime_call),)
            )
            assert attn_plan.prepared.owners == ()
            assert attn_plan.selection.source == "tuned"
            cfg = attn_plan.selection.config
            assert isinstance(cfg, SparseMlaConfig)
            # Zero leaked benchmark fixture owners after tune/prepare.
            assert len(fixture_refs) == 1
            gc.collect()
            assert fixture_refs[0]() is None
            # On GB10 (40/48 SMs), M=24 H=64 decode flips to prefill_mg and M=8 H=32 extend flips to split decode.
            if torch.cuda.get_device_capability(device) == (12, 1):
                assert cfg.use_prefill_mg is expect_prefill_mg

            (spec,) = attn_plan.scratch_specs()
            scratch = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
            bind_kw = dict(
                scratch=scratch,
                q=q,
                kv_cache=kv_cache,
                selected_indices=selected,
                cache_lengths=cache_seqlens,
                selected_lengths=selected_lengths,
            )
            if dual:
                bind_kw.update(
                    extra_kv_cache=extra_kv,
                    extra_selected_indices=extra_selected,
                    extra_selected_lengths=extra_lengths,
                )
            binding = sparse_mla.bind(attn_plan, **bind_kw)
            st = sparse_mla_state(attn_plan, device=device)
            st.prime(
                binding.runtime,
                kv_cache=kv_cache,
                extra_kv_cache=extra_kv,
            )
            session.freeze()

            # Eager baseline then CUDA graph capture & replay parity (output and LSE).
            binding.runtime.scratch.output_buffer.fill_(float("nan"))
            binding.runtime.scratch.final_lse.fill_(float("nan"))
            eager_res = sparse_mla.run(binding)
            torch.cuda.synchronize(device)
            if return_lse or mode != "decode":
                assert isinstance(eager_res, tuple)
                eager_out, eager_lse = eager_res[0].clone(), eager_res[1].clone()
                assert torch.isneginf(eager_lse[0]).all()
                assert torch.isfinite(eager_lse[1:]).all()
            else:
                assert not isinstance(eager_res, tuple)
                eager_out, eager_lse = eager_res.clone(), None
            assert torch.equal(eager_out[0], torch.zeros_like(eager_out[0]))
            assert torch.isfinite(eager_out[1:]).all()

            graph = torch.cuda.CUDAGraph()
            graph_holder: list[object] = []
            try:
                with session.capture(), torch.cuda.graph(graph):
                    graph_holder.append(sparse_mla.run(binding))
                binding.runtime.scratch.output_buffer.fill_(float("nan"))
                binding.runtime.scratch.final_lse.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                graph_res = graph_holder[0]
                if eager_lse is not None:
                    assert isinstance(graph_res, tuple)
                    graph_out, graph_lse = graph_res
                    assert torch.equal(graph_lse, eager_lse)
                else:
                    assert not isinstance(graph_res, tuple)
                    graph_out = graph_res
                assert torch.equal(graph_out, eager_out)
            finally:
                graph.reset()
