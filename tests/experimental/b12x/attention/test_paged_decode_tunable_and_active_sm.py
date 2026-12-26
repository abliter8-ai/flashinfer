"""Contract, active-SM, parity, CUDAGraph, and autotune tests for paged_decode."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import device as _device_utils
from b12x._lib.utils.device import get_active_sm_count, limit_active_sm_count
from b12x.attention import paged_decode
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention.paged_decode import _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    autotune_effort,
    detect_device,
)

from ..conftest import require_b12x

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_32 = DeviceIdentity("nvidia", (12, 1), 32, "NVIDIA GB10 32SM")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_84 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA SM103")


def _query(**changes) -> _tuning.PagedDecodeQuery:
    return replace(
        _tuning.PagedDecodeQuery(
            kv_dtype="float8_e4m3fn",
            num_q_heads=32,
            num_kv_heads=4,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            max_batch=4,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            has_sinks=False,
            descale_layout="tensor",
            sm_count=48,
            autotune_effort="default",
        ),
        **changes,
    )


# ---------------------------------------------------------------------------
# Host-only CPU contract and active-SM tests
# ---------------------------------------------------------------------------


def test_paged_decode_contract_version_and_compile_knobs() -> None:
    assert _tuning.TUNING.candidate_contract_version == 12
    assert _tuning.TUNING.config_schema_version == 22
    assert [(k.name, k.binding) for k in _tuning.TUNING.knobs] == [
        ("head_splits", ParameterBinding.COMPILE),
        ("split_kv", ParameterBinding.COMPILE),
        ("max_splits", ParameterBinding.RUNTIME),
        ("stage_rows", ParameterBinding.COMPILE),
        ("num_stages", ParameterBinding.COMPILE),
    ]


@pytest.mark.parametrize(
    "device",
    (
        SM121_48,
        SM121_44,
        SM121_40,
        SM121_32,
        SM120_188,
        SM120_170,
        SM120_84,
        SM103_148,
        None,
    ),
)
@pytest.mark.parametrize(
    (
        "kv_dtype",
        "dqk",
        "dvo",
        "page_size",
        "hq",
        "hkv",
        "batch",
        "max_q",
        "window",
        "causal",
    ),
    [
        ("bfloat16", 64, 64, 64, 32, 4, 1, 1, -1, True),
        ("bfloat16", 128, 128, 64, 32, 4, 1, 1, -1, True),
        ("bfloat16", 128, 128, 64, 32, 4, 8, 1, 4096, True),
        ("bfloat16", 128, 128, 64, 16, 2, 2, 8, 512, False),
        ("bfloat16", 256, 256, 64, 16, 2, 4, 1, -1, True),
        ("float8_e4m3fn", 64, 64, 64, 32, 4, 1, 1, -1, True),
        ("float8_e4m3fn", 128, 128, 64, 32, 4, 4, 1, -1, True),
        ("float8_e4m3fn", 192, 128, 64, 32, 4, 4, 1, -1, True),
        ("float8_e4m3fn", 256, 256, 64, 16, 2, 2, 1, -1, True),
        ("float8_e4m3fn", 128, 128, 64, 16, 2, 4, 8, -1, False),
        ("nvfp4_4o6k", 128, 128, 128, 16, 2, 1, 8, -1, True),
        ("nvfp4_4o6k", 128, 128, 128, 16, 2, 8, 1, -1, True),
        ("nvfp4_4o6k", 256, 256, 128, 16, 4, 4, 1, -1, True),
        ("nvfp4_4o6k", 512, 256, 128, 16, 2, 2, 1, -1, True),
        ("nvfp4_4o6kv", 128, 128, 128, 16, 2, 4, 1, -1, True),
    ],
)
def test_paged_decode_default_effort_bounded_and_nested_across_architectures(
    device,
    kv_dtype: str,
    dqk: int,
    dvo: int,
    page_size: int,
    hq: int,
    hkv: int,
    batch: int,
    max_q: int,
    window: int,
    causal: bool,
) -> None:
    sm_count = 48 if device is None else device.sm_count
    q = _query(
        kv_dtype=kv_dtype,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        num_q_heads=hq,
        num_kv_heads=hkv,
        max_batch=batch,
        max_q_per_req=max_q,
        window_left=window,
        causal=causal,
        sm_count=sm_count,
    )
    base = _tuning.TUNING.default_config(q, device)
    _tuning.validate_config(q, base, device)

    off_cfgs = {
        cfg
        for _, cfg in _tuning.TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    def_q = replace(q, autotune_effort="default")
    def_entries = tuple(_tuning.TUNING.choices(def_q, device))
    def_cfgs = {cfg for _, cfg in def_entries}
    audit_q = replace(q, autotune_effort="audit")
    audit_space = _tuning.TUNING.parameter_space(audit_q, device)

    assert off_cfgs == {base}
    assert base in def_cfgs
    for assign, cfg in def_entries:
        _tuning.validate_config(def_q, cfg, device)
        assert (
            _tuning._stage_bytes(q, cfg.stage_rows, cfg.num_stages) + 2048
            <= _tuning.SMEM_LIMIT
        )
        audit_space.validate(assign)
        assert _tuning.TUNING.lower(audit_q, device, assign) == cfg

    legal_hs = tuple(
        hs for hs in _tuning._head_split_choices(q) if _tuning._rows_fit(q, hs)
    )
    compile_keys = {_preparation._compile_key(def_q, cfg) for cfg in def_cfgs}
    max_compile = 8 if base.head_splits in legal_hs[:2] else 10
    assert len(compile_keys) <= max_compile
    assert len(def_cfgs) <= 24
    if len(legal_hs) >= 2 or len(_tuning._stage_choices(q, base)) >= 2:
        assert len(def_cfgs) >= 2


def test_paged_decode_single_split_dominance_and_1d_stage_variation() -> None:
    # SM121 under-subscribed orphan query (work=32 < 48 SMs, _split_budget == 1):
    # default_config stays unsplit, while default effort prunes dominated
    # single-split merges (split_kv=True, max_splits=1) and races multi-wave
    # split_kv=True (max_splits in {2, 3}) alongside stage_rows=32.
    q_sm121 = _query(
        kv_dtype="float8_e4m3fn",
        num_q_heads=32,
        num_kv_heads=4,
        max_batch=8,
        max_q_per_req=1,
        sm_count=48,
    )
    base = _tuning.default_config(q_sm121, SM121_48)
    assert (base.head_splits, base.split_kv, base.max_splits, base.num_stages) == (
        1,
        False,
        1,
        16,
    )
    def_cfgs = {cfg for _, cfg in _tuning.TUNING.choices(q_sm121, SM121_48)}
    assert all(not cfg.split_kv or cfg.max_splits >= 2 for cfg in def_cfgs)
    assert {
        cfg.max_splits
        for cfg in def_cfgs
        if cfg.head_splits == 1 and cfg.stage_rows == 16
    } == {1, 2, 3}
    assert {
        (cfg.head_splits, cfg.num_stages)
        for cfg in def_cfgs
        if cfg.stage_rows == 16 and not cfg.split_kv
    } == {
        (1, 8),
        (1, 16),
        (1, 24),
        (2, 16),
    }

    # Saturated SM121 query (work=64 >= 48 SMs): default effort stays strictly
    # unsplit with 1D stage_rows=16 perturbations plus stage_rows=32.
    q_sat = replace(q_sm121, max_batch=16)
    sat_cfgs = {cfg for _, cfg in _tuning.TUNING.choices(q_sat, SM121_48)}
    assert all(not cfg.split_kv for cfg in sat_cfgs)
    assert {(cfg.head_splits, cfg.stage_rows, cfg.num_stages) for cfg in sat_cfgs} == {
        (1, 16, 8),
        (1, 16, 16),
        (1, 16, 24),
        (2, 16, 16),
        (1, 32, 8),
    }

    # On SM120 with sm_count=48, default_config keeps split_kv=True (max_splits=1);
    # default effort retains base, exposes unsplit split_kv=False, and anchors
    # 1D stage_rows=16 num_stages perturbations on the non-dominated unsplit config.
    base_sm120 = _tuning.default_config(q_sm121, SM120_84)
    assert (base_sm120.split_kv, base_sm120.max_splits) == (True, 1)
    def_sm120 = {cfg for _, cfg in _tuning.TUNING.choices(q_sm121, SM120_84)}
    assert base_sm120 in def_sm120
    assert any(not cfg.split_kv and cfg.head_splits == 1 for cfg in def_sm120)
    assert {cfg.num_stages for cfg in def_sm120 if cfg.stage_rows == 16} == {8, 16, 24}
    assert {
        cfg.num_stages
        for cfg in def_sm120
        if cfg.stage_rows == 16 and not cfg.split_kv and cfg.head_splits == 1
    } == {8, 16, 24}

    # 1D stage variation invariant: any candidate with num_stages != base.num_stages
    # at default effort keeps (head_splits, split_kv) == (base.head_splits, base.split_kv).
    q_nvfp4 = _query(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        page_size=128,
        max_batch=1,
        max_q_per_req=8,
        sm_count=48,
    )
    base_nv = _tuning.default_config(q_nvfp4, SM121_48)
    def_nv = {cfg for _, cfg in _tuning.TUNING.choices(q_nvfp4, SM121_48)}
    assert len({_preparation._compile_key(q_nvfp4, cfg) for cfg in def_nv}) <= 8
    for cfg in def_nv:
        if (
            cfg.stage_rows == base_nv.stage_rows
            and cfg.num_stages != base_nv.num_stages
        ):
            assert (cfg.head_splits, cfg.split_kv, cfg.max_splits) == (
                base_nv.head_splits,
                base_nv.split_kv,
                base_nv.max_splits,
            )
    assert any(cfg.head_splits == 2 and cfg.split_kv for cfg in def_nv)
    assert any(cfg.head_splits == 1 and not cfg.split_kv for cfg in def_nv)
    assert {cfg.num_stages for cfg in def_nv if cfg.stage_rows == 16} == {8, 12, 16}
    assert {cfg.num_stages for cfg in def_nv if cfg.stage_rows == 32} == {6}

    # MSA block-sparse and tree-mask queries stay valid and bounded.
    q_msa = _query(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        page_size=128,
        max_batch=2,
        max_q_per_req=4,
        msa_block_sparse=True,
        sm_count=48,
    )
    msa_cfgs = {cfg for _, cfg in _tuning.TUNING.choices(q_msa, SM121_48)}
    assert _tuning.default_config(q_msa, SM121_48) in msa_cfgs
    assert len({_preparation._compile_key(q_msa, cfg) for cfg in msa_cfgs}) <= 8
    assert 2 <= len(msa_cfgs) <= 20
    for cfg in msa_cfgs:
        _tuning.validate_config(q_msa, cfg, SM121_48)

    q_tree = _query(
        kv_dtype="float8_e4m3fn",
        num_q_heads=16,
        num_kv_heads=2,
        page_size=64,
        max_batch=2,
        max_q_per_req=8,
        has_tree_mask=True,
        sm_count=48,
    )
    tree_cfgs = {cfg for _, cfg in _tuning.TUNING.choices(q_tree, SM121_48)}
    assert _tuning.default_config(q_tree, SM121_48) in tree_cfgs
    assert len({_preparation._compile_key(q_tree, cfg) for cfg in tree_cfgs}) <= 8
    assert 2 <= len(tree_cfgs) <= 20


def test_paged_decode_compile_key_and_jobs_differentiate_knobs_exclude_effort(
    monkeypatch,
) -> None:
    q = _query(kv_dtype="float8_e4m3fn", max_batch=2, sm_count=48)
    base = _tuning.default_config(q, SM121_48)
    alt_stage = replace(base, num_stages=8)
    alt_hs = replace(base, head_splits=2, max_splits=_tuning._split_budget(q, 2))
    alt_unsplit = replace(base, split_kv=False, max_splits=1)

    keys = {
        _preparation._compile_key(q, cfg)
        for cfg in (base, alt_stage, alt_hs, alt_unsplit)
    }
    assert len(keys) == 4
    assert _preparation._compile_key(
        replace(q, autotune_effort="default"), base
    ) == _preparation._compile_key(replace(q, autotune_effort="audit"), base)
    assert _preparation._compile_key(
        replace(q, sm_count=48), base
    ) == _preparation._compile_key(replace(q, sm_count=40), base)

    # Plan construction & compile-job emission stay CPU-safe and ignore autotune_effort.
    caps = paged_decode.Caps(
        device="cpu",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=2,
        max_q_per_req=1,
        kv_dtype=torch.float8_e4m3fn,
    )
    with autotune_effort("default"):
        p_def = paged_decode.plan(caps)
    with autotune_effort("audit"):
        p_aud = paged_decode.plan(caps)
    assert p_def.query.sm_count == 1
    assert p_def.query.autotune_effort == "default"
    assert p_aud.query.autotune_effort == "audit"
    detected = SimpleNamespace(ordinal=0)
    cfg = _tuning.default_config(p_def.query, SM121_48)
    assert p_def._compile_jobs(cfg, detected) == p_aud._compile_jobs(cfg, detected)


def test_paged_decode_audit_exposes_full_smem_legal_stage_domain() -> None:
    # FP8 D=128: SMEM fits up to 24 stages; audit reaches full range [2, 24]
    # including 12 and 20, while default keeps {8, 16, 24} and off keeps {16}.
    q_fp8 = _query(
        kv_dtype="float8_e4m3fn",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        max_batch=1,
        max_q_per_req=1,
        sm_count=48,
    )
    fp8_off = {
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(q_fp8, autotune_effort="off"), SM121_48
        )
    }
    fp8_def = {
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(q_fp8, autotune_effort="default"), SM121_48
        )
    }
    fp8_audit = {
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(q_fp8, autotune_effort="audit"), SM121_48
        )
    }
    assert {cfg.num_stages for cfg in fp8_off} == {16}
    assert {cfg.num_stages for cfg in fp8_def if cfg.stage_rows == 16} == {8, 16, 24}
    assert {cfg.num_stages for cfg in fp8_def if cfg.stage_rows == 32} == {8}
    assert len({_preparation._compile_key(q_fp8, cfg) for cfg in fp8_def}) <= 8
    fp8_audit_stages = {cfg.num_stages for cfg in fp8_audit}
    assert fp8_audit_stages == set(range(2, 25))
    assert {12, 20} <= fp8_audit_stages
    with pytest.raises(ValueError, match="shared memory"):
        _tuning.validate_config(
            q_fp8, replace(_tuning.default_config(q_fp8, SM121_48), num_stages=25)
        )

    # BF16 D=128: SMEM fits up to 12 stages; audit reaches full range [2, 12]
    # including 8, 10, 11, 12, while default keeps {5, 9} and off keeps {9}.
    q_bf16 = _query(
        kv_dtype="bfloat16",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        max_batch=1,
        max_q_per_req=1,
        sm_count=48,
    )
    bf16_off = {
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(q_bf16, autotune_effort="off"), SM121_48
        )
    }
    bf16_def = {
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(q_bf16, autotune_effort="default"), SM121_48
        )
    }
    bf16_audit = {
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(q_bf16, autotune_effort="audit"), SM121_48
        )
    }
    assert {cfg.num_stages for cfg in bf16_off} == {9}
    assert {cfg.num_stages for cfg in bf16_def if cfg.stage_rows == 16} == {5, 9}
    assert {cfg.num_stages for cfg in bf16_def if cfg.stage_rows == 32} == {4}
    assert len({_preparation._compile_key(q_bf16, cfg) for cfg in bf16_def}) <= 8
    bf16_audit_stages = {cfg.num_stages for cfg in bf16_audit}
    assert bf16_audit_stages == set(range(2, 13))
    assert {8, 10, 11, 12} <= bf16_audit_stages
    with pytest.raises(ValueError, match="shared memory"):
        _tuning.validate_config(
            q_bf16, replace(_tuning.default_config(q_bf16, SM121_48), num_stages=13)
        )


def test_paged_decode_make_plan_respects_active_sm_count_and_limit_cpu(
    monkeypatch,
) -> None:
    caps = paged_decode.Caps(
        device="cuda:0",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=6,
        max_q_per_req=1,
        kv_dtype=torch.float8_e4m3fn,
    )

    # 1. Active SM query via b12x._lib.utils.device primitives + limit_active_sm_count(40)
    monkeypatch.setattr(
        _device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(_device_utils, "get_num_sm", lambda _dev: 48)
    plan_48 = paged_decode.plan(caps)
    assert plan_48.query.sm_count == 48
    cfg_48 = _tuning.default_config(plan_48.query, SM121_48)
    assert (cfg_48.split_kv, cfg_48.max_splits) == (True, 2)

    with limit_active_sm_count(40):
        plan_40 = paged_decode.plan(caps)
    assert plan_40.query.sm_count == 40
    cfg_40 = _tuning.default_config(plan_40.query, SM121_40)
    assert (cfg_40.split_kv, cfg_40.max_splits) == (False, 1)

    # 2. Simulated CUDA Green Context partition (36 active SMs) and further SM cap (32)
    monkeypatch.setattr(
        _device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: 36
    )
    plan_36 = paged_decode.plan(caps)
    assert plan_36.query.sm_count == 36
    with limit_active_sm_count(32):
        plan_32 = paged_decode.plan(caps)
    assert plan_32.query.sm_count == 32

    # 3. Direct module-local _preparation.get_active_sm_count override
    monkeypatch.setattr(_preparation, "get_active_sm_count", lambda _dev: 44)
    plan_44 = paged_decode.plan(caps)
    assert plan_44.query.sm_count == 44


def test_paged_decode_scratch_envelope_matches_split_kv_and_head_splits() -> None:
    q = _query(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        page_size=128,
        max_batch=4,
        max_q_per_req=1,
        sm_count=48,
    )
    base = _tuning.default_config(q, SM121_48)
    assert base.split_kv is True
    base_bytes = sum(
        s.nbytes for s in _preparation.scratch_specs(q, base, torch.device("cpu"))
    )
    def_cfgs = [cfg for _, cfg in _tuning.TUNING.choices(q, SM121_48)]
    max_cand_bytes = max(
        sum(s.nbytes for s in _preparation.scratch_specs(q, c, torch.device("cpu")))
        for c in def_cfgs
    )
    # With the 2-wave runtime max_splits rung (2 * base.max_splits), peak
    # candidate scratch stays bounded by 2x base and within the 256 MiB cap.
    assert max_cand_bytes == 2 * base_bytes
    assert max_cand_bytes <= 256 << 20
    unsplit = [c for c in def_cfgs if not c.split_kv]
    assert unsplit
    assert _preparation.scratch_specs(q, unsplit[0], torch.device("cpu")) == ()


# ---------------------------------------------------------------------------
# GPU parity, CUDAGraph, live PreparationSession autotune, and active-SM tests
# ---------------------------------------------------------------------------


def _dequant_nvfp4_block16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (vals * sf).to(torch.bfloat16)


def _nvfp4_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
) -> torch.Tensor:
    k_bf16 = _dequant_nvfp4_block16(k_cache, k_scales)
    v_bf16 = _dequant_nvfp4_block16(v_cache, v_scales)
    ref, _ = paged_attention_reference(
        q.contiguous(),
        k_bf16,
        v_bf16,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=-1,
        attention_sink_bias=None,
    )
    return ref


def _make_decode_inputs(
    *,
    device: torch.device,
    kv_dtype: str,
    hq: int,
    hkv: int,
    dqk: int,
    dvo: int,
    page_size: int,
    batch: int,
    q_per_req: int,
    seq_len: int,
    seed: int = 20261221,
):
    torch.manual_seed(seed)
    total_q = batch * q_per_req
    pages_per_req = (seq_len + page_size - 1) // page_size
    num_pages = batch * pages_per_req
    q = torch.randn((total_q, hq, dqk), device=device, dtype=torch.bfloat16) * 0.25
    k_scales = v_scales = k_descale = v_descale = None

    if kv_dtype.startswith("nvfp4"):
        # Deterministic valid E2M1 nibbles and E4M3 scales (no NaN/Inf).
        k_cache = torch.randint(
            0,
            256,
            (num_pages, page_size, hkv, dqk // 2),
            device=device,
            dtype=torch.uint8,
        )
        v_cache = torch.randint(
            0,
            256,
            (num_pages, page_size, hkv, dvo // 2),
            device=device,
            dtype=torch.uint8,
        )
        scale_vals = torch.tensor(
            [0x28, 0x30, 0x34, 0x38, 0x3C], device=device, dtype=torch.uint8
        )
        k_scales = scale_vals[
            torch.randint(
                0,
                scale_vals.numel(),
                (num_pages, page_size, hkv, dqk // 16),
                device=device,
            )
        ]
        v_scales = scale_vals[
            torch.randint(
                0,
                scale_vals.numel(),
                (num_pages, page_size, hkv, dvo // 16),
                device=device,
            )
        ]
    elif kv_dtype == "float8_e4m3fn":
        k_raw = torch.randn((num_pages, page_size, hkv, dqk), device=device) * 0.5
        v_raw = torch.randn((num_pages, page_size, hkv, dvo), device=device) * 0.5
        kd = float(k_raw.abs().amax()) / 448.0
        vd = float(v_raw.abs().amax()) / 448.0
        k_cache = (k_raw / kd).to(torch.float8_e4m3fn)
        v_cache = (v_raw / vd).to(torch.float8_e4m3fn)
        k_descale = torch.tensor([kd], device=device, dtype=torch.float32)
        v_descale = torch.tensor([vd], device=device, dtype=torch.float32)
    else:
        k_cache = (
            torch.randn((num_pages, page_size, hkv, dqk), device=device) * 0.5
        ).to(torch.bfloat16)
        v_cache = (
            torch.randn((num_pages, page_size, hkv, dvo), device=device) * 0.5
        ).to(torch.bfloat16)

    page_table = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        .view(batch, pages_per_req)
        .contiguous()
    )
    cache_seqlens = torch.full((batch,), seq_len, device=device, dtype=torch.int32)
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, device=device, dtype=torch.int32
    )
    out = torch.full(
        (total_q, hq, dvo), float("nan"), device=device, dtype=torch.bfloat16
    )

    def reference(q_tensor: torch.Tensor) -> torch.Tensor:
        if kv_dtype.startswith("nvfp4"):
            return _nvfp4_reference(
                q_tensor,
                k_cache,
                k_scales,
                v_cache,
                v_scales,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
            )
        kd_req = k_descale.expand(batch).contiguous() if k_descale is not None else None
        vd_req = v_descale.expand(batch).contiguous() if v_descale is not None else None
        ref, _ = paged_attention_reference(
            q_tensor.contiguous(),
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            k_descale=kd_req,
            v_descale=vd_req,
            causal=True,
            window_left=-1,
            attention_sink_bias=None,
        )
        return ref

    bind_kwargs = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        k_descale=k_descale,
        v_descale=v_descale,
        k_scales=k_scales,
        v_scales=v_scales,
    )
    return bind_kwargs, out, reference


@pytest.mark.parametrize(
    (
        "kv_dtype",
        "hq",
        "hkv",
        "dqk",
        "dvo",
        "page_size",
        "batch",
        "q_per_req",
        "seq_len",
    ),
    [
        ("bfloat16", 32, 4, 128, 128, 64, 2, 1, 512),
        ("float8_e4m3fn", 32, 4, 64, 64, 64, 1, 1, 512),
        ("float8_e4m3fn", 32, 4, 128, 128, 64, 2, 1, 512),
        ("nvfp4_4o6k", 16, 2, 128, 128, 128, 4, 1, 512),
        ("nvfp4_4o6k", 16, 2, 128, 128, 128, 1, 8, 512),
    ],
)
@torch.no_grad()
def test_paged_decode_tunable_variants_parity_and_cuda_graph_gpu(
    kv_dtype: str,
    hq: int,
    hkv: int,
    dqk: int,
    dvo: int,
    page_size: int,
    batch: int,
    q_per_req: int,
    seq_len: int,
) -> None:
    device = require_b12x()
    kv_arg = (
        kv_dtype
        if kv_dtype.startswith("nvfp4")
        else (torch.float8_e4m3fn if kv_dtype == "float8_e4m3fn" else torch.bfloat16)
    )
    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_per_req,
        kv_dtype=kv_arg,
        window_left=-1,
        causal=True,
        has_sinks=False,
    )
    ident = detect_device(device).identity
    probe = paged_decode.plan(caps)
    default_choices = [cfg for _, cfg in _tuning.TUNING.choices(probe.query, ident)]
    assert len(default_choices) >= 2

    bind_kwargs, out, ref_fn = _make_decode_inputs(
        device=device,
        kv_dtype=kv_dtype,
        hq=hq,
        hkv=hkv,
        dqk=dqk,
        dvo=dvo,
        page_size=page_size,
        batch=batch,
        q_per_req=q_per_req,
        seq_len=seq_len,
    )
    expected = ref_fn(bind_kwargs["q"])
    q_neg = -bind_kwargs["q"]
    expected_neg = ref_fn(q_neg)
    atol = 4e-2 if kv_dtype != "bfloat16" else 2e-2

    for cfg in default_choices:
        decl = paged_decode.plan(caps, override=cfg)
        holder: dict[str, object] = {}

        def prepare_call(state, _decl=decl, _holder=holder):
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in _decl.scratch_specs()
            ]
            binding = state.bind(plan=_decl, scratch=scratch, output=out, **bind_kwargs)
            _holder["state"] = state
            _holder["binding"] = binding
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(scratch, binding)
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=2
        ) as session:
            session.prepare((decl.request(name="pd", prepare_call=prepare_call),))
            session.freeze()
            st = holder["state"]
            bd = holder["binding"]
            with kernel_resolution_guard("paged_decode tunable variant replay"):
                out.fill_(float("nan"))
                st.run(bd)
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float(), expected.float(), rtol=2e-2, atol=atol
                )

                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        st.run(bd)
                    bind_kwargs["q"].copy_(q_neg)
                    out.fill_(float("nan"))
                    alloc_before = torch.cuda.memory_allocated(device)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.cuda.memory_allocated(device) == alloc_before
                    assert torch.isfinite(out).all()
                    torch.testing.assert_close(
                        out.float(), expected_neg.float(), rtol=2e-2, atol=atol
                    )
                finally:
                    graph.reset()
                    bind_kwargs["q"].neg_()


@pytest.mark.parametrize(
    (
        "kv_dtype",
        "hq",
        "hkv",
        "dqk",
        "dvo",
        "page_size",
        "batch",
        "q_per_req",
        "seq_len",
    ),
    [
        ("float8_e4m3fn", 32, 4, 64, 64, 64, 1, 1, 2048),
        ("nvfp4_4o6k", 16, 2, 128, 128, 128, 8, 1, 2048),
        ("nvfp4_4o6k", 16, 2, 128, 128, 128, 1, 8, 2048),
    ],
)
@torch.no_grad()
def test_paged_decode_live_preparation_autotune_race_gpu(
    tmp_path,
    kv_dtype: str,
    hq: int,
    hkv: int,
    dqk: int,
    dvo: int,
    page_size: int,
    batch: int,
    q_per_req: int,
    seq_len: int,
) -> None:
    device = require_b12x()
    kv_arg = kv_dtype if kv_dtype.startswith("nvfp4") else torch.float8_e4m3fn
    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_per_req,
        kv_dtype=kv_arg,
        window_left=-1,
        causal=True,
        has_sinks=False,
    )
    bind_kwargs, out, ref_fn = _make_decode_inputs(
        device=device,
        kv_dtype=kv_dtype,
        hq=hq,
        hkv=hkv,
        dqk=dqk,
        dvo=dvo,
        page_size=page_size,
        batch=batch,
        q_per_req=q_per_req,
        seq_len=seq_len,
    )
    expected = ref_fn(bind_kwargs["q"])

    with autotune_effort("default"):
        decl = paged_decode.plan(caps)

    holder: dict[str, object] = {}

    q_seed = bind_kwargs["q"].clone()

    def make_call(state):
        specs = _preparation.scratch_specs(state.query, state.config, device)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = state.bind(plan=decl, scratch=scratch, output=out, **bind_kwargs)
        holder["state"] = state
        holder["binding"] = binding
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: bind_kwargs["q"].copy_(q_seed),
            output=out,
            owners=(scratch, binding, q_seed),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=str(tmp_path),
        compile_workers=2,
        samples=5,
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="pd_autotune",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        session.freeze()
        assert decl.selection.source == "tuned"
        st = holder["state"]
        bd = holder["binding"]
        with kernel_resolution_guard("paged_decode live autotune replay"):
            out.fill_(float("nan"))
            st.run(bd)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(
                out.float(), expected.float(), rtol=2e-2, atol=4e-2
            )

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    st.run(bd)
                out.fill_(float("nan"))
                alloc_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
                torch.testing.assert_close(
                    out.float(), expected.float(), rtol=2e-2, atol=4e-2
                )
            finally:
                graph.reset()


@torch.no_grad()
def test_paged_decode_live_active_sm_limit_gpu() -> None:
    device = require_b12x()
    active_sms = get_active_sm_count(device)
    if active_sms <= 40:
        pytest.skip(f"requires GPU with >40 active SMs, got {active_sms}")

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=6,
        max_q_per_req=1,
        kv_dtype=torch.float8_e4m3fn,
        window_left=-1,
        causal=True,
        has_sinks=False,
    )
    uncapped_plan = paged_decode.plan(caps)
    assert uncapped_plan.query.sm_count == active_sms

    with limit_active_sm_count(40):
        capped_plan = paged_decode.plan(caps)
        assert capped_plan.query.sm_count == 40
        ident = detect_device(device).identity
        if ident.compute_capability == (12, 1):
            cfg_capped = _tuning.default_config(capped_plan.query, ident)
            assert (cfg_capped.split_kv, cfg_capped.max_splits) == (False, 1)

        bind_kwargs, out, ref_fn = _make_decode_inputs(
            device=device,
            kv_dtype="float8_e4m3fn",
            hq=32,
            hkv=4,
            dqk=128,
            dvo=128,
            page_size=64,
            batch=6,
            q_per_req=1,
            seq_len=512,
        )
        expected = ref_fn(bind_kwargs["q"])
        holder: dict[str, object] = {}

        def prepare_call(state):
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in capped_plan.scratch_specs()
            ]
            binding = state.bind(
                plan=capped_plan, scratch=scratch, output=out, **bind_kwargs
            )
            holder["state"] = state
            holder["binding"] = binding
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(scratch, binding)
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=2
        ) as session:
            session.prepare(
                (capped_plan.request(name="pd_40sm", prepare_call=prepare_call),)
            )
            session.freeze()
            st = holder["state"]
            bd = holder["binding"]
            with kernel_resolution_guard("paged_decode 40-SM capped replay"):
                out.fill_(float("nan"))
                st.run(bd)
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float(), expected.float(), rtol=2e-2, atol=4e-2
                )
