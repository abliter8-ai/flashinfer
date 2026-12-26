"""SM121 paged_decode default split-KV tuning, autotuner knob, and graph parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import paged_decode
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention.paged_decode import _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
)

from ..conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "Synthetic SM120-48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 160, "Synthetic SM103")


def _query(**changes) -> _tuning.PagedDecodeQuery:
    return replace(
        _tuning.PagedDecodeQuery(
            kv_dtype="float8_e4m3fn",
            num_q_heads=16,
            num_kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            max_batch=1,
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


@pytest.mark.parametrize("kv_dtype", ["float8_e4m3fn", "bfloat16"])
@pytest.mark.parametrize("window_left", [127, 511, 1023])
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "batch", "max_q_per_req", "head_dim"),
    [
        (16, 2, 2, 8, 128),
        (16, 2, 4, 8, 128),
        (16, 2, 6, 8, 128),
        (16, 2, 12, 8, 128),
        (8, 1, 4, 8, 128),
        (16, 1, 4, 4, 128),
        (32, 4, 1, 8, 128),
        (16, 2, 4, 8, 64),
    ],
)
def test_sm121_non_causal_windowed_drafter_defaults_unsplit(
    kv_dtype: str,
    window_left: int,
    num_q_heads: int,
    num_kv_heads: int,
    batch: int,
    max_q_per_req: int,
    head_dim: int,
) -> None:
    q = _query(
        kv_dtype=kv_dtype,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        max_batch=batch,
        max_q_per_req=max_q_per_req,
        window_left=window_left,
        causal=False,
    )
    cfg = _tuning.TUNING.default_config(q, SM121)
    expected_stages = 16 if kv_dtype == "float8_e4m3fn" else 9
    assert cfg.split_kv is False
    assert cfg.max_splits == 1
    assert cfg.head_splits == 1
    assert cfg.num_stages == expected_stages
    _tuning.validate_config(q, cfg, SM121)
    assert _preparation.scratch_specs(q, cfg, SM121) == ()

    # Non-SM121 architectures retain split_kv=True for batch <= 12.
    for other in (SM120, SM120_LOW, SM103, None):
        other_cfg = _tuning.TUNING.default_config(q, other)
        assert other_cfg.split_kv is True
        assert other_cfg.num_stages == expected_stages


@pytest.mark.parametrize("kv_dtype", ["float8_e4m3fn", "bfloat16"])
@pytest.mark.parametrize(
    (
        "num_q_heads",
        "num_kv_heads",
        "batch",
        "max_q_per_req",
        "head_dim",
        "window_left",
    ),
    [
        (16, 2, 1, 8, 128, 511),
        (16, 2, 1, 8, 128, 1023),
        (16, 1, 2, 4, 128, 1023),
        (16, 1, 4, 8, 128, 1023),
        (16, 1, 8, 8, 128, 1023),
        (16, 2, 2, 8, 256, 1023),
        (16, 2, 2, 8, 128, -1),
        (16, 2, 6, 8, 128, -1),
        (16, 2, 2, 8, 128, 1024),
        (16, 2, 2, 8, 128, 2047),
        (16, 2, 6, 8, 128, 4095),
    ],
)
def test_sm121_non_causal_low_cta_or_wide_window_stays_split(
    kv_dtype: str,
    num_q_heads: int,
    num_kv_heads: int,
    batch: int,
    max_q_per_req: int,
    head_dim: int,
    window_left: int,
) -> None:
    q = _query(
        kv_dtype=kv_dtype,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        max_batch=batch,
        max_q_per_req=max_q_per_req,
        window_left=window_left,
        causal=False,
    )
    cfg = _tuning.TUNING.default_config(q, SM121)
    assert cfg.split_kv is True
    assert cfg.max_splits >= 4
    assert cfg.num_stages == _tuning.TUNING.default_config(q, SM120).num_stages


@pytest.mark.parametrize(
    ("kv_dtype", "page_size", "batch", "num_kv_heads"),
    [
        ("float8_e4m3fn", 64, 16, 2),
        ("float8_e4m3fn", 64, 24, 2),
        ("float8_e4m3fn", 64, 8, 4),
        ("bfloat16", 64, 16, 2),
        ("bfloat16", 64, 32, 2),
        ("nvfp4_4o6k", 128, 25, 2),
        ("nvfp4_4o6k", 128, 16, 4),
    ],
)
def test_sm121_single_split_budget_disables_split_kv(
    kv_dtype: str, page_size: int, batch: int, num_kv_heads: int
) -> None:
    q = _query(
        kv_dtype=kv_dtype,
        num_q_heads=num_kv_heads * 8,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=1,
        window_left=-1,
        causal=True,
        sm_count=48,
    )
    cfg = _tuning.TUNING.default_config(q, SM121)
    assert cfg.split_kv is False
    assert cfg.max_splits == 1
    _tuning.validate_config(q, cfg, SM121)
    assert _preparation.scratch_specs(q, cfg, SM121) == ()

    # Non-SM121 devices preserve existing behavior unchanged.
    for other in (SM120_LOW, SM103, None):
        other_cfg = _tuning.TUNING.default_config(q, other)
        assert other_cfg.split_kv is True


def test_audit_exposes_split_kv_knob_and_preserves_legacy_split_baseline() -> None:
    assert _tuning.TUNING.candidate_contract_version == 12
    assert [k.name for k in _tuning.TUNING.knobs] == [
        "head_splits",
        "split_kv",
        "max_splits",
        "stage_rows",
        "num_stages",
    ]

    # Non-causal windowed drafter on SM121: default_config is unsplit, while
    # default effort races a bounded neighborhood including split_kv=True with
    # a runtime-bound max_splits wave ladder and stage_rows=32.
    q_nc = _query(max_batch=2, max_q_per_req=8, window_left=1023, causal=False)
    default_nc = _tuning.TUNING.default_config(q_nc, SM121)
    assert (default_nc.split_kv, default_nc.max_splits) == (False, 1)
    assert {
        c
        for _, c in _tuning.TUNING.choices(replace(q_nc, autotune_effort="off"), SM121)
    } == {default_nc}
    default_choices_nc = {c for _, c in _tuning.TUNING.choices(q_nc, SM121)}
    assert default_nc in default_choices_nc
    assert {c.split_kv for c in default_choices_nc} == {False, True}
    assert {c.stage_rows for c in default_choices_nc} == {16, 32}
    assert len({_preparation._compile_key(q_nc, c) for c in default_choices_nc}) <= 10
    audit_nc = {
        c
        for _, c in _tuning.TUNING.choices(
            replace(q_nc, autotune_effort="audit"), SM121
        )
    }
    assert default_choices_nc <= audit_nc
    assert {c.split_kv for c in audit_nc} == {False, True}
    assert {c.stage_rows for c in audit_nc} == {16, 32}
    assert replace(default_nc, split_kv=True, max_splits=12) in audit_nc
    for cfg in audit_nc:
        _tuning.validate_config(q_nc, cfg, SM121)
        if not cfg.split_kv:
            assert cfg.max_splits == 1
        else:
            assert 2 <= cfg.max_splits <= _tuning.MAX_SPLITS

    # Full-context causal decode on SM121: default stays split, audit also reaches split_kv=False.
    q_full = _query(max_batch=1, max_q_per_req=1, window_left=-1, causal=True)
    default_full = _tuning.TUNING.default_config(q_full, SM121)
    assert (default_full.split_kv, default_full.max_splits) == (True, 24)
    audit_full = {
        c
        for _, c in _tuning.TUNING.choices(
            replace(q_full, autotune_effort="audit"), SM121
        )
    }
    assert default_full in audit_full
    assert replace(default_full, split_kv=False, max_splits=1) in audit_full
    for cfg in audit_full:
        _tuning.validate_config(q_full, cfg, SM121)


@pytest.mark.parametrize(
    (
        "kv_dtype",
        "hq",
        "hkv",
        "dqk",
        "dvo",
        "batch",
        "q_per_req",
        "seq_len",
        "window_left",
        "causal",
        "exp_split",
    ),
    [
        ("float8_e4m3fn", 16, 2, 128, 128, 2, 8, 2048, 127, False, False),
        ("float8_e4m3fn", 16, 2, 128, 128, 2, 8, 2048, 511, False, False),
        ("float8_e4m3fn", 16, 2, 128, 128, 2, 8, 2048, 1023, False, False),
        ("float8_e4m3fn", 16, 2, 128, 128, 6, 8, 2048, 1023, False, False),
        ("bfloat16", 16, 2, 128, 128, 2, 8, 2048, 1023, False, False),
        ("bfloat16", 16, 2, 128, 128, 6, 8, 2048, 1023, False, False),
        ("float8_e4m3fn", 16, 2, 128, 128, 16, 1, 1024, -1, True, False),
        ("bfloat16", 16, 2, 128, 128, 16, 1, 1024, -1, True, False),
    ],
)
def test_sm121_paged_decode_default_cuda_graph_replay_parity(
    kv_dtype: str,
    hq: int,
    hkv: int,
    dqk: int,
    dvo: int,
    batch: int,
    q_per_req: int,
    seq_len: int,
    window_left: int,
    causal: bool,
    exp_split: bool,
) -> None:
    require_b12x()
    device = torch.device("cuda")
    if detect_device(device).identity.compute_capability != (12, 1):
        pytest.skip("SM121-only default verification")

    torch.manual_seed(121)
    page_size = 64
    pages_per_req = (seq_len + page_size - 1) // page_size
    num_pages = batch * pages_per_req + 4
    total_q = batch * q_per_req
    q = torch.randn((total_q, hq, dqk), device=device, dtype=torch.bfloat16) * 0.25
    kv_dt = torch.float8_e4m3fn if kv_dtype == "float8_e4m3fn" else torch.bfloat16
    if kv_dtype == "float8_e4m3fn":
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
        k_descale = v_descale = None

    page_table = (
        torch.arange(batch * pages_per_req, device=device, dtype=torch.int32)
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
    inputs = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=None,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    caps = paged_decode.Caps(
        device="cuda",
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_per_req,
        kv_dtype=kv_dt,
        window_left=window_left,
        causal=causal,
        has_sinks=False,
    )
    decl = paged_decode.plan(caps)
    binding_holder: dict[str, object] = {}

    def prepare_call(state):
        scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in decl.scratch_specs()
        ]
        binding = state.bind(plan=decl, scratch=scratch, output=out, **inputs)
        binding_holder["state"] = state
        binding_holder["binding"] = binding
        return PreparedCall(run=lambda: state.run(binding), output=out)

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((decl.request(name="pd", prepare_call=prepare_call),))
        session.freeze()
        cfg = decl.selection.config
        assert cfg.split_kv is exp_split
        assert cfg.max_splits == 1
        assert decl.scratch_specs() == ()

        def _ref():
            kd_req = (
                k_descale.expand(batch).contiguous() if k_descale is not None else None
            )
            vd_req = (
                v_descale.expand(batch).contiguous() if v_descale is not None else None
            )
            ref, _ = paged_attention_reference(
                q.contiguous(),
                k_cache,
                v_cache,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                k_descale=kd_req,
                v_descale=vd_req,
                causal=causal,
                window_left=window_left,
                attention_sink_bias=None,
            )
            return ref

        expected = _ref()
        st = binding_holder["state"]
        bd = binding_holder["binding"]
        with kernel_resolution_guard("SM121 paged_decode default replay"):
            out.fill_(float("nan"))
            st.run(bd)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            atol = 3e-2 if kv_dtype == "float8_e4m3fn" else 2e-2
            torch.testing.assert_close(
                out.float(), expected.float(), rtol=2e-2, atol=atol
            )

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    st.run(bd)
                q.neg_()
                expected_neg = _ref()
                out.fill_(float("nan"))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float(), expected_neg.float(), rtol=2e-2, atol=atol
                )
            finally:
                graph.reset()
