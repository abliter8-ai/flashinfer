"""Contract, operand-validation, cache-key, FakeTensor, and device-context tests for quantization.mla_norm_mxfp8."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.quantization import mla_norm_mxfp8, mxfp8
import b12x.quantization.mla_norm_mxfp8._preparation as prep
import b12x.quantization.mla_norm_mxfp8._reduce_norm as rn
from tests.experimental.b12x.quantization.test_mla_reduce_norm_and_swa import (
    _dequant_swa_rows,
    _ref_apply_kv_rope_tail64,
    _ref_pack_swa_mxfp8_rows,
    _ref_rmsnorm,
)


def _mock_projection_and_norm(
    *,
    kv_rope_dim: int = 0,
    fuse_kv_rope: bool = False,
    split_angles: bool = False,
    quantize_swa_kv: bool = False,
):
    proj = SimpleNamespace(
        query=SimpleNamespace(
            recipe="mxfp8",
            workspace_form="provided",
            output_mode="provided",
            alpha_mode="unit",
        ),
        core=SimpleNamespace(
            device="cuda:1",
            reduction=object(),
            lowering=SimpleNamespace(
                n=1792,
                l=1,
                c_dtype="bfloat16",
                programmatic_serialization=False,
                policy=SimpleNamespace(split_k_slices=4, split_k_atomic_bf16=False),
            ),
        ),
    )
    norm = SimpleNamespace(
        query=mla_norm_mxfp8.Query(
            rows=16,
            query_weight_dtype="bfloat16",
            kv_weight_dtype="bfloat16",
            kv_rope_dim=kv_rope_dim,
            fuse_kv_rope=fuse_kv_rope,
            split_angles=split_angles,
            quantize_swa_kv=quantize_swa_kv,
        ),
        programmatic_serialization=False,
    )
    return proj, norm


def test_supports_reduce_norm_and_prepare_cache_key_parity(monkeypatch):
    # 1. supports_reduce_norm rejects kv_rope_dim > 0 and quantize_swa_kv=True.
    assert not rn.supports_reduce_norm(*_mock_projection_and_norm(kv_rope_dim=64))
    assert not rn.supports_reduce_norm(*_mock_projection_and_norm(quantize_swa_kv=True))

    proj_ok, norm_ok = _mock_projection_and_norm(kv_rope_dim=0)
    assert rn.supports_reduce_norm(proj_ok, norm_ok)

    # 2. prepare_reduce_norm and _NormalizePartials.run produce IDENTICAL _program cache keys
    #    for both SWA (default write_kv=False) and non-SWA (default write_kv=True),
    #    and clamp split_angles=False whenever fuse_kv_rope=False.
    @contextmanager
    def spy_cuda_device(_target):
        yield

    monkeypatch.setattr(torch.cuda, "device", spy_cuda_device)

    class _FakeLaunch:
        def __getitem__(self, _grid):
            return lambda *_args: None

    captured: list[tuple[object, ...]] = []

    def spy_program(*args):
        captured.append(args)
        return _FakeLaunch()

    monkeypatch.setattr(rn, "_program", spy_program)

    partials = SimpleNamespace(
        shape=(4, 16, 1792),
        is_contiguous=lambda: True,
        device=torch.device("cuda", 1),
    )
    qw = SimpleNamespace(dtype=torch.bfloat16)
    kw = SimpleNamespace(dtype=torch.bfloat16)
    swa_cache = SimpleNamespace(
        shape=(2, 128 * 528), stride=lambda d: 128 * 528 if d == 0 else 1
    )
    swa_slots = SimpleNamespace(dtype=torch.int64)

    # Non-SWA: explicit split_angles=True with fuse_kv_rope=False must still warm split_angles=False.
    assert (
        rn.prepare_reduce_norm(
            proj_ok,
            norm_ok,
            fuse_kv_rope=False,
            split_angles=True,
            fuse_swa_write=False,
        )
        is True
    )
    np_non_swa = rn._NormalizePartials(
        16,
        (
            qw,
            kw,
            None,
            None,
            None,
            None,
            None,
            SimpleNamespace(dtype=torch.float8_e8m0fnu),
        ),
        False,
        False,
        False,
        True,
        False,
        False,
        write_kv=True,
    )
    np_non_swa.run(partials, None, 16 * 1792, 0, False)
    assert len(captured) == 2
    assert captured[0] == captured[1]

    # SWA: prepare_reduce_norm(fuse_swa_write=True) matches run_reduce_norm_with_swa default write_kv=False.
    captured.clear()
    assert rn.prepare_reduce_norm(proj_ok, norm_ok, fuse_swa_write=True) is True
    np_swa = rn._NormalizePartials(
        16,
        (qw, kw, None, None, None, None, None, None),
        False,
        False,
        False,
        True,
        False,
        False,
        fuse_swa_write=True,
        swa_cache=swa_cache,
        swa_slots=swa_slots,
        swa_page_size=128,
        write_kv=False,
    )
    np_swa.run(partials, None, 16 * 1792, 0, False)
    assert len(captured) == 2
    assert captured[0] == captured[1]

    # Plan-derived fuse_kv_rope / split_angles defaults when omitted in prepare_reduce_norm.
    proj_rope, norm_rope = _mock_projection_and_norm(
        fuse_kv_rope=True, split_angles=True
    )
    captured.clear()
    assert rn.prepare_reduce_norm(proj_rope, norm_rope) is True
    assert len(captured) == 1
    assert captured[0][8] is True
    assert captured[0][9] is True


def test_device_scoping_across_materialize_state_run_swa_quant_and_reduce_norm(
    monkeypatch,
):
    events: list[tuple[object, ...]] = []

    @contextmanager
    def spy_cuda_device(target):
        events.append(("enter", target))
        try:
            yield
        finally:
            events.append(("exit", target))

    monkeypatch.setattr(torch.cuda, "device", spy_cuda_device)

    # 1. plan().materialize rejects ordinal=None and wraps compile_norm + load_programs.
    q = mla_norm_mxfp8.Query(
        rows=16, query_weight_dtype="bfloat16", kv_weight_dtype="bfloat16"
    )
    p = mla_norm_mxfp8.plan(q)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        p._materialize(
            SimpleNamespace(config=mla_norm_mxfp8.Config(False)),
            SimpleNamespace(ordinal=None),
        )

    monkeypatch.setattr(
        prep,
        "compile_norm",
        lambda payload, pdl, ordinal, fused: events.append(("compile", ordinal, fused))
        or "prog",
    )
    monkeypatch.setattr(
        prep, "load_programs", lambda prog: events.append(("load", prog))
    )
    monkeypatch.setattr(prep, "attach_programs", lambda state, prog: state)
    state = p._materialize(
        SimpleNamespace(config=mla_norm_mxfp8.Config(False)),
        SimpleNamespace(ordinal=2),
    )
    assert state.device == torch.device("cuda", 2)
    assert events == [
        ("enter", torch.device("cuda", 2)),
        ("compile", 2, prep._DEFAULT_FUSED_GRID),
        ("load", "prog"),
        ("exit", torch.device("cuda", 2)),
    ]

    # 2. State.run wraps Triton/CuTe launch in torch.cuda.device(self.device).
    class _FakeLaunch:
        def __getitem__(self, grid):
            def _call(*_args, **_kwargs):
                events.append(("launch", grid))

            return _call

    events.clear()
    dev = torch.device("cpu")
    rows = 16
    val_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
    cpu_state = prep.State(q, dev, False, _FakeLaunch(), fused_grid=False)
    cpu_state.run(
        torch.empty((rows, 1792), dtype=torch.bfloat16),
        torch.empty((1280,), dtype=torch.bfloat16),
        torch.empty((512,), dtype=torch.bfloat16),
        torch.empty((rows, 1280), dtype=torch.bfloat16),
        torch.empty((rows, 512), dtype=torch.bfloat16),
        torch.empty(val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(sr_shape, dtype=torch.uint8),
        torch.empty(sm_shape, dtype=torch.uint8),
    )
    assert events == [("enter", dev), ("launch", (16, 2, 1)), ("exit", dev)]

    # 3. _NormalizePartials.run wraps BOTH _program resolution AND launch inside torch.cuda.device.
    monkeypatch.setattr(
        rn,
        "_program",
        lambda *args: events.append(("program", args[0])) or _FakeLaunch(),
    )
    events.clear()
    partials = torch.empty((4, rows, 1792), dtype=torch.float32)
    projected = torch.empty((rows, 1792), dtype=torch.bfloat16)
    qw = torch.empty((1280,), dtype=torch.bfloat16)
    kw = torch.empty((512,), dtype=torch.bfloat16)
    qbf = torch.empty((rows, 1280), dtype=torch.bfloat16)
    kv = torch.empty((rows, 512), dtype=torch.bfloat16)
    enc = torch.empty(val_shape, dtype=torch.float8_e4m3fn)
    sr = torch.empty(sr_shape, dtype=torch.uint8)
    sm = torch.empty(sm_shape, dtype=torch.uint8)
    norm_partials = rn._NormalizePartials(
        rows,
        (qw, kw, None, qbf, kv, enc, sr, sm),
        False,
        False,
        False,
        True,
        False,
        False,
        write_kv=False,
    )
    norm_partials.run(partials, projected, rows * 1792, 0, False)
    assert events == [
        ("enter", dev),
        ("program", None),
        ("launch", (16, 2, 1)),
        ("exit", dev),
    ]

    # 4a. run_swa_quant bypasses physical torch.cuda.device switching during FakeTensor tracing
    #     (so fake CUDA tracing works without touching physical CUDA devices),
    # 4b. and still enters torch.cuda.device(device) under Dynamo compilation.
    monkeypatch.setattr(
        torch.library,
        "wrap_triton",
        lambda _fn: _FakeLaunch(),
    )
    events.clear()
    with FakeTensorMode():
        fake_proj = torch.empty((rows, 1792), dtype=torch.bfloat16, device="cuda:0")
        fake_qw = torch.empty((1280,), dtype=torch.bfloat16, device="cuda:0")
        fake_kw = torch.empty((512,), dtype=torch.bfloat16, device="cuda:0")
        fake_vals = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
        fake_sm = torch.empty(sm_shape, dtype=torch.uint8, device="cuda:0")
        mla_norm_mxfp8.run_swa_quant(
            fake_proj,
            fake_qw,
            fake_kw,
            out_encoded_bases=(fake_vals, None, fake_sm),
        )
    assert events == [("launch", (16, 2, 1))]

    events.clear()
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    with FakeTensorMode():
        fake_proj = torch.empty((rows, 1792), dtype=torch.bfloat16, device="cuda:0")
        fake_qw = torch.empty((1280,), dtype=torch.bfloat16, device="cuda:0")
        fake_kw = torch.empty((512,), dtype=torch.bfloat16, device="cuda:0")
        fake_vals = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
        fake_sm = torch.empty(sm_shape, dtype=torch.uint8, device="cuda:0")
        mla_norm_mxfp8.run_swa_quant(
            fake_proj,
            fake_qw,
            fake_kw,
            out_encoded_bases=(fake_vals, None, fake_sm),
        )
    assert events == [
        ("enter", torch.device("cuda", 0)),
        ("launch", (16, 2, 1)),
        ("exit", torch.device("cuda", 0)),
    ]

    # 5. _run_impl wraps execution.run(...) in torch.cuda.device(a.device).
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _SpyCore:
        lowering: object
        reduction: object = None

    @dataclass(frozen=True)
    class _SpyProj:
        core: _SpyCore

        def run(self, *_args):
            events.append(("gemm_run", self.core.reduction.rows))

    spy_proj = _SpyProj(
        core=_SpyCore(
            lowering=SimpleNamespace(
                policy=SimpleNamespace(split_k_slices=4, split_k_atomic_bf16=False)
            )
        )
    )
    spy_norm = SimpleNamespace(
        query=mla_norm_mxfp8.Query(
            rows=rows, query_weight_dtype="bfloat16", kv_weight_dtype="bfloat16"
        ),
        programmatic_serialization=False,
    )
    monkeypatch.setattr(rn, "plan_from_handle", lambda h: h)
    monkeypatch.setattr(
        rn,
        "require_prepared",
        lambda handle, _op, _dev: spy_proj if handle == 1 else spy_norm,
    )
    monkeypatch.setattr(rn, "supports_reduce_norm", lambda _p, _n: True)
    monkeypatch.setattr(rn, "dense_scale_view_from_storage", lambda s, _m, _k: s)
    orig_validate = rn._validate_reduce_norm_operands
    monkeypatch.setattr(
        rn, "_validate_reduce_norm_operands", lambda **_kw: (False, False, False)
    )
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: False)
    events.clear()
    with FakeTensorMode():
        fake_a = torch.empty((rows, 128), dtype=torch.float8_e4m3fn, device="cuda:0")
        fake_as = torch.empty((1, 1, 4, 32, 4, 4), dtype=torch.uint8, device="cuda:0")
        fake_b = torch.empty((1792, 128), dtype=torch.float8_e4m3fn, device="cuda:0")
        fake_bs = torch.empty((14, 1, 4, 32, 4, 4), dtype=torch.uint8, device="cuda:0")
        fake_qw = torch.empty((1280,), dtype=torch.bfloat16, device="cuda:0")
        fake_kw = torch.empty((512,), dtype=torch.bfloat16, device="cuda:0")
        fake_proj = torch.empty((rows, 1792), dtype=torch.bfloat16, device="cuda:0")
        fake_ws = torch.empty(
            (rows * 1792 * 4 * 4,), dtype=torch.uint8, device="cuda:0"
        )
        fake_qbf = torch.empty((rows, 1280), dtype=torch.bfloat16, device="cuda:0")
        fake_kv = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda:0")
        fake_enc = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
        fake_sr = torch.empty(sr_shape, dtype=torch.uint8, device="cuda:0")
        fake_sm = torch.empty(sm_shape, dtype=torch.uint8, device="cuda:0")
        rn._run_impl(
            fake_a,
            fake_as,
            fake_b,
            fake_bs,
            fake_qw,
            fake_kw,
            fake_proj,
            fake_ws,
            fake_qbf,
            fake_kv,
            fake_enc,
            fake_sr,
            fake_sm,
            1,
            2,
        )
    assert events == [
        ("enter", torch.device("cuda", 0)),
        ("gemm_run", rows),
        ("exit", torch.device("cuda", 0)),
    ]

    # 6. reduce_norm_partials rejects non-tensor partials with ValueError (not AttributeError)
    #    and guards FakeTensor partials without calling data_ptr().
    monkeypatch.setattr(rn, "_validate_reduce_norm_operands", orig_validate)
    with pytest.raises(ValueError, match="reduce_norm_partials requires"):
        mla_norm_mxfp8.reduce_norm_partials(
            None, qw, kw, projected, qbf, kv, enc, sr, sm
        )
    with FakeTensorMode():
        fake_partials = torch.empty(
            (4, rows, 1792), dtype=torch.float32, device="cuda:0"
        )
        with pytest.raises(ValueError, match="qw device"):
            mla_norm_mxfp8.reduce_norm_partials(
                fake_partials, qw, kw, projected, qbf, kv, enc, sr, sm
            )


def test_reduce_norm_partials_and_projection_overlap_validation_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    rows = 16
    partials = torch.randn((4, rows, 1792), device=device, dtype=torch.float32) * 0.25
    qw = torch.ones((1280,), device=device, dtype=torch.bfloat16)
    kw = torch.ones((512,), device=device, dtype=torch.bfloat16)
    projected = torch.empty((rows, 1792), device=device, dtype=torch.bfloat16)
    qbf = torch.empty((rows, 1280), device=device, dtype=torch.bfloat16)
    kv = torch.empty((rows, 512), device=device, dtype=torch.bfloat16)
    val_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
    enc = torch.empty(val_shape, device=device, dtype=torch.float8_e4m3fn)
    sr = torch.empty(sr_shape, device=device, dtype=torch.uint8)
    sm = torch.empty(sm_shape, device=device, dtype=torch.uint8)

    # 1. Strided kv slice [rows, 576][:, :512] rejected by contiguity check.
    kv_wide = torch.full((rows, 576), 7.0, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="kv must be contiguous"):
        mla_norm_mxfp8.reduce_norm_partials(
            partials, qw, kw, projected, qbf, kv_wide[:, :512], enc, sr, sm
        )
    assert torch.all(kv_wide == 7.0)

    # 2. Misaligned output pointer (offset by 2 bytes) rejected by 16-byte alignment check.
    qbf_misaligned = torch.empty(
        (rows * 1280 + 8,), device=device, dtype=torch.bfloat16
    )[1 : 1 + rows * 1280].view(rows, 1280)
    with pytest.raises(ValueError, match="query_low must be 16-byte aligned"):
        mla_norm_mxfp8.reduce_norm_partials(
            partials, qw, kw, projected, qbf_misaligned, kv, enc, sr, sm
        )

    # 3. Output-output, output-partials, output-swa_cache, output-workspace, and workspace-input overlaps rejected.
    overlap_qbf = projected.view(-1)[: rows * 1280].view(rows, 1280)
    with pytest.raises(ValueError, match="outputs must not overlap each other"):
        mla_norm_mxfp8.reduce_norm_partials(
            partials,
            qw,
            kw,
            projected,
            overlap_qbf,
            kv,
            enc,
            sr,
            sm,
            write_projected=True,
        )
    overlap_kv_partials = (
        partials.view(torch.bfloat16).view(-1)[: rows * 512].view(rows, 512)
    )
    with pytest.raises(ValueError, match="outputs must not overlap inputs"):
        mla_norm_mxfp8.reduce_norm_partials(
            partials, qw, kw, projected, qbf, overlap_kv_partials, enc, sr, sm
        )

    # Projection workspace / swa_cache / extra_inputs overlap caught in _validate_reduce_norm_operands.
    swa_cache = torch.empty((2, 128 * 528), device=device, dtype=torch.uint8)
    swa_slots = torch.arange(rows, device=device, dtype=torch.int64)
    overlap_kv_swa = (
        swa_cache.view(torch.bfloat16).view(-1)[: rows * 512].view(rows, 512)
    )
    with pytest.raises(ValueError, match="outputs must not overlap each other"):
        mla_norm_mxfp8.reduce_norm_partials(
            partials,
            qw,
            kw,
            projected,
            qbf,
            overlap_kv_swa,
            enc,
            sr,
            sm,
            swa_cache=swa_cache,
            swa_slots=swa_slots,
            write_kv=True,
        )

    workspace = torch.empty((rows * 1792 * 4,), device=device, dtype=torch.uint8)
    a_buf = torch.empty((rows, 128), device=device, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="workspace must be a 16-byte aligned"):
        rn._validate_reduce_norm_operands(
            device=device,
            rows=rows,
            qw=qw,
            kw=kw,
            projected=projected,
            query_low=qbf,
            kv=kv,
            encoded=enc,
            scale_rows=sr,
            scale_mma=sm,
            workspace=workspace[1:],
        )
    with pytest.raises(ValueError, match="outputs must not overlap each other"):
        rn._validate_reduce_norm_operands(
            device=device,
            rows=rows,
            qw=qw,
            kw=kw,
            projected=projected,
            query_low=qbf,
            kv=workspace.view(torch.bfloat16)[: rows * 512].view(rows, 512),
            encoded=enc,
            scale_rows=sr,
            scale_mma=sm,
            workspace=workspace,
            extra_inputs=(("a", a_buf),),
        )
    with pytest.raises(ValueError, match="outputs must not overlap inputs"):
        rn._validate_reduce_norm_operands(
            device=device,
            rows=rows,
            qw=workspace.view(torch.bfloat16)[:1280],
            kw=kw,
            projected=projected,
            query_low=qbf,
            kv=kv,
            encoded=enc,
            scale_rows=sr,
            scale_mma=sm,
            workspace=workspace,
        )
    with pytest.raises(ValueError, match="outputs must not overlap inputs"):
        rn._validate_reduce_norm_operands(
            device=device,
            rows=rows,
            qw=qw,
            kw=kw,
            projected=projected,
            query_low=qbf,
            kv=kv,
            encoded=enc,
            scale_rows=sr,
            scale_mma=sm,
            extra_inputs=(("a", enc.view(-1)[: rows * 128].view(rows, 128)),),
        )

    # 4. write_kv=False with swa_cache=None genuinely skips KV stores (placeholder untouched).
    kv_sentinel = torch.full((rows, 512), 42.0, device=device, dtype=torch.bfloat16)
    mla_norm_mxfp8.reduce_norm_partials(
        partials,
        qw,
        kw,
        projected,
        qbf,
        kv_sentinel,
        enc,
        sr,
        sm,
        swa_cache=None,
        write_kv=False,
    )
    torch.cuda.synchronize(device)
    assert torch.all(kv_sentinel == 42.0)


def test_run_swa_quant_validates_geometry_outputs_cos_sin_and_interleaved_angles_on_cuda(
    monkeypatch,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    rows = 16
    torch.manual_seed(20261288)
    projected = torch.randn((rows, 1792), device=device, dtype=torch.bfloat16) * 0.5
    qw = (torch.randn((1280,), device=device) * 0.25 + 1.0).bfloat16()
    kw = (torch.randn((512,), device=device) * 0.25 + 1.0).bfloat16()
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32)
    cos = torch.cos(theta).contiguous()
    sin = torch.sin(theta).contiguous()

    # 1. Rejects out-of-range/unaligned q_features, kv_features != 512, and mismatched projected width.
    with pytest.raises(ValueError, match="multiple of 128 in"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, q_features=2176)
    with pytest.raises(ValueError, match="multiple of 128 in"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, q_features=64)
    with pytest.raises(ValueError, match="kv_features == 512"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, kv_features=256)
    with pytest.raises(ValueError, match="projected tensor with shape"):
        mla_norm_mxfp8.run_swa_quant(
            torch.randn((rows, 2048), device=device, dtype=torch.bfloat16), qw, kw
        )

    # 2. Rejects explicit out_query / out_kv when write_qbf / write_kv_bf16 is False.
    out_q = torch.full((rows, 1280), 3.0, device=device, dtype=torch.bfloat16)
    out_kv = torch.full((rows, 512), 4.0, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out_query requires write_qbf=True"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, out_query=out_q)
    with pytest.raises(ValueError, match="out_kv requires write_kv_bf16=True"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, out_kv=out_kv)
    assert torch.all(out_q == 3.0) and torch.all(out_kv == 4.0)

    # 3. Rejects non-contiguous out_swa_mxfp8 and misaligned out_kv.
    swa_wide = torch.full((rows, 544), 0x5A, device=device, dtype=torch.uint8)
    with pytest.raises(ValueError, match="out_swa_mxfp8 must be contiguous"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, out_swa_mxfp8=swa_wide[:, :528])
    assert torch.all(swa_wide == 0x5A)

    kv_misaligned = torch.empty((rows * 512 + 8,), device=device, dtype=torch.bfloat16)[
        1 : 1 + rows * 512
    ].view(rows, 512)
    with pytest.raises(ValueError, match="out_kv must be 16-byte aligned"):
        mla_norm_mxfp8.run_swa_quant(
            projected, qw, kw, write_kv_bf16=True, out_kv=kv_misaligned
        )

    # 4. Rejects non-unit stride cos/sin, zero-width cos/sin, over-wide cos, and mismatched rows.
    freqs = torch.complex(cos, sin)
    with pytest.raises(ValueError, match="KV RoPE cos/sin"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, cos=freqs.real, sin=freqs.imag)
    with pytest.raises(ValueError, match="kv_rope_dim must be 64"):
        mla_norm_mxfp8.run_swa_quant(
            projected,
            qw,
            kw,
            cos=torch.empty((rows, 0), device=device, dtype=torch.float32),
            sin=torch.empty((rows, 0), device=device, dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="kv_rope_dim must be 64"):
        mla_norm_mxfp8.run_swa_quant(
            projected,
            qw,
            kw,
            cos=torch.cat([cos, cos], dim=-1),
            sin=torch.cat([sin, sin], dim=-1),
        )
    with pytest.raises(ValueError, match="KV RoPE cos/sin"):
        mla_norm_mxfp8.run_swa_quant(projected, qw, kw, cos=cos[:1], sin=sin[:1])

    # 5. Overlap guards in run_swa_quant: output-output, output-input, and cos/sin-output.
    with pytest.raises(ValueError, match="outputs must not overlap each other"):
        mla_norm_mxfp8.run_swa_quant(
            projected,
            qw,
            kw,
            write_kv_bf16=True,
            out_kv=out_q.view(-1)[: rows * 512].view(rows, 512),
            write_qbf=True,
            out_query=out_q,
        )
    with pytest.raises(ValueError, match="outputs must not overlap inputs"):
        mla_norm_mxfp8.run_swa_quant(
            projected,
            qw,
            kw,
            write_kv_bf16=True,
            out_kv=projected.view(-1)[: rows * 512].view(rows, 512),
        )
    cos_overlay = out_kv.view(torch.float32).view(-1)[: rows * 32].view(rows, 32)
    with pytest.raises(ValueError, match="outputs must not overlap inputs"):
        mla_norm_mxfp8.run_swa_quant(
            projected,
            qw,
            kw,
            cos=cos_overlay,
            sin=sin,
            write_kv_bf16=True,
            out_kv=out_kv,
        )

    # 6. Harmless input-input aliasing (kw = qw[:512]) and out_encoded_bases=(vals, None, sm) succeed,
    #    while interleaved [rows, 32, 2] angles infer split_angles=False accurately when omitted.
    interleaved_angles = torch.stack([cos, sin], dim=-1).contiguous()
    with pytest.raises(ValueError, match="disagrees with split_angles"):
        mla_norm_mxfp8.run_swa_quant(
            projected, qw, kw, angles=interleaved_angles, split_angles=True
        )
    val_shape, _, sm_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
    vals_buf = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    sm_buf = torch.empty(sm_shape, dtype=torch.uint8, device=device)
    entered_devices = []
    orig_cuda_device = torch.cuda.device

    class _SpyCudaDevice(orig_cuda_device):
        def __init__(self, dev):
            entered_devices.append(dev)
            super().__init__(dev)

    monkeypatch.setattr(torch.cuda, "device", _SpyCudaDevice)
    _, kv_got, swa_got, _ = mla_norm_mxfp8.run_swa_quant(
        projected,
        qw,
        qw[:512],
        angles=interleaved_angles,
        write_kv_bf16=True,
        out_encoded_bases=(vals_buf, None, sm_buf),
    )
    monkeypatch.setattr(torch.cuda, "device", orig_cuda_device)
    assert entered_devices == [projected.device]
    torch.cuda.synchronize(device)
    kv_ref = _ref_apply_kv_rope_tail64(
        _ref_rmsnorm(projected[:, 1280:], qw[:512]), cos, sin
    )
    assert (kv_got.float() - kv_ref.float()).abs().max().item() <= 2e-2
    assert torch.equal(swa_got, _ref_pack_swa_mxfp8_rows(kv_got))

    # 7. Real torch.compile(fullgraph=True) tracing succeeds without data_ptr() graph breaks.
    compiled_swa = torch.compile(
        lambda p, q_w, k_w: mla_norm_mxfp8.run_swa_quant(p, q_w, k_w)[1],
        fullgraph=True,
    )
    swa_compiled = compiled_swa(projected, qw, kw)
    torch.cuda.synchronize(device)
    _, swa_eager, _ = mla_norm_mxfp8.run_swa_quant(projected, qw, kw)
    torch.cuda.synchronize(device)
    assert torch.equal(swa_compiled, swa_eager)


def test_prepared_swa_only_run_under_no_grad_with_none_optional_outputs():
    """Verify b12x::mla_norm_mxfp8_prepared_swa works with None optional mutates_args under no_grad."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda")
    rows = 16
    torch.manual_seed(20261299)
    projected = torch.randn((rows, 1792), device=device, dtype=torch.bfloat16) * 0.5
    qw = torch.ones((1280,), device=device, dtype=torch.bfloat16)
    kw = torch.ones((512,), device=device, dtype=torch.bfloat16)
    val_shape, _, sm_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
    vals = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    sm = torch.zeros(sm_shape, dtype=torch.uint8, device=device)
    kv_swa_out = torch.full((rows, 528), 0xAA, dtype=torch.uint8, device=device)

    query = mla_norm_mxfp8.Query(
        rows=rows,
        query_weight_dtype="bfloat16",
        kv_weight_dtype="bfloat16",
        quantize_swa_kv=True,
        write_kv_bf16=False,
        write_qbf=False,
        write_scale_rows=False,
    )
    declaration = mla_norm_mxfp8.plan(query)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="swa-only-no-grad",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            projected,
                            qw,
                            kw,
                            None,
                            None,
                            vals,
                            None,
                            sm,
                            kv_swa_out=kv_swa_out,
                        )
                    ),
                ),
            )
        )
        kv_swa_out.fill_(0xAA)
        with torch.no_grad():
            mla_norm_mxfp8.run(
                projected,
                qw,
                kw,
                None,
                None,
                vals,
                None,
                sm,
                plan=declaration,
                kv_swa_out=kv_swa_out,
            )
    torch.cuda.synchronize(device)
    kv_ref = _ref_rmsnorm(projected[:, 1280:], kw)
    swa_ref = _ref_pack_swa_mxfp8_rows(kv_ref)
    assert (kv_swa_out[:, 512:] == swa_ref[:, 512:]).float().mean().item() >= 0.99
    assert (
        _dequant_swa_rows(kv_swa_out) - _dequant_swa_rows(swa_ref)
    ).abs().max().item() <= 5e-2
