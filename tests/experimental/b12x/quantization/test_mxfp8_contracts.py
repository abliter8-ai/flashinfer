"""Contract, aliasing, device-context, zero-row, and k_alignment=64 tests for quantization.mxfp8."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8
import b12x.quantization.mxfp8._preparation as prep
from b12x.quantization.mxfp8._tuning import TUNING
from .test_mxfp8 import _reference_mxfp8_rows_and_mma
from ..conftest import require_b12x


def test_mxfp8_rejects_overlapping_buffers_and_preserves_meta_and_fake_tensors():
    rows, cols = 128, 128
    source = torch.ones((rows, cols), dtype=torch.bfloat16)
    values = torch.empty((rows, cols), dtype=torch.float8_e4m3fn)
    shared_scales = torch.empty(512, dtype=torch.uint8)

    # 1. query_from_call rejects scale_rows / scale_mma overlap (512 B == 512 B at M=128, K=128).
    with pytest.raises(ValueError, match="must not overlap"):
        mxfp8.query_from_call(
            source, values, shared_scales.view(rows, cols // 32), shared_scales
        )

    # 2. query_from_call rejects values overlapping source storage.
    aliased_values = (
        source.view(torch.uint8)
        .flatten()[: rows * cols]
        .view(torch.float8_e4m3fn)
        .view(rows, cols)
    )
    scale_rows = torch.empty((rows, cols // 32), dtype=torch.uint8)
    scale_mma = torch.empty(512, dtype=torch.uint8)
    with pytest.raises(ValueError, match="must not overlap"):
        mxfp8.query_from_call(source, aliased_values, scale_rows, scale_mma)

    # 3. query_from_call rejects cross-device tensors and invalid tuning parameters.
    with pytest.raises(ValueError, match="device differs"):
        mxfp8.query_from_call(
            source,
            torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="meta"),
            scale_rows,
            scale_mma,
        )
    with pytest.raises(ValueError, match="value order"):
        mxfp8.query_from_call(
            source, values, scale_rows, scale_mma, value_order="invalid"
        )

    # 4. Meta tensors and CUDA FakeTensors bypass physical pointer overlap checks.
    meta_query = mxfp8.query_from_call(
        torch.empty((rows, cols), dtype=torch.bfloat16, device="meta"),
        torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((rows, cols // 32), dtype=torch.uint8, device="meta"),
        torch.empty(512, dtype=torch.uint8, device="meta"),
    )
    assert meta_query.rows == rows and meta_query.columns == cols

    with FakeTensorMode():
        fake_src = torch.empty((rows, cols), dtype=torch.bfloat16, device="cuda:0")
        fake_val = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="cuda:0")
        fake_sr = torch.empty((1, rows, cols // 32), dtype=torch.uint8, device="cuda:0")
        fake_sm = torch.empty((1, 1, 1, 32, 4, 4), dtype=torch.uint8, device="cuda:0")
        fake_rows = mxfp8.dense_rows_from_bases(fake_val, fake_sr, fake_sm)
        fake_view = mxfp8.dense_scale_view_from_storage(fake_sm, rows, cols)
        fake_base = mxfp8.dense_scale_storage(fake_view)
        fake_query = mxfp8.query_from_call(
            fake_src, fake_rows.values, fake_rows.scale_rows, fake_rows.scale_mma
        )
        assert fake_query.rows == rows and fake_query.columns == cols
        assert fake_base.shape == fake_sm.shape

    # 5. Disjoint slices of one aligned pool pass query_from_call and _check,
    #    while overlapping buffers raise before reaching the quantizer.
    pool = torch.empty(rows * cols * 4 + 2048, dtype=torch.uint8)
    off_src = 0
    off_val = off_src + rows * cols * 2
    off_sr = off_val + rows * cols
    off_sm = off_sr + 512
    p_src = pool[off_src:off_val].view(torch.bfloat16).view(rows, cols)
    p_val = pool[off_val:off_sr].view(torch.float8_e4m3fn).view(rows, cols)
    p_sr = pool[off_sr:off_sm].view(rows, cols // 32)
    p_sm = pool[off_sm : off_sm + 512]
    query = mxfp8.query_from_call(p_src, p_val, p_sr, p_sm)

    launched = False

    def fail_launch(*_args):
        nonlocal launched
        launched = True
        raise AssertionError("quantizer must not launch on overlapping buffers")

    state = prep._Mxfp8RowsExecutionState(query, torch.device("cpu"), fail_launch)
    state._check(p_src, p_val, p_sr, p_sm)
    with pytest.raises(ValueError, match="must not overlap"):
        state.run(p_src, p_val, shared_scales.view(rows, cols // 32), shared_scales)
    with pytest.raises(ValueError, match="must not overlap"):
        state.run(source, aliased_values, p_sr, p_sm)
    assert not launched


def test_mxfp8_state_run_device_guard_zero_rows_and_materialize(monkeypatch):
    events: list[tuple[object, ...]] = []

    @contextmanager
    def spy_cuda_device(target):
        events.append(("enter", target))
        try:
            yield
        finally:
            events.append(("exit", target))

    monkeypatch.setattr(torch.cuda, "device", spy_cuda_device)

    rows, cols = 4, 128
    source = torch.empty((rows, cols), dtype=torch.bfloat16)
    values = torch.empty((rows, cols), dtype=torch.float8_e4m3fn)
    scale_rows = torch.empty((rows, cols // 32), dtype=torch.uint8)
    scale_mma = torch.empty(512, dtype=torch.uint8)
    query = mxfp8.query_from_call(source, values, scale_rows, scale_mma, expected_m=16)

    def spy_quantizer(s, v, sr, sm):
        events.append(("quantize", tuple(s.shape)))

    dev = torch.device("cpu")
    state = prep._Mxfp8RowsExecutionState(query, dev, spy_quantizer)

    # 1. Normal execution wraps quantizer in torch.cuda.device(self.device).
    state.run(source, values, scale_rows, scale_mma)
    assert events == [("enter", dev), ("quantize", (4, 128)), ("exit", dev)]

    # 2. Empty [0, K] source validates cleanly (linear and swizzled scale_mma)
    #    and returns early without launching.
    events.clear()
    empty_src = torch.empty((0, cols), dtype=torch.bfloat16)
    empty_val = torch.empty((0, cols), dtype=torch.float8_e4m3fn)
    empty_sr = torch.empty((0, cols // 32), dtype=torch.uint8)
    empty_sm = torch.empty(0, dtype=torch.uint8)
    state.run(empty_src, empty_val, empty_sr, empty_sm)
    assert events == []

    swizzled_empty_sm = torch.empty((1, 0, 1, 32, 4, 4), dtype=torch.uint8).permute(
        3, 4, 1, 5, 2, 0
    )
    swizzled_query = mxfp8.query_from_call(
        empty_src, empty_val, empty_sr, swizzled_empty_sm, expected_m=16
    )
    assert swizzled_query.scale_mma_layout == "dense_gemm_swizzled"
    swizzled_state = prep._Mxfp8RowsExecutionState(swizzled_query, dev, spy_quantizer)
    swizzled_state.run(empty_src, empty_val, empty_sr, swizzled_empty_sm)
    assert events == []

    # 3. materialize wraps compile_mxfp8_rows and load_programs in torch.cuda.device(target).
    monkeypatch.setattr(
        prep,
        "compile_mxfp8_rows",
        lambda qp, ordinal, sm_count: events.append(("compile", ordinal, sm_count))
        or "compiled-q",
    )
    monkeypatch.setattr(
        prep, "load_programs", lambda prog: events.append(("load", prog))
    )
    events.clear()
    p = mxfp8.plan(query)
    mat = p._materialize(
        SimpleNamespace(config=None),
        SimpleNamespace(ordinal=2, identity=SimpleNamespace(sm_count=170)),
    )
    assert mat.device == torch.device("cuda", 2)
    assert events == [
        ("enter", torch.device("cuda", 2)),
        ("compile", 2, 170),
        ("load", "compiled-q"),
        ("exit", torch.device("cuda", 2)),
    ]


def test_mxfp8_tuning_rejects_int32_extent_overflow():
    base = mxfp8.Mxfp8Query(
        rows=8,
        columns=128,
        dtype="bfloat16",
        value_order="linear",
        scale_rows_layout="row_major",
        scale_rows_storage="uint8",
        scale_mma_layout="linear_storage",
        scale_mma_storage="uint8",
    )
    with pytest.raises(ValueError, match="positive integer"):
        TUNING.validate_query(replace(base, rows=0), None)
    with pytest.raises(ValueError, match="requires K divisible by 32"):
        TUNING.validate_query(replace(base, columns=96 + 16), None)
    with pytest.raises(ValueError, match="int32 indexing"):
        TUNING.validate_query(replace(base, rows=2**31), None)
    with pytest.raises(ValueError, match="int32 indexing"):
        TUNING.validate_query(replace(base, columns=2**31), None)
    # rows * columns == 2**31 overflows source/values int32 indexing.
    with pytest.raises(ValueError, match="int32 indexing"):
        TUNING.validate_query(replace(base, rows=2**17, columns=16384), None)
    TUNING.validate_query(replace(base, rows=2**17 - 1, columns=16384), None)
    # rows=1, columns=2**29 -> m_tiles=1, k_tiles=2**22 -> m_tiles*k_tiles*512 == 2**31.
    with pytest.raises(ValueError, match="int32 indexing"):
        TUNING.validate_query(replace(base, rows=1, columns=2**29), None)
    TUNING.validate_query(replace(base, rows=1, columns=2**29 - 128), None)


@pytest.mark.parametrize(("rows", "columns"), ((4, 64), (9, 192), (129, 576)))
def test_quantize_dense_rows_and_scale_view_support_k_alignment_64(
    rows: int, columns: int
):
    device = require_b12x()
    torch.manual_seed(20261255 + rows * 31 + columns)
    source = (
        torch.randn((rows, columns), device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    shapes = mxfp8.dense_rows_storage_shapes(rows, columns, k_alignment=64)
    values_base = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
    scale_rows_base = torch.empty(shapes[1], dtype=torch.uint8, device=device)
    scale_mma_base = torch.empty(shapes[2], dtype=torch.uint8, device=device)

    # dense_rows_from_bases rejects overlapping bases on CUDA.
    aliased_sr = scale_mma_base.view(-1)[: scale_rows_base.numel()].view(shapes[1])
    with pytest.raises(ValueError, match="must not overlap"):
        mxfp8.dense_rows_from_bases(
            values_base, aliased_sr, scale_mma_base, k_alignment=64
        )
    aliased_val_sr = (
        values_base.view(torch.uint8)
        .view(-1)[: scale_rows_base.numel()]
        .view(shapes[1])
    )
    with pytest.raises(ValueError, match="must not overlap"):
        mxfp8.dense_rows_from_bases(
            values_base, aliased_val_sr, scale_mma_base, k_alignment=64
        )

    dense_rows = mxfp8.dense_rows_from_bases(
        values_base, scale_rows_base, scale_mma_base, k_alignment=64
    )
    scale_view = mxfp8.dense_scale_view_from_storage(
        scale_mma_base, rows, columns, k_alignment=64
    )
    assert scale_view.shape == dense_rows.scale_mma.shape
    assert scale_view.stride() == dense_rows.scale_mma.stride()
    assert scale_view.dtype == dense_rows.scale_mma.dtype
    assert scale_view.data_ptr() == scale_mma_base.data_ptr()

    query = mxfp8.query_from_call(
        source, dense_rows.values, dense_rows.scale_rows, dense_rows.scale_mma
    )
    declaration = mxfp8.plan(query)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name=f"dense-k64-{rows}-{columns}",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            source,
                            dense_rows.values,
                            dense_rows.scale_rows,
                            dense_rows.scale_mma,
                        )
                    ),
                ),
            )
        )
        # Re-poison all three output bases after prepare so quantize_dense_rows
        # must overwrite every byte itself.
        values_base.view(torch.uint8).fill_(0x5A)
        scale_rows_base.fill_(0xA5)
        scale_mma_base.fill_(0xAA)
        mxfp8.quantize_dense_rows(
            source, values_base, scale_rows_base, scale_mma_base, plan=declaration
        )
    torch.cuda.synchronize(device)
    ref_values, ref_scale_rows, ref_scale_mma = _reference_mxfp8_rows_and_mma(source)
    assert torch.equal(values_base.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scale_rows_base[0], ref_scale_rows)
    assert torch.equal(scale_mma_base.view(-1), ref_scale_mma)


def test_quantize_rows_rejects_overlapping_scales_and_handles_zero_rows_on_cuda():
    device = require_b12x()
    rows, cols = 128, 128
    source = torch.ones((rows, cols), dtype=torch.bfloat16, device=device)
    values = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.empty((rows, cols // 32), dtype=torch.uint8, device=device)
    scale_mma = torch.empty(512, dtype=torch.uint8, device=device)

    query = mxfp8.query_from_call(source, values, scale_rows, scale_mma)
    declaration = mxfp8.plan(query)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="alias-and-empty",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, values, scale_rows, scale_mma)
                    ),
                ),
            )
        )
        shared = torch.full((512,), 0x5A, dtype=torch.uint8, device=device)
        with pytest.raises(ValueError, match="must not overlap"):
            mxfp8.quantize_rows(
                source, values, shared.view(rows, cols // 32), shared, plan=declaration
            )
        assert torch.all(shared == 0x5A)

        # Empty [0, K] batch succeeds without raising or CUDA error.
        empty_src = torch.empty((0, cols), dtype=torch.bfloat16, device=device)
        empty_val = torch.empty((0, cols), dtype=torch.float8_e4m3fn, device=device)
        empty_sr = torch.empty((0, cols // 32), dtype=torch.uint8, device=device)
        empty_sm = torch.empty(0, dtype=torch.uint8, device=device)
        mxfp8.quantize_rows(empty_src, empty_val, empty_sr, empty_sm, plan=declaration)
        torch.cuda.synchronize(device)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA devices")
def test_quantize_rows_executes_on_non_current_cuda_device():
    require_b12x()
    target = torch.device("cuda", 1)
    if not mxfp8.is_supported(target):
        pytest.skip("cuda:1 is not a supported b12x device")
    rows, cols = 16, 128
    torch.manual_seed(20261277)
    source = torch.randn((rows, cols), device=target, dtype=torch.bfloat16) * 0.5
    values = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=target)
    scale_rows = torch.empty((rows, cols // 32), dtype=torch.uint8, device=target)
    scale_mma = torch.full((512,), 0xAA, dtype=torch.uint8, device=target)

    query = mxfp8.query_from_call(source, values, scale_rows, scale_mma)
    declaration = mxfp8.plan(query)
    with torch.cuda.device(0):
        with PreparationSession(
            device=target, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    declaration.request(
                        name="non-current-device",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(source, values, scale_rows, scale_mma)
                        ),
                    ),
                )
            )
            values.view(torch.uint8).fill_(0x5A)
            scale_rows.fill_(0xA5)
            scale_mma.fill_(0xAA)
            mxfp8.quantize_rows(source, values, scale_rows, scale_mma, plan=declaration)
    torch.cuda.synchronize(target)
    ref_values, ref_scale_rows, ref_scale_mma = _reference_mxfp8_rows_and_mma(source)
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scale_rows, ref_scale_rows)
    assert torch.equal(scale_mma, ref_scale_mma)
