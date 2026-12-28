"""Contract, alignment, plan-matching, and CUDA device-context tests for gemm.mla_query_projection."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import mla_query_projection
import b12x.gemm.mla_query_projection._bf16 as bf16_mod
import b12x.gemm.mla_query_projection._preparation as prep
from b12x.gemm.mla_query_projection._tuning import ProjectionQuery
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x
from tests.experimental.b12x.gemm.test_mla_query_projection import (
    _inputs,
    _prepared,
    _reference,
)


def test_projection_state_run_rejects_mismatched_ndim_device_heads_rows_and_dtype(
    monkeypatch,
):
    called = False

    def fail_launch(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("kernel launch must not be reached on plan mismatch")

    from b12x.gemm._shared import mxfp8_bmm as kernels

    monkeypatch.setattr(kernels, "_run_mla_query_prepared", fail_launch)
    monkeypatch.setattr(bf16_mod, "_run_prepared", fail_launch)

    dev = torch.device("cpu")
    for weight_format in ("mxfp8", "bf16"):
        query = ProjectionQuery(
            heads=16,
            max_rows=4,
            weight_format=weight_format,
            output_dtype="bfloat16",
            b_major="n",
            sf_axis="n",
        )
        state = prep._ProjectionExecutionState(query, dev, object())
        weight = (
            (torch.empty(1), torch.empty(1))
            if weight_format == "mxfp8"
            else torch.empty(16, 192, 512, dtype=torch.bfloat16)
        )
        q_pe = torch.empty(4, 16, 64, dtype=torch.bfloat16)
        out_bf16 = torch.empty(4, 16, 576, dtype=torch.bfloat16)
        out_fp8 = torch.empty(4, 16, 576, dtype=torch.float8_e4m3fn)

        # 1. Both rank and K must match the compiled projection.
        for shape in ((16,), (16, 4, 256)):
            with pytest.raises(ValueError, match=r"q_nope must have shape \[H,M,192\]"):
                state.run(
                    torch.empty(shape, dtype=torch.bfloat16), weight, q_pe, out_bf16
                )

        # 2. Wrong device raises ValueError before launch.
        with pytest.raises(ValueError, match="device, heads, or exact M"):
            state.run(
                torch.empty(16, 4, 192, dtype=torch.bfloat16, device="meta"),
                weight,
                q_pe,
                out_bf16,
            )

        # 3. Wrong head count raises ValueError before launch.
        with pytest.raises(ValueError, match="device, heads, or exact M"):
            state.run(
                torch.empty(8, 4, 192, dtype=torch.bfloat16),
                weight,
                torch.empty(4, 8, 64, dtype=torch.bfloat16),
                torch.empty(4, 8, 576, dtype=torch.bfloat16),
            )

        # 4. Wrong row count raises ValueError before launch.
        with pytest.raises(ValueError, match="device, heads, or exact M"):
            state.run(
                torch.empty(16, 2, 192, dtype=torch.bfloat16),
                weight,
                torch.empty(2, 16, 64, dtype=torch.bfloat16),
                torch.empty(2, 16, 576, dtype=torch.bfloat16),
            )

        # 5. Wrong output dtype raises ValueError before launch (prevents 2x OOB writes).
        with pytest.raises(ValueError, match="output dtype"):
            state.run(
                torch.empty(16, 4, 192, dtype=torch.bfloat16),
                weight,
                q_pe,
                out_fp8,
                q_scale=torch.ones(1, dtype=torch.float32),
            )
    assert not called


def test_projection_materialize_compile_and_run_scope_target_cuda_device(monkeypatch):
    from b12x.gemm._shared import mxfp8_bmm as kernels

    events: list[tuple[object, ...]] = []

    @contextmanager
    def spy_cuda_device(target):
        events.append(("dev_enter", target))
        try:
            yield
        finally:
            events.append(("dev_exit", target))

    @contextmanager
    def spy_cuda_stream(target):
        events.append(("stream_enter", target))
        try:
            yield
        finally:
            events.append(("stream_exit", target))

    monkeypatch.setattr(torch.cuda, "device", spy_cuda_device)
    monkeypatch.setattr(torch.cuda, "stream", spy_cuda_stream)

    # 1. compile_mxfp8 wraps kernels._compile_mla_query_projection in torch.cuda.device.
    monkeypatch.setattr(
        kernels,
        "_compile_mla_query_projection",
        lambda **kw: events.append(("compile_mxfp8", kw["device"])) or "compiled-mx",
    )
    query_mx = ProjectionQuery(
        heads=16,
        max_rows=4,
        weight_format="mxfp8",
        output_dtype="bfloat16",
        b_major="n",
        sf_axis="n",
    )
    res = prep.compile_mxfp8.__wrapped__(prep.TUNING.encode_query(query_mx), 3)
    assert res == "compiled-mx"
    assert events == [
        ("dev_enter", 3),
        ("compile_mxfp8", torch.device("cuda", 3)),
        ("dev_exit", 3),
    ]

    # 2. plan().materialize wraps compiler and load_programs in torch.cuda.device(target),
    #    and rejects ordinal=None.
    monkeypatch.setattr(
        prep,
        "compile_mxfp8",
        lambda payload, ordinal: events.append(("compiler", ordinal)) or "prog",
    )
    monkeypatch.setattr(
        prep, "load_programs", lambda prog: events.append(("load", prog))
    )
    p = mla_query_projection.plan(query_mx)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        p._materialize(None, SimpleNamespace(ordinal=None))

    events.clear()
    state = p._materialize(None, SimpleNamespace(ordinal=2))
    assert state.device == torch.device("cuda", 2)
    assert events == [
        ("dev_enter", torch.device("cuda", 2)),
        ("compiler", 2),
        ("load", "prog"),
        ("dev_exit", torch.device("cuda", 2)),
    ]

    # 3. MXFP8 state.run wraps _run_mla_query_prepared in torch.cuda.device(self.device).
    monkeypatch.setattr(kernels, "_rhs_tensors", lambda w: w)
    monkeypatch.setattr(
        kernels,
        "_run_mla_query_prepared",
        lambda *args, **kw: events.append(("run_mx", kw["stream"])) or args[5],
    )
    events.clear()
    dev = torch.device("cpu")
    mx_state = prep._ProjectionExecutionState(query_mx, dev, "prog")
    q_nope = torch.empty(16, 4, 192, dtype=torch.bfloat16)
    q_pe = torch.empty(4, 16, 64, dtype=torch.bfloat16)
    out = torch.empty(4, 16, 576, dtype=torch.bfloat16)
    mx_state.run(q_nope, (torch.empty(1), torch.empty(1)), q_pe, out)
    assert events == [
        ("dev_enter", dev),
        ("run_mx", None),
        ("dev_exit", dev),
    ]

    # 4. _bf16._run_prepared enters torch.cuda.device(q_nope.device) when stream is None,
    #    enters torch.cuda.stream(target) when stream is provided, ignores unused q_scale
    #    for BF16 output, and enforces both expected_heads and expected_m.
    monkeypatch.setattr(bf16_mod, "_validate", lambda *args: (16, 4, False))

    class _FakeLauncher:
        def __getitem__(self, grid):
            def _call(*args):
                events.append(("launch_bf16", grid, args[3] is args[4]))

            return _call

    events.clear()
    weight = torch.empty(16, 192, 512, dtype=torch.bfloat16)
    bf16_mod._run_prepared(
        q_nope,
        weight,
        q_pe,
        None,
        out,
        launcher=_FakeLauncher(),
        block_m=16,
        output_fp8=False,
        expected_heads=16,
        expected_m=4,
        stream=None,
    )
    assert events == [
        ("dev_enter", dev),
        ("launch_bf16", (16, 16, 1), True),
        ("dev_exit", dev),
    ]

    # Explicit stream path enters torch.cuda.stream(target) and skips record_stream on unused q_scale.
    recorded: list[int] = []

    class _RecordingTensor:
        def __init__(self, base: torch.Tensor, tag: int):
            self._base = base
            self._tag = tag
            self.device = base.device

        def stride(self, dim: int) -> int:
            return self._base.stride(dim)

        def record_stream(self, stream) -> None:
            recorded.append((self._tag, stream))

    monkeypatch.setattr(bf16_mod, "_torch_stream", lambda s, d: ("stream-obj", s, d))
    events.clear()
    r_q = _RecordingTensor(q_nope, 1)
    r_w = _RecordingTensor(weight, 2)
    r_pe = _RecordingTensor(q_pe, 3)
    r_out = _RecordingTensor(out, 4)
    unused_q_scale = _RecordingTensor(torch.ones(1, dtype=torch.float32), 99)
    bf16_mod._run_prepared(
        r_q,
        r_w,
        r_pe,
        unused_q_scale,
        r_out,
        launcher=_FakeLauncher(),
        block_m=16,
        output_fp8=False,
        expected_heads=16,
        expected_m=4,
        stream=1234,
    )
    expected_stream = ("stream-obj", 1234, dev)
    assert events == [
        ("stream_enter", expected_stream),
        ("launch_bf16", (16, 16, 1), True),
        ("stream_exit", expected_stream),
    ]
    assert recorded == [(tag, expected_stream) for tag in (1, 2, 3, 4)]

    with pytest.raises(ValueError, match="prepared specialization"):
        bf16_mod._run_prepared(
            q_nope,
            weight,
            q_pe,
            None,
            out,
            launcher=_FakeLauncher(),
            block_m=16,
            output_fp8=False,
            expected_heads=8,
            expected_m=4,
            stream=None,
        )
    with pytest.raises(ValueError, match="prepared specialization"):
        bf16_mod._run_prepared(
            q_nope,
            weight,
            q_pe,
            None,
            out,
            launcher=_FakeLauncher(),
            block_m=16,
            output_fp8=False,
            expected_heads=16,
            expected_m=1,
            stream=None,
        )


def _oversized_m_views(q_nope, q_pe, out):
    stride_m = (1 << 31) + 193
    return (
        q_nope.as_strided(q_nope.shape, (q_nope.stride(0), stride_m, 1)),
        q_pe.as_strided(q_pe.shape, (stride_m, q_pe.stride(1), 1)),
        out.as_strided(out.shape, (stride_m, out.stride(1), 1)),
    )


def test_bf16_launcher_zeroes_singleton_m_strides(monkeypatch):
    heads = 16
    q_nope, q_pe, out = _oversized_m_views(
        torch.empty(heads, 1, 192, dtype=torch.bfloat16),
        torch.empty(1, heads, 64, dtype=torch.bfloat16),
        torch.empty(1, heads, 576, dtype=torch.bfloat16),
    )
    weight = torch.empty(heads, 192, 512, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    launched = {}

    def launch(*args):
        names = bf16_mod._mla_query_projection_bf16_kernel.arg_names
        launched.update(zip(names, args, strict=True))

    bf16_mod._run_prepared(
        q_nope,
        weight,
        q_pe,
        None,
        out,
        launcher={(16, heads, 1): launch},
        block_m=16,
        output_fp8=False,
    )
    assert (launched["q_stride_h"], launched["q_stride_m"]) == (192, 0)
    assert (launched["pe_stride_h"], launched["pe_stride_m"]) == (64, 0)
    assert (launched["out_stride_h"], launched["out_stride_m"]) == (576, 0)


def test_bf16_validate_rejects_int32_offset_overflow():
    class _StubCudaTensor:
        def __init__(self, shape, strides, dtype=torch.bfloat16, ptr=4096):
            self.shape = shape
            self._strides = strides
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = torch.device("cuda", 0)
            self._ptr = ptr

        def stride(self, dim=None):
            if dim is None:
                return self._strides
            return self._strides[dim]

        def data_ptr(self) -> int:
            return self._ptr

        def element_size(self) -> int:
            return 2 if self.dtype == torch.bfloat16 else 1

    # H=16, M=4, K=192 with head stride 143_165_584 (divisible by 16): 15 * 143_165_584 >= 2**31.
    q_overflow = _StubCudaTensor((16, 4, 192), (143_165_584, 192, 1))
    weight = _StubCudaTensor((16, 192, 512), (192 * 512, 512, 1), ptr=1 << 20)
    q_pe = _StubCudaTensor((4, 16, 64), (16 * 64, 64, 1), ptr=2 << 20)
    out = _StubCudaTensor((4, 16, 576), (16 * 576, 576, 1), ptr=3 << 20)
    with pytest.raises(ValueError, match="exceeds int32 indexing"):
        bf16_mod._validate(q_overflow, weight, q_pe, None, out)


@pytest.mark.parametrize("weight_format", ["mxfp8", "bf16"])
def test_prepared_plans_reject_mismatched_heads_and_output_dtype_on_cuda(
    weight_format: str,
):
    require_b12x()
    m = 4
    q_nope16, w16, q_pe16, q_scale = _inputs(
        heads=16, m=m, weight_format=weight_format, seed=41
    )
    q_nope8, w8, q_pe8, _ = _inputs(heads=8, m=m, weight_format=weight_format, seed=42)

    with _prepared(w16, heads=16, m=m, output_dtype=torch.bfloat16) as plan_bf16:
        # Mismatched output dtype (FP8 buffer half the byte size of BF16): must reject cleanly.
        out_fp8 = torch.full((m, 16, 576), 0x5A, device="cuda", dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        with pytest.raises(ValueError, match="output dtype"):
            mla_query_projection.run(
                q_nope16, w16, q_pe16, out_fp8, plan=plan_bf16, q_scale=q_scale
            )
        assert torch.all(out_fp8.view(torch.uint8) == 0x5A)

        # Mismatched head count (8 vs planned 16): must reject cleanly without OOB writes.
        out_h8 = torch.full((m, 8, 576), 3.0, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="device, heads, or exact M"):
            mla_query_projection.run(q_nope8, w8, q_pe8, out_h8, plan=plan_bf16)
        assert torch.all(out_h8 == 3.0)

        if weight_format == "mxfp8":
            # Matching K=256 operands are valid for BMM, not this K=192 plan.
            q256 = q_nope16.new_empty((16, m, 256))
            w256 = tuple(t.new_empty((16, 256, t.size(-1))) for t in w16)
            out_ok = torch.full((m, 16, 576), 1.5, device="cuda", dtype=torch.bfloat16)
            with pytest.raises(ValueError, match=r"q_nope must have shape \[H,M,192\]"):
                mla_query_projection.run(q256, w256, q_pe16, out_ok, plan=plan_bf16)
            assert torch.all(out_ok == 1.5)

            bad_ptr_q = torch.randn(16, m, 200, device="cuda", dtype=torch.bfloat16)[
                ..., 1:193
            ]
            with pytest.raises(ValueError, match="16-byte aligned"):
                mla_query_projection.run(bad_ptr_q, w16, q_pe16, out_ok, plan=plan_bf16)
            assert torch.all(out_ok == 1.5)

    with _prepared(w16, heads=16, m=m, output_dtype=torch.float8_e4m3fn) as plan_fp8:
        out_bf16 = torch.full((m, 16, 576), 2.5, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="output dtype"):
            mla_query_projection.run(q_nope16, w16, q_pe16, out_bf16, plan=plan_fp8)
        assert torch.all(out_bf16 == 2.5)
    torch.cuda.synchronize()


def test_bf16_validate_rejects_misaligned_pointers_strides_and_overlapping_out_on_cuda():
    require_b12x()
    heads, m = 16, 4
    q_nope, weight, q_pe, q_scale = _inputs(
        heads=heads, m=m, weight_format="bf16", seed=51
    )
    out = torch.empty(m, heads, 576, device="cuda", dtype=torch.bfloat16)

    with _prepared(weight, heads=heads, m=m, output_dtype=torch.bfloat16) as plan_bf16:
        # 1. Base pointer offset by 2 bytes (misaligned for 16-byte Triton specialization).
        bad_ptr_q = torch.randn(heads, m, 200, device="cuda", dtype=torch.bfloat16)[
            ..., 1:193
        ]
        out.fill_(1.5)
        with pytest.raises(ValueError, match="16-byte aligned"):
            mla_query_projection.run(bad_ptr_q, weight, q_pe, out, plan=plan_bf16)
        assert torch.all(out == 1.5)

        # 2. Outer stride 196 (not a multiple of 16 elements).
        bad_stride_q = torch.randn(heads, m, 196, device="cuda", dtype=torch.bfloat16)[
            ..., :192
        ]
        with pytest.raises(ValueError, match="multiples of 16 elements"):
            mla_query_projection.run(bad_stride_q, weight, q_pe, out, plan=plan_bf16)
        assert torch.all(out == 1.5)

        # 3. Broadcast out (stride 0), self-overlapping out (stride < 576), and out aliasing q_nope.
        broadcast_out = torch.empty(
            1, heads, 576, device="cuda", dtype=torch.bfloat16
        ).expand(m, heads, 576)
        with pytest.raises(ValueError, match="internal storage overlap"):
            mla_query_projection.run(
                q_nope, weight, q_pe, broadcast_out, plan=plan_bf16
            )

        backing = torch.empty(m * heads * 576, device="cuda", dtype=torch.bfloat16)
        overlap_out = backing.as_strided((m, heads, 576), (heads * 64, 64, 1))
        with pytest.raises(ValueError, match="internal storage overlap"):
            mla_query_projection.run(q_nope, weight, q_pe, overlap_out, plan=plan_bf16)

        aliased_q = out.view(-1)[: heads * m * 192].view(heads, m, 192)
        with pytest.raises(ValueError, match="must not overlap"):
            mla_query_projection.run(aliased_q, weight, q_pe, out, plan=plan_bf16)

        # 4. Valid 16-element-aligned padded stride (208 % 16 == 0) executes and matches parity.
        padded_q = torch.randn(heads, m, 208, device="cuda", dtype=torch.bfloat16)[
            ..., :192
        ]
        mla_query_projection.run(padded_q, weight, q_pe, out, plan=plan_bf16)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out, _reference(padded_q, weight, q_pe), rtol=0.03, atol=0.03
        )

    # 5. M=1 permits odd strides, even beyond the launcher's int32 range.
    q1_raw = torch.randn(heads, 1, 192, device="cuda", dtype=torch.bfloat16)
    q1_odd_m_stride = q1_raw.as_strided((heads, 1, 192), (192, 193, 1))
    pe1 = torch.randn(1, heads, 64, device="cuda", dtype=torch.bfloat16)
    out1 = torch.empty(1, heads, 576, device="cuda", dtype=torch.bfloat16)
    with _prepared(weight, heads=heads, m=1, output_dtype=torch.bfloat16) as plan_m1:
        mla_query_projection.run(q1_odd_m_stride, weight, pe1, out1, plan=plan_m1)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out1, _reference(q1_raw, weight, pe1), rtol=0.03, atol=0.03
        )

        # One nonzero term per head makes the reference exact in BF16.
        q1_raw.zero_()
        q1_raw[:, 0].diagonal().fill_(1)
        out1.fill_(float("nan"))
        q_large, pe_large, out_large = _oversized_m_views(q1_raw, pe1, out1)
        mla_query_projection.run(q_large, weight, pe_large, out_large, plan=plan_m1)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out1, _reference(q1_raw, weight, pe1), rtol=0, atol=0
        )

    with _prepared(
        weight, heads=heads, m=m, output_dtype=torch.float8_e4m3fn
    ) as plan_fp8:
        # 6. FP8 output with stride 584 (584 % 16 == 8) rejected before launch.
        bad_out_fp8 = torch.empty(
            m, heads, 584, device="cuda", dtype=torch.float8_e4m3fn
        )[..., :576]
        with pytest.raises(ValueError, match="multiples of 16 elements"):
            mla_query_projection.run(
                q_nope, weight, q_pe, bad_out_fp8, plan=plan_fp8, q_scale=q_scale
            )


@pytest.mark.parametrize(("weight_format", "heads"), [("bf16", 11), ("mxfp8", 8)])
def test_explicit_stream_executes_and_matches_reference_on_cuda(
    weight_format: str, heads: int
):
    require_b12x()
    m = 4
    q_nope, weight, q_pe, _ = _inputs(
        heads=heads, m=m, weight_format=weight_format, seed=61 + heads
    )
    out = torch.full((m, heads, 576), float("nan"), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    unused_cpu_scale = torch.ones(1, dtype=torch.float32)
    with _prepared(weight, heads=heads, m=m, output_dtype=torch.bfloat16) as plan_bf16:
        # Synchronize the non-default stream with input/NaN-fill work on the default stream.
        stream.wait_stream(torch.cuda.current_stream())
        mla_query_projection.run(
            q_nope,
            weight,
            q_pe,
            out,
            plan=plan_bf16,
            q_scale=unused_cpu_scale,
            stream=stream,
        )
        stream.synchronize()
    torch.testing.assert_close(
        out, _reference(q_nope, weight, q_pe), rtol=0.03, atol=0.03
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA devices")
@pytest.mark.parametrize(("weight_format", "heads"), [("bf16", 11), ("mxfp8", 8)])
def test_mla_query_projection_executes_on_non_current_cuda_device(
    weight_format: str, heads: int
):
    require_b12x()
    target = torch.device("cuda", 1)
    if not mla_query_projection.is_supported(target):
        pytest.skip("cuda:1 is not a supported b12x device")
    m = 4
    with torch.cuda.device(target):
        q_nope, weight, q_pe, _ = _inputs(
            heads=heads, m=m, weight_format=weight_format, seed=71 + heads
        )
        out = torch.empty(m, heads, 576, device=target, dtype=torch.bfloat16)
    query = ProjectionQuery(
        heads=heads,
        max_rows=m,
        weight_format=weight_format,
        output_dtype="bfloat16",
        b_major="n",
        sf_axis="n",
    )
    declaration = mla_query_projection.plan(query)
    with torch.cuda.device(0):
        with PreparationSession(
            device=target, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    declaration.request(
                        name=f"mla-non-current-{weight_format}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(q_nope, weight, q_pe, out)
                        ),
                    ),
                )
            )
            out.fill_(float("nan"))
            mla_query_projection.run(q_nope, weight, q_pe, out, plan=declaration)
            torch.cuda.synchronize(target)
            expected = _reference(q_nope, weight, q_pe)
            torch.testing.assert_close(out, expected, rtol=0.03, atol=0.03)

            stream = torch.cuda.Stream(device=target)
            out.fill_(float("nan"))
            stream.wait_stream(torch.cuda.current_stream(target))
            assert torch.cuda.current_device() == 0
            mla_query_projection.run(
                q_nope, weight, q_pe, out, plan=declaration, stream=stream
            )
            stream.synchronize()
            torch.testing.assert_close(out, expected, rtol=0.03, atol=0.03)
