"""CPU contract and GPU CUDA-graph stream validation tests for mxfp8_bmm._torch_stream."""

from __future__ import annotations

from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cuda.bindings.runtime as cudart
import pytest
import torch

from b12x import gemm
from b12x._lib.utils.device import limit_active_sm_count
from b12x.gemm import mla_query_projection
from b12x.gemm._shared import mxfp8_bmm
from b12x.testing.reference.helpers import require_b12x
from tests.experimental.b12x.gemm.test_bmm import (
    BATCH,
    _logical_b,
    _make_pack,
    _prepared as _prepared_bmm,
    _rhs_views,
    _spec,
)
from tests.experimental.b12x.gemm.test_mla_query_projection import (
    _inputs as _mla_inputs,
    _prepared as _prepared_mla,
    _reference as _mla_reference,
)


def _fake_stream(handle: int, device_index: int) -> SimpleNamespace:
    return SimpleNamespace(
        cuda_stream=handle,
        device=torch.device("cuda", device_index),
    )


def test_torch_stream_current_stream_fast_path_avoids_driver_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching the target device current stream avoids driver context queries and ambient device reads."""
    device = torch.device("cuda", 1)
    current = _fake_stream(0x123400, 1)

    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: (_ for _ in ()).throw(AssertionError("must not read ambient device")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev: (
            current
            if dev == device
            else (_ for _ in ()).throw(AssertionError(f"unexpected device {dev}"))
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not wrap current stream in ExternalStream")
        ),
    )
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuStreamGetCtx_v2",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not query cuStreamGetCtx_v2 for current stream")
        ),
        raising=False,
    )
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuStreamGetCtx",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not query cuStreamGetCtx for current stream")
        ),
    )
    monkeypatch.setattr(
        cudart,
        "cudaStreamGetDevice",
        lambda *args, **kwargs: (
            cudart.cudaError_t.cudaErrorStreamCaptureUnsupported,
            None,
        ),
    )

    assert mxfp8_bmm._torch_stream(current.cuda_stream, device) is current
    assert (
        mxfp8_bmm._torch_stream(cuda.CUstream(current.cuda_stream), device) is current
    )
    assert mxfp8_bmm._torch_stream(None, device) is current


@pytest.mark.parametrize("use_v2", [True, False])
def test_torch_stream_non_current_stream_resolves_device_via_driver_ctx_and_restores_stack(
    monkeypatch: pytest.MonkeyPatch,
    use_v2: bool,
) -> None:
    """Non-current raw handles resolve device through cuStreamGetCtx(_v2) and always pop the context."""
    device = torch.device("cuda", 1)
    current = _fake_stream(0x111100, 1)
    side_handle = 0x222200
    events: list[tuple[str, object]] = []
    wrapped: list[tuple[int, torch.device]] = []

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: current)
    monkeypatch.setattr(
        cudart,
        "cudaStreamGetDevice",
        lambda *args, **kwargs: (
            cudart.cudaError_t.cudaErrorStreamCaptureUnsupported,
            None,
        ),
    )

    def fake_external(handle: int, device: torch.device) -> SimpleNamespace:
        wrapped.append((handle, device))
        return _fake_stream(handle, device.index)

    monkeypatch.setattr(torch.cuda, "ExternalStream", fake_external)

    if use_v2:
        monkeypatch.setattr(
            mxfp8_bmm.cuda,
            "cuStreamGetCtx_v2",
            lambda handle: (
                events.append(("get_ctx_v2", int(handle)))
                or (cuda.CUresult.CUDA_SUCCESS, 0xCAFE01, 0xBEEF01)
            ),
            raising=False,
        )
    else:
        monkeypatch.delattr(mxfp8_bmm.cuda, "cuStreamGetCtx_v2", raising=False)
        monkeypatch.setattr(
            mxfp8_bmm.cuda,
            "cuStreamGetCtx",
            lambda handle: (
                events.append(("get_ctx", int(handle)))
                or (cuda.CUresult.CUDA_SUCCESS, 0xCAFE01)
            ),
        )

    def fake_push(ctx: object) -> tuple[cuda.CUresult]:
        events.append(("push", ctx))
        return (cuda.CUresult.CUDA_SUCCESS,)

    def fake_get_dev() -> tuple[cuda.CUresult, int]:
        events.append(("get_dev", None))
        return (cuda.CUresult.CUDA_SUCCESS, 1)

    def fake_pop() -> tuple[cuda.CUresult, int]:
        events.append(("pop", None))
        return (cuda.CUresult.CUDA_SUCCESS, 0xCAFE01)

    monkeypatch.setattr(mxfp8_bmm.cuda, "cuCtxPushCurrent", fake_push)
    monkeypatch.setattr(mxfp8_bmm.cuda, "cuCtxGetDevice", fake_get_dev)
    monkeypatch.setattr(mxfp8_bmm.cuda, "cuCtxPopCurrent", fake_pop)

    resolved = mxfp8_bmm._torch_stream(side_handle, device)
    assert resolved.cuda_stream == side_handle
    assert resolved.device == device
    assert wrapped == [(side_handle, device)]
    assert events == [
        ("get_ctx_v2" if use_v2 else "get_ctx", side_handle),
        ("push", 0xCAFE01),
        ("get_dev", None),
        ("pop", None),
    ]


def test_torch_stream_rejects_cross_device_and_invalid_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-device raw streams, Stream objects, negative/overflow handles, and driver errors fail closed."""
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    cur_by_dev = {
        0: _fake_stream(0x1000, 0),
        1: _fake_stream(0x2000, 1),
    }
    default_by_dev = {
        0: _fake_stream(0, 0),
        1: _fake_stream(0, 1),
    }
    pop_count = 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: cur_by_dev[dev.index])
    monkeypatch.setattr(
        torch.cuda, "default_stream", lambda dev: default_by_dev[dev.index]
    )

    # Stream 0 resolves to target device default stream without driver query.
    assert mxfp8_bmm._torch_stream(0, dev1) is default_by_dev[1]

    # Negative and >u64 handles fail with ValueError before touching driver queries.
    with pytest.raises(ValueError, match="invalid CUDA stream handle: -1"):
        mxfp8_bmm._torch_stream(-1, dev1)
    with pytest.raises(ValueError, match="invalid CUDA stream handle"):
        mxfp8_bmm._torch_stream(1 << 64, dev1)

    # Passing GPU 0s active stream handle against GPU 1 operands must not match GPU 1s
    # current stream and must raise a cross-device mismatch while popping the context.
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuStreamGetCtx_v2",
        lambda handle: (cuda.CUresult.CUDA_SUCCESS, 0xC000, 0),
        raising=False,
    )
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuCtxPushCurrent",
        lambda ctx: (cuda.CUresult.CUDA_SUCCESS,),
    )
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuCtxGetDevice",
        lambda: (cuda.CUresult.CUDA_SUCCESS, 0),
    )

    def fake_pop() -> tuple[cuda.CUresult, int]:
        nonlocal pop_count
        pop_count += 1
        return (cuda.CUresult.CUDA_SUCCESS, 0xC000)

    monkeypatch.setattr(mxfp8_bmm.cuda, "cuCtxPopCurrent", fake_pop)

    with pytest.raises(
        ValueError, match=r"stream is on cuda:0, but BMM operands are on cuda:1"
    ):
        mxfp8_bmm._torch_stream(0x1000, dev1)
    assert pop_count == 1

    # torch.cuda.Stream on wrong device is rejected.
    class _FakeTorchStream:
        def __init__(self, device: torch.device) -> None:
            self.device = device

    monkeypatch.setattr(torch.cuda, "Stream", _FakeTorchStream)
    with pytest.raises(
        ValueError, match=r"stream is on cuda:0, but BMM operands are on cuda:1"
    ):
        mxfp8_bmm._torch_stream(_FakeTorchStream(dev0), dev1)

    # Driver cuStreamGetCtx error fails closed without pushing/popping.
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuStreamGetCtx_v2",
        lambda handle: (cuda.CUresult.CUDA_ERROR_INVALID_HANDLE, None, None),
        raising=False,
    )
    with pytest.raises(
        ValueError, match="invalid CUDA stream handle: CUDA_ERROR_INVALID_HANDLE"
    ):
        mxfp8_bmm._torch_stream(0xDEAD, dev1)
    assert pop_count == 1

    # Null context fails closed without pushing/popping.
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuStreamGetCtx_v2",
        lambda handle: (cuda.CUresult.CUDA_SUCCESS, 0, 0),
        raising=False,
    )
    with pytest.raises(ValueError, match="null CUDA context"):
        mxfp8_bmm._torch_stream(0xDEAD, dev1)
    assert pop_count == 1

    # cuCtxPushCurrent failure does not pop.
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuStreamGetCtx_v2",
        lambda handle: (cuda.CUresult.CUDA_SUCCESS, 0xC000, 0),
        raising=False,
    )
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuCtxPushCurrent",
        lambda ctx: (cuda.CUresult.CUDA_ERROR_INVALID_CONTEXT,),
    )
    with pytest.raises(
        ValueError, match="invalid CUDA stream handle: CUDA_ERROR_INVALID_CONTEXT"
    ):
        mxfp8_bmm._torch_stream(0xDEAD, dev1)
    assert pop_count == 1

    # cuCtxGetDevice failure still pops the pushed context.
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuCtxPushCurrent",
        lambda ctx: (cuda.CUresult.CUDA_SUCCESS,),
    )
    monkeypatch.setattr(
        mxfp8_bmm.cuda,
        "cuCtxGetDevice",
        lambda: (cuda.CUresult.CUDA_ERROR_INVALID_CONTEXT, 0),
    )
    with pytest.raises(
        ValueError, match="invalid CUDA stream handle: CUDA_ERROR_INVALID_CONTEXT"
    ):
        mxfp8_bmm._torch_stream(0xDEAD, dev1)
    assert pop_count == 2


@pytest.mark.parametrize("major", ["n", "k"])
@pytest.mark.parametrize("active_sms", [None, 40])
def test_bmm_cuda_graph_capture_with_raw_int_and_forked_streams(
    major: str, active_sms: int | None
) -> None:
    """gemm.bmm captures and replays accurately with raw integer main, CUstream, and forked capture streams."""
    require_b12x()
    m = 4
    device = torch.device("cuda", torch.cuda.current_device())
    with limit_active_sm_count(active_sms, device=device):
        rhs = _rhs_views(*_make_pack())[major]
        logical = _logical_b(rhs, major)
        lhs = torch.zeros(
            BATCH, m, logical.shape[1], device=device, dtype=torch.bfloat16
        )
        out_main = torch.full(
            (BATCH, m, logical.shape[2]),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )
        out_custream = torch.full_like(out_main, float("nan"))
        out_fork = torch.full_like(out_main, float("nan"))
        capture_stream = torch.cuda.Stream(device=device)
        fork_stream = torch.cuda.Stream(device=device)

        with _prepared_bmm(rhs, major, m) as plan:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                gemm.bmm(
                    lhs,
                    rhs,
                    out_main,
                    plan=plan,
                    stream=capture_stream.cuda_stream,
                    **_spec(major),
                )
                gemm.bmm(
                    lhs,
                    rhs,
                    out_custream,
                    plan=plan,
                    stream=cuda.CUstream(capture_stream.cuda_stream),
                    **_spec(major),
                )
                fork_event = torch.cuda.Event()
                fork_event.record(capture_stream)
                fork_stream.wait_event(fork_event)
                gemm.bmm(
                    lhs,
                    rhs,
                    out_fork,
                    plan=plan,
                    stream=fork_stream.cuda_stream,
                    **_spec(major),
                )
                join_event = torch.cuda.Event()
                join_event.record(fork_stream)
                capture_stream.wait_event(join_event)

            fresh = torch.randn_like(lhs)
            lhs.copy_(fresh)
            out_main.fill_(float("nan"))
            out_custream.fill_(float("nan"))
            out_fork.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()

        reference64 = torch.bmm(fresh.double(), logical.double())
        bound = (
            torch.bmm(fresh, logical).double() - reference64
        ).abs().max() * 1.05 + 1e-12
        for out in (out_main, out_custream, out_fork):
            assert torch.isfinite(out).all()
            assert (out.double() - reference64).abs().max() <= bound


@pytest.mark.parametrize("weight_format,heads", [("mxfp8", 8), ("bf16", 11)])
def test_mla_query_projection_cuda_graph_capture_with_raw_int_and_forked_streams(
    weight_format: str, heads: int
) -> None:
    """mla_query_projection.run captures and replays with raw integer main and forked capture streams."""
    require_b12x()
    m = 4
    device = torch.device("cuda", torch.cuda.current_device())
    q_nope, weight, q_pe, _ = _mla_inputs(heads=heads, m=m, weight_format=weight_format)
    out_main = torch.full(
        (m, heads, 576), float("nan"), device=device, dtype=torch.bfloat16
    )
    out_fork = torch.full_like(out_main, float("nan"))
    capture_stream = torch.cuda.Stream(device=device)
    fork_stream = torch.cuda.Stream(device=device)

    with _prepared_mla(weight, heads=heads, m=m, output_dtype=torch.bfloat16) as plan:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            mla_query_projection.run(
                q_nope,
                weight,
                q_pe,
                out_main,
                plan=plan,
                stream=capture_stream.cuda_stream,
            )
            fork_event = torch.cuda.Event()
            fork_event.record(capture_stream)
            fork_stream.wait_event(fork_event)
            mla_query_projection.run(
                q_nope,
                weight,
                q_pe,
                out_fork,
                plan=plan,
                stream=fork_stream.cuda_stream,
            )
            join_event = torch.cuda.Event()
            join_event.record(fork_stream)
            capture_stream.wait_event(join_event)

        fresh_nope = torch.randn_like(q_nope)
        fresh_pe = torch.randn_like(q_pe)
        q_nope.copy_(fresh_nope)
        q_pe.copy_(fresh_pe)
        out_main.fill_(float("nan"))
        out_fork.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

    expected = _mla_reference(fresh_nope, weight, fresh_pe)
    for out in (out_main, out_fork):
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, expected, rtol=0.03, atol=0.03)


def test_bmm_cuda_graph_capture_on_green_context_raw_streams() -> None:
    """gemm.bmm captures and replays with raw integer handles on primary and forked green-context streams."""
    require_b12x()
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    part_sms = 40 if num_sm > 40 else ((num_sm // 2) & ~7)
    if part_sms < 8:
        pytest.skip("GPU has too few SMs to partition a green context")

    try:
        streams, _resources = split_device_green_ctx_by_sm_count(device, [part_sms])
    except Exception as exc:
        pytest.skip(f"Green context partitioning unavailable: {exc}")

    green_main, green_fork = streams[0], streams[1]
    m = 4
    major = "n"
    rhs = _rhs_views(*_make_pack())[major]
    logical = _logical_b(rhs, major)
    lhs = torch.zeros(BATCH, m, logical.shape[1], device=device, dtype=torch.bfloat16)
    out_main = torch.full(
        (BATCH, m, logical.shape[2]), float("nan"), device=device, dtype=torch.bfloat16
    )
    out_fork = torch.full_like(out_main, float("nan"))

    with _prepared_bmm(rhs, major, m) as plan:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=green_main):
            gemm.bmm(
                lhs,
                rhs,
                out_main,
                plan=plan,
                stream=green_main.cuda_stream,
                **_spec(major),
            )
            fork_event = torch.cuda.Event()
            fork_event.record(green_main)
            green_fork.wait_event(fork_event)
            gemm.bmm(
                lhs,
                rhs,
                out_fork,
                plan=plan,
                stream=green_fork.cuda_stream,
                **_spec(major),
            )
            join_event = torch.cuda.Event()
            join_event.record(green_fork)
            green_main.wait_event(join_event)

        fresh = torch.randn_like(lhs)
        lhs.copy_(fresh)
        out_main.fill_(float("nan"))
        out_fork.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

    reference64 = torch.bmm(fresh.double(), logical.double())
    bound = (
        torch.bmm(fresh, logical).double() - reference64
    ).abs().max() * 1.05 + 1e-12
    for out in (out_main, out_fork):
        assert torch.isfinite(out).all()
        assert (out.double() - reference64).abs().max() <= bound
