from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from b12x.gemm import block_fp8_linear as bfl
from b12x.gemm._shared import block_fp8, wo_mxfp8
from b12x.gemm.block_fp8_linear import _preparation as prep
from b12x.preparation import Plan, PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x


def test_block_fp8_plan_is_declarative() -> None:
    declaration = bfl.plan(
        bfl.Caps(
            device="cpu",
            max_tokens=8,
            in_features=256,
            out_features=384,
            output_dtype=torch.bfloat16,
        )
    )
    assert isinstance(declaration, Plan)
    assert declaration.query.max_tokens == 8
    assert declaration.query.in_features == 256
    assert declaration.query.out_features == 384


def test_block_fp8_runtime_rejects_invalid_plan() -> None:
    source = torch.empty((1, 128), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="requires a Plan"):
        bfl.run(source, object(), plan=object())


def _cpu_binding(monkeypatch, quantize, dense):
    # Keep the real scratch views and storage checks, changing only the device gate.
    def check_cpu(name, tensor):
        assert not tensor.is_cuda, name

    monkeypatch.setattr(wo_mxfp8, "_check_gpu_tensor", check_cpu)
    caps = bfl.Caps(device="cpu", max_tokens=4, in_features=256, out_features=256)
    scratch_plan = block_fp8._scratch_plan(caps, (16, 64), workspace_nbytes=1024)
    state = prep._BlockFP8ExecutionState(
        bfl.plan(caps).query,
        None,
        caps.device,
        scratch_plan,
        quantize,
        SimpleNamespace(
            run=dense,
            lowering=SimpleNamespace(
                policy=SimpleNamespace(split_k_slices=1, split_k_atomic_bf16=False)
            ),
        ),
    )
    rows = wo_mxfp8.empty_mxfp8_rows_for_dense_gemm(256, 256, device="cpu")
    (spec,) = scratch_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype)
    binding = state.bind(
        scratch=scratch,
        source=torch.ones(4, 256, dtype=caps.source_dtype),
        packed_weight=bfl.Weight(rows, 256, 256, caps.block_size),
        output=torch.empty(4, 256, 1, dtype=caps.output_dtype),
        bias=torch.ones(256, dtype=caps.output_dtype),
    )
    return state, binding, scratch


def test_block_fp8_record_stream_skips_capture_and_deduplicates_storage(monkeypatch):
    recorded = []

    class CudaView(torch.Tensor):
        is_cuda = True

        def record_stream(self, stream):
            recorded.append((self.untyped_storage().data_ptr(), stream))

    first = torch.empty(4).as_subclass(CudaView)
    second = torch.empty(2).as_subclass(CudaView)
    tensors = (first[:2], None, first[2:], second[1:], torch.empty(1))
    stream = object()
    capturing = Mock(return_value=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    prep._record_stream_tensors(stream, tensors)
    assert not recorded

    capturing.return_value = False
    prep._record_stream_tensors(stream, tensors)
    assert recorded == [(first.data_ptr(), stream), (second.data_ptr(), stream)]

    recorded.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    capturing.side_effect = AssertionError("unexpected CUDA capture query")
    prep._record_stream_tensors(stream, tensors)
    assert recorded == [(first.data_ptr(), stream), (second.data_ptr(), stream)]


def test_block_fp8_execution_context_orders_device_and_streams(monkeypatch):
    device = torch.device("cuda:1")
    active = {"device": None, "stream": None}
    events = []

    @contextmanager
    def use(key, value):
        if key == "stream":
            assert active["device"] == device
        previous = active[key]
        active[key] = value
        try:
            yield
        finally:
            active[key] = previous

    def record(stage):
        events.append((stage, active["device"], active["stream"]))

    def dense(*args, out, stream, **kwargs):
        assert stream == requested
        record("dense")
        out.fill_(2)

    class Output(torch.Tensor):
        def __iadd__(self, bias):
            record("bias")
            return super().__iadd__(bias)

    state, binding, _ = _cpu_binding(
        monkeypatch, lambda *args: record("quantize"), dense
    )
    state = replace(state, device=device)
    binding = replace(binding, output=binding.output.as_subclass(Output))
    monkeypatch.setattr(torch.Tensor, "device", device)
    monkeypatch.setattr(torch.cuda, "device", partial(use, "device"))
    monkeypatch.setattr(torch.cuda, "stream", partial(use, "stream"))
    monkeypatch.setattr(torch.cuda, "Stream", SimpleNamespace)

    def external_stream(raw, *, device):
        assert raw not in (0, 1, 2)
        return ("external", raw, device)

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)
    monkeypatch.setattr(
        torch.cuda, "default_stream", lambda device: ("default", device)
    )
    monkeypatch.setattr(block_fp8, "require_prepared", lambda *args: state)

    stream = torch.cuda.Stream(device=device)
    current_stream = SimpleNamespace(cuda_stream=0xCAFE, device=device)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: current_stream)
    import cuda.bindings.driver as cuda

    ctx_stack: list[int] = []

    def fake_get_ctx_v2(handle):
        raw = int(handle)
        assert raw not in (0, 1, 2)
        if raw == 1234:
            return cuda.CUresult.CUDA_SUCCESS, 0x101, 0
        if raw == 5678:
            return cuda.CUresult.CUDA_SUCCESS, 0x100, 0
        return cuda.CUresult.CUDA_ERROR_INVALID_HANDLE, 0, 0

    def fake_push_ctx(ctx):
        ctx_stack.append(int(ctx))
        return (cuda.CUresult.CUDA_SUCCESS,)

    def fake_get_device():
        dev = 1 if ctx_stack[-1] == 0x101 else 0
        return cuda.CUresult.CUDA_SUCCESS, dev

    def fake_pop_ctx():
        return cuda.CUresult.CUDA_SUCCESS, ctx_stack.pop()

    monkeypatch.setattr(cuda, "cuStreamGetCtx_v2", fake_get_ctx_v2, raising=False)
    monkeypatch.setattr(cuda, "cuCtxPushCurrent", fake_push_ctx)
    monkeypatch.setattr(cuda, "cuCtxGetDevice", fake_get_device)
    monkeypatch.setattr(cuda, "cuCtxPopCurrent", fake_pop_ctx)

    for requested, expected in (
        (stream, stream),
        (1234, ("external", 1234, device)),
        (0, ("default", device)),
        (1, ("default", device)),
        (None, None),
    ):
        bfl.quantize_input(
            binding.source, plan=binding.plan, out=binding.x_q, stream=requested
        )
        result = state.run_binding(binding, stream=requested)
        assert events == [
            (stage, device, expected)
            for stage in ("quantize", "quantize", "dense", "bias")
        ]
        assert torch.all(result == 3)
        assert active == {"device": None, "stream": None}
        events.clear()

    for requested in (2, torch.cuda.Stream(device=device, cuda_stream=2)):
        with pytest.raises(ValueError, match="cudaStreamPerThread"):
            state.run_binding(binding, stream=requested)
    with pytest.raises(ValueError, match="stream device differs"):
        state.run_binding(
            binding, stream=torch.cuda.Stream(device=torch.device("cuda:0"))
        )
    with pytest.raises(ValueError, match="stream device cuda:0 differs"):
        state.run_binding(binding, stream=5678)
    with pytest.raises(ValueError, match="invalid block-FP8 CUDA stream handle"):
        state.run_binding(binding, stream=9999)
    assert not events
    assert active == {"device": None, "stream": None}


def test_block_fp8_alias_check_computes_one_interval_per_nonempty_tensor(monkeypatch):
    pool = torch.empty(16)
    writes = (pool[::4], pool[1:4])
    reads = (pool[5:8], pool[9:12])
    interval = Mock(wraps=block_fp8._byte_interval)
    monkeypatch.setattr(block_fp8, "_byte_interval", interval)

    block_fp8._check_no_aliasing((*writes, None, pool[:0]), (*reads, None, pool[:0]))
    assert interval.call_count == len(writes) + len(reads)


def _assert_prelaunch_guards(binding, scratch, bind, run):
    source, output = binding.source, binding.output
    misaligned = source.new_empty(source.numel() + 1)[1:].view_as(source)
    assert misaligned.data_ptr() % 16 == 2
    wrong_dtype = torch.empty_like(output, dtype=torch.float32)
    scratch.fill_(0xA5)
    output.view(torch.uint8).fill_(0x5A)
    wrong_dtype.view(torch.uint8).fill_(0x5A)
    args = dict(source=source, packed_weight=binding.packed_weight, output=output)
    for change, error in (
        ({"source": misaligned}, "source must be 16-byte aligned"),
        ({"source": source.T.contiguous().T}, "contiguous"),
        ({"output": wrong_dtype}, "output"),
        ({"output": torch.empty_like(output, dtype=torch.float16)}, "output"),
        ({"output": torch.empty_like(output, device="meta")}, "output"),
        ({"bias": output[0, :-1, 0]}, "bias differs"),
        ({"bias": wrong_dtype[0, :, 0]}, "bias differs"),
        ({"bias": output[0, :, 0]}, "must not overlap"),
        ({"output": source.unsqueeze(-1)}, "must not overlap"),
        (
            {"output": scratch[: output.nbytes].view(output.dtype).view_as(output)},
            "must not overlap",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            bind(scratch=scratch, **(args | change))
        with pytest.raises(ValueError, match=error):
            run(replace(binding, **change))
    assert torch.all(scratch == 0xA5)
    assert torch.all(output.view(torch.uint8) == 0x5A)
    assert torch.all(wrong_dtype.view(torch.uint8) == 0x5A)


def test_block_fp8_bind_and_run_reject_misaligned_bad_dtype_bad_bias_and_aliasing(
    monkeypatch,
):
    quantize = Mock(side_effect=AssertionError("unexpected quantization"))
    dense = Mock(side_effect=AssertionError("unexpected GEMM"))
    state, binding, scratch = _cpu_binding(monkeypatch, quantize, dense)
    _assert_prelaunch_guards(binding, scratch, state.bind, state.run_binding)
    with pytest.raises(ValueError, match="output dtype"):
        block_fp8.build_block_fp8_linear_binding(
            plan=binding.plan,
            source=binding.source,
            packed_weight=binding.packed_weight,
            x_q=binding.x_q,
            output=binding.output.float(),
        )
    rows = binding.x_q
    with pytest.raises(ValueError, match="must not overlap"):
        state.run_binding(replace(binding, workspace=rows.values.view(torch.float32)))
    for storage in (binding.source, rows.values):
        scales = storage.view(torch.float8_e8m0fnu).flatten()[: rows.scale_rows.numel()]
        with pytest.raises(ValueError, match="must not overlap"):
            state.quantize_input(
                binding.source,
                out=replace(rows, scale_rows=scales.view_as(rows.scale_rows)),
            )
    quantize.assert_not_called()
    dense.assert_not_called()
    assert torch.all(scratch == 0xA5)
    assert torch.all(binding.output.view(torch.uint8) == 0x5A)


def test_block_fp8_quantize_dest_storage_scratch_alignment_and_weight_alias_guards(
    monkeypatch,
):
    quantize = Mock(side_effect=AssertionError("unexpected quantization"))
    dense = Mock(side_effect=AssertionError("unexpected GEMM"))
    state, binding, scratch = _cpu_binding(monkeypatch, quantize, dense)

    # Scratch spec must advertise 16-byte base alignment and reject misaligned bases.
    (spec,) = state.scratch.scratch_specs()
    assert spec.alignment == 16
    misaligned_scratch = torch.empty(spec.shape[0] + 16, dtype=torch.uint8)[1:]
    assert misaligned_scratch.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        state.bind(
            scratch=misaligned_scratch,
            source=binding.source,
            packed_weight=binding.packed_weight,
            output=binding.output,
        )

    # Quantizer destination rejects expanded/non-contiguous/non-canonical/misaligned/wrong-device views.
    rows = binding.x_q
    expanded_values = rows.values[:1].expand_as(rows.values)
    with pytest.raises(ValueError, match="out.values must be contiguous"):
        state.quantize_input(binding.source, out=replace(rows, values=expanded_values))

    non_contig_scales = rows.scale_rows[:, :1, :].expand_as(rows.scale_rows)
    assert not non_contig_scales.is_contiguous()
    with pytest.raises(ValueError, match="out.scale_rows must be contiguous"):
        state.quantize_input(
            binding.source, out=replace(rows, scale_rows=non_contig_scales)
        )

    bad_mma = torch.empty(rows.scale_mma.shape, dtype=rows.scale_mma.dtype)
    with pytest.raises(ValueError, match="canonical permuted MMA layout"):
        state.quantize_input(binding.source, out=replace(rows, scale_mma=bad_mma))

    misaligned_values = (
        torch.empty(rows.values.numel() + 16, dtype=torch.uint8)[
            1 : 1 + rows.values.numel()
        ]
        .view(torch.float8_e4m3fn)
        .view_as(rows.values)
    )
    assert misaligned_values.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        state.quantize_input(
            binding.source, out=replace(rows, values=misaligned_values)
        )

    meta_values = torch.empty(rows.values.shape, dtype=rows.values.dtype, device="meta")
    with pytest.raises(ValueError, match="differs from prepared device"):
        state.quantize_input(binding.source, out=replace(rows, values=meta_values))

    # Output aliasing packed_weight.weight.scale_rows or values_tiled is rejected and preserved.
    pw = binding.packed_weight
    scale_rows = pw.weight.scale_rows
    scale_rows.view(torch.uint8).fill_(0x33)
    # Build a smaller 1-row binding whose output fits inside scale_rows bytes (256 * 8 = 2048 B).
    caps_small = bfl.Caps(device="cpu", max_tokens=1, in_features=256, out_features=256)
    scratch_small_plan = block_fp8._scratch_plan(caps_small, (16, 64))
    (spec_small,) = scratch_small_plan.scratch_specs()
    scratch_small = torch.full(spec_small.shape, 0xA5, dtype=spec_small.dtype)
    state_small = prep._BlockFP8ExecutionState(
        bfl.plan(caps_small).query,
        None,
        caps_small.device,
        scratch_small_plan,
        quantize,
        SimpleNamespace(run=dense),
    )
    src_small = torch.ones(1, 256, dtype=caps_small.source_dtype)
    out_from_scale_rows = (
        scale_rows.view(torch.uint8)
        .flatten()[: 256 * 2]
        .view(caps_small.output_dtype)
        .view(1, 256, 1)
    )
    with pytest.raises(ValueError, match="must not overlap"):
        state_small.bind(
            scratch=scratch_small,
            source=src_small,
            packed_weight=pw,
            output=out_from_scale_rows,
        )
    assert torch.all(scale_rows.view(torch.uint8) == 0x33)

    tiled_buf = torch.full((1, 4096, 4096), 0x44, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    pw_tiled = replace(pw, weight=replace(pw.weight, values_tiled=tiled_buf))
    out_from_tiled = (
        tiled_buf.view(torch.uint8)
        .flatten()[: 256 * 2]
        .view(caps_small.output_dtype)
        .view(1, 256, 1)
    )
    with pytest.raises(ValueError, match="must not overlap"):
        state_small.bind(
            scratch=scratch_small,
            source=src_small,
            packed_weight=pw_tiled,
            output=out_from_tiled,
        )
    assert torch.all(tiled_buf.view(torch.uint8) == 0x44)

    # Disjoint strided 1-D bias and 1-row output sharing one BF16 pool are allowed through bind and run_binding; true overlap is rejected.
    caps_128 = bfl.Caps(device="cpu", max_tokens=1, in_features=256, out_features=128)
    scratch_128_plan = block_fp8._scratch_plan(caps_128, (16, 64))
    (spec_128,) = scratch_128_plan.scratch_specs()
    scratch_128 = torch.empty(spec_128.shape, dtype=spec_128.dtype)
    rows_128 = wo_mxfp8.empty_mxfp8_rows_for_dense_gemm(128, 256, device="cpu")
    pw_128 = bfl.Weight(rows_128, 256, 128, caps_128.block_size)
    disjoint_calls: list[str] = []
    state_128 = prep._BlockFP8ExecutionState(
        bfl.plan(caps_128).query,
        None,
        caps_128.device,
        scratch_128_plan,
        lambda *args: disjoint_calls.append("quantize"),
        SimpleNamespace(
            run=lambda *args, out, **kw: (disjoint_calls.append("dense"), out.fill_(2)),
            lowering=SimpleNamespace(
                policy=SimpleNamespace(split_k_slices=1, split_k_atomic_bf16=False)
            ),
        ),
    )
    pool = torch.zeros((128, 256), dtype=torch.bfloat16)
    disjoint_bias = pool[:, 0]
    disjoint_bias.fill_(1)
    disjoint_output = pool[:1, 8:136].unsqueeze(-1)
    assert disjoint_output.data_ptr() % 16 == 0
    ok_binding = state_128.bind(
        scratch=scratch_128,
        source=src_small,
        packed_weight=pw_128,
        output=disjoint_output,
        bias=disjoint_bias,
    )
    assert ok_binding.bias is disjoint_bias
    disjoint_result = state_128.run_binding(ok_binding)
    assert disjoint_calls == ["quantize", "dense"]
    assert torch.all(disjoint_result == 3)
    assert torch.all(disjoint_bias == 1)
    overlapping_output = pool[:1, 0:128].unsqueeze(-1)
    with pytest.raises(ValueError, match="must not overlap"):
        state_128.bind(
            scratch=scratch_128,
            source=src_small,
            packed_weight=pw_128,
            output=overlapping_output,
            bias=disjoint_bias,
        )

    # Invalid output stride/alignment and undersized non-atomic split-K workspace fail before quantization.
    scratch.fill_(0xA5)
    strided_out = torch.empty((4, 256, 2), dtype=torch.bfloat16)[:, :, :1]
    with pytest.raises(ValueError, match="group-major layout"):
        state.run_binding(replace(binding, output=strided_out))
    split_state = replace(
        state,
        dense=SimpleNamespace(
            run=dense,
            lowering=SimpleNamespace(
                policy=SimpleNamespace(split_k_slices=2, split_k_atomic_bf16=False)
            ),
        ),
    )
    undersized_ws = torch.empty(16, dtype=torch.float32)
    with pytest.raises(ValueError, match="split-K workspace"):
        split_state.run_binding(replace(binding, workspace=undersized_ws))

    quantize.assert_not_called()
    dense.assert_not_called()
    assert torch.all(scratch == 0xA5)


def test_block_fp8_single_execution_context_per_functional_call(monkeypatch):
    device = torch.device("cuda:1")
    import cuda.bindings.driver as cuda

    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev: SimpleNamespace(cuda_stream=0xCAFE, device=device),
    )
    monkeypatch.setattr(
        cuda,
        "cuStreamGetCtx_v2",
        lambda _h: (cuda.CUresult.CUDA_SUCCESS, 0x101, 0),
        raising=False,
    )
    monkeypatch.setattr(
        cuda, "cuCtxPushCurrent", lambda _ctx: (cuda.CUresult.CUDA_SUCCESS,)
    )
    monkeypatch.setattr(cuda, "cuCtxGetDevice", lambda: (cuda.CUresult.CUDA_SUCCESS, 1))
    monkeypatch.setattr(
        cuda, "cuCtxPopCurrent", lambda: (cuda.CUresult.CUDA_SUCCESS, 0x101)
    )
    external_wraps = 0

    def count_external(raw, *, device):
        nonlocal external_wraps
        external_wraps += 1
        return ("external", raw, device)

    state, binding, _ = _cpu_binding(
        monkeypatch, lambda *args: None, lambda *args, out, **kw: out.fill_(1)
    )
    func_state = replace(
        state,
        query=replace(state.query, output_mode="functional"),
        device=device,
    )
    monkeypatch.setattr(torch.Tensor, "device", device)
    monkeypatch.setattr(
        prep,
        "empty_dense_gemm_mnl_view",
        lambda m, n, l, *, device, dtype: torch.empty((m, n, l), dtype=dtype),
    )
    monkeypatch.setattr(
        prep,
        "empty_mxfp8_rows_bases",
        lambda m, k, *, num_groups, device, initialize_scales: (
            wo_mxfp8.empty_mxfp8_rows_bases(
                m, k, num_groups=num_groups, device="cpu", initialize_scales=False
            )
        ),
    )

    @contextmanager
    def noop(_v):
        yield

    monkeypatch.setattr(torch.cuda, "device", noop)
    monkeypatch.setattr(torch.cuda, "stream", noop)
    monkeypatch.setattr(torch.cuda, "ExternalStream", count_external)

    recorded: list[tuple[object, int]] = []
    monkeypatch.setattr(
        prep,
        "_record_stream_tensors",
        lambda stream_obj, tensors: recorded.append(
            (stream_obj, sum(1 for t in tensors if t is not None))
        ),
    )

    func_state.run(
        binding.source, binding.packed_weight, bias=binding.bias, stream=1234
    )
    assert external_wraps == 1
    assert recorded == [(("external", 1234, device), 6)]

    recorded.clear()
    state_cuda = replace(state, device=device)
    state_cuda.quantize_input(binding.source, out=binding.x_q, stream=1234)
    assert recorded == [(("external", 1234, device), 4)]

    recorded.clear()
    state_cuda.run_binding(binding, stream=1234)
    assert recorded == [(("external", 1234, device), 10)]


def test_block_fp8_current_stream_fast_path_avoids_driver_and_runtime_queries(
    monkeypatch,
):
    device = torch.device("cuda:1")
    current = SimpleNamespace(cuda_stream=0x123400, device=device)
    import cuda.bindings.driver as cuda
    import cuda.bindings.runtime as cudart

    entered_streams: list[object] = []

    @contextmanager
    def fake_device(_dev):
        yield

    @contextmanager
    def fake_stream(stream_obj):
        entered_streams.append(stream_obj)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: current)
    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not wrap current stream in ExternalStream")
        ),
    )
    monkeypatch.setattr(
        cuda,
        "cuStreamGetCtx_v2",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not query cuStreamGetCtx_v2 for current stream")
        ),
        raising=False,
    )
    monkeypatch.setattr(
        cuda,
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

    with prep._execution_context(device, current.cuda_stream) as resolved:
        assert resolved is current
    assert entered_streams == [current]


@pytest.mark.parametrize("use_v2", [True, False])
def test_block_fp8_raw_stream_validation_uses_driver_ctx_and_pops_on_error(
    monkeypatch, use_v2: bool
):
    device = torch.device("cuda:1")
    import cuda.bindings.driver as cuda
    import cuda.bindings.runtime as cudart

    events: list[str] = []
    monkeypatch.setattr(
        cudart,
        "cudaStreamGetDevice",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not call cudaStreamGetDevice")
        ),
    )
    if use_v2:
        monkeypatch.setattr(
            cuda,
            "cuStreamGetCtx_v2",
            lambda _h: (
                events.append("get_ctx_v2") or (cuda.CUresult.CUDA_SUCCESS, 0xBEEF, 0)
            ),
            raising=False,
        )
    else:
        monkeypatch.delattr(cuda, "cuStreamGetCtx_v2", raising=False)
        monkeypatch.setattr(
            cuda,
            "cuStreamGetCtx",
            lambda _h: (
                events.append("get_ctx") or (cuda.CUresult.CUDA_SUCCESS, 0xBEEF)
            ),
        )
    monkeypatch.setattr(
        cuda,
        "cuCtxPushCurrent",
        lambda _ctx: (events.append("push") or (cuda.CUresult.CUDA_SUCCESS,)),
    )
    monkeypatch.setattr(
        cuda,
        "cuCtxGetDevice",
        lambda: (events.append("get_dev") or (cuda.CUresult.CUDA_SUCCESS, 1)),
    )
    monkeypatch.setattr(
        cuda,
        "cuCtxPopCurrent",
        lambda: (events.append("pop") or (cuda.CUresult.CUDA_SUCCESS, 0xBEEF)),
    )

    prep._validate_raw_cuda_stream_device(0x222200, device)
    assert events == [
        "get_ctx_v2" if use_v2 else "get_ctx",
        "push",
        "get_dev",
        "pop",
    ]

    # Context stack must still be popped if cuCtxGetDevice fails.
    events.clear()
    monkeypatch.setattr(
        cuda,
        "cuCtxGetDevice",
        lambda: (
            events.append("get_dev_fail")
            or (cuda.CUresult.CUDA_ERROR_INVALID_CONTEXT, 0)
        ),
    )
    with pytest.raises(ValueError, match="CUDA_ERROR_INVALID_CONTEXT"):
        prep._validate_raw_cuda_stream_device(0x222200, device)
    assert events[-1] == "pop"

    # Null context and overflowing raw handles are rejected before pushing context.
    if use_v2:
        monkeypatch.setattr(
            cuda,
            "cuStreamGetCtx_v2",
            lambda _h: (cuda.CUresult.CUDA_SUCCESS, 0, 0),
            raising=False,
        )
    else:
        monkeypatch.setattr(
            cuda,
            "cuStreamGetCtx",
            lambda _h: (cuda.CUresult.CUDA_SUCCESS, 0),
        )
    with pytest.raises(ValueError, match="null CUDA context"):
        prep._validate_raw_cuda_stream_device(0x222200, device)
    with pytest.raises(ValueError, match="invalid block-FP8 CUDA stream handle"):
        prep._validate_raw_cuda_stream_device(1 << 80, device)


def _make_block_fp8_weight(
    out_features: int,
    in_features: int,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = (
        torch.randn((out_features, in_features), device="cuda", dtype=torch.bfloat16)
        / 8
    ).to(torch.float8_e4m3fn)
    if block_size == 32:
        n_blocks = (out_features + 31) // 32
        k_blocks = in_features // 32
        scale_u8 = (
            (
                torch.arange(n_blocks, device="cuda")[:, None]
                + 2 * torch.arange(k_blocks, device="cuda")[None, :]
            )
            % 7
            + 123
        ).to(torch.uint8)
        return weight, scale_u8.view(torch.float8_e8m0fnu)
    scale_u8 = (
        torch.arange(
            (out_features // 128) * (in_features // 128),
            device="cuda",
            dtype=torch.int32,
        )
        % 3
        + 126
    ).to(torch.uint8)
    scale = scale_u8.view(torch.float8_e8m0fnu).reshape(
        out_features // 128,
        in_features // 128,
    )
    return weight, scale


def _v41_dequantized_operands(x, weight, scale):
    from tests.experimental.b12x.gemm.test_fp8_quant_deepgemm_parity import (
        _per_token_cast_to_fp8,
    )

    values, scales = _per_token_cast_to_fp8(x, gran_k=32)
    x_deq = values.float() * scales.repeat_interleave(32, dim=1)
    w_deq = (
        weight.float()
        * (
            scale.float()
            .repeat_interleave(32, dim=0)
            .repeat_interleave(32, dim=1)[: weight.shape[0], : weight.shape[1]]
        )
    )
    return x_deq, w_deq


def _assert_v41_accumulation_matches_reference(
    source, weight, scale, actual, *, atomic_slices=1
):
    x_deq, w_deq = _v41_dequantized_operands(source, weight, scale)
    a, b = x_deq.double(), w_deq.double()
    exact = a @ b.T
    absolute_products = a.abs() @ b.abs().T
    # Native MXF8 MMA and the source K32 GEMM both accumulate in FP32, not
    # FP64. Their summation orders need not match, particularly when tiny
    # K32 groups precede nearly cancelling larger groups. The standard dot
    # product bound is gamma_K * sum(abs(a_i*b_i)), u = 2**-24. UE8M0
    # scaling is an exact power-of-two operation for these finite operands.
    k_u = source.shape[-1] * 2.0**-24
    accumulation_error = (k_u / (1.0 - k_u)) * absolute_products
    if atomic_slices > 1:
        # Atomic split-K rounds each partial and every accumulated BF16 sum.
        # Bound those extra roundings using the sum of absolute exact partials.
        partial_k = source.shape[-1] // atomic_slices
        absolute_partials = sum(
            (a[:, start : start + partial_k] @ b[:, start : start + partial_k].T).abs()
            for start in range(0, source.shape[-1], partial_k)
        )
        rounding_u = 2.0**-8
        operations = atomic_slices + 1
        gamma = operations * rounding_u / (1.0 - operations * rounding_u)
        accumulation_error = (
            1.0 + gamma
        ) * accumulation_error + gamma * absolute_partials
    # Final BF16/FP16 round-to-nearest contributes at most half the local ULP.
    actual64 = actual.double()
    below = torch.nextafter(actual, torch.full_like(actual, -float("inf"))).double()
    above = torch.nextafter(actual, torch.full_like(actual, float("inf"))).double()
    rounding_error = 0.5 * torch.maximum(actual64 - below, above - actual64)
    assert torch.isfinite(actual).all()
    assert torch.all((actual64 - exact).abs() <= accumulation_error + rounding_error)


def _reference_from_quantized_operands(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = 128,
) -> torch.Tensor:
    if block_size == 32:
        x_deq, w_deq = _v41_dequantized_operands(x, weight, scale)
    else:
        from tests.experimental.b12x.gemm.test_fp8_quant_deepgemm_parity import (
            _per_token_cast_to_fp8,
        )

        values, scales = _per_token_cast_to_fp8(x, gran_k=32)
        x_deq = values.float() * scales.repeat_interleave(32, dim=1)
        w_deq = weight.float() * scale.float().repeat_interleave(
            128, dim=0
        ).repeat_interleave(128, dim=1)
    reference = x_deq.double() @ w_deq.double().T
    rounded = reference.to(x.dtype)
    # Torch's half constructors convert through FP32; correct double rounding.
    for direction in (-float("inf"), float("inf")):
        adjacent = torch.nextafter(rounded, torch.full_like(rounded, direction))
        closer = (reference - adjacent.double()).abs() < (
            reference - rounded.double()
        ).abs()
        rounded = torch.where(closer, adjacent, rounded)
    return rounded


@contextmanager
def _prepared(
    source, packed, *, capacity=None, functional=False, config=None, bias=None
):
    capacity = source.shape[0] if capacity is None else capacity
    caps = bfl.Caps(
        device=source.device,
        max_tokens=capacity,
        in_features=source.shape[1],
        out_features=packed.out_features,
        source_dtype=source.dtype,
        output_dtype=source.dtype,
        block_size=packed.block_size,
        output_mode="functional" if functional else "provided",
    )
    plan = bfl.plan(caps, override=config)

    def prepare(state):
        if functional:
            return PreparedCall(run=lambda: state.run(source, packed, bias=bias))
        (spec,) = state.scratch.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=source.device)
        output = torch.empty(
            (source.shape[0], packed.out_features, 1),
            dtype=source.dtype,
            device=source.device,
        )
        binding = state.bind(
            scratch=scratch,
            source=source,
            packed_weight=packed,
            output=output,
            bias=bias,
        )
        return PreparedCall(
            run=lambda: state.run_binding(binding),
            output=output,
            owners=(scratch, binding),
        )

    with PreparationSession(
        device=source.device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((plan.request(name="block-fp8", prepare_call=prepare),))
        session.freeze()
        yield plan


def _storage(plan, source, packed, *, bias=None):
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=source.device)
    output = torch.empty(
        (source.shape[0], packed.out_features, 1),
        dtype=source.dtype,
        device=source.device,
    )
    binding = bfl.bind(
        plan,
        scratch=scratch,
        source=source,
        packed_weight=packed,
        output=output,
        bias=bias,
    )
    return binding, scratch, output


def test_block_fp8_non_default_stream_quantize_gemm_and_bias_stay_ordered():
    require_b12x()
    torch.manual_seed(20260901)
    default = torch.cuda.default_stream()
    other = torch.cuda.Stream()
    with torch.cuda.stream(default):
        source = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16).mul_(0.25)
        weight, scale = _make_block_fp8_weight(384, 256)
        packed = bfl.pack_weight(weight, scale)
        bias = torch.randn(384, device="cuda", dtype=source.dtype)
        expected = _reference_from_quantized_operands(source, weight, scale) + bias
        observed = torch.empty_like(expected)
        for functional in (False, True):
            with _prepared(source, packed, functional=functional, bias=bias) as plan:
                if not functional:
                    binding, _, _ = _storage(plan, source, packed, bias=bias)
                for stream in (other, other.cuda_stream):
                    if not functional:
                        binding.x_q.values.view(torch.uint8).zero_()
                        binding.output.fill_(float("nan"))
                    other.wait_stream(default)
                    torch.cuda._sleep(100_000_000)
                    if functional:
                        result = bfl.run(
                            source, packed, plan=plan, bias=bias, stream=stream
                        )
                    else:
                        result = binding.run(stream=stream)
                    # Snapshot before a misplaced default-stream bias can catch up.
                    with torch.cuda.stream(other):
                        observed.copy_(result)
                    other.synchronize()
                    torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_block_fp8_explicit_stream_protects_temporary_inputs_from_allocator_reuse():
    require_b12x()
    torch.manual_seed(20260903)
    default = torch.cuda.default_stream()
    consumer = torch.cuda.Stream()
    with torch.cuda.stream(default):
        weight, scale = _make_block_fp8_weight(384, 256)
        packed = bfl.pack_weight(weight, scale)
        template_src = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16).mul_(
            0.25
        )
        template_bias = torch.randn(384, device="cuda", dtype=torch.bfloat16)
        expected = (
            _reference_from_quantized_operands(template_src, weight, scale)
            + template_bias
        )
        # 1. Functional run + standalone quantize_input with temporary source/bias and caller-owned out.
        with _prepared(
            template_src, packed, functional=True, bias=template_bias
        ) as plan:
            expected_rows = bfl.quantize_input(template_src, plan=plan)
            default.synchronize()
            for stream in (consumer, consumer.cuda_stream):
                temp_src = template_src.clone()
                temp_q_src = template_src.clone()
                temp_bias = template_bias.clone()
                temp_out_rows = wo_mxfp8.empty_mxfp8_rows_for_dense_gemm(
                    32, 256, device="cuda"
                )
                src_ptr = temp_src.data_ptr()
                q_src_ptr = temp_q_src.data_ptr()
                bias_ptr = temp_bias.data_ptr()
                consumer.wait_stream(default)
                with torch.cuda.stream(consumer):
                    torch.cuda._sleep(200_000_000)
                result = bfl.run(
                    temp_src, packed, plan=plan, bias=temp_bias, stream=stream
                )
                q_rows = bfl.quantize_input(
                    temp_q_src, plan=plan, out=temp_out_rows, stream=stream
                )
                del temp_src, temp_q_src, temp_bias
                clobbers = []
                for _ in range(8):
                    c_src = torch.full_like(template_src, -7.5)
                    c_bias = torch.full_like(template_bias, -7.5)
                    assert c_src.data_ptr() not in (src_ptr, q_src_ptr)
                    assert c_bias.data_ptr() != bias_ptr
                    clobbers.append((c_src, c_bias))
                assert not consumer.query()
                consumer.synchronize()
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                assert torch.equal(
                    q_rows.values.view(torch.uint8),
                    expected_rows.values.view(torch.uint8),
                )
                assert torch.equal(
                    q_rows.scale_rows.view(torch.uint8),
                    expected_rows.scale_rows.view(torch.uint8),
                )
                del clobbers

        # 2. Bound execution with temporary source/bias/output/scratch and explicit-stream CUDA Graph capture.
        with _prepared(
            template_src, packed, functional=False, bias=template_bias
        ) as bound_plan:
            default.synchronize()
            for stream in (consumer, consumer.cuda_stream):
                temp_src = template_src.clone()
                temp_bias = template_bias.clone()
                binding, temp_scratch, temp_out = _storage(
                    bound_plan, temp_src, packed, bias=temp_bias
                )
                src_ptr = temp_src.data_ptr()
                bias_ptr = temp_bias.data_ptr()
                scratch_ptr = temp_scratch.data_ptr()
                scratch_shape = tuple(temp_scratch.shape)
                consumer.wait_stream(default)
                with torch.cuda.stream(consumer):
                    torch.cuda._sleep(200_000_000)
                result = binding.run(stream=stream)
                del binding, temp_src, temp_bias, temp_scratch
                clobbers = []
                for _ in range(8):
                    c_src = torch.full_like(template_src, -7.5)
                    c_bias = torch.full_like(template_bias, -7.5)
                    c_scratch = torch.full(
                        scratch_shape, 0xA5, dtype=torch.uint8, device="cuda"
                    )
                    assert c_src.data_ptr() != src_ptr
                    assert c_bias.data_ptr() != bias_ptr
                    assert c_scratch.data_ptr() != scratch_ptr
                    clobbers.append((c_src, c_bias, c_scratch))
                assert not consumer.query()
                consumer.synchronize()
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                torch.testing.assert_close(temp_out[:, :, 0], expected, rtol=0, atol=0)
                del clobbers

            # Explicit-stream CUDA Graph capture remains capture-safe with record_stream and stream ownership checks.
            cap_binding, cap_scratch, cap_out = _storage(
                bound_plan, template_src, packed, bias=template_bias
            )
            graph = torch.cuda.CUDAGraph()
            try:
                consumer.wait_stream(default)
                with torch.cuda.graph(graph, stream=consumer):
                    cap_binding.run(stream=consumer.cuda_stream)
                with torch.cuda.stream(consumer):
                    cap_scratch.fill_(0x5A)
                    cap_out.fill_(float("nan"))
                    graph.replay()
                consumer.synchronize()
                torch.testing.assert_close(cap_out[:, :, 0], expected, rtol=0, atol=0)
            finally:
                graph.reset()

            # Forked side-stream raw handle during active CUDA Graph capture exercises the
            # non-current driver-API context validation path without invalidating capture.
            fork_binding, fork_scratch, fork_out = _storage(
                bound_plan, template_src, packed, bias=template_bias
            )
            side = torch.cuda.Stream()
            fork_graph = torch.cuda.CUDAGraph()
            try:
                consumer.wait_stream(default)
                with torch.cuda.graph(fork_graph, stream=consumer):
                    side.wait_stream(consumer)
                    fork_binding.run(stream=side.cuda_stream)
                    consumer.wait_stream(side)
                with torch.cuda.stream(consumer):
                    fork_scratch.fill_(0x5A)
                    fork_out.fill_(float("nan"))
                    fork_graph.replay()
                consumer.synchronize()
                torch.testing.assert_close(fork_out[:, :, 0], expected, rtol=0, atol=0)
            finally:
                fork_graph.reset()


def test_block_fp8_cuda_guards_reject_misaligned_source_and_bias_output_alias():
    require_b12x()
    source = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    packed = bfl.pack_weight(*_make_block_fp8_weight(256, 256))
    with _prepared(source, packed) as plan:
        binding, scratch, _ = _storage(plan, source, packed)
        _assert_prelaunch_guards(
            binding, scratch, partial(bfl.bind, plan), bfl.Binding.run
        )


@pytest.mark.parametrize("tokens", [8, 9, 127, 128, 129])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_block_fp8_padding_poison_and_graph(tokens, dtype):
    require_b12x()
    torch.manual_seed(20260901)
    source = torch.randn(tokens, 256, device="cuda", dtype=dtype).mul_(0.25)
    weight, scale = _make_block_fp8_weight(384, 256)
    packed = bfl.pack_weight(weight, scale)
    expected = _reference_from_quantized_operands(source, weight, scale)
    with _prepared(source, packed) as plan:
        binding, scratch, output = _storage(plan, source, packed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            bfl.run(binding=binding)
        for poison in (0, 255):
            scratch.fill_(poison)
            output.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(output[:, :, 0], expected, rtol=0, atol=0)
        graph.reset()


@pytest.mark.parametrize("tokens", [8, 9, 127, 128, 129])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_block_fp8_functional_padding_poison(tokens, dtype, monkeypatch):
    from b12x.gemm._shared import block_fp8 as impl

    require_b12x()
    torch.manual_seed(20260902)
    source = torch.randn(tokens, 256, device="cuda", dtype=dtype).mul_(0.25)
    weight, scale = _make_block_fp8_weight(384, 256)
    packed = bfl.pack_weight(weight, scale)
    expected = _reference_from_quantized_operands(source, weight, scale)
    allocate = impl.empty_mxfp8_rows_bases
    poison = 0

    def poisoned(*args, **kwargs):
        bases = allocate(*args, **kwargs)
        if not kwargs.get("initialize_scales", True):
            bases[1].fill_(poison)
            bases[2].fill_(poison)
        return bases

    monkeypatch.setattr(impl, "empty_mxfp8_rows_bases", poisoned)
    with _prepared(source, packed, functional=True) as plan:
        first = bfl.run(source, packed, plan=plan)
        poison = 255
        second = bfl.run(source, packed, plan=plan)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(first, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_block_fp8_public_quantizer_preserves_scale_padding(dtype):
    require_b12x()
    source = torch.randn(129, 256, device="cuda", dtype=dtype).mul_(0.25)
    weight, scale = _make_block_fp8_weight(384, 256)
    with _prepared(source, bfl.pack_weight(weight, scale)) as plan:
        rows = bfl.quantize_input(source, plan=plan)
        physical = (
            rows.scale_mma.view(torch.uint8)
            .permute(5, 2, 1, 0, 4, 3)
            .reshape(1, 256, 8)
        )
        torch.testing.assert_close(physical[:, :129], rows.scale_rows.view(torch.uint8))
        assert torch.all(physical[:, 129:] == 127)


@pytest.mark.parametrize(
    "capacity,k,n,counts",
    [
        (1, 128, 256, (1,)),
        (8, 256, 384, (1, 2, 4, 8)),
        (4096, 128, 1536, (1824,)),
        (512, 1024, 8192, (16, 32, 128)),
        (4096, 1024, 16384, (16,)),
    ],
)
def test_block_fp8_planned_capacity_replays_live_rows(capacity, k, n, counts):
    require_b12x()
    torch.manual_seed(20260528)
    source = torch.randn(capacity, k, device="cuda", dtype=torch.bfloat16).mul_(0.25)
    weight, scale = _make_block_fp8_weight(n, k)
    packed = bfl.pack_weight(weight, scale)
    with _prepared(source, packed) as plan:
        _, scratch, output = _storage(plan, source, packed)
        pointers = source.data_ptr(), scratch.data_ptr(), output.data_ptr()
        for rows in counts:
            binding = bfl.bind(
                plan,
                scratch=scratch,
                source=source[:rows],
                packed_weight=packed,
                output=output[:rows],
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                bfl.run(binding=binding)
            source.neg_()
            output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert pointers == (
                source.data_ptr(),
                scratch.data_ptr(),
                output.data_ptr(),
            )
            expected = _reference_from_quantized_operands(source[:rows], weight, scale)
            torch.testing.assert_close(
                output[:rows, :, 0], expected, rtol=0.01, atol=1e-4
            )
            assert torch.isnan(output[rows:]).all()
            graph.reset()


@pytest.mark.parametrize(
    "tokens,in_features,out_features",
    [
        (1, 5120, 1280),
        (8, 5120, 512),
        (9, 256, 96),
        (129, 256, 160),
        (33, 1280, 8192),
        (7, 1024, 5120),
        (9, 6144, 25600),
    ],
)
def test_block_fp8_linear_v41_independent_k32_n32_scales(
    tokens: int,
    in_features: int,
    out_features: int,
) -> None:
    """Neither K128 replication nor N128 sharing may corrupt V4.1 scales."""
    require_b12x()
    torch.manual_seed(20260910)
    source = torch.randn(
        (tokens, in_features),
        device="cuda",
        dtype=torch.bfloat16,
    ).mul_(0.25)
    # Include tiny groups: unfloored legacy activation quantization differs here.
    source[:, :32].mul_(1e-5)
    weight, scale = _make_block_fp8_weight(out_features, in_features, 32)
    packed = bfl.pack_weight(weight, scale, block_size=(32, 32))
    torch.testing.assert_close(
        packed.weight.values.view(torch.uint8),
        weight.view(torch.uint8),
        rtol=0,
        atol=0,
    )
    from tests.experimental.b12x.gemm.test_fp8_quant_deepgemm_parity import (
        _per_token_cast_to_fp8,
        _sf_fp32_to_e8m0_u8,
    )

    x_values, x_scales = _per_token_cast_to_fp8(source, 32)
    with _prepared(source, packed, functional=True) as plan:
        x_q = bfl.quantize_input(source, plan=plan)
        actual = bfl.run(source, packed, plan=plan)
    torch.testing.assert_close(
        x_q.values.view(torch.uint8),
        x_values.view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        x_q.scale_rows.view(torch.uint8)[0],
        _sf_fp32_to_e8m0_u8(x_scales),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        packed.weight.scale_rows.view(torch.uint8)[0],
        scale.view(torch.uint8).repeat_interleave(32, dim=0)[:out_features],
        rtol=0,
        atol=0,
    )
    _assert_v41_accumulation_matches_reference(source, weight, scale, actual)


def test_block_fp8_linear_v41_rejects_lossy_weight_scale_repacking() -> None:
    require_b12x()
    weight = torch.ones((64, 128), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.full((2, 4), 0.3, device="cuda")
    with pytest.raises(ValueError, match="exact UE8M0"):
        bfl.pack_weight(weight, scales, block_size=(32, 32))


@torch.no_grad()
def test_shared_declarations_bind_distinct_weights_and_replay_after_alias_release():
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    source = torch.randn(8, 256, dtype=torch.bfloat16, device=device) / 4
    weights = [_make_block_fp8_weight(384, 256, block_size=32) for _ in range(2)]
    packed = [
        bfl.pack_weight(weight, scale, block_size=(32, 32)) for weight, scale in weights
    ]
    caps = bfl.Caps(
        device=device,
        max_tokens=8,
        in_features=256,
        out_features=384,
        output_dtype=torch.bfloat16,
        block_size=(32, 32),
    )
    plans = [bfl.plan(caps) for _ in range(2)]
    primed = []

    def prepare(state):
        primed.append(state)
        (spec,) = state.scratch.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        output = torch.empty((8, 384, 1), dtype=torch.bfloat16, device=device)
        binding = state.bind(
            scratch=scratch, source=source, packed_weight=packed[0], output=output
        )
        return PreparedCall(run=lambda: state.run_binding(binding), output=output)

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        progress = []
        session.prepare(
            tuple(
                plan.request(name=f"layer.{index}", prepare_call=prepare)
                for index, plan in enumerate(plans)
            ),
            progress=progress.append,
        )
        assert len(primed) == 1
        assert progress[-1].total_requests == progress[-1].completed_requests == 1
        assert plans[0].prepared is plans[1].prepared
        storage = [
            _storage(plan, source, weight) for plan, weight in zip(plans, packed)
        ]
        for (binding, scratch, output), (weight, scale) in zip(storage, weights):
            bfl.run(binding=binding)
            _assert_v41_accumulation_matches_reference(
                source, weight, scale, output[:, :, 0]
            )
            assert torch.count_nonzero(output) > 0
        assert not torch.equal(storage[0][2], storage[1][2])
        session.release(plans[0])
        session.freeze()
        binding, scratch, output = storage[1]
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                bfl.run(binding=binding)
            source.neg_()
            scratch.fill_(255)
            output.fill_(float("nan"))
            pointer = output.data_ptr()
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert (
                output.data_ptr() == pointer
                and torch.cuda.memory_allocated(device) == allocated
            )
            _assert_v41_accumulation_matches_reference(
                source, *weights[1], output[:, :, 0]
            )
            assert torch.count_nonzero(output) > 0
        finally:
            graph.reset()
