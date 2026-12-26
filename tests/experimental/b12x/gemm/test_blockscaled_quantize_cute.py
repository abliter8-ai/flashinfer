"""CPU contract and SM120 parity tests for CuTe-DSL blockscaled quantization."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x.gemm.blockscaled import _quantize, _quantize_cute
from b12x.quantization.nvfp4._kernel import Bf16ToFp4TmaKernel
from b12x.testing.reference.helpers import dequantize_grouped_nvfp4, require_b12x


def test_blockscaled_quantize_launch_geometry_cpu() -> None:
    nvfp4 = _quantize_cute.BlockscaledQuantizeLaunch(
        input_k=288,
        k=304,
        fp4=True,
        reciprocal=True,
        group=16,
        swiglu=True,
        pad_scale_rows=True,
        vec_loads=True,
        release_dependents=True,
    )
    assert nvfp4.groups == 19
    assert nvfp4.k_tiles == 5
    assert nvfp4.is_nvfp4 is True
    assert nvfp4.has_k_pad is True
    assert nvfp4.pad_byte == 0
    assert nvfp4.pad_word == 0x00000000
    assert nvfp4.vec_loads is True
    assert nvfp4.release_dependents is True

    mxfp4 = _quantize_cute.BlockscaledQuantizeLaunch(
        input_k=96,
        k=96,
        fp4=True,
        reciprocal=False,
        group=32,
        swiglu=False,
        pad_scale_rows=False,
        vec_loads=False,
        release_dependents=False,
    )
    assert mxfp4.groups == 3
    assert mxfp4.k_tiles == 1
    assert mxfp4.is_nvfp4 is False
    assert mxfp4.has_k_pad is False
    assert mxfp4.pad_byte == 127
    assert mxfp4.pad_word == 0x7F7F7F7F
    assert mxfp4.vec_loads is False
    assert mxfp4.release_dependents is False

    mxfp8 = _quantize_cute.BlockscaledQuantizeLaunch(
        input_k=256,
        k=256,
        fp4=False,
        reciprocal=False,
        group=32,
        swiglu=False,
        pad_scale_rows=True,
        vec_loads=True,
        release_dependents=False,
    )
    assert mxfp8.groups == 8
    assert mxfp8.k_tiles == 2
    assert mxfp8.is_nvfp4 is False
    assert mxfp8.pad_byte == 127
    assert mxfp8.pad_word == 0x7F7F7F7F


@pytest.mark.parametrize(
    ("input_k", "k", "fp4", "group"),
    [
        (0, 16, True, 16),
        (24, 16, True, 16),
        (12, 16, True, 16),
        (16, 16, True, 8),
        (16, 24, True, 16),
        (16, 16, False, 16),
    ],
)
def test_compile_blockscaled_quantize_rejects_invalid_shapes_cpu(
    input_k: int, k: int, fp4: bool, group: int
) -> None:
    with pytest.raises(ValueError):
        _quantize_cute.compile_blockscaled_quantize(
            input_k,
            k,
            fp4,
            False,
            group,
            False,
            True,
            True,
            False,
            0,
        )


def test_bf16_to_fp4_tma_liveness_validation_cpu() -> None:
    assert Bf16ToFp4TmaKernel("retain").liveness_strategy == "retain"
    assert Bf16ToFp4TmaKernel("packed").liveness_strategy == "packed"
    with pytest.raises(ValueError, match="unsupported"):
        Bf16ToFp4TmaKernel("unknown")


def test_run_quantized_dense_rope_rejects_all_workspace_aliases_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from b12x.gemm.blockscaled import _epilogues

    rows, k, n, rope_dim = 4, 128, 128, 64
    scale_size = 512
    sf_start = rows * k
    alpha_start = sf_start + scale_size
    req_ws = alpha_start + 16

    called: list[str] = []
    state = types.SimpleNamespace(
        query=types.SimpleNamespace(
            recipe="mxfp8",
            num_tokens=rows,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_aligned=True,
        ),
        config=types.SimpleNamespace(mode="quantized", fuse_swiglu=False),
        offsets=(sf_start, alpha_start, req_ws, req_ws),
        required_workspace=req_ws,
        programs={"quantize": lambda *a, **kw: called.append("quantize")},
    )
    rope_runner = types.SimpleNamespace(
        rope_dim=rope_dim,
        alpha_one=torch.ones(1, dtype=torch.float32),
        runner=lambda *a, **kw: called.append("rope_runner"),
    )
    monkeypatch.setattr(_epilogues, "require_prepared", lambda *a, **kw: state)

    # Large aligned buffer to carve disjoint and aliased operands safely on CPU.
    ws_buf = torch.arange(req_ws + 65536, dtype=torch.uint8)
    ws_off = (-ws_buf.data_ptr()) % 16
    workspace = ws_buf[ws_off : ws_off + req_ws]

    def _aligned(shape, dtype):
        nbytes = (
            int(torch.tensor(shape).prod().item())
            * torch.empty((), dtype=dtype).element_size()
        )
        raw = torch.zeros(nbytes + 16, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        return raw[off : off + nbytes].view(dtype).view(*shape)

    source = _aligned((rows, k), torch.bfloat16)
    weight_values = _aligned((n, k), torch.float8_e4m3fn)
    weight_scales = _aligned((n, k // 32), torch.uint8)
    output = _aligned((rows, n), torch.bfloat16)
    angles = _aligned((rows, rope_dim), torch.float32)

    # 1. Aliased angles inside workspace prefix
    aliased_angles = (
        workspace[: rows * rope_dim * 4].view(torch.float32).view(rows, rope_dim)
    )
    before = aliased_angles.view(torch.uint8).clone()
    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            output,
            workspace,
            aliased_angles,
        )
        is False
    )
    assert torch.equal(aliased_angles.view(torch.uint8), before)

    # 2. Aliased weight_values inside workspace
    ws_big_raw = torch.arange(n * k + req_ws + 64, dtype=torch.uint8)
    ws_big_off = (-ws_big_raw.data_ptr()) % 16
    ws_big = ws_big_raw[ws_big_off : ws_big_off + n * k + req_ws]
    aliased_wv = ws_big[: n * k].view(torch.float8_e4m3fn).view(n, k)
    before_wv = aliased_wv.clone()
    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            source,
            aliased_wv,
            weight_scales,
            output,
            ws_big,
            angles,
        )
        is False
    )
    assert torch.equal(aliased_wv.view(torch.uint8), before_wv.view(torch.uint8))

    # 3. Aliased 2D and 6D-permuted weight_scales inside workspace
    aliased_ws_2d = ws_big[: n * (k // 32)].view(n, k // 32)
    before_ws = aliased_ws_2d.clone()
    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            source,
            weight_values,
            aliased_ws_2d,
            output,
            ws_big,
            angles,
        )
        is False
    )
    assert torch.equal(aliased_ws_2d, before_ws)

    aliased_ws_6d = ws_big[:512].view(1, 1, 32, 4, 4, 1).permute(3, 4, 1, 5, 2, 0)
    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            source,
            weight_values,
            aliased_ws_6d,
            output,
            ws_big,
            angles,
        )
        is False
    )

    # 4. Aliased source and output inside workspace
    aliased_src = ws_big[: rows * k * 2].view(torch.bfloat16).view(rows, k)
    aliased_out = ws_big[: rows * n * 2].view(torch.bfloat16).view(rows, n)
    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            aliased_src,
            weight_values,
            weight_scales,
            output,
            ws_big,
            angles,
        )
        is False
    )
    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            aliased_out,
            ws_big,
            angles,
        )
        is False
    )
    assert called == []


class _FakeDriverStream:
    """CUstream-like handle implementing __int__ without subclassing int."""

    def __init__(self, handle: int) -> None:
        self._handle = handle

    def __int__(self) -> int:
        return self._handle


class _FakeStreamWrapper:
    """Wrapper exposing .cuda_stream without subclassing torch.cuda.Stream."""

    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle


@pytest.mark.parametrize(
    ("stream_arg", "expected_int"),
    [
        (None, None),
        (0x1234, 0x1234),
        (_FakeDriverStream(0x5678), 0x5678),
        (_FakeStreamWrapper(0x9ABC), 0x9ABC),
    ],
)
def test_run_quantized_dense_rope_shared_device_and_stream_context_cpu(
    monkeypatch: pytest.MonkeyPatch,
    stream_arg: object,
    expected_int: int | None,
) -> None:
    import contextlib
    import types

    from b12x.gemm.blockscaled import _epilogues

    rows, k, n, rope_dim = 4, 128, 128, 64
    scale_size = 512
    sf_start = rows * k
    alpha_start = sf_start + scale_size
    req_ws = alpha_start + 16

    active = {"device": None, "stream": None}
    events: list[tuple[str, object, object, object]] = []

    @contextlib.contextmanager
    def fake_cuda_device(dev):
        prev = active["device"]
        active["device"] = dev
        try:
            yield
        finally:
            active["device"] = prev

    class FakeExternalStream:
        def __init__(self, stream_ptr: int, device=None) -> None:
            self.cuda_stream = int(stream_ptr)
            self.device = device

    @contextlib.contextmanager
    def fake_torch_stream(stream_obj):
        prev = active["stream"]
        active["stream"] = (stream_obj.cuda_stream, stream_obj.device)
        try:
            yield
        finally:
            active["stream"] = prev

    def fake_quantize(*args, **kwargs):
        events.append(("quantize", active["device"], active["stream"], None))

    def fake_runner(*args, **kwargs):
        events.append(
            (
                "rope_runner",
                active["device"],
                active["stream"],
                kwargs.get("stream_int"),
            )
        )

    state = types.SimpleNamespace(
        query=types.SimpleNamespace(
            recipe="mxfp8",
            num_tokens=rows,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_aligned=True,
        ),
        config=types.SimpleNamespace(mode="quantized", fuse_swiglu=False),
        offsets=(sf_start, alpha_start, req_ws, req_ws),
        required_workspace=req_ws,
        programs={"quantize": fake_quantize},
    )
    rope_runner = types.SimpleNamespace(
        rope_dim=rope_dim,
        alpha_one=torch.ones(1, dtype=torch.float32),
        runner=fake_runner,
    )
    monkeypatch.setattr(_epilogues, "require_prepared", lambda *a, **kw: state)
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "ExternalStream", FakeExternalStream)
    monkeypatch.setattr(torch.cuda, "stream", fake_torch_stream)

    def _aligned(shape, dtype):
        nbytes = (
            int(torch.tensor(shape).prod().item())
            * torch.empty((), dtype=dtype).element_size()
        )
        raw = torch.zeros(nbytes + 16, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        return raw[off : off + nbytes].view(dtype).view(*shape)

    source = _aligned((rows, k), torch.bfloat16)
    weight_values = _aligned((n, k), torch.float8_e4m3fn)
    weight_scales = _aligned((n, k // 32), torch.uint8)
    output = _aligned((rows, n), torch.bfloat16)
    workspace = _aligned((req_ws,), torch.uint8)
    angles = _aligned((rows, rope_dim), torch.float32)

    assert (
        _epilogues.run_quantized_dense_rope(
            rope_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            output,
            workspace,
            angles,
            stream=stream_arg,
        )
        is True
    )
    expected_stream = None if expected_int is None else (expected_int, source.device)
    assert events == [
        ("quantize", source.device, expected_stream, None),
        ("rope_runner", source.device, expected_stream, expected_int),
    ]
    assert active == {"device": None, "stream": None}


def test_run_quantized_dense_residual_guards_and_stream_context_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import types

    from b12x.gemm.blockscaled import _epilogues

    rows, k, n = 4, 128, 128
    scale_size = 512
    sf_start = rows * k
    alpha_start = sf_start + scale_size
    req_ws = alpha_start + 16

    active = {"device": None, "stream": None}
    events: list[tuple[str, object, object, object]] = []

    @contextlib.contextmanager
    def fake_cuda_device(dev):
        prev = active["device"]
        active["device"] = dev
        try:
            yield
        finally:
            active["device"] = prev

    class FakeExternalStream:
        def __init__(self, stream_ptr: int, device=None) -> None:
            self.cuda_stream = int(stream_ptr)
            self.device = device

    @contextlib.contextmanager
    def fake_torch_stream(stream_obj):
        prev = active["stream"]
        active["stream"] = (stream_obj.cuda_stream, stream_obj.device)
        try:
            yield
        finally:
            active["stream"] = prev

    def fake_quantize(*args, **kwargs):
        events.append(("quantize", active["device"], active["stream"], None))

    def fake_runner(*args, **kwargs):
        events.append(
            (
                "residual_runner",
                active["device"],
                active["stream"],
                kwargs.get("stream_int"),
            )
        )

    def _make_state(*, fuse_swiglu=False, source_aligned=True):
        return types.SimpleNamespace(
            query=types.SimpleNamespace(
                recipe="mxfp8",
                num_tokens=rows,
                in_features=k,
                padded_in_features=k,
                out_features=n,
                source_aligned=source_aligned,
            ),
            config=types.SimpleNamespace(mode="quantized", fuse_swiglu=fuse_swiglu),
            offsets=(sf_start, alpha_start, req_ws, req_ws),
            required_workspace=req_ws,
            programs={"quantize": fake_quantize},
        )

    state_box = {"state": _make_state()}
    residual_runner = types.SimpleNamespace(
        alpha_one=torch.ones(1, dtype=torch.float32),
        runner=fake_runner,
    )
    monkeypatch.setattr(
        _epilogues, "require_prepared", lambda *a, **kw: state_box["state"]
    )
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "ExternalStream", FakeExternalStream)
    monkeypatch.setattr(torch.cuda, "stream", fake_torch_stream)

    def _aligned(shape, dtype):
        nbytes = (
            int(torch.tensor(shape).prod().item())
            * torch.empty((), dtype=dtype).element_size()
        )
        raw = torch.zeros(nbytes + 16, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        return raw[off : off + nbytes].view(dtype).view(*shape)

    source = _aligned((rows, k), torch.bfloat16)
    weight_values = _aligned((n, k), torch.float8_e4m3fn)
    weight_scales = _aligned((n, k // 32), torch.uint8)
    output = _aligned((rows, n), torch.bfloat16)
    residual = _aligned((rows, n), torch.bfloat16)
    workspace = _aligned((req_ws,), torch.uint8)

    # Reject fuse_swiglu=True
    state_box["state"] = _make_state(fuse_swiglu=True)
    assert (
        _epilogues.run_quantized_dense_residual(
            residual_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            output,
            residual,
            workspace,
        )
        is False
    )
    state_box["state"] = _make_state()

    # Reject wrong source width and misaligned source
    assert (
        _epilogues.run_quantized_dense_residual(
            residual_runner,
            object(),
            _aligned((rows, k // 2), torch.bfloat16),
            weight_values,
            weight_scales,
            output,
            residual,
            workspace,
        )
        is False
    )
    raw_src = torch.zeros(rows * k * 2 + 32, dtype=torch.uint8)
    off_src = (-raw_src.data_ptr()) % 16
    misaligned_src = (
        raw_src[off_src + 2 : off_src + 2 + rows * k * 2]
        .view(torch.bfloat16)
        .view(rows, k)
    )
    assert (
        _epilogues.run_quantized_dense_residual(
            residual_runner,
            object(),
            misaligned_src,
            weight_values,
            weight_scales,
            output,
            residual,
            workspace,
        )
        is False
    )

    # Reject misaligned workspace and workspace aliasing residual
    raw_ws = torch.zeros(req_ws + 32, dtype=torch.uint8)
    off_ws = (-raw_ws.data_ptr()) % 16
    misaligned_ws = raw_ws[off_ws + 4 : off_ws + 4 + req_ws]
    assert (
        _epilogues.run_quantized_dense_residual(
            residual_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            output,
            residual,
            misaligned_ws,
        )
        is False
    )
    ws_big = _aligned((rows * n * 2 + req_ws,), torch.uint8)
    aliased_residual = ws_big[: rows * n * 2].view(torch.bfloat16).view(rows, n)
    assert (
        _epilogues.run_quantized_dense_residual(
            residual_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            output,
            aliased_residual,
            ws_big,
        )
        is False
    )
    assert events == []

    # Accept output == residual and verify CUstream-like stream + device wrap both launches.
    drv_stream = _FakeDriverStream(0xCAFE)
    assert (
        _epilogues.run_quantized_dense_residual(
            residual_runner,
            object(),
            source,
            weight_values,
            weight_scales,
            output,
            output,
            workspace,
            stream=drv_stream,
        )
        is True
    )
    assert events == [
        ("quantize", source.device, (0xCAFE, source.device), None),
        ("residual_runner", source.device, (0xCAFE, source.device), 0xCAFE),
    ]
    assert active == {"device": None, "stream": None}


def test_bf16_to_fp4_tma_deduplicates_liveness_and_checks_alignments_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from b12x.quantization.nvfp4 import _impl
    from b12x.quantization.nvfp4._tuning import (
        TUNING,
        Nvfp4QuantizationConfig,
        Nvfp4QuantizationQuery,
    )

    # Both legacy config spellings validate, while TUNING.knobs emits a single candidate.
    q = Nvfp4QuantizationQuery(dtype="bfloat16", rows=128, columns=128)
    TUNING.validate_config(
        q, Nvfp4QuantizationConfig(backend="cutedsl", liveness_strategy="retain"), None
    )
    TUNING.validate_config(
        q, Nvfp4QuantizationConfig(backend="cutedsl", liveness_strategy="packed"), None
    )
    liveness_knob = [k for k in TUNING.knobs if k.name == "liveness_strategy"][0]
    assert liveness_knob.values == ("packed",)
    assert TUNING.default_config(q, None).liveness_strategy == "packed"

    compile_specs: list[object] = []
    monkeypatch.setattr(_impl, "_KERNEL_CACHE", {})
    monkeypatch.setattr(
        _impl, "get_active_sm_count", lambda _d=None, *, available_sms=None: 188
    )
    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_impl, "attach_programs", lambda fn, *a: fn)

    def fake_b12x_compile(kernel, *args, compile_spec=None, **kwargs):
        compile_specs.append(compile_spec)
        return lambda *a: None

    monkeypatch.setattr(_impl, "b12x_compile", fake_b12x_compile)

    launch_retain = _impl.compile_bf16_to_fp4_tma(128, 128, liveness_strategy="retain")
    launch_packed = _impl.compile_bf16_to_fp4_tma(128, 128, liveness_strategy="packed")
    assert launch_retain is launch_packed
    assert len(compile_specs) == 1
    assert compile_specs[0].version == 4
    assert json.loads(compile_specs[0].json_key)["facts"] == [
        ["M", 128],
        ["K", 128],
        ["mac", 188],
    ]

    # Verify all four runtime alignment checks match compiled assumed_align (16, 4, 16, 16).
    monkeypatch.setattr(_impl, "_validate_launch_tensor", lambda *a, **kw: None)

    def _aligned_u8(nbytes: int) -> torch.Tensor:
        raw = torch.zeros(nbytes + 32, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        return raw[off : off + nbytes]

    m, k = 128, 128
    bf16_buf = _aligned_u8(m * k * 2 + 16)
    gs_buf = _aligned_u8(16)
    pa_buf = _aligned_u8(m * k // 2 + 16)
    sf_buf = _aligned_u8(m * k // 16 + 16)

    good_bf16 = bf16_buf[: m * k * 2].view(torch.bfloat16).view(m, k)
    good_gs = gs_buf[:4].view(torch.float32)
    good_pa = pa_buf[: m * k // 2]
    good_sf = sf_buf[: m * k // 16]

    with pytest.raises(ValueError, match="bf16_input must be 16-byte aligned"):
        launch_packed(
            bf16_buf[2 : 2 + m * k * 2].view(torch.bfloat16).view(m, k),
            good_gs,
            good_pa,
            good_sf,
        )
    raw_gs_bytes = bytearray(16)
    bad_gs = torch.frombuffer(raw_gs_bytes, dtype=torch.float32, count=1, offset=1)
    if bad_gs.data_ptr() % 4 == 0:
        bad_gs = torch.frombuffer(raw_gs_bytes, dtype=torch.float32, count=1, offset=2)
    assert bad_gs.data_ptr() % 4 != 0
    with pytest.raises(ValueError, match="global_scale must be 4-byte aligned"):
        launch_packed(good_bf16, bad_gs, good_pa, good_sf)
    with pytest.raises(ValueError, match="packed_a_flat must be 16-byte aligned"):
        launch_packed(good_bf16, good_gs, pa_buf[8 : 8 + m * k // 2], good_sf)
    with pytest.raises(ValueError, match="scale_flat must be 16-byte aligned"):
        launch_packed(good_bf16, good_gs, good_pa, sf_buf[4 : 4 + m * k // 16])


def test_blockscaled_quantize_run_alignment_guards_match_assumed_align_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    launched: list[tuple[int, int, int, int, int, int, int]] = []
    compiled_aligns: list[tuple[int, ...]] = []

    def fake_make_ptr(dtype, ptr, addr_space, assumed_align=1):
        return (int(ptr), int(assumed_align))

    def fake_compile(launch_obj, *args, **kwargs):
        compiled_aligns.append(tuple(a[1] for a in args[:6]))

        def _raw(*run_args):
            launched.append(tuple(a[0] for a in run_args[:6]) + (run_args[6],))

        return _raw

    monkeypatch.setattr(_quantize_cute, "make_ptr", fake_make_ptr)
    monkeypatch.setattr(_quantize_cute, "b12x_compile", fake_compile)
    monkeypatch.setattr(_quantize_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_quantize_cute, "attach_programs", lambda fn, *a: fn)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def _aligned_u8(nbytes: int) -> torch.Tensor:
        raw = torch.zeros(nbytes + 32, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        return raw[off : off + nbytes]

    src_u8 = _aligned_u8(1024)
    q_u8 = _aligned_u8(1024)
    s_u8 = _aligned_u8(1024)
    g_u8 = _aligned_u8(64)

    # Aligned NVFP4 (vec_loads=True): src=16, q=16, s=16, ag/wg/alpha=4
    run_aligned = _quantize_cute.compile_blockscaled_quantize._function(
        64, 64, True, False, 16, False, True, True, False, 0
    )
    assert compiled_aligns[-1] == (16, 16, 16, 4, 4, 4)

    # 8-byte aligned packed_values and 4-byte aligned packed_scales must fail
    # because the compiled pointers declare assumed_align=16.
    with pytest.raises(ValueError, match="packed_values must be 16-byte aligned"):
        run_aligned(
            src_u8[:256], q_u8[8:264], s_u8[:512], g_u8[:4], g_u8[4:8], g_u8[8:12], 1
        )
    with pytest.raises(ValueError, match="packed_scales must be 16-byte aligned"):
        run_aligned(
            src_u8[:256], q_u8[:256], s_u8[4:516], g_u8[:4], g_u8[4:8], g_u8[8:12], 1
        )
    with pytest.raises(ValueError, match="source must be 16-byte aligned"):
        run_aligned(
            src_u8[2:258], q_u8[:256], s_u8[:512], g_u8[:4], g_u8[4:8], g_u8[8:12], 1
        )
    with pytest.raises(ValueError, match="scale pointers must be 4-byte aligned"):
        run_aligned(
            src_u8[:256], q_u8[:256], s_u8[:512], g_u8[1:5], g_u8[4:8], g_u8[8:12], 1
        )
    assert launched == []

    # Valid aligned pointers launch cleanly.
    run_aligned(
        src_u8[:256], q_u8[:256], s_u8[:512], g_u8[:4], g_u8[4:8], g_u8[8:12], 2
    )
    assert len(launched) == 1

    # Unaligned fallback (vec_loads=False): src=2, q=16, s=16, ag/wg/alpha=4
    run_unaligned = _quantize_cute.compile_blockscaled_quantize._function(
        64, 64, True, False, 16, False, True, False, False, 0
    )
    assert compiled_aligns[-1] == (2, 16, 16, 4, 4, 4)
    with pytest.raises(ValueError, match="source must be 2-byte aligned"):
        run_unaligned(
            src_u8[1:257], q_u8[:256], s_u8[:512], g_u8[:4], g_u8[4:8], g_u8[8:12], 1
        )
    # 2-byte aligned source is accepted under vec_loads=False.
    run_unaligned(
        src_u8[2:258], q_u8[:256], s_u8[:512], g_u8[:4], g_u8[4:8], g_u8[8:12], 2
    )
    assert len(launched) == 2


def test_pad_activation_scale_rows_union_and_mxfp8_invariant_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import types

    from b12x.gemm.blockscaled import _preparation
    from b12x.gemm.blockscaled._preparation import _pad_activation_scale_rows

    compact_lowering = types.SimpleNamespace(
        m=16,
        mma_tiler_mn=(16, 32),
        tile_k=1024,
        load_path="tma",
        swap_ab=False,
        fused_quant=False,
        direct_m1_wo_a_inputs=False,
        programmatic_serialization=False,
        quantize_c=False,
    )
    general_lowering = types.SimpleNamespace(
        m=128,
        mma_tiler_mn=(128, 128),
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        fused_quant=False,
        direct_m1_wo_a_inputs=False,
        programmatic_serialization=True,
        quantize_c=False,
    )
    # MXFP8 (including dense RoPE epilogue callers) always pads scale rows.
    mxfp8_q = types.SimpleNamespace(recipe="mxfp8")
    assert _pad_activation_scale_rows(mxfp8_q, compact_lowering) is True
    assert _pad_activation_scale_rows(mxfp8_q, general_lowering) is True
    assert _pad_activation_scale_rows(mxfp8_q, None) is True

    # Exercise compile_packed directly to verify pad_scale_rows and
    # release_dependents are unioned across dense_lowering and short_lowering.
    nvfp4_q = types.SimpleNamespace(
        recipe="nvfp4",
        in_features=128,
        padded_in_features=128,
        out_features=128,
        num_tokens=16,
        expected_m=16,
        global_scale_kind="direct",
        source_aligned=True,
        source_activation="none",
        swiglu_limit=None,
        round_silu=True,
    )
    cfg = types.SimpleNamespace(mode="quantized", fuse_swiglu=False)
    lowering_map = {"compact": compact_lowering, "general": general_lowering}
    recorded: list[tuple[bool, bool, float | None, bool]] = []

    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(_preparation, "_decode_query", lambda payload: nvfp4_q)
    monkeypatch.setattr(
        _preparation.BlockscaledConfig, "from_config", classmethod(lambda cls, m: cfg)
    )
    monkeypatch.setattr(
        _preparation, "functional_mxfp8_quantization", lambda q, c: False
    )
    monkeypatch.setattr(
        _preparation._module__lib_dense_gemm_preparation,
        "_compile_dense_lowering",
        lambda payload, ordinal: {"dense": payload},
    )
    monkeypatch.setattr(
        _preparation._module__lib_dense_gemm_preparation._DenseLowering,
        "from_dict",
        classmethod(lambda cls, d: lowering_map[d["kind"]]),
    )

    def fake_compile_quantize(
        input_k,
        k,
        fp4,
        reciprocal,
        group,
        swiglu,
        pad_scale_rows,
        vec_loads,
        release_dependents,
        ordinal,
        *,
        swiglu_limit=None,
        round_silu=True,
    ):
        recorded.append(
            (
                bool(pad_scale_rows),
                bool(release_dependents),
                swiglu_limit,
                bool(round_silu),
            )
        )
        return "quant_prog"

    monkeypatch.setattr(
        _quantize_cute, "compile_blockscaled_quantize", fake_compile_quantize
    )

    _preparation.compile_packed({}, {}, {"kind": "compact"}, None, 0, 128, (12, 0))
    nvfp4_q.swiglu_limit = 7.0
    nvfp4_q.round_silu = False
    _preparation.compile_packed(
        {}, {}, {"kind": "compact"}, {"kind": "general"}, 0, 128, (12, 0)
    )
    assert recorded == [(False, False, None, True), (True, True, 7.0, False)]


def _dev_ordinal(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


def _run_triton_reference(
    source: torch.Tensor,
    *,
    input_k: int,
    k: int,
    fp4: bool,
    reciprocal: bool,
    group: int,
    swiglu: bool,
    pad_scale_rows: bool,
    ag: torch.Tensor,
    wg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import triton

    m = source.shape[0]
    stored_k = k // 2 if fp4 else k
    q_dtype = torch.uint8 if fp4 else torch.float8_e4m3fn
    q_ref = torch.full(
        (m * stored_k,), 0xAA, dtype=torch.uint8, device=source.device
    ).view(q_dtype)
    groups = k // group
    k_tiles = (groups + 3) // 4
    scale_size = ((m + 127) // 128) * k_tiles * 512
    pad_fill = 0 if (fp4 and group == 16) else 127
    s_ref = torch.full((scale_size,), pad_fill, dtype=torch.uint8, device=source.device)
    if pad_scale_rows:
        for r in range(((m + 127) // 128) * 128):
            for g in range(groups):
                off = (
                    (r // 128 * k_tiles + g // 4) * 512
                    + (r % 32) * 16
                    + ((r // 32) % 4) * 4
                    + (g % 4)
                )
                s_ref[off] = 0xFF
    alpha_ref = torch.full((1,), -999.0, dtype=torch.float32, device=source.device)
    grid = (m, triton.cdiv(groups, 16), 1)
    _quantize._quantize[grid](
        source,
        q_ref,
        s_ref,
        ag,
        wg,
        alpha_ref,
        m,
        INPUT_K=input_k,
        K=k,
        FP4=fp4,
        RECIPROCAL=reciprocal,
        GROUP=group,
        CHUNKS=16,
        SWIGLU=swiglu,
        PAD_SCALE_ROWS=pad_scale_rows,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return q_ref, s_ref, alpha_ref


@pytest.mark.parametrize(
    ("m", "input_k", "k", "fp4", "reciprocal", "group", "swiglu", "pad_scale_rows"),
    [
        (1, 256, 256, True, False, 16, False, True),
        (7, 256, 256, True, True, 16, False, False),
        (16, 48, 48, True, False, 16, False, True),
        (127, 24, 32, True, False, 16, False, True),
        (128, 512, 512, True, True, 16, False, True),
        (129, 288, 304, True, False, 16, False, True),
        (1, 128, 128, True, False, 16, True, True),
        (17, 512, 512, True, True, 16, True, True),
        (128, 256, 256, True, False, 16, True, True),
        (1, 96, 96, True, False, 32, False, True),
        (17, 288, 512, True, False, 32, False, True),
        (129, 256, 256, True, False, 32, False, True),
        (1, 96, 96, False, False, 32, False, True),
        (17, 288, 512, False, False, 32, False, True),
        (129, 512, 512, False, False, 32, False, True),
    ],
)
def test_blockscaled_quantize_cute_matches_triton_reference(
    m: int,
    input_k: int,
    k: int,
    fp4: bool,
    reciprocal: bool,
    group: int,
    swiglu: bool,
    pad_scale_rows: bool,
) -> None:
    device = require_b12x()
    torch.manual_seed(1337 + m + input_k + k + group + int(swiglu))
    width = 2 * input_k if swiglu else input_k
    source = (torch.randn((m, width), device=device, dtype=torch.float32) * 1.75).to(
        torch.bfloat16
    )
    source[0, : min(width, 16)] = 0.0
    if m > 1:
        source[1, : min(width, 8)] = -0.0
    ag = torch.tensor([128.0], dtype=torch.float32, device=device)
    wg = torch.tensor([0.375], dtype=torch.float32, device=device)

    q_ref, s_ref, alpha_ref = _run_triton_reference(
        source,
        input_k=input_k,
        k=k,
        fp4=fp4,
        reciprocal=reciprocal,
        group=group,
        swiglu=swiglu,
        pad_scale_rows=pad_scale_rows,
        ag=ag,
        wg=wg,
    )

    stored_k = k // 2 if fp4 else k
    q_dtype = torch.uint8 if fp4 else torch.float8_e4m3fn
    q_out = torch.full((m * stored_k,), 0x55, dtype=torch.uint8, device=device).view(
        q_dtype
    )
    groups = k // group
    k_tiles = (groups + 3) // 4
    scale_size = ((m + 127) // 128) * k_tiles * 512
    s_out = torch.full((scale_size,), 0xEE, dtype=torch.uint8, device=device)
    alpha_out = torch.full((1,), -123.0, dtype=torch.float32, device=device)

    fn = _quantize_cute.compile_blockscaled_quantize(
        input_k,
        k,
        fp4,
        reciprocal,
        group,
        swiglu,
        pad_scale_rows,
        True,
        False,
        _dev_ordinal(device),
    )
    fn(source, q_out, s_out, ag, wg, alpha_out, m)
    torch.cuda.synchronize(device)

    torch.testing.assert_close(alpha_out, alpha_ref, rtol=0.0, atol=0.0)
    if swiglu:
        # Compare dequantized values directly (rejects any sign or scale-jump bug)
        # while tolerating <=1-ULP BF16 differences from IEEE exp vs Triton exp.
        dq_out = dequantize_grouped_nvfp4(
            q_out.view(1, m, stored_k),
            as_grouped_scale_view(s_out.view(1, -1), m, k),
            k,
            ag,
        )
        dq_ref = dequantize_grouped_nvfp4(
            q_ref.view(1, m, stored_k),
            as_grouped_scale_view(s_ref.view(1, -1), m, k),
            k,
            ag,
        )
        # Every value must match sign and stay within a single FP4 quantization step.
        assert torch.all((dq_out * dq_ref) >= 0).item()
        torch.testing.assert_close(dq_out, dq_ref, rtol=0.05, atol=0.05)
        if pad_scale_rows:
            for r in range(m, ((m + 127) // 128) * 128):
                for g in range(groups):
                    off = (
                        (r // 128 * k_tiles + g // 4) * 512
                        + (r % 32) * 16
                        + ((r // 32) % 4) * 4
                        + (g % 4)
                    )
                    assert int(s_out[off].item()) == 0
    else:
        torch.testing.assert_close(
            q_out.view(torch.uint8), q_ref.view(torch.uint8), rtol=0.0, atol=0.0
        )
        if pad_scale_rows:
            torch.testing.assert_close(s_out, s_ref, rtol=0.0, atol=0.0)
        else:
            for r in range(m):
                for g in range(groups):
                    off = (
                        (r // 128 * k_tiles + g // 4) * 512
                        + (r % 32) * 16
                        + ((r // 32) % 4) * 4
                        + (g % 4)
                    )
                    assert int(s_out[off].item()) == int(s_ref[off].item())


def test_blockscaled_quantize_cute_deterministic_edge_vectors() -> None:
    """Pin NVFP4 scale-op order, all-NaN blocks, UE8M0 boundaries, and zero g_scale."""
    device = require_b12x()
    ordinal = _dev_ordinal(device)

    # 1. Concrete NVFP4 scale tie vector: amax=5.0, g=1.2750000953674316 -> 0x39
    #    (requires (amax * (1/6)) * g matching Triton _quantize.py:65).
    m, k = 2, 64
    src = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    src[0, 0] = 5.0
    src[1, :16] = float("nan")  # All-NaN block must keep scale 0
    ag = torch.tensor([1.2750000953674316], dtype=torch.float32, device=device)
    wg = torch.tensor([0.5], dtype=torch.float32, device=device)
    q_ref, s_ref, alpha_ref = _run_triton_reference(
        src[:1],
        input_k=k,
        k=k,
        fp4=True,
        reciprocal=False,
        group=16,
        swiglu=False,
        pad_scale_rows=True,
        ag=ag,
        wg=wg,
    )
    q_out = torch.empty((m * (k // 2),), dtype=torch.uint8, device=device)
    s_out = torch.empty((512,), dtype=torch.uint8, device=device)
    alpha_out = torch.empty((1,), dtype=torch.float32, device=device)
    fn_nv = _quantize_cute.compile_blockscaled_quantize(
        k, k, True, False, 16, False, True, True, False, ordinal
    )
    fn_nv(src, q_out, s_out, ag, wg, alpha_out, m)
    torch.cuda.synchronize(device)
    assert int(s_out[0].item()) == 0x39
    assert int(s_out[0].item()) == int(s_ref[0].item())
    assert int(s_out[16].item()) == 0  # row 1, group 0 (all-NaN)
    torch.testing.assert_close(q_out[: k // 2], q_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(alpha_out, alpha_ref, rtol=0.0, atol=0.0)

    # 2. Zero activation global scale writes zero payload, scales, and finite 0 alpha.
    ag_zero = torch.tensor([0.0], dtype=torch.float32, device=device)
    q_out.fill_(0xFF)
    s_out.fill_(0xFF)
    alpha_out.fill_(1.0)
    fn_nv(src, q_out, s_out, ag_zero, wg, alpha_out, m)
    torch.cuda.synchronize(device)
    assert int(torch.count_nonzero(q_out).item()) == 0
    assert int(torch.count_nonzero(s_out).item()) == 0
    assert float(alpha_out.item()) == 0.0

    # 3. UE8M0 power-of-two boundary + smallest-normal/zero vectors for MXFP4 & MXFP8.
    src_mx = torch.zeros((1, 128), dtype=torch.bfloat16, device=device)
    src_mx[0, 0] = 6.0  # exact power-of-two ratio 1.0 -> byte 127
    src_mx[0, 32] = 6.03125  # just above 6.0 -> ratio > 1.0 -> byte 128
    src_mx[0, 64] = 2.0**-110  # tiny normal (normal in both MXFP4 and MXFP8)
    # group 3 (96..127) all zeros -> byte 127
    for fp4_flag in (True, False):
        q_mx_ref, s_mx_ref, a_mx_ref = _run_triton_reference(
            src_mx,
            input_k=128,
            k=128,
            fp4=fp4_flag,
            reciprocal=False,
            group=32,
            swiglu=False,
            pad_scale_rows=True,
            ag=ag,
            wg=wg,
        )
        q_mx = torch.empty_like(q_mx_ref)
        s_mx = torch.empty_like(s_mx_ref)
        a_mx = torch.empty_like(a_mx_ref)
        fn_mx = _quantize_cute.compile_blockscaled_quantize(
            128, 128, fp4_flag, False, 32, False, True, True, False, ordinal
        )
        fn_mx(src_mx, q_mx, s_mx, ag, wg, a_mx, 1)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            q_mx.view(torch.uint8), q_mx_ref.view(torch.uint8), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(s_mx, s_mx_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(a_mx, a_mx_ref, rtol=0.0, atol=0.0)

    # 4. Minimum UE8M0 byte-0 boundary (2^-126 / 6.0 < 2^-127 -> byte 0, scale=2^-127):
    #    exact IEEE inv_scale = 2^127 gives 2^-126 * 2^127 = 2.0 (FP4 code 4) without FTZ.
    src_sub = torch.zeros((1, 128), dtype=torch.bfloat16, device=device)
    src_sub[0, 0] = 2.0**-126
    q_sub = torch.empty((64,), dtype=torch.uint8, device=device)
    s_sub = torch.empty((512,), dtype=torch.uint8, device=device)
    a_sub = torch.empty((1,), dtype=torch.float32, device=device)
    fn_sub = _quantize_cute.compile_blockscaled_quantize(
        128, 128, True, False, 32, False, True, True, False, ordinal
    )
    fn_sub(src_sub, q_sub, s_sub, ag, wg, a_sub, 1)
    torch.cuda.synchronize(device)
    assert int(s_sub[0].item()) == 0
    assert int(q_sub[0].item() & 0x0F) == 4


def test_blockscaled_quantize_cute_unaligned_guards_and_cuda_graph() -> None:
    device = require_b12x()
    ordinal = _dev_ordinal(device)
    torch.manual_seed(2026)
    m, k = 19, 256
    backing = torch.randn((m * k + 1,), device=device, dtype=torch.bfloat16)
    unaligned = backing[1:].view(m, k)
    assert unaligned.is_contiguous()
    assert unaligned.data_ptr() % 16 != 0

    ag = torch.tensor([64.0], dtype=torch.float32, device=device)
    wg = torch.tensor([0.5], dtype=torch.float32, device=device)
    q_ref, s_ref, alpha_ref = _run_triton_reference(
        unaligned,
        input_k=k,
        k=k,
        fp4=True,
        reciprocal=False,
        group=16,
        swiglu=False,
        pad_scale_rows=True,
        ag=ag,
        wg=wg,
    )

    q_out = torch.empty_like(q_ref)
    s_out = torch.empty_like(s_ref)
    alpha_out = torch.empty_like(alpha_ref)

    # Aligned variant rejects unaligned source, unaligned q/s, and skips m == 0 cleanly.
    fn_aligned = _quantize_cute.compile_blockscaled_quantize(
        k, k, True, False, 16, False, True, True, False, ordinal
    )
    with pytest.raises(ValueError, match="source must be 16-byte aligned"):
        fn_aligned(unaligned, q_out, s_out, ag, wg, alpha_out, m)
    aligned_src = unaligned.clone().contiguous()
    bad_q = torch.empty((q_out.numel() + 8,), dtype=torch.uint8, device=device)[8:]
    with pytest.raises(ValueError, match="packed_values must be 16-byte aligned"):
        fn_aligned(aligned_src, bad_q, s_out, ag, wg, alpha_out, m)
    bad_s = torch.empty((s_out.numel() + 4,), dtype=torch.uint8, device=device)[4:]
    with pytest.raises(ValueError, match="packed_scales must be 16-byte aligned"):
        fn_aligned(aligned_src, q_out, bad_s, ag, wg, alpha_out, m)
    fn_aligned(aligned_src, q_out, s_out, ag, wg, alpha_out, 0)

    # Unaligned variant handles 2-byte aligned source cleanly and replays in CUDA graph.
    fn = _quantize_cute.compile_blockscaled_quantize(
        k, k, True, False, 16, False, True, False, False, ordinal
    )
    fn(unaligned, q_out, s_out, ag, wg, alpha_out, m)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(q_out, q_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_out, s_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(alpha_out, alpha_ref, rtol=0.0, atol=0.0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(unaligned, q_out, s_out, ag, wg, alpha_out, m)
    q_out.fill_(0xFF)
    s_out.fill_(0xFF)
    alpha_out.fill_(-1.0)
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(q_out, q_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_out, s_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(alpha_out, alpha_ref, rtol=0.0, atol=0.0)


def test_blockscaled_quantize_cute_pdl_producer_consumer_graph() -> None:
    """Exercise real qualified MXFP8 producer-consumer SM120 PDL ordering in a CUDA graph."""
    from dataclasses import replace

    from cuda.bindings import runtime as cudart

    from b12x import gemm
    from b12x._lib.intrinsics.reference import as_grouped_scale_view_mx
    from b12x.gemm.blockscaled._a16 import _layout
    from b12x.preparation import PreparationSession, PreparedCall

    device = require_b12x()
    ordinal = _dev_ordinal(device)
    torch.manual_seed(4242)
    m, n, k, slices = 8, 1792, 5120, 2

    source = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    w_q = (torch.randn((n, k, 1), dtype=torch.bfloat16, device=device) * 0.25).to(
        torch.float8_e4m3fn
    )
    w_sf_bytes = torch.full(
        (((n + 127) // 128) * ((k // 32 + 3) // 4) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    w_sf = as_grouped_scale_view_mx(w_sf_bytes.view(1, -1), n, k)
    ag = torch.ones((1,), dtype=torch.float32, device=device)

    sf_start, alpha_start, partial_start, total = _layout(
        m, n, k, False, (64, 64, slices), group=32
    )
    ws_pdl = torch.empty((total,), dtype=torch.uint8, device=device)
    ws_ref = torch.empty((total,), dtype=torch.uint8, device=device)
    out_pdl = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
    split_bytes = slices * m * n * 4

    query = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        workspace_nbytes=split_bytes,
        rhs_prefetch_ready=True,
        allow_bf16_atomic_reduction=False,
    )
    base_cfg = gemm.DenseGemmConfig(
        backend="cutedsl",
        tile_m=16,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=slices,
        large_m_unroll=False,
        target_occupancy=None,
    )
    plan_ref = gemm.plan(query, override=base_cfg)
    plan_pdl = gemm.plan(
        query, override=replace(base_cfg, programmatic_serialization=True)
    )

    def _make_req(plan, name, ws, out):
        pv = ws[: m * k].view(torch.float8_e4m3fn).view(m, k, 1)
        ps = ws[sf_start : sf_start + ((m + 127) // 128) * ((k // 32 + 3) // 4) * 512]
        sfa = as_grouped_scale_view_mx(ps.view(1, -1), m, k)
        sp = ws[partial_start : partial_start + split_bytes].view(torch.float32)
        return plan.request(
            name=name,
            prepare_call=lambda st: PreparedCall(
                run=lambda: st.run(
                    pv, sfa, w_q, w_sf, None, out, sp, torch.bfloat16, None
                ),
            ),
        )

    quant_pdl = _quantize_cute.compile_blockscaled_quantize(
        k, k, False, False, 32, False, True, True, True, ordinal
    )
    quant_ref = _quantize_cute.compile_blockscaled_quantize(
        k, k, False, False, 32, False, True, True, False, ordinal
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                _make_req(plan_ref, "ref_mxfp8", ws_ref, out_ref),
                _make_req(plan_pdl, "pdl_mxfp8", ws_pdl, out_pdl),
            )
        )

        def _run_pair(quant_fn, plan, ws, out):
            packed_v = ws[: m * k].view(torch.float8_e4m3fn)
            packed_s = ws[
                sf_start : sf_start + ((m + 127) // 128) * ((k // 32 + 3) // 4) * 512
            ]
            alpha = ws[alpha_start : alpha_start + 4].view(torch.float32)
            split_ws = ws[partial_start : partial_start + split_bytes].view(
                torch.float32
            )
            quant_fn(source, packed_v, packed_s, ag, ag, alpha, m)
            sfa = as_grouped_scale_view_mx(packed_s.view(1, -1), m, k)
            gemm.mm(
                (packed_v.view(m, k, 1), sfa),
                (w_q, w_sf),
                out=out,
                workspace=split_ws,
                plan=plan,
            )

        _run_pair(quant_pdl, plan_pdl, ws_pdl, out_pdl)
        _run_pair(quant_ref, plan_ref, ws_ref, out_ref)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_pdl, out_ref, rtol=0.0, atol=0.0)

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with torch.cuda.graph(graph):
                _run_pair(quant_pdl, plan_pdl, ws_pdl, out_pdl)
            graph.instantiate()

            status, _, _, _, count = cudart.cudaGraphGetEdges(graph.raw_cuda_graph())
            assert status == cudart.cudaError_t.cudaSuccess
            status, from_nodes, _, data, returned = cudart.cudaGraphGetEdges(
                graph.raw_cuda_graph(), count
            )
            assert status == cudart.cudaError_t.cudaSuccess and returned == count
            pdl_producers = {
                int(from_nodes[i])
                for i in range(returned)
                if int(data[i].from_port) == 1 and int(data[i].type) == 1
            }
            # Both quant_pdl -> gemm and gemm -> reduce must be programmatic edges.
            assert len(pdl_producers) >= 2

            for scale in (-1.5, 0.75, 2.25):
                source.normal_().mul_(scale)
                ws_pdl.fill_(0xFF)
                out_pdl.fill_(123.5)
                graph.replay()
                _run_pair(quant_ref, plan_ref, ws_ref, out_ref)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_pdl, out_ref, rtol=0.0, atol=0.0)
        finally:
            graph.reset()


@pytest.mark.parametrize(
    ("swiglu_limit", "round_silu"),
    [
        (7.0, True),
        (7.0, False),
        (None, False),
    ],
)
def test_blockscaled_quantize_cute_swiglu_limit_and_round_silu(
    swiglu_limit: float | None,
    round_silu: bool,
) -> None:
    import triton

    device = require_b12x()
    torch.manual_seed(9001 + int(round_silu) + int(swiglu_limit or 0))
    m, input_k, k, group = 17, 256, 256, 16
    # Wide magnitude range exercises swiglu_limit clamping on both gate and up.
    source = (
        torch.randn((m, 2 * input_k), device=device, dtype=torch.float32) * 5.0
    ).to(torch.bfloat16)
    ag = torch.tensor([64.0], dtype=torch.float32, device=device)
    wg = torch.tensor([0.5], dtype=torch.float32, device=device)

    stored_k = k // 2
    groups = k // group
    k_tiles = (groups + 3) // 4
    scale_size = ((m + 127) // 128) * k_tiles * 512

    q_ref = torch.full((m * stored_k,), 0xAA, dtype=torch.uint8, device=device)
    s_ref = torch.full((scale_size,), 0xFF, dtype=torch.uint8, device=device)
    alpha_ref = torch.full((1,), -999.0, dtype=torch.float32, device=device)
    _quantize._quantize[(m, triton.cdiv(groups, 16), 1)](
        source,
        q_ref,
        s_ref,
        ag,
        wg,
        alpha_ref,
        m,
        INPUT_K=input_k,
        K=k,
        FP4=True,
        RECIPROCAL=False,
        GROUP=group,
        CHUNKS=16,
        SWIGLU=True,
        PAD_SCALE_ROWS=True,
        SWIGLU_LIMIT=swiglu_limit,
        ROUND_SILU=round_silu,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )

    q_out = torch.full((m * stored_k,), 0x55, dtype=torch.uint8, device=device)
    s_out = torch.full((scale_size,), 0xEE, dtype=torch.uint8, device=device)
    alpha_out = torch.full((1,), -123.0, dtype=torch.float32, device=device)
    fn = _quantize_cute.compile_blockscaled_quantize(
        input_k,
        k,
        True,
        False,
        group,
        True,
        True,
        True,
        False,
        _dev_ordinal(device),
        swiglu_limit=swiglu_limit,
        round_silu=round_silu,
    )
    fn(source, q_out, s_out, ag, wg, alpha_out, m)
    torch.cuda.synchronize(device)

    torch.testing.assert_close(alpha_out, alpha_ref, rtol=0.0, atol=0.0)
    sfa_out = as_grouped_scale_view(s_out.view(1, -1), m, k)
    sfa_ref = as_grouped_scale_view(s_ref.view(1, -1), m, k)
    deq_out = dequantize_grouped_nvfp4(q_out.view(1, m, stored_k), sfa_out, k, ag)
    deq_ref = dequantize_grouped_nvfp4(q_ref.view(1, m, stored_k), sfa_ref, k, ag)
    torch.testing.assert_close(deq_out, deq_ref, rtol=0.05, atol=0.05)
