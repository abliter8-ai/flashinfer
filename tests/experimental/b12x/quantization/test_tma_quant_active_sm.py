"""Tests for active-SM sizing, per-ordinal caching, and device ownership in NVFP4/MXFP6 quantizers."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x._lib.utils import device as device_utils
from b12x.quantization import mxfp6 as mxfp6_mod
from b12x.quantization.mxfp6 import _preparation as mxfp6_prep
from b12x.quantization.mxfp6 import fp6_dense_weights as mxfp6_dense_weights
from b12x.quantization.mxfp6 import fp6_row_gs as mxfp6_row_gs
from b12x.quantization.mxfp6._tuning import Mxfp6DenseQuery
from b12x.quantization.nvfp4 import _impl as nvfp4_impl
from b12x.quantization.nvfp4 import _preparation as nvfp4_prep
from b12x.testing.reference.helpers import require_b12x


class _FakeStorage:
    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeCudaTensor:
    """Lightweight CUDA-like tensor stub usable in CPU-only CI without CUDA linkage."""

    _NEXT_PTR = 0x10000000

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        ptr: int | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self._elem_size = dtype.itemsize
        nbytes = max(64, math.prod(self.shape) * self._elem_size)
        if ptr is None:
            ptr = _FakeCudaTensor._NEXT_PTR
            _FakeCudaTensor._NEXT_PTR += ((nbytes + 255) // 256) * 256
        self._ptr = ptr

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> _FakeCudaTensor:
        return self

    def data_ptr(self) -> int:
        return self._ptr

    def storage_offset(self) -> int:
        return 0

    def element_size(self) -> int:
        return self._elem_size

    def numel(self) -> int:
        return math.prod(self.shape)

    def untyped_storage(self) -> _FakeStorage:
        return _FakeStorage(self._ptr)

    def view(self, *args) -> _FakeCudaTensor:
        if len(args) == 1 and isinstance(args[0], torch.dtype):
            return _FakeCudaTensor(self.shape, args[0], self.device, ptr=self._ptr)
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return _FakeCudaTensor(tuple(shape), self.dtype, self.device, ptr=self._ptr)

    def permute(self, *dims: int) -> _FakeCudaTensor:
        new_shape = tuple(self.shape[d] for d in dims)
        return _FakeCudaTensor(new_shape, self.dtype, self.device, ptr=self._ptr)


def _install_fake_cuda_device_context(monkeypatch, *, current_ordinal: int = 0):
    """Patch torch.cuda availability and device context to track active ordinal."""
    active_ordinal = [current_ordinal]
    entered_ordinals: list[int] = []

    @contextmanager
    def _fake_device(ordinal):
        prev = active_ordinal[0]
        ord_int = int(ordinal)
        entered_ordinals.append(ord_int)
        active_ordinal[0] = ord_int
        try:
            yield
        finally:
            active_ordinal[0] = prev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active_ordinal[0])
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    return active_ordinal, entered_ordinals


def _make_launch_args(kind: str, ordinal: int, *, m: int = 128, k: int = 128):
    dev = torch.device("cuda", ordinal)
    if kind == "nvfp4":
        return (
            _FakeCudaTensor((m, k), torch.bfloat16, dev),
            _FakeCudaTensor((1,), torch.float32, dev),
            _FakeCudaTensor((m * k // 2,), torch.uint8, dev),
            _FakeCudaTensor((m * k // 16,), torch.uint8, dev),
        )
    if kind == "mxfp6":
        packed_k_bytes = (k * 3) // 4
        return (
            _FakeCudaTensor((m, k), torch.bfloat16, dev),
            _FakeCudaTensor((1,), torch.float32, dev),
            _FakeCudaTensor((m * packed_k_bytes,), torch.uint8, dev),
            _FakeCudaTensor((m * k // 32,), torch.uint8, dev),
        )
    assert kind == "fp6_row_gs"
    return (
        _FakeCudaTensor((m, k), torch.bfloat16, dev),
        _FakeCudaTensor((1,), torch.float32, dev),
        _FakeCudaTensor((m,), torch.float32, dev),
        _FakeCudaTensor((m,), torch.bfloat16, dev),
        _FakeCudaTensor((1,), torch.float32, dev),
    )


def test_nvfp4_tma_uses_active_sm_count_and_device_ordinal(monkeypatch):
    compiled_calls: list[tuple[int, int, int, object]] = []
    isolated_cache: dict = {}
    active_ordinal, entered_ordinals = _install_fake_cuda_device_context(
        monkeypatch, current_ordinal=0
    )
    monkeypatch.setattr(nvfp4_impl, "_KERNEL_CACHE", isolated_cache)
    monkeypatch.setattr(
        nvfp4_impl, "current_cuda_stream", lambda: ("stream", active_ordinal[0])
    )
    monkeypatch.setattr(
        nvfp4_impl, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(nvfp4_impl, "attach_programs", lambda fn, _raw: fn)
    monkeypatch.setattr(
        device_utils,
        "get_num_sm",
        lambda dev: 48 if dev.index == 0 else 170,
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )

    def _fake_compile(*args, **kwargs):
        # args: (kernel, bf16_fake, gs_fake, pa_fake, scale_fake, mac, stream)
        stream_tag, stream_ord = args[6]
        assert stream_tag == "stream"
        compiled_calls.append(
            (args[5], active_ordinal[0], stream_ord, kwargs["compile_spec"])
        )
        return lambda *_a: None

    monkeypatch.setattr(nvfp4_impl, "b12x_compile", _fake_compile)

    with device_utils.limit_active_sm_count(40, device=0):
        launch_40 = nvfp4_impl.compile_bf16_to_fp4_tma(
            128, 128, liveness_strategy="packed", device=torch.device("cuda", 0)
        )
    launch_48 = nvfp4_impl.compile_bf16_to_fp4_tma(
        128, 128, liveness_strategy="packed", device=torch.device("cuda", 0)
    )
    launch_dev1 = nvfp4_impl.compile_bf16_to_fp4_tma(
        128, 128, liveness_strategy="packed", device=torch.device("cuda", 1)
    )
    launch_explicit = nvfp4_impl.compile_bf16_to_fp4_tma(
        128,
        128,
        liveness_strategy="packed",
        device=torch.device("cuda", 0),
        sm_count=44,
    )

    assert [
        (mac, comp_ord, stream_ord) for mac, comp_ord, stream_ord, _ in compiled_calls
    ] == [
        (40, 0, 0),
        (48, 0, 0),
        (170, 1, 1),
        (44, 0, 0),
    ]
    assert entered_ordinals == [0, 0, 1, 0]
    assert active_ordinal[0] == 0
    assert (
        len({id(launch_40), id(launch_48), id(launch_dev1), id(launch_explicit)}) == 4
    )
    spec_keys = [spec.json_key for _, _, _, spec in compiled_calls]
    assert len(set(spec_keys)) == 4


def test_mxfp6_tma_uses_active_sm_count_and_keys_cache_on_mac(monkeypatch):
    compiled_calls: list[tuple[int, int, int, object]] = []
    isolated_cache: dict = {}
    active_ordinal, entered_ordinals = _install_fake_cuda_device_context(
        monkeypatch, current_ordinal=0
    )
    monkeypatch.setattr(mxfp6_mod, "_KERNEL_CACHE_FP6", isolated_cache)
    monkeypatch.setattr(
        mxfp6_mod, "current_cuda_stream", lambda: ("stream", active_ordinal[0])
    )
    monkeypatch.setattr(mxfp6_mod, "make_ptr", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        mxfp6_mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(mxfp6_mod, "attach_programs", lambda fn, _raw: fn)
    monkeypatch.setattr(
        device_utils,
        "get_num_sm",
        lambda dev: 48 if dev.index == 0 else 170,
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )

    def _fake_compile(*args, **kwargs):
        # args: (kernel, bf16_fake, gs_fake, pa_fake, sfa_fake, mac, stream)
        stream_tag, stream_ord = args[6]
        assert stream_tag == "stream"
        compiled_calls.append(
            (args[5], active_ordinal[0], stream_ord, kwargs["compile_spec"])
        )
        return lambda *_a: None

    monkeypatch.setattr(mxfp6_mod, "b12x_compile", _fake_compile)

    with device_utils.limit_active_sm_count(40, device=0):
        launch_40 = mxfp6_mod.compile_bf16_to_fp6_tma(
            128, 128, device=torch.device("cuda", 0)
        )
    launch_48 = mxfp6_mod.compile_bf16_to_fp6_tma(
        128, 128, device=torch.device("cuda", 0)
    )
    launch_dev1 = mxfp6_mod.compile_bf16_to_fp6_tma(
        128, 128, device=torch.device("cuda", 1)
    )
    launch_40_again = mxfp6_mod.compile_bf16_to_fp6_tma(
        128, 128, device=torch.device("cuda", 0), sm_count=40
    )

    assert [
        (mac, comp_ord, stream_ord) for mac, comp_ord, stream_ord, _ in compiled_calls
    ] == [
        (40, 0, 0),
        (48, 0, 0),
        (170, 1, 1),
    ]
    assert entered_ordinals == [0, 0, 1]
    assert active_ordinal[0] == 0
    assert launch_40 is launch_40_again
    assert launch_40 is not launch_48
    assert launch_48 is not launch_dev1
    spec_keys = [spec.json_key for _, _, _, spec in compiled_calls]
    assert len(set(spec_keys)) == 3


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp6", "fp6_row_gs"])
def test_quantizers_separate_homogeneous_multi_gpu_handles_and_scope_launch(
    monkeypatch, kind
):
    """Equal-SM GPUs keep distinct handles, share compile specs, scope launch streams, and reject mismatched tensors."""
    compiled_calls: list[tuple[int, object, object]] = []
    raw_dispatches: list[tuple[int, int, object]] = []
    isolated_cache: dict = {}
    active_ordinal, entered_ordinals = _install_fake_cuda_device_context(
        monkeypatch, current_ordinal=0
    )
    streams = {0: ("non_default_stream", 0), 1: ("target_stream", 1)}
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )

    def _fake_compile(*args, **kwargs):
        compile_ord = active_ordinal[0]
        compile_stream = args[-1]
        compiled_calls.append((compile_ord, compile_stream, kwargs["compile_spec"]))

        def _fake_raw(*launch_args):
            raw_dispatches.append((compile_ord, active_ordinal[0], launch_args[-1]))

        return _fake_raw

    if kind == "nvfp4":
        monkeypatch.setattr(nvfp4_impl, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(
            nvfp4_impl, "current_cuda_stream", lambda: streams[active_ordinal[0]]
        )
        monkeypatch.setattr(
            nvfp4_impl, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(nvfp4_impl, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(nvfp4_impl, "b12x_compile", _fake_compile)
        compile_fn = lambda dev: nvfp4_impl.compile_bf16_to_fp4_tma(
            128, 128, liveness_strategy="packed", device=dev
        )
    elif kind == "mxfp6":
        monkeypatch.setattr(mxfp6_mod, "_KERNEL_CACHE_FP6", isolated_cache)
        monkeypatch.setattr(
            mxfp6_mod, "current_cuda_stream", lambda: streams[active_ordinal[0]]
        )
        monkeypatch.setattr(mxfp6_mod, "make_ptr", lambda *_a, **_kw: 0)
        monkeypatch.setattr(
            mxfp6_mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(mxfp6_mod, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(mxfp6_mod, "b12x_compile", _fake_compile)
        compile_fn = lambda dev: mxfp6_mod.compile_bf16_to_fp6_tma(128, 128, device=dev)
    else:
        monkeypatch.setattr(mxfp6_row_gs, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(
            mxfp6_row_gs, "current_cuda_stream", lambda: streams[active_ordinal[0]]
        )
        monkeypatch.setattr(
            mxfp6_row_gs, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(mxfp6_row_gs, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(mxfp6_row_gs, "b12x_compile", _fake_compile)
        compile_fn = lambda dev: mxfp6_row_gs.compile_fp6_row_gs(
            128, 128, fmt="e3m2", device=dev
        )

    launch_dev0 = compile_fn(torch.device("cuda", 0))
    launch_dev1 = compile_fn(torch.device("cuda", 1))
    launch_default = compile_fn(None)
    launch_dev1_int = compile_fn(1)

    assert launch_dev0 is not launch_dev1
    assert launch_default is launch_dev0
    assert launch_dev1_int is launch_dev1
    assert [(ord_i, st) for ord_i, st, _ in compiled_calls] == [
        (0, ("non_default_stream", 0)),
        (1, ("target_stream", 1)),
    ]
    assert compiled_calls[0][2].json_key == compiled_calls[1][2].json_key
    assert entered_ordinals == [0, 1]
    assert active_ordinal[0] == 0

    args_dev0 = _make_launch_args(kind, 0)
    args_dev1 = _make_launch_args(kind, 1)

    # With GPU 0 current on its non-default stream, invoking GPU 1's launcher
    # enters GPU 1, selects GPU 1's stream, dispatches GPU 1's raw executable,
    # and restores GPU 0 afterward.
    launch_dev1(*args_dev1)
    assert active_ordinal[0] == 0
    launch_dev0(*args_dev0)
    assert active_ordinal[0] == 0
    assert raw_dispatches == [
        (1, 1, ("target_stream", 1)),
        (0, 0, ("non_default_stream", 0)),
    ]
    assert entered_ordinals == [0, 1, 1, 0]

    # Passing tensors on the wrong CUDA ordinal fails before raw dispatch.
    with pytest.raises(ValueError, match="cuda:0"):
        launch_dev0(*args_dev1)
    with pytest.raises(ValueError, match="cuda:1"):
        launch_dev1(*args_dev0)
    assert len(raw_dispatches) == 2
    assert active_ordinal[0] == 0


def test_mxfp6_per_row_two_stage_isolates_ordinals_and_scopes_dispatch(monkeypatch):
    """Per-row large-M MXFP6 isolates row-scale and TMA executables across equal-SM GPUs."""
    active_ordinal, entered_ordinals = _install_fake_cuda_device_context(
        monkeypatch, current_ordinal=0
    )
    streams = {0: ("non_default_stream", 0), 1: ("target_stream", 1)}
    row_gs_cache: dict = {}
    tma_cache: dict = {}
    events: list[tuple[str, int, int, object]] = []

    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )
    monkeypatch.setattr(mxfp6_row_gs, "_KERNEL_CACHE", row_gs_cache)
    monkeypatch.setattr(
        mxfp6_row_gs, "current_cuda_stream", lambda: streams[active_ordinal[0]]
    )
    monkeypatch.setattr(
        mxfp6_row_gs, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(mxfp6_row_gs, "attach_programs", lambda fn, _raw: fn)

    monkeypatch.setattr(mxfp6_mod, "_KERNEL_CACHE_FP6", tma_cache)
    monkeypatch.setattr(
        mxfp6_mod, "current_cuda_stream", lambda: streams[active_ordinal[0]]
    )
    monkeypatch.setattr(mxfp6_mod, "make_ptr", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        mxfp6_mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(mxfp6_mod, "attach_programs", lambda fn, _raw: fn)

    def _make_compiler(stage: str):
        def _fake_compile(*args, **kwargs):
            compile_ord = active_ordinal[0]
            events.append((f"{stage}_compile", compile_ord, compile_ord, args[-1]))

            def _fake_raw(*launch_args):
                events.append(
                    (f"{stage}_launch", compile_ord, active_ordinal[0], launch_args[-1])
                )

            return _fake_raw

        return _fake_compile

    monkeypatch.setattr(mxfp6_row_gs, "b12x_compile", _make_compiler("row_gs"))
    monkeypatch.setattr(mxfp6_mod, "b12x_compile", _make_compiler("tma"))

    def _fake_empty(*shape, dtype=None, device=None):
        shape_t = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return _FakeCudaTensor(tuple(shape_t), dtype, torch.device(device))

    def _fake_alloc_outputs(m, k, *, device=None, emit="packed", zero_init=True):
        dev = torch.device(device)
        k_bytes = k if emit == "bytes" else (k * 3) // 4
        packed = _FakeCudaTensor((m * k_bytes,), torch.uint8, dev)
        scale = _FakeCudaTensor((m * k // 32,), torch.uint8, dev)
        return SimpleNamespace(
            packed_a_flat=packed,
            packed_a_storage=packed,
            scale_flat=scale,
            scale_storage=scale,
        )

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(
        mxfp6_mod, "allocate_bf16_to_fp6_tma_outputs", _fake_alloc_outputs
    )

    x0 = _FakeCudaTensor((128, 256), torch.bfloat16, torch.device("cuda", 0))
    wgs0 = _FakeCudaTensor((1,), torch.float32, torch.device("cuda", 0))
    x1 = _FakeCudaTensor((128, 256), torch.bfloat16, torch.device("cuda", 1))
    wgs1 = _FakeCudaTensor((1,), torch.float32, torch.device("cuda", 1))

    mxfp6_dense_weights._quantize_matrix_fp6_bytes_per_row(x0, "e3m2", wgs0)
    mxfp6_dense_weights._quantize_matrix_fp6_bytes_per_row(x1, "e3m2", wgs1)

    assert active_ordinal[0] == 0
    assert len(row_gs_cache) == 2
    assert len(tma_cache) == 2
    assert events == [
        ("row_gs_compile", 0, 0, ("non_default_stream", 0)),
        ("row_gs_launch", 0, 0, ("non_default_stream", 0)),
        ("tma_compile", 0, 0, ("non_default_stream", 0)),
        ("tma_launch", 0, 0, ("non_default_stream", 0)),
        ("row_gs_compile", 1, 1, ("target_stream", 1)),
        ("row_gs_launch", 1, 1, ("target_stream", 1)),
        ("tma_compile", 1, 1, ("target_stream", 1)),
        ("tma_launch", 1, 1, ("target_stream", 1)),
    ]
    assert entered_ordinals == [0, 0, 0, 0, 1, 1, 1, 1]


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp6", "fp6_row_gs"])
@pytest.mark.parametrize("cuda_available", [True, False])
@pytest.mark.parametrize("bad_device", ["cpu", torch.device("cpu"), "meta", -1])
def test_quantizers_reject_explicit_non_cuda_device_before_cache_lookup(
    monkeypatch, kind, cuda_available, bad_device
):
    isolated_cache: dict = {}
    compiled_calls: list[object] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    if cuda_available:
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _forbid_compile(*_a, **_kw):
        compiled_calls.append(True)
        raise AssertionError("b12x_compile must not run for non-CUDA device")

    if kind == "nvfp4":
        monkeypatch.setattr(nvfp4_impl, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(nvfp4_impl, "b12x_compile", _forbid_compile)
        with pytest.raises(ValueError, match="CUDA device required"):
            nvfp4_impl.compile_bf16_to_fp4_tma(
                128, 128, liveness_strategy="packed", device=bad_device
            )
    elif kind == "mxfp6":
        monkeypatch.setattr(mxfp6_mod, "_KERNEL_CACHE_FP6", isolated_cache)
        monkeypatch.setattr(mxfp6_mod, "b12x_compile", _forbid_compile)
        with pytest.raises(ValueError, match="CUDA device required"):
            mxfp6_mod.compile_bf16_to_fp6_tma(128, 128, device=bad_device)
    else:
        monkeypatch.setattr(mxfp6_row_gs, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(mxfp6_row_gs, "b12x_compile", _forbid_compile)
        with pytest.raises(ValueError, match="CUDA device required"):
            mxfp6_row_gs.compile_fp6_row_gs(128, 128, fmt="e3m2", device=bad_device)

    assert isolated_cache == {}
    assert compiled_calls == []


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp6", "fp6_row_gs"])
def test_tma_quantizers_skip_cuda_device_context_without_cuda(monkeypatch, kind):
    isolated_cache: dict = {}
    device_ctx_calls: list[object] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda ord_val: device_ctx_calls.append(ord_val) or nullcontext(),
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )

    if kind == "nvfp4":
        monkeypatch.setattr(nvfp4_impl, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(nvfp4_impl, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(
            nvfp4_impl, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(nvfp4_impl, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(nvfp4_impl, "b12x_compile", lambda *_a, **_kw: object())
        nvfp4_impl.compile_bf16_to_fp4_tma(
            128, 128, liveness_strategy="packed", sm_count=40
        )
    elif kind == "mxfp6":
        monkeypatch.setattr(mxfp6_mod, "_KERNEL_CACHE_FP6", isolated_cache)
        monkeypatch.setattr(mxfp6_mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(mxfp6_mod, "make_ptr", lambda *_a, **_kw: 0)
        monkeypatch.setattr(
            mxfp6_mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(mxfp6_mod, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(mxfp6_mod, "b12x_compile", lambda *_a, **_kw: object())
        mxfp6_mod.compile_bf16_to_fp6_tma(128, 128, sm_count=40)
    else:
        monkeypatch.setattr(mxfp6_row_gs, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(mxfp6_row_gs, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(
            mxfp6_row_gs, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None
        )
        monkeypatch.setattr(mxfp6_row_gs, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(mxfp6_row_gs, "b12x_compile", lambda *_a, **_kw: object())
        mxfp6_row_gs.compile_fp6_row_gs(128, 128, fmt="e3m2")

    assert device_ctx_calls == []


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp6"])
def test_tma_quantizers_kernel_resolution_guard_hits_warmed_budget_and_fails_closed(
    monkeypatch, kind
):
    isolated_cache: dict = {}
    _install_fake_cuda_device_context(monkeypatch, current_ordinal=0)
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )

    if kind == "nvfp4":
        monkeypatch.setattr(nvfp4_impl, "_KERNEL_CACHE", isolated_cache)
        monkeypatch.setattr(nvfp4_impl, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(nvfp4_impl, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(nvfp4_impl, "b12x_compile", lambda *_a, **_kw: object())
        compile_fn = lambda dev: nvfp4_impl.compile_bf16_to_fp4_tma(
            128, 128, liveness_strategy="packed", device=dev
        )
    else:
        monkeypatch.setattr(mxfp6_mod, "_KERNEL_CACHE_FP6", isolated_cache)
        monkeypatch.setattr(mxfp6_mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(mxfp6_mod, "make_ptr", lambda *_a, **_kw: 0)
        monkeypatch.setattr(mxfp6_mod, "attach_programs", lambda fn, _raw: fn)
        monkeypatch.setattr(mxfp6_mod, "b12x_compile", lambda *_a, **_kw: object())
        compile_fn = lambda dev: mxfp6_mod.compile_bf16_to_fp6_tma(128, 128, device=dev)

    with device_utils.limit_active_sm_count(40, device=0):
        warmed = compile_fn(torch.device("cuda", 0))

    with kernel_resolution_guard("capture"):
        with device_utils.limit_active_sm_count(40, device=0):
            assert compile_fn(torch.device("cuda", 0)) is warmed
        with pytest.raises(KernelResolutionFrozenError):
            compile_fn(torch.device("cuda", 0))
        with device_utils.limit_active_sm_count(40, device=1):
            with pytest.raises(KernelResolutionFrozenError):
                compile_fn(torch.device("cuda", 1))


def test_nvfp4_and_mxfp6_preparation_forward_device_sm_count(monkeypatch):
    nvfp4_plan = nvfp4_prep.plan(128, 256)
    fake_device = SimpleNamespace(
        ordinal=1,
        identity=SimpleNamespace(sm_count=40),
    )
    cfg = nvfp4_prep.TUNING.default_config(nvfp4_plan.query, None)
    jobs = nvfp4_plan._compile_jobs(cfg, fake_device)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == 40

    seen_nvfp4: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(
        nvfp4_prep,
        "compile_bf16_to_fp4_tma",
        lambda m, k, *, liveness_strategy="packed", device=None, sm_count=None: (
            seen_nvfp4.append((m, k, liveness_strategy, device, sm_count)) or "ok"
        ),
    )
    nvfp4_prep.compile_quantizer.__wrapped__(
        nvfp4_prep.TUNING.encode_query(nvfp4_plan.query),
        cfg.to_dict(),
        1,
        40,
    )
    assert seen_nvfp4 == [
        (128, 256, cfg.liveness_strategy, torch.device("cuda", 1), 40)
    ]

    seen_mxfp6: list[tuple] = []
    seen_row_gs: list[tuple] = []
    monkeypatch.setattr(
        mxfp6_prep._module__lib_dense_gemm_preparation,
        "_compile_dense_lowering",
        lambda *_a, **_kw: SimpleNamespace(),
    )
    monkeypatch.setattr(mxfp6_prep, "attach_programs", lambda obj, *_a: obj)
    monkeypatch.setattr(
        mxfp6_mod,
        "compile_bf16_to_fp6_tma",
        lambda m, k, fmt, emit, per_row, *, device=None, sm_count=None: (
            seen_mxfp6.append((m, k, fmt, emit, per_row, device, sm_count)) or "ok"
        ),
    )
    monkeypatch.setattr(
        mxfp6_row_gs,
        "compile_fp6_row_gs",
        lambda m, k, fmt="e4m3", *, device=None: (
            seen_row_gs.append((m, k, fmt, device)) or "ok"
        ),
    )
    q6 = Mxfp6DenseQuery(
        max_tokens=128,
        in_features=256,
        out_features=256,
        weight_format="e2m3",
        activation_format="e3m2",
        weight_storage="packed",
        global_scale_kind="multiplier",
        output_mode="functional",
        per_row_global_scale=True,
    )
    c6 = mxfp6_prep.TUNING.default_config(q6, None)
    mxfp6_prep.compile_mxfp6_dense.__wrapped__(
        mxfp6_prep.TUNING.encode_query(q6),
        mxfp6_prep.TUNING.encode_config(c6),
        1,
        40,
    )
    assert seen_mxfp6 == [
        (128, 256, "e3m2", "bytes", True, torch.device("cuda", 1), 40)
    ]
    assert seen_row_gs == [(128, 256, "e3m2", torch.device("cuda", 1))]


def test_tma_quantizers_cuda_bit_exact_under_active_sm_limit():
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    full_sms = device_utils.get_active_sm_count(device)
    clamped_sms = max(1, full_sms - 8)

    torch.manual_seed(0)
    x = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)

    # NVFP4 TMA quantizer parity under active SM cap
    fp4_full = nvfp4_impl.compile_bf16_to_fp4_tma(
        256, 256, liveness_strategy="packed", device=device
    )
    with device_utils.limit_active_sm_count(clamped_sms, device=device):
        fp4_clamped = nvfp4_impl.compile_bf16_to_fp4_tma(
            256, 256, liveness_strategy="packed", device=device
        )
    assert fp4_clamped is not fp4_full

    out_fp4_full = nvfp4_impl.allocate_bf16_to_fp4_tma_outputs(256, 256, device=device)
    out_fp4_clamped = nvfp4_impl.allocate_bf16_to_fp4_tma_outputs(
        256, 256, device=device
    )
    out_fp4_full.packed_a_flat.fill_(0xA5)
    out_fp4_full.scale_flat.fill_(0x5A)
    out_fp4_clamped.packed_a_flat.fill_(0x3C)
    out_fp4_clamped.scale_flat.fill_(0xC3)
    fp4_full(x, gs, out_fp4_full.packed_a_flat, out_fp4_full.scale_flat)
    fp4_clamped(x, gs, out_fp4_clamped.packed_a_flat, out_fp4_clamped.scale_flat)
    assert torch.equal(out_fp4_full.packed_a_flat, out_fp4_clamped.packed_a_flat)
    assert torch.equal(out_fp4_full.scale_flat, out_fp4_clamped.scale_flat)

    # MXFP6 TMA quantizer parity under active SM cap
    fp6_full = mxfp6_mod.compile_bf16_to_fp6_tma(256, 256, fmt="e3m2", device=device)
    with device_utils.limit_active_sm_count(clamped_sms, device=device):
        fp6_clamped = mxfp6_mod.compile_bf16_to_fp6_tma(
            256, 256, fmt="e3m2", device=device
        )
    assert fp6_clamped is not fp6_full

    out_fp6_full = mxfp6_mod.allocate_bf16_to_fp6_tma_outputs(256, 256, device=device)
    out_fp6_clamped = mxfp6_mod.allocate_bf16_to_fp6_tma_outputs(
        256, 256, device=device
    )
    out_fp6_full.packed_a_flat.fill_(0xA5)
    out_fp6_full.scale_storage.fill_(0x5A)
    out_fp6_clamped.packed_a_flat.fill_(0x3C)
    out_fp6_clamped.scale_storage.fill_(0xC3)
    fp6_full(x, gs, out_fp6_full.packed_a_flat, out_fp6_full.scale_storage)
    fp6_clamped(x, gs, out_fp6_clamped.packed_a_flat, out_fp6_clamped.scale_storage)
    assert torch.equal(out_fp6_full.packed_a_flat, out_fp6_clamped.packed_a_flat)
    assert torch.equal(out_fp6_full.scale_storage, out_fp6_clamped.scale_storage)

    # Large-M per-row MXFP6 (two-stage row_gs + TMA quantizer) parity under active SM cap
    codes_full, scales_full, alpha_full, inv_gs_full = (
        mxfp6_dense_weights._quantize_matrix_fp6_bytes_per_row(x, "e3m2", gs)
    )
    with device_utils.limit_active_sm_count(clamped_sms, device=device):
        codes_clamped, scales_clamped, alpha_clamped, inv_gs_clamped = (
            mxfp6_dense_weights._quantize_matrix_fp6_bytes_per_row(x, "e3m2", gs)
        )
    assert torch.equal(codes_full, codes_clamped)
    assert torch.equal(scales_full, scales_clamped)
    assert torch.equal(alpha_full, alpha_clamped)
    assert torch.equal(inv_gs_full, inv_gs_clamped)
