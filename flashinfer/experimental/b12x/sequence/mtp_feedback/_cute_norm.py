"""Research-only CuTeDSL normalization stages for Qwen3.8 MTP feedback."""

from __future__ import annotations

from collections.abc import Callable
import math
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as compile_cute
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.reduction import block_reduce, warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_THREADS = 256
_WARPS = _THREADS // 32
_LOCK = RLock()
_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_CACHE, mirrors=(_WARMED,), lock=_LOCK)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@cute.jit
def _sum_block(value: Float32, reduction: cute.Tensor) -> Float32:
    return block_reduce(
        warp_reduce(value, _add),
        _add,
        reduction,
        Float32(0.0),
    )


class _TokenNorm:
    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = int(hidden_size)
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(source, weight, output, eps).launch(
            grid=(tokens, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ) -> None:
        token, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        base = Int64(token) * Int64(self.hidden_size)
        square_sum = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            column = thread_i + Int32(item * _THREADS)
            if column < Int32(self.hidden_size):
                value = Float32(source[base + column.to(Int64)])
                square_sum += value * value

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )
        inverse = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=4,
        )
        total = _sum_block(square_sum, reduction)
        if thread_i == Int32(0):
            inverse[0] = cute.math.rsqrt(
                total / Float32(self.hidden_size) + eps,
                fastmath=True,
            )
        cute.arch.sync_threads()
        inv_rms = Float32(inverse[0])
        for item in cutlass.range_constexpr(self.items):
            column = thread_i + Int32(item * _THREADS)
            if column < Int32(self.hidden_size):
                offset = base + column.to(Int64)
                output[offset] = BFloat16(
                    Float32(source[offset])
                    * inv_rms
                    * (Float32(1.0) + Float32(weight[column.to(Int64)]))
                )


class _StateNorm:
    def __init__(self, streams: int, hidden_size: int) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(source, weight, output, eps).launch(
            grid=(tokens, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ) -> None:
        token, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        token_base = Int64(token) * Int64(self.streams * self.hidden_size)
        square_sum = Float32(0.0)
        for residual_stream in cutlass.range_constexpr(self.streams):
            stream_base = token_base + Int64(residual_stream * self.hidden_size)
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * _THREADS)
                if column < Int32(self.hidden_size):
                    value = Float32(source[stream_base + column.to(Int64)])
                    square_sum += value * value

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )
        inverse = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=4,
        )
        total = _sum_block(square_sum, reduction)
        if thread_i == Int32(0):
            inverse[0] = cute.math.rsqrt(
                total / Float32(self.streams * self.hidden_size) + eps,
                fastmath=True,
            )
        cute.arch.sync_threads()
        inv_rms = Float32(inverse[0])
        for residual_stream in cutlass.range_constexpr(self.streams):
            stream_base = token_base + Int64(residual_stream * self.hidden_size)
            weight_base = Int64(residual_stream * self.hidden_size)
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * _THREADS)
                if column < Int32(self.hidden_size):
                    offset = stream_base + column.to(Int64)
                    output[offset] = BFloat16(
                        Float32(source[offset])
                        * inv_rms
                        * (
                            Float32(1.0)
                            + Float32(weight[weight_base + column.to(Int64)])
                        )
                    )


def _pointer(tensor: torch.Tensor) -> cute.Pointer:
    return make_ptr(
        BFloat16,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=2,
    )


def _fake_pointer() -> cute.Pointer:
    return make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2)


def _launch(
    kind: str,
    entry: object,
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
    *,
    tokens: int,
    streams: int,
    hidden_size: int,
) -> None:
    device_index = source.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    compile_key = (kind, int(streams), int(hidden_size))
    key = (int(device_index), compile_key)
    with torch.cuda.device(device_index):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            compiled = _CACHE.get(key)
            warmed = compiled is not None and _WARMED.get(key) is compiled
        if capturing and not warmed:
            raise RuntimeError(
                "MTP CuTe normalization kernels must be compiled and warm-run "
                "before CUDA graph capture"
            )
        if compiled is None:
            with _LOCK:
                compiled = _CACHE.get(key)
                if compiled is None:
                    raise_if_kernel_resolution_frozen(
                        "cute.compile", target=entry, cache_key=key
                    )
                    compiled = compile_cute(
                        entry,
                        _fake_pointer(),
                        _fake_pointer(),
                        _fake_pointer(),
                        Float32(1.0e-6),
                        Int32(1),
                        current_cuda_stream(),
                        compile_spec=KernelCompileSpec.from_key(
                            "sequence.mtp_feedback.norm",
                            2,
                            compile_key,
                        ),
                    )
                    _CACHE[key] = compiled
        run_compiled(
            compiled,
            (
                _pointer(source),
                _pointer(weight),
                _pointer(output),
                float(eps),
                int(tokens),
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _CACHE.get(key) is compiled:
                _WARMED[key] = compiled


_MAX_GRID_X = (1 << 31) - 1


def _require_pos_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_eps(eps: float) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(
            f"eps must be a finite positive float, got {type(eps).__name__}"
        )
    eps_value = float(eps)
    if not math.isfinite(eps_value) or eps_value <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps_value}")
    return eps_value


def _overlaps_real(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.numel() == 0 or right.numel() == 0:
        return False
    left_start = int(left.data_ptr())
    left_end = left_start + int(left.numel()) * int(left.element_size())
    right_start = int(right.data_ptr())
    right_end = right_start + int(right.numel()) * int(right.element_size())
    return left_start < right_end and right_start < left_end


def _validate_norm_tensors(
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    source_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    eps: float,
) -> tuple[int, float]:
    eps_value = _validate_eps(eps)
    for name, tensor in (("source", source), ("weight", weight), ("output", output)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.layout != torch.strided:
            raise ValueError(f"{name} must have strided layout, got {tensor.layout}")
        if tensor.dtype != torch.bfloat16:
            raise TypeError(
                f"{name} must have dtype torch.bfloat16, got {tensor.dtype}"
            )
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if weight.device != source.device:
        raise ValueError(f"weight must be on {source.device}, got {weight.device}")
    if output.device != source.device:
        raise ValueError(f"output must be on {source.device}, got {output.device}")
    if tuple(source.shape) != source_shape:
        raise ValueError(
            f"source must have shape {source_shape}, got {tuple(source.shape)}"
        )
    if tuple(weight.shape) != weight_shape:
        raise ValueError(
            f"weight must have shape {weight_shape}, got {tuple(weight.shape)}"
        )
    if tuple(output.shape) != source_shape:
        raise ValueError(
            f"output must have shape {source_shape}, got {tuple(output.shape)}"
        )
    tokens = int(source_shape[0])
    if tokens > _MAX_GRID_X:
        raise ValueError(
            f"tokens must be <= {_MAX_GRID_X} for CUDA grid.x, got {tokens}"
        )
    if _overlaps_real(output, weight):
        raise ValueError("output must not overlap weight")
    if (
        output.numel()
        and int(output.data_ptr()) != int(source.data_ptr())
        and _overlaps_real(output, source)
    ):
        raise ValueError("output must not partially overlap source")
    return tokens, eps_value


def token_norm(
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    eps: float,
    hidden_size: int,
) -> None:
    hidden = _require_pos_int("hidden_size", hidden_size)
    if not isinstance(source, torch.Tensor):
        raise TypeError(f"source must be a torch.Tensor, got {type(source).__name__}")
    if source.ndim != 2:
        raise ValueError(
            f"source must have shape [tokens, {hidden}], got {tuple(source.shape)}"
        )
    tokens, eps_value = _validate_norm_tensors(
        source,
        weight,
        output,
        source_shape=(int(source.shape[0]), hidden),
        weight_shape=(hidden,),
        eps=eps,
    )
    if tokens == 0:
        return
    _launch(
        "token",
        _TokenNorm(hidden),
        source,
        weight,
        output,
        eps_value,
        tokens=tokens,
        streams=1,
        hidden_size=hidden,
    )


def state_norm(
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
) -> None:
    stream_count = _require_pos_int("streams", streams)
    hidden = _require_pos_int("hidden_size", hidden_size)
    if not isinstance(source, torch.Tensor):
        raise TypeError(f"source must be a torch.Tensor, got {type(source).__name__}")
    if source.ndim != 3:
        raise ValueError(
            f"source must have shape [tokens, {stream_count}, {hidden}], got "
            f"{tuple(source.shape)}"
        )
    tokens, eps_value = _validate_norm_tensors(
        source,
        weight,
        output,
        source_shape=(int(source.shape[0]), stream_count, hidden),
        weight_shape=(stream_count * hidden,),
        eps=eps,
    )
    if tokens == 0:
        return
    _launch(
        "state",
        _StateNorm(stream_count, hidden),
        source,
        weight,
        output,
        eps_value,
        tokens=tokens,
        streams=stream_count,
        hidden_size=hidden,
    )


def clear_caches() -> None:
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


__all__ = ["clear_caches", "state_norm", "token_norm"]
