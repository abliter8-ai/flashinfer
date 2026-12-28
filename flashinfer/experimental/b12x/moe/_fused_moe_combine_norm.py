"""SM120 fused MoE exit: weighted unpermute, residual adds, and RMSNorm.

Experimental owner: b12x MoE maintainers. Tracking: MoE exit pipeline follow-up
to #373. The input index table maps each token and top-k slot to its permuted
expert row. Out-of-range slots contribute zero, including on graph replay.
"""

from __future__ import annotations

import math
import numbers
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64
from torch.fx.experimental.symbolic_shapes import statically_known_true

from b12x.preparation._tracing import (
    is_alias_of as _is_alias_of,
    is_fake_or_meta_tensor as _is_fake_or_meta,
    safe_data_ptr as _safe_data_ptr,
    safe_storage_offset as _safe_storage_offset,
)

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    compile_only_launches_enabled,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as compile_cute
from b12x._lib.gating import default_is_supported
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_THREADS = 256
_WARPS = _THREADS // 32
_LOCK = RLock()
_CACHE: dict[tuple[object, ...], object] = {}
_WARMED: dict[tuple[object, ...], object] = {}
register_program_cache(_CACHE, mirrors=(_WARMED,), lock=_LOCK)


def is_supported(device=None) -> bool:
    """Return whether this experimental kernel can run on the target device."""
    return default_is_supported(device)


def clear_fused_moe_combine_norm_cache() -> None:
    """Clear in-process compiled executable and warm-state caches."""
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


class _FusedMoeExit:
    def __init__(
        self,
        hidden_size: int,
        top_k: int,
        has_shared_expert: bool,
        has_residual: bool,
        norm_dtype: str | None,
        use_pdl: bool,
        fast_math: bool,
    ) -> None:
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.has_shared_expert = has_shared_expert
        self.has_residual = has_residual
        self.norm_dtype = norm_dtype
        self.use_pdl = use_pdl
        self.fast_math = fast_math
        self.items = (hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        expert_outputs: cute.Pointer,
        unpermute_indices: cute.Pointer,
        expert_weights: cute.Pointer,
        shared_expert: cute.Pointer,
        residual: cute.Pointer,
        norm_weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        eps: Float64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            expert_outputs,
            unpermute_indices,
            expert_weights,
            shared_expert,
            residual,
            norm_weight,
            output,
            rows,
            eps,
        ).launch(
            grid=(rows, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _block_sum(self, value, partials):
        thread, _, _ = cute.arch.thread_idx()
        lane = Int32(thread) % Int32(32)
        warp = Int32(thread) // Int32(32)
        for stage in cutlass.range_constexpr(5):
            value = value + cute.arch.shuffle_sync_bfly(value, offset=16 >> stage)
        if lane == Int32(0):
            partials[warp] = value
        cute.arch.sync_threads()
        total = partials[0]
        for part in cutlass.range_constexpr(1, _WARPS):
            total = total + partials[part]
        return total

    @cute.kernel
    def kernel(
        self,
        expert_outputs: cute.Pointer,
        unpermute_indices: cute.Pointer,
        expert_weights: cute.Pointer,
        shared_expert: cute.Pointer,
        residual: cute.Pointer,
        norm_weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        eps: Float64,
    ) -> None:
        token, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        tid = Int32(thread)
        token_offset = Int64(token) * Int64(self.top_k)
        output_base = Int64(token) * Int64(self.hidden_size)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        source_rows = cute.make_rmem_tensor((self.top_k,), Int32)
        route_weights = cute.make_rmem_tensor((self.top_k,), Float32)
        for route in cutlass.range_constexpr(self.top_k):
            source_rows[route] = unpermute_indices[token_offset + Int64(route)]
            route_weights[route] = expert_weights[token_offset + Int64(route)]

        values = None
        if cutlass.const_expr(self.norm_dtype is not None):
            values = cute.make_rmem_tensor((self.items,), Float32)
        for item in cutlass.range_constexpr(self.items):
            column = tid + Int32(item * _THREADS)
            value = Float32(0.0)
            if column < Int32(self.hidden_size):
                col64 = column.to(Int64)
                for route in cutlass.range_constexpr(self.top_k):
                    index = source_rows[route]
                    if index >= Int32(0) and index < rows * Int32(self.top_k):
                        source = index.to(Int64) * Int64(self.hidden_size)
                        value += (
                            Float32(expert_outputs[source + col64])
                            * route_weights[route]
                        )
                if cutlass.const_expr(self.has_shared_expert):
                    value += Float32(shared_expert[output_base + col64])
                if cutlass.const_expr(self.has_residual):
                    value += Float32(residual[output_base + col64])
            if cutlass.const_expr(self.norm_dtype is not None):
                values[item] = value
            else:
                if column < Int32(self.hidden_size):
                    output[output_base + column.to(Int64)] = BFloat16(value)

        if cutlass.const_expr(self.norm_dtype is not None):
            allocator = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(self.norm_dtype == "fp64"):
                square_sum = Float64(0.0)
                for item in cutlass.range_constexpr(self.items):
                    value64 = Float64(values[item])
                    square_sum += value64 * value64
                partials = allocator.allocate_tensor(
                    element_type=Float64,
                    layout=cute.make_layout((_WARPS,)),
                    byte_alignment=16,
                )
                total = self._block_sum(square_sum, partials)
                inverse = Float64(1.0) / cute.math.sqrt(
                    total / Float64(self.hidden_size) + eps,
                    fastmath=False,
                )
                for item in cutlass.range_constexpr(self.items):
                    column = tid + Int32(item * _THREADS)
                    if column < Int32(self.hidden_size):
                        gain = Float64(norm_weight[column.to(Int64)])
                        normalized = Float64(values[item]) * inverse * gain
                        output[output_base + column.to(Int64)] = normalized.to(BFloat16)
            else:
                square_sum = Float32(0.0)
                for item in cutlass.range_constexpr(self.items):
                    square_sum += values[item] * values[item]
                partials = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((_WARPS,)),
                    byte_alignment=16,
                )
                total = self._block_sum(square_sum, partials)
                inverse = cute.math.rsqrt(
                    total / Float32(self.hidden_size) + Float32(eps),
                    fastmath=self.fast_math,
                )
                for item in cutlass.range_constexpr(self.items):
                    column = tid + Int32(item * _THREADS)
                    if column < Int32(self.hidden_size):
                        gain = Float32(norm_weight[column.to(Int64)])
                        normalized = values[item] * inverse * gain
                        output[output_base + column.to(Int64)] = BFloat16(normalized)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def _pointer(tensor: torch.Tensor, dtype) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=tensor.element_size(),
    )


def _tensor_nbytes(tensor: torch.Tensor):
    return tensor.numel() * tensor.element_size()


def _check_operand_types(
    *,
    expert_outputs: object,
    unpermute_indices: object,
    expert_weights: object,
    output: object,
    shared_expert: object = None,
    residual: object = None,
    norm_weight: object = None,
) -> None:
    for tensor, name in (
        (expert_outputs, "expert_outputs"),
        (unpermute_indices, "unpermute_indices"),
        (expert_weights, "expert_weights"),
        (output, "output"),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
    for tensor, name in (
        (shared_expert, "shared_expert"),
        (residual, "residual"),
        (norm_weight, "norm_weight"),
    ):
        if tensor is not None and not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor or None, got {type(tensor).__name__}"
            )


def _check_autograd_contract(
    *,
    output: torch.Tensor,
    inputs: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    compiling = torch.compiler.is_compiling()
    if isinstance(output, torch.Tensor):
        if output.requires_grad:
            raise RuntimeError("fused MoE combine+norm output must not require grad")
        if not compiling:
            if output.is_inference() and not torch.is_inference_mode_enabled():
                raise RuntimeError(
                    "Inplace update to inference tensor outside InferenceMode is not allowed."
                )
            if torch.autograd.forward_ad.unpack_dual(output).tangent is not None:
                raise RuntimeError(
                    "fused MoE combine+norm does not support forward-mode AD dual tensors for output"
                )
    grad_enabled = torch.is_grad_enabled()
    for name, tensor in inputs:
        if not isinstance(tensor, torch.Tensor):
            continue
        if (
            not compiling
            and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
        ):
            raise RuntimeError(
                f"fused MoE combine+norm does not support forward-mode AD dual tensors for {name}"
            )
        if grad_enabled and tensor.requires_grad:
            raise RuntimeError(
                f"fused MoE combine+norm does not support autograd for {name}; "
                "run under torch.no_grad() or torch.inference_mode()"
            )


def _check_no_neg_or_conj(
    tensors: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    if torch.compiler.is_compiling():
        return
    for name, tensor in tensors:
        if isinstance(tensor, torch.Tensor) and (tensor.is_neg() or tensor.is_conj()):
            raise ValueError(
                f"{name} must not have lazy negative or conjugate bits set"
            )


def _bump_output_version(output: torch.Tensor) -> None:
    if not output.is_inference():
        torch.autograd.graph.increment_version(output)


def _check_eps(eps: object) -> float | torch.SymFloat:
    if isinstance(eps, bool):
        raise TypeError("eps must be a real number, not bool")
    if torch.compiler.is_compiling():
        if not isinstance(eps, (int, float, torch.SymFloat, torch.SymInt)):
            raise TypeError(f"eps must be a real number, got {type(eps).__name__}")
        if isinstance(eps, torch.SymInt):
            return eps * 1.0
        if isinstance(eps, int):
            try:
                eps = float(eps)
            except OverflowError as exc:
                raise ValueError("eps must be finite and nonnegative") from exc
        if isinstance(eps, float) and (eps < 0.0 or eps != eps or eps == float("inf")):
            raise ValueError("eps must be finite and nonnegative")
        return eps
    if isinstance(eps, torch.SymFloat):
        torch._check(eps >= 0.0)
        torch._check(eps < float("inf"))
        return eps
    if isinstance(eps, torch.SymInt):
        torch._check(eps >= 0)
        return eps * 1.0
    if not isinstance(eps, numbers.Real):
        raise TypeError(f"eps must be a real number, got {type(eps).__name__}")
    if eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    try:
        eps_f = float(eps)
    except OverflowError as exc:
        raise ValueError("eps must be finite and nonnegative") from exc
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError("eps must be finite and nonnegative")
    return eps_f


def _check_routed_rows(rows: int | torch.SymInt, top_k: int | torch.SymInt) -> None:
    if not isinstance(rows, torch.SymInt) and not 0 < rows < 2**31:
        raise ValueError("the routed row count must fit a positive signed int32")
    if not isinstance(top_k, torch.SymInt) and not 0 < top_k < 2**31:
        raise ValueError("the routed row count must fit a positive signed int32")
    if isinstance(rows, torch.SymInt) or isinstance(top_k, torch.SymInt):
        torch._check(rows > 0)
        torch._check(top_k > 0)
        torch._check(rows * top_k < 2**31)
        return
    if not 0 < rows * top_k < 2**31:
        raise ValueError("the routed row count must fit a positive signed int32")


def _validate_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype | tuple[torch.dtype, ...],
    shape: tuple[int | torch.SymInt, ...],
    allow_meta: bool = False,
    allow_fake: bool = True,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not allow_fake and _is_fake_or_meta(tensor):
        raise ValueError(
            "PreparedMoeCombineNorm.run requires materialized CUDA tensors; "
            "use b12x.moe.combine_norm.run for FakeTensor tracing"
        )
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not have lazy negative or conjugate bits set")
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    device_ok = (allow_meta and tensor.is_meta) or (
        tensor.is_cuda and tensor.device == device
    )
    if not device_ok or tensor.dtype not in dtypes or tensor.ndim != len(shape):
        raise ValueError(
            f"{name} must be contiguous CUDA {dtypes} with shape {shape} on {device}"
        )
    for actual, expected in zip(tensor.shape, shape, strict=True):
        if isinstance(actual, torch.SymInt) or isinstance(expected, torch.SymInt):
            torch._check(actual == expected)
        elif actual != expected:
            raise ValueError(
                f"{name} must be contiguous CUDA {dtypes} with shape {shape} on {device}"
            )
    if not tensor.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous CUDA {dtypes} with shape {shape} on {device}"
        )


def _check_no_overlap(
    output: torch.Tensor,
    sources: tuple[torch.Tensor | None, ...],
    *,
    check_ptr: bool,
) -> None:
    out_ptr = _safe_data_ptr(output) if check_ptr else None
    for src in sources:
        if src is None:
            continue
        src_ptr = _safe_data_ptr(src) if check_ptr else None
        if out_ptr is None or src_ptr is None:
            if not _is_alias_of(output, src):
                continue
            out_bytes = _tensor_nbytes(output)
            src_bytes = _tensor_nbytes(src)
            if statically_known_true(out_bytes == 0) or statically_known_true(
                src_bytes == 0
            ):
                continue
            out_start = _safe_storage_offset(output) * output.element_size()
            out_end = out_start + out_bytes
            src_start = _safe_storage_offset(src) * src.element_size()
            src_end = src_start + src_bytes
            if statically_known_true(out_end <= src_start) or statically_known_true(
                src_end <= out_start
            ):
                continue
            if statically_known_true(out_start < src_end) and statically_known_true(
                src_start < out_end
            ):
                raise ValueError("output must not overlap an input")
            torch._check((out_end <= src_start) | (src_end <= out_start))
            continue
        if output.nbytes == 0 or src.nbytes == 0:
            continue
        start = out_ptr
        end = start + output.nbytes
        src_start = src_ptr
        src_end = src_start + src.nbytes
        if start < src_end and src_start < end:
            raise ValueError("output must not overlap an input")


class FusedMoeCombineResidualNormKernel:
    """One-launch register-resident MoE exit for contiguous BF16 activations."""

    def __init__(
        self,
        hidden_size: int,
        top_k: int,
        *,
        norm_dtype: str | None = "fp32",
        use_pdl: bool = True,
        fast_math: bool = False,
    ) -> None:
        if (
            isinstance(hidden_size, bool)
            or not isinstance(hidden_size, int)
            or not 0 < hidden_size <= 16384
        ):
            raise ValueError("hidden_size must be an int in 1..16384")
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 2 <= top_k <= 16
        ):
            raise ValueError("top_k must be an int in 2..16")
        if norm_dtype not in (None, "fp32", "fp64"):
            raise ValueError("norm_dtype must be None, 'fp32', or 'fp64'")
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.norm_dtype = norm_dtype
        self.use_pdl = bool(use_pdl)
        self.fast_math = bool(fast_math)

    def _compile(self, device: torch.device, norm_weight_dtype: torch.dtype, key):
        ordinal = device.index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        cache_key = (ordinal, key)
        with _LOCK:
            compiled = _CACHE.get(cache_key)
            if compiled is not None:
                retain_program_carriers(compiled)
                return compiled
        entry = _FusedMoeExit(
            self.hidden_size,
            self.top_k,
            key[0],
            key[1],
            self.norm_dtype,
            self.use_pdl,
            self.fast_math,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=entry, cache_key=cache_key
        )
        norm_type = Float32 if norm_weight_dtype == torch.float32 else BFloat16
        if torch.cuda.is_available():
            with torch.cuda.device(ordinal):
                compile_stream = current_cuda_stream()
                compiled = compile_cute(
                    entry,
                    make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                    make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                    make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                    make_ptr(
                        norm_type,
                        16,
                        cute.AddressSpace.gmem,
                        assumed_align=norm_weight_dtype.itemsize,
                    ),
                    make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                    Int32(1),
                    Float64(1.0e-6),
                    compile_stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.fused_combine_residual_norm", 1, key
                    ),
                )
        else:
            compiled = compile_cute(
                entry,
                make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                make_ptr(
                    norm_type,
                    16,
                    cute.AddressSpace.gmem,
                    assumed_align=norm_weight_dtype.itemsize,
                ),
                make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                Int32(1),
                Float64(1.0e-6),
                cuda.CUstream(0),
                compile_spec=KernelCompileSpec.from_key(
                    "moe.fused_combine_residual_norm", 1, key
                ),
            )
        with _LOCK:
            existing = _CACHE.get(cache_key)
            if existing is not None:
                compiled = existing
            elif not planning() and not isinstance(compiled, DeferredCuTeKernel):
                _CACHE[cache_key] = compiled
            retain_program_carriers(compiled)
            return compiled

    def run(
        self,
        expert_outputs: torch.Tensor,
        unpermute_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        shared_expert: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        eps: float = 1.0e-6,
    ) -> torch.Tensor:
        _check_operand_types(
            expert_outputs=expert_outputs,
            unpermute_indices=unpermute_indices,
            expert_weights=expert_weights,
            output=output,
            shared_expert=shared_expert,
            residual=residual,
            norm_weight=norm_weight,
        )
        _check_autograd_contract(
            output=output,
            inputs=(
                ("expert_outputs", expert_outputs),
                ("unpermute_indices", unpermute_indices),
                ("expert_weights", expert_weights),
                ("shared_expert", shared_expert),
                ("residual", residual),
                ("norm_weight", norm_weight),
            ),
        )
        device = expert_outputs.device
        rows = unpermute_indices.shape[0] if unpermute_indices.ndim == 2 else 0
        shape = (rows, self.top_k)
        _validate_tensor(
            unpermute_indices,
            "unpermute_indices",
            device=device,
            dtype=torch.int32,
            shape=shape,
        )
        _validate_tensor(
            expert_weights,
            "expert_weights",
            device=device,
            dtype=torch.float32,
            shape=shape,
        )
        _validate_tensor(
            expert_outputs,
            "expert_outputs",
            device=device,
            dtype=torch.bfloat16,
            shape=(rows * self.top_k, self.hidden_size),
        )
        _validate_tensor(
            output,
            "output",
            device=device,
            dtype=torch.bfloat16,
            shape=(rows, self.hidden_size),
        )
        _check_routed_rows(rows, self.top_k)
        eps_checked = _check_eps(eps)
        for tensor, name in ((shared_expert, "shared_expert"), (residual, "residual")):
            if tensor is not None:
                _validate_tensor(
                    tensor,
                    name,
                    device=device,
                    dtype=torch.bfloat16,
                    shape=(rows, self.hidden_size),
                )
        if self.norm_dtype is None:
            if norm_weight is not None:
                raise ValueError("norm_weight requires norm_dtype='fp32' or 'fp64'")
            norm_weight_dtype = torch.bfloat16
        else:
            if norm_weight is None:
                raise ValueError("norm_weight is required when RMSNorm is enabled")
            norm_weight_dtype = norm_weight.dtype
            _validate_tensor(
                norm_weight,
                "norm_weight",
                device=device,
                dtype=(torch.bfloat16, torch.float32),
                shape=(self.hidden_size,),
            )
        sources = (
            expert_outputs,
            unpermute_indices,
            expert_weights,
            shared_expert,
            residual,
            norm_weight,
        )
        any_fake = _is_fake_or_meta(output) or any(
            _is_fake_or_meta(src) for src in sources if src is not None
        )
        _check_no_overlap(output, sources, check_ptr=not any_fake)

        compile_only = compile_only_launches_enabled()
        if any_fake and not compile_only:
            raise ValueError(
                "FusedMoeCombineResidualNormKernel.run does not execute on "
                "FakeTensor or meta inputs outside compile_only_launches(); "
                "use b12x.moe.combine_norm.run for compiler tracing"
            )
        if not compile_only and device.index != torch.cuda.current_device():
            raise ValueError(
                "select the input CUDA device before launching the MoE exit"
            )

        key = (
            shared_expert is not None,
            residual is not None,
            self.hidden_size,
            self.top_k,
            self.norm_dtype,
            str(norm_weight_dtype),
            self.use_pdl,
            self.fast_math,
        )
        ordinal = 0 if device.index is None else int(device.index)
        cache_key = (ordinal, key)
        capturing = (
            False
            if (compile_only and not torch.cuda.is_available())
            else torch.cuda.is_current_stream_capturing()
        )
        with _LOCK:
            compiled = _CACHE.get(cache_key)
            warmed = compiled is not None and _WARMED.get(cache_key) is compiled
            if compiled is not None:
                retain_program_carriers(compiled)
        if compiled is None:
            if not is_supported(device):
                raise RuntimeError(
                    "FusedMoeCombineResidualNormKernel requires SM120/SM121"
                )
            if capturing:
                raise RuntimeError(
                    "compile and warm-run the MoE exit before graph capture"
                )
            compiled = self._compile(device, norm_weight_dtype, key)
        elif capturing and not warmed:
            raise RuntimeError("compile and warm-run the MoE exit before graph capture")
        if compile_only:
            for program in program_keys(compiled):
                record_program(program, compiled)
            return output

        shared = output if shared_expert is None else shared_expert
        residual_tensor = output if residual is None else residual
        weight = output if norm_weight is None else norm_weight
        run_compiled(
            compiled,
            (
                _pointer(expert_outputs, BFloat16),
                _pointer(unpermute_indices, Int32),
                _pointer(expert_weights, Float32),
                _pointer(shared, BFloat16),
                _pointer(residual_tensor, BFloat16),
                _pointer(
                    weight,
                    Float32 if norm_weight_dtype == torch.float32 else BFloat16,
                ),
                _pointer(output, BFloat16),
                Int32(int(rows)),
                Float64(float(eps_checked)),
                current_cuda_stream(),
            ),
        )
        _bump_output_version(output)
        if not capturing:
            with _LOCK:
                if _CACHE.get(cache_key) is compiled:
                    _WARMED[cache_key] = compiled
        return output


def fused_moe_combine_residual_norm(
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    shared_expert: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_dtype: str | None = "fp32",
    eps: float = 1.0e-6,
    use_pdl: bool = True,
    fast_math: bool = False,
) -> torch.Tensor:
    """Apply the fused MoE exit to one static top-k and hidden geometry.

    ``residual`` is read-only: the post-addition pre-norm stream is consumed
    in registers and is not written back into ``residual``.
    """
    if not isinstance(expert_outputs, torch.Tensor):
        raise TypeError(
            f"expert_outputs must be a torch.Tensor, got {type(expert_outputs).__name__}"
        )
    if not isinstance(unpermute_indices, torch.Tensor):
        raise TypeError(
            f"unpermute_indices must be a torch.Tensor, got {type(unpermute_indices).__name__}"
        )
    if expert_outputs.ndim != 2:
        raise ValueError(
            f"expert_outputs must be 2D, got shape {tuple(expert_outputs.shape)}"
        )
    if unpermute_indices.ndim != 2:
        raise ValueError(
            f"unpermute_indices must be 2D, got shape {tuple(unpermute_indices.shape)}"
        )
    return FusedMoeCombineResidualNormKernel(
        int(expert_outputs.shape[1]),
        int(unpermute_indices.shape[1]),
        norm_dtype=norm_dtype,
        use_pdl=use_pdl,
        fast_math=fast_math,
    ).run(
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
    )


__all__ = [
    "FusedMoeCombineResidualNormKernel",
    "fused_moe_combine_residual_norm",
    "is_supported",
]
