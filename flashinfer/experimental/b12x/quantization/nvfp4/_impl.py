"""BF16 → NVFP4 TMA quantization kernel API."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Tuple

import cutlass
import cutlass.cute as cute
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import register_program_cache
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
)
from b12x._lib.intrinsics.math import align_up
from b12x._lib.utils.device import (
    _normalize_cuda_device,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.quantization.nvfp4._kernel import Bf16ToFp4TmaKernel
from b12x._lib.runtime_control import (
    raise_if_kernel_resolution_frozen,
)

_TILE_M = 128
_TILE_K = 128
_SF_VEC_SIZE = 16
_KERNEL_CACHE: Dict[Tuple, object] = {}
register_program_cache(_KERNEL_CACHE)


def _validate_tiled_shape(M: int, K: int) -> None:
    if M <= 0 or K <= 0:
        raise ValueError(f"M and K must be positive, got M={M}, K={K}")
    if M % _TILE_M != 0 or K % _TILE_K != 0:
        raise ValueError(
            f"M and K must be multiples of ({_TILE_M}, {_TILE_K}), got M={M}, K={K}"
        )


def _validate_launch_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: torch.device,
) -> None:
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if tensor.device != device or tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _contiguous_byte_interval(tensor: torch.Tensor) -> tuple[int, int]:
    begin = (
        tensor.untyped_storage().data_ptr()
        + tensor.storage_offset() * tensor.element_size()
    )
    return begin, begin + tensor.numel() * tensor.element_size()


def _overlaps(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    lhs_begin, lhs_end = _contiguous_byte_interval(lhs)
    rhs_begin, rhs_end = _contiguous_byte_interval(rhs)
    return lhs_begin < rhs_end and rhs_begin < lhs_end


@dataclass
class BF16ToFP4TMAOutputs:
    packed_a_storage: torch.Tensor
    scale_storage: torch.Tensor
    packed_a_view: object
    sfa_ptr: object

    @property
    def packed_a_flat(self) -> torch.Tensor:
        return self.packed_a_storage.view(-1)

    @property
    def scale_flat(self) -> torch.Tensor:
        return self.scale_storage.view(-1)


def allocate_bf16_to_fp4_tma_outputs(
    M: int,
    K: int,
    *,
    device: torch.device = torch.device("cuda"),
) -> BF16ToFP4TMAOutputs:
    _validate_tiled_shape(M, K)
    rows_pad = align_up(M, _TILE_M)
    cols_pad_sf = align_up(K // _SF_VEC_SIZE, 4)
    packed_a_storage = torch.zeros(1, M, K // 2, dtype=torch.uint8, device=device)
    scale_storage = torch.zeros(
        rows_pad * cols_pad_sf, dtype=torch.uint8, device=device
    )
    packed_a_view = packed_a_storage.permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
    sfa_ptr = make_ptr(
        cutlass.Float8E4M3FN,
        scale_storage.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    return BF16ToFP4TMAOutputs(
        packed_a_storage=packed_a_storage,
        scale_storage=scale_storage,
        packed_a_view=packed_a_view,
        sfa_ptr=sfa_ptr,
    )


def compile_bf16_to_fp4_tma(
    M: int,
    K: int,
    *,
    liveness_strategy: str,
    device: torch.device | int | str | None = None,
    sm_count: int | None = None,
):
    """Compile the BF16→FP4 TMA kernel for (M, K). Returns a launch callable.

    The callable signature is: ``launch(bf16_input, global_scale, packed_a_flat, scale_flat)``
    where packed_a_flat and scale_flat come from ``BF16ToFP4TMAOutputs``.
    """
    _validate_tiled_shape(M, K)
    if liveness_strategy not in {"retain", "packed"}:
        raise ValueError(
            f"liveness_strategy must be 'retain' or 'packed', got {liveness_strategy!r}"
        )
    norm_device, ordinal = _normalize_cuda_device(device)
    if device is not None and (norm_device is None or norm_device.type != "cuda"):
        raise ValueError(f"CUDA device required, got {device!r}")
    mac = int(get_active_sm_count(norm_device, available_sms=sm_count))
    spec_key = (M, K, mac)
    cache_key = (ordinal, *spec_key)
    cached = _KERNEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ab = cutlass.Float4E2M1FN
    bf = cutlass.BFloat16
    bf16_fake = cute.runtime.make_fake_compact_tensor(
        bf, (M, K), stride_order=(1, 0), assumed_align=16
    )
    gs_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    pa_fake = cute.runtime.make_fake_compact_tensor(
        ab, (M, K, 1), stride_order=(1, 0, 2), assumed_align=16
    )
    scale_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8,
        (M * K // _SF_VEC_SIZE,),
        assumed_align=16,
    )
    kernel = Bf16ToFp4TmaKernel("packed")
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    from cutlass.base_dsl.compiler import OptLevel

    dev_ctx = (
        torch.cuda.device(ordinal)
        if (ordinal is not None and torch.cuda.is_available())
        else nullcontext()
    )
    with dev_ctx:
        raw = b12x_compile(
            kernel,
            bf16_fake,
            gs_fake,
            pa_fake,
            scale_fake,
            mac,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "quantization.bf16_to_fp4_tma",
                4,
                spec_key,
                labels=("M", "K", "mac"),
            ),
            dsl_compile_options=OptLevel(1),
        )

    def launch(bf16_input, global_scale, packed_a_flat, scale_flat):
        target_device = (
            torch.device("cuda", ordinal) if ordinal is not None else bf16_input.device
        )
        _validate_launch_tensor(
            bf16_input,
            name="bf16_input",
            dtype=torch.bfloat16,
            shape=(M, K),
            device=target_device,
        )
        _validate_launch_tensor(
            global_scale,
            name="global_scale",
            dtype=torch.float32,
            shape=(1,),
            device=target_device,
        )
        _validate_launch_tensor(
            packed_a_flat,
            name="packed_a_flat",
            dtype=torch.uint8,
            shape=(M * K // 2,),
            device=target_device,
        )
        _validate_launch_tensor(
            scale_flat,
            name="scale_flat",
            dtype=torch.uint8,
            shape=(M * K // _SF_VEC_SIZE,),
            device=target_device,
        )
        if bf16_input.data_ptr() % 16 != 0:
            raise ValueError("bf16_input must be 16-byte aligned")
        if global_scale.data_ptr() % 4 != 0:
            raise ValueError("global_scale must be 4-byte aligned")
        if packed_a_flat.data_ptr() % 16 != 0:
            raise ValueError("packed_a_flat must be 16-byte aligned")
        if scale_flat.data_ptr() % 16 != 0:
            raise ValueError("scale_flat must be 16-byte aligned")
        if _overlaps(packed_a_flat, scale_flat):
            raise ValueError("packed_a_flat and scale_flat must not overlap")
        if _overlaps(bf16_input, packed_a_flat) or _overlaps(bf16_input, scale_flat):
            raise ValueError("bf16_input must not overlap either output")
        if _overlaps(global_scale, packed_a_flat) or _overlaps(
            global_scale, scale_flat
        ):
            raise ValueError("global_scale must not overlap either output")
        pa_view = (
            packed_a_flat.view(1, M, K // 2)
            .permute(1, 2, 0)
            .view(torch.float4_e2m1fn_x2)
        )
        launch_ctx = (
            torch.cuda.device(ordinal)
            if (ordinal is not None and torch.cuda.is_available())
            else nullcontext()
        )
        with launch_ctx:
            raw(bf16_input, global_scale, pa_view, scale_flat, current_cuda_stream())

    attach_programs(launch, raw)
    _KERNEL_CACHE[cache_key] = launch
    return launch
