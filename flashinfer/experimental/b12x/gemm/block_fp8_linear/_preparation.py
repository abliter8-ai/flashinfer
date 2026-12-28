"""Prepared native block-FP8 linear launchers."""

from __future__ import annotations

import b12x._lib.dense_gemm.buffers as _module__lib_dense_gemm_buffers
import b12x._lib.dense_gemm.preparation as _module__lib_dense_gemm_preparation


from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import cuda_stream_to_int
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan
from b12x.preparation.types import require_prepared
from .._tuning import DenseGemmConfig
from ._tuning import BlockFp8LinearQuery, TUNING, dense_query
from .._shared.block_fp8 import (
    BlockFP8LinearBinding,
    BlockFP8LinearScratchCaps,
    BlockFP8LinearWeight,
    _check_linear_buffers,
    _check_mxfp8_quant_dest,
    _check_no_aliasing,
    _physical_mxfp8_k,
    _scratch_plan,
    _source_2d,
)
from .._shared.wo_mxfp8 import (
    MXFP8Rows,
    empty_dense_gemm_mnl_view,
    empty_mxfp8_rows_bases,
    mxfp8_rows_from_bases,
)


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def _dense_lowering(query, config, device):
    from .._preparation import _configured_lowering

    return _configured_lowering(dense_query(query), config, device)


def _workspace_nbytes(lowering):
    policy = lowering.policy
    return (
        policy.split_k_slices * lowering.m * lowering.n * 4
        if policy.split_k_slices > 1 and not policy.split_k_atomic_bf16
        else 0
    )


@dataclass(frozen=True)
class _BlockFP8Compiled:
    """Exact compiled launchers plus their lowering metadata."""

    lowering: object
    quantize: object
    dense: object | None = None


def _block_fp8_pdl_context_key(_query_payload, _config_payload, ordinal, _sm_count):
    from b12x._lib.dense_gemm._prefill_128x256 import prefill_128x256_pdl_enabled

    return (prefill_128x256_pdl_enabled(int(ordinal)),)


@program_cache(scope="preparation", context_key=_block_fp8_pdl_context_key)
def compile_block_fp8(query_payload, config_payload, ordinal, sm_count):
    """Compile the exact selected native branch from metadata."""
    from b12x._lib.quant.mxfp8_rows import _get_compiled_mxfp8_rows_quant

    query = BlockFp8LinearQuery(**dict(query_payload))
    config = DenseGemmConfig(**dict(config_payload))

    from b12x._lib.utils.l2 import get_l2_cache_size

    l2_cache_size = get_l2_cache_size(ordinal)

    class _Device:
        identity = None

        def __init__(self):
            self.sm_count = sm_count
            self.l2_cache_size = l2_cache_size

    lowering = _dense_lowering(query, config, _Device())
    subgroup_width, threads = (8, 128) if query.max_tokens <= 8 else (4, 256)
    with torch.cuda.device(ordinal):
        quantize = _get_compiled_mxfp8_rows_quant(
            _physical_mxfp8_k(query.in_features),
            _dtype(query.source_dtype),
            subgroup_width,
            threads,
            "linear",
            1e-4 if query.weight_block_size == 32 else 0.0,
            device_ordinal=ordinal,
            sm_count=sm_count,
        )
        dense_programs = _module__lib_dense_gemm_preparation._compile_dense_lowering(
            lowering.to_dict(), ordinal
        )
    return attach_programs(
        _BlockFP8Compiled(
            lowering=lowering,
            quantize=quantize,
            dense=dense_programs,
        ),
        quantize,
        dense_programs,
    )


def _validate_raw_cuda_stream_device(raw_stream: int, device: torch.device) -> None:
    import cuda.bindings.driver as cuda

    try:
        handle = cuda.CUstream(raw_stream)
    except OverflowError as exc:
        raise ValueError(f"invalid block-FP8 CUDA stream handle: {raw_stream}") from exc
    # Query the owning context through the driver API instead of cudaStreamGetDevice,
    # which returns cudaErrorStreamCaptureUnsupported and invalidates active stream
    # capture on drivers such as 580.x.
    get_ctx_v2 = getattr(cuda, "cuStreamGetCtx_v2", None)
    if get_ctx_v2 is not None:
        error, ctx, _green_ctx = get_ctx_v2(handle)
    else:
        error, ctx = cuda.cuStreamGetCtx(handle)
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise ValueError(f"invalid block-FP8 CUDA stream handle: {error.name}")
    if ctx is None or int(ctx) == 0:
        raise ValueError("invalid block-FP8 CUDA stream handle: null CUDA context")
    (push_error,) = cuda.cuCtxPushCurrent(ctx)
    if push_error != cuda.CUresult.CUDA_SUCCESS:
        raise ValueError(f"invalid block-FP8 CUDA stream handle: {push_error.name}")
    try:
        dev_error, stream_device = cuda.cuCtxGetDevice()
        if dev_error != cuda.CUresult.CUDA_SUCCESS:
            raise ValueError(f"invalid block-FP8 CUDA stream handle: {dev_error.name}")
    finally:
        cuda.cuCtxPopCurrent()
    device_index = (
        torch.cuda.current_device() if device.index is None else int(device.index)
    )
    if int(stream_device) != device_index:
        raise ValueError(
            f"block-FP8 stream device cuda:{int(stream_device)} differs from "
            f"prepared device cuda:{device_index}"
        )


def _record_stream_tensors(
    torch_stream: torch.cuda.Stream | None, tensors: Iterable[torch.Tensor | None]
) -> None:
    if torch_stream is None or (
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    ):
        return
    seen_storages: set[int] = set()
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            storage_ptr = int(tensor.untyped_storage().data_ptr())
            if storage_ptr in seen_storages:
                continue
            seen_storages.add(storage_ptr)
            tensor.record_stream(torch_stream)


@contextmanager
def _execution_context(device: torch.device, stream: object | None):
    """Enter the target CUDA device and optional explicit stream context.

    Raw handles 0 and 1 (cudaStreamLegacy) select the device's default stream.
    Keep external streams alive until every tensor recorded on them (including
    persistent weights) is freed.
    """
    torch_stream = None
    with ExitStack() as stack:
        if device.type == "cuda":
            stack.enter_context(torch.cuda.device(device))
            if stream is not None:
                if isinstance(stream, torch.cuda.Stream):
                    if stream.device != device:
                        raise ValueError(
                            "block-FP8 stream device differs from prepared device"
                        )
                    if getattr(stream, "cuda_stream", None) == 2:
                        raise ValueError(
                            "block-FP8 does not support cudaStreamPerThread"
                        )
                    torch_stream = stream
                else:
                    if isinstance(stream, bool):
                        raise TypeError("block-FP8 stream cannot be a bool")
                    raw_stream = cuda_stream_to_int(stream)
                    if raw_stream is not None and raw_stream < 0:
                        raise ValueError(
                            f"block-FP8 stream handle must be nonnegative, got {raw_stream}"
                        )
                    if raw_stream == 2:
                        raise ValueError(
                            "block-FP8 does not support cudaStreamPerThread"
                        )
                    if raw_stream is None or raw_stream in (0, 1):
                        torch_stream = torch.cuda.default_stream(device)
                    else:
                        current = torch.cuda.current_stream(device)
                        if raw_stream == int(current.cuda_stream):
                            torch_stream = current
                        else:
                            _validate_raw_cuda_stream_device(raw_stream, device)
                            torch_stream = torch.cuda.ExternalStream(
                                raw_stream, device=device
                            )
                stack.enter_context(torch.cuda.stream(torch_stream))
        yield torch_stream


@dataclass(frozen=True)
class _BlockFP8ExecutionState:
    query: BlockFp8LinearQuery
    config: DenseGemmConfig
    device: torch.device
    scratch: object
    quantize: object | None
    dense: object | None

    def _check_source(self, source):
        source_2d = _source_2d(source)
        if (
            source.device != self.device
            or source_2d.dtype != _dtype(self.query.source_dtype)
            or source_2d.shape[0] > self.query.max_tokens
            or source_2d.shape[1] != self.query.in_features
        ):
            raise ValueError("block-FP8 source differs from prepared capacity")
        return source_2d

    def _quantize_in_context(
        self,
        source_2d: torch.Tensor,
        *,
        out: MXFP8Rows | None,
        _initialize_scales: bool,
    ) -> MXFP8Rows:
        physical_k = _physical_mxfp8_k(self.query.in_features)
        if out is None:
            bases = empty_mxfp8_rows_bases(
                source_2d.shape[0],
                physical_k,
                num_groups=1,
                device=self.device,
                initialize_scales=_initialize_scales,
            )
            out = mxfp8_rows_from_bases(
                *bases,
                source_2d.shape[0],
                physical_k,
                num_groups=1,
            )
        self.quantize(source_2d, out.values, out.scale_rows, out.scale_mma)
        return out

    def quantize_input(
        self,
        source,
        *,
        out: MXFP8Rows | None = None,
        _initialize_scales=True,
        stream=None,
    ):
        source_2d = self._check_source(source)
        physical_k = _physical_mxfp8_k(self.query.in_features)
        if out is not None:
            _check_mxfp8_quant_dest(
                out,
                m=source_2d.shape[0],
                k=physical_k,
                device=self.device,
            )
            _check_no_aliasing(
                (out.values, out.scale_rows, out.scale_mma), (source_2d,)
            )
        with _execution_context(self.device, stream) as torch_stream:
            external: tuple[torch.Tensor | None, ...] = (source_2d,)
            if out is not None:
                external += (out.values, out.scale_rows, out.scale_mma)
            _record_stream_tensors(torch_stream, external)
            return self._quantize_in_context(
                source_2d,
                out=out,
                _initialize_scales=_initialize_scales,
            )

    def _validate_run_inputs(
        self, source_2d, packed_weight, x_q, output, workspace, bias
    ):
        if (
            not isinstance(packed_weight, BlockFP8LinearWeight)
            or packed_weight.in_features != self.query.in_features
            or packed_weight.out_features != self.query.out_features
            or packed_weight.block_size != (self.query.weight_block_size,) * 2
        ):
            raise ValueError("block-FP8 weight geometry differs from preparation")
        weight = packed_weight.weight
        m = int(source_2d.shape[0])
        physical_k = _physical_mxfp8_k(self.query.in_features)
        out_dtype = _dtype(self.query.output_dtype)
        _module__lib_dense_gemm_preparation._require_dense_value(
            output,
            (m, self.query.out_features, 1),
            out_dtype,
            self.device,
            "block-FP8 output",
        )
        policy = self.dense.lowering.policy
        if (
            policy.split_k_slices > 1
            and not policy.split_k_atomic_bf16
            and workspace is not None
        ):
            if (
                workspace.dtype != torch.float32
                or workspace.device != self.device
                or not workspace.is_contiguous()
                or workspace.data_ptr() % 16
                or workspace.numel()
                < policy.split_k_slices * m * self.query.out_features
            ):
                raise ValueError(
                    "split-K workspace must be aligned contiguous FP32 storage "
                    "with sufficient capacity"
                )
        if x_q is not None:
            _check_mxfp8_quant_dest(
                x_q,
                m=m,
                k=physical_k,
                device=self.device,
            )
        _check_linear_buffers(source_2d, weight, x_q, output, workspace, bias)
        return weight, physical_k

    def _execute_in_context(
        self,
        source,
        source_2d,
        weight,
        physical_k,
        *,
        x_q,
        output,
        workspace,
        bias,
        torch_stream,
        stream,
    ):
        external: tuple[torch.Tensor | None, ...] = (
            source_2d,
            weight.values,
            weight.scale_rows,
            weight.scale_mma,
            weight.values_tiled,
            output,
            workspace,
            bias,
        )
        if x_q is not None:
            external += (x_q.values, x_q.scale_rows, x_q.scale_mma)
        _record_stream_tensors(torch_stream, external)
        x_q = self._quantize_in_context(
            source_2d,
            out=x_q,
            _initialize_scales=False,
        )
        self.dense.run(
            (x_q.values.view(source_2d.shape[0], physical_k, 1), x_q.scale_mma),
            (
                weight.values.view(self.query.out_features, physical_k, 1),
                weight.scale_mma,
            ),
            out=output,
            stream=stream,
            split_k_workspace=workspace,
        )
        result = output[:, :, 0]
        if bias is not None:
            result += bias
        return result.view(*source.shape[:-1], self.query.out_features)

    def bind(self, *, plan=None, **kwargs):
        if self.query.output_mode != "provided":
            raise ValueError(
                "functional block-FP8 plan does not accept a caller output binding"
            )
        return self.scratch.bind(plan=plan, **kwargs)

    def run_binding(self, binding: BlockFP8LinearBinding, *, stream=None):
        if (
            binding.plan is not None
            and require_prepared(binding.plan, "gemm.block_fp8_linear") is not self
        ):
            raise ValueError("binding belongs to another prepared block-FP8 plan")
        source_2d = self._check_source(binding.source)
        weight, physical_k = self._validate_run_inputs(
            source_2d,
            binding.packed_weight,
            binding.x_q,
            binding.output,
            binding.workspace,
            binding.bias,
        )
        with _execution_context(self.device, stream) as torch_stream:
            return self._execute_in_context(
                binding.source,
                source_2d,
                weight,
                physical_k,
                x_q=binding.x_q,
                output=binding.output,
                workspace=binding.workspace,
                bias=binding.bias,
                torch_stream=torch_stream,
                stream=stream,
            )

    def run(self, source, packed_weight, *, bias=None, workspace=None, stream=None):
        if self.query.output_mode != "functional":
            raise ValueError(
                "prepared block-FP8 plan requires caller-provided output binding"
            )
        source_2d = self._check_source(source)
        with _execution_context(self.device, stream) as torch_stream:
            output = empty_dense_gemm_mnl_view(
                source_2d.shape[0],
                self.query.out_features,
                1,
                device=self.device,
                dtype=_dtype(self.query.output_dtype),
            )
            weight, physical_k = self._validate_run_inputs(
                source_2d,
                packed_weight,
                None,
                output,
                workspace,
                bias,
            )
            return self._execute_in_context(
                source,
                source_2d,
                weight,
                physical_k,
                x_q=None,
                output=output,
                workspace=workspace,
                bias=bias,
                torch_stream=torch_stream,
                stream=stream,
            )


def plan(
    caps: BlockFP8LinearScratchCaps, *, invocation=FrozenMapping(), override=None
) -> Plan:
    if not isinstance(caps, BlockFP8LinearScratchCaps):
        raise TypeError("plan requires BlockFP8LinearScratchCaps")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("block-FP8 invocation semantics belong in Caps")
    query = BlockFp8LinearQuery(
        max_tokens=caps.max_tokens,
        in_features=caps.in_features,
        out_features=caps.out_features,
        source_dtype=str(caps.source_dtype).removeprefix("torch."),
        output_dtype=str(caps.output_dtype).removeprefix("torch."),
        output_mode=caps.output_mode,
        weight_block_size=caps.block_size[0],
    )

    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, device):
        return (
            CompileJob.create(
                "b12x.gemm.block_fp8_linear._preparation:compile_block_fp8",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
                device.identity.sm_count,
            ),
        )

    def memory(config, device):
        alpha = _module__lib_dense_gemm_buffers.alpha_one_resident(
            torch.device("cuda", device.ordinal)
        )
        resident = 0 if alpha is None else alpha.numel() * alpha.element_size()
        workspace_nbytes = _workspace_nbytes(_dense_lowering(query, config, device))
        return MemoryRequirements(
            scratch=_scratch_plan(
                caps,
                (config.tile_m, config.tile_n),
                workspace_nbytes=workspace_nbytes,
            ).scratch_specs(),
            persistent=(
                PersistentMemory(("dense.alpha_one", device.ordinal), 4, resident),
            ),
        )

    def materialize(selection, device):
        config = selection.config
        programs = compile_block_fp8(
            compile_query,
            TUNING.encode_config(config),
            device.ordinal,
            device.identity.sm_count,
        )
        load_programs(programs)
        resolved_device = torch.device("cuda", device.ordinal)
        lowering = programs.lowering
        core = _module__lib_dense_gemm_preparation._DenseExecutionState(
            lowering,
            resolved_device,
            programs.dense["gemm"],
            programs.dense.get("reduce"),
            _module__lib_dense_gemm_buffers._cached_alpha_one(resolved_device)
            if lowering.alpha_is_one
            else None,
        )
        workspace_nbytes = _workspace_nbytes(lowering)
        return _BlockFP8ExecutionState(
            query,
            config,
            resolved_device,
            _scratch_plan(
                caps,
                (config.tile_m, config.tile_n),
                workspace_nbytes=workspace_nbytes,
            ),
            programs.quantize,
            core,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
        shared=True,
    )


__all__ = ["plan", "compile_block_fp8"]
