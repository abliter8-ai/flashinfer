"""Compile jobs and caller-owned bindings for split normalization."""

import contextlib
from dataclasses import dataclass
import torch
from torch._subclasses.fake_tensor import is_fake as _is_fake_tensor
from torch._subclasses.functional_tensor import FunctionalTensor as _FunctionalTensor
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from ._tuning import Query, Config, TUNING

_DEFAULT_FUSED_GRID = True


@program_cache(scope="preparation")
def compile_norm(payload, pdl, ordinal, fused_grid: bool = _DEFAULT_FUSED_GRID):
    from ._kernels import compile_fused_mla_norm_mxfp8, mla_norm_mxfp8_kernel

    query = Query(**dict(payload))
    if fused_grid:
        with torch.cuda.device(ordinal):
            return compile_fused_mla_norm_mxfp8(
                q_features=query.query_features,
                kv_features=query.kv_features,
                epsilon=query.epsilon,
                min_amax=query.min_amax,
                qw_is_bf16=(query.query_weight_dtype == "bfloat16"),
                kw_is_bf16=(query.kv_weight_dtype == "bfloat16"),
                incoming_pdl=bool(pdl),
                release_dependents=bool(query.release_dependents),
                fuse_kv_rope=bool(query.fuse_kv_rope),
                split_angles=bool(query.split_angles),
                write_qbf=bool(query.write_qbf),
                write_scale_rows=bool(query.write_scale_rows),
                kv_rope_dim=int(query.kv_rope_dim),
                quantize_swa_kv=bool(query.quantize_swa_kv),
                write_kv_bf16=bool(query.write_kv_bf16),
                rows=int(query.rows),
            )
    q_weight_dtype = getattr(torch, query.query_weight_dtype)
    kv_weight_dtype = getattr(torch, query.kv_weight_dtype)
    rope_args = (
        (
            torch.float32,
            torch.float32,
            query.kv_rope_dim // 2,
            query.kv_rope_dim // 2,
            query.kv_rope_dim,
        )
        if query.kv_rope_dim > 0
        else (None, None, 0, 0, 0)
    )
    swa_args = (
        (torch.uint8, True, query.write_kv_bf16)
        if query.quantize_swa_kv
        else (None, False, query.write_kv_bf16)
    )
    with torch.cuda.device(ordinal):
        return mla_norm_mxfp8_kernel.warmup(
            torch.bfloat16,
            q_weight_dtype,
            kv_weight_dtype,
            torch.bfloat16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
            torch.uint8,
            query.query_features,
            query.kv_features,
            query.epsilon,
            query.min_amax,
            pdl,
            query.release_dependents,
            torch.float32 if query.fuse_kv_rope else torch.bfloat16,
            query.fuse_kv_rope,
            query.split_angles,
            query.write_qbf,
            query.write_scale_rows,
            *rope_args,
            *swa_args,
            grid=(query.rows, 2, 1),
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )


def _has_real_storage(tensor: torch.Tensor) -> bool:
    if (
        torch.compiler.is_dynamo_compiling()
        or not isinstance(tensor, torch.Tensor)
        or tensor.is_meta
    ):
        return False
    return not _is_fake_tensor(tensor) and not isinstance(tensor, _FunctionalTensor)


def _launch_device_context(device: torch.device, *tensors: torch.Tensor):
    if not torch.compiler.is_dynamo_compiling() and any(
        not _has_real_storage(tensor) for tensor in tensors
    ):
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    if not _has_real_storage(tensor) or tensor.numel() == 0:
        return 0, 0
    start = int(tensor.data_ptr())
    elem_size = int(tensor.element_size())
    if tensor.is_contiguous():
        return start, start + int(tensor.numel()) * elem_size
    min_offset = 0
    max_offset = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            delta = (int(size) - 1) * int(stride)
            if delta > 0:
                max_offset += delta
            else:
                min_offset += delta
    return start + min_offset * elem_size, start + (max_offset + 1) * elem_size


def _check_outputs_disjoint(
    output_spans: list[tuple[int, int, str]],
    input_spans: list[tuple[int, int, str]],
    *,
    output_message: str,
    input_message: str,
) -> None:
    nonempty_outputs = sorted(
        (start, end, name) for start, end, name in output_spans if end > start
    )
    for (_, prev_end, _), (next_start, _, _) in zip(
        nonempty_outputs, nonempty_outputs[1:]
    ):
        if next_start < prev_end:
            raise ValueError(output_message)
    for out_start, out_end, _ in nonempty_outputs:
        for in_start, in_end, _ in input_spans:
            if in_end > in_start and out_start < in_end and in_start < out_end:
                raise ValueError(input_message)


def _check_aligned_contiguous(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} device {tensor.device} differs from {device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} dtype {tensor.dtype} not in {dtypes}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} shape {tuple(tensor.shape)} differs from {shape}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if _has_real_storage(tensor) and tensor.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def _validate_kv_rope_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rows: int,
    kv_rope_dim: int,
    device: torch.device,
    output_tensors: list[torch.Tensor],
) -> tuple[int, int]:
    half_rope = kv_rope_dim // 2
    for angle in (cos, sin):
        if (
            not isinstance(angle, torch.Tensor)
            or angle.device != device
            or angle.dtype != torch.float32
            or angle.ndim != 2
            or tuple(angle.shape) != (rows, half_rope)
            or angle.stride(1) != 1
            or (_has_real_storage(angle) and angle.data_ptr() % 16)
            or (rows > 1 and (angle.stride(0) * angle.element_size()) % 16)
        ):
            raise ValueError(
                "MLA normalization KV RoPE cos/sin must be 16-byte aligned FP32 [rows, kv_rope_dim/2] tensors"
            )
        angle_start, angle_end = _tensor_byte_span(angle)
        if angle_end > angle_start:
            for output_tensor in output_tensors:
                out_start, out_end = _tensor_byte_span(output_tensor)
                if (
                    out_end > out_start
                    and angle_start < out_end
                    and out_start < angle_end
                ):
                    raise ValueError(
                        "MLA normalization KV RoPE angles must not overlap outputs"
                    )
    return int(cos.stride(0)), int(sin.stride(0))


def _validate_kv_rope_angles(
    angles: torch.Tensor,
    *,
    rows: int,
    device: torch.device,
    expected_split: bool | None = None,
) -> bool:
    if (
        not isinstance(angles, torch.Tensor)
        or angles.device != device
        or angles.dtype != torch.float32
        or not angles.is_contiguous()
        or (_has_real_storage(angles) and angles.data_ptr() % 16)
        or angles.ndim not in (2, 3)
        or int(angles.shape[0]) != rows
    ):
        raise ValueError(
            "MLA fused KV rotary expects 16-byte aligned contiguous [rows, 64] or [rows, 32, 2] FP32 angles"
        )
    if angles.ndim == 2 and int(angles.shape[1]) == 64:
        inferred_split = True
    elif angles.ndim == 3 and tuple(angles.shape[1:]) == (32, 2):
        inferred_split = False
    else:
        raise ValueError(
            "MLA fused KV rotary expects 16-byte aligned contiguous [rows, 64] or [rows, 32, 2] FP32 angles"
        )
    if expected_split is not None and bool(expected_split) != inferred_split:
        raise ValueError("MLA fused KV rotary angles shape disagrees with split_angles")
    return inferred_split


@dataclass(frozen=True)
class State:
    query: Query
    device: torch.device
    programmatic_serialization: bool
    program: object
    fused_grid: bool = _DEFAULT_FUSED_GRID

    def run(
        self,
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        *,
        angles=None,
        cos=None,
        sin=None,
        kv_swa_out=None,
    ):
        q = self.query
        from b12x.quantization import mxfp8

        values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
            q.rows, q.query_features
        )
        facts = [
            (projected, (q.rows, q.query_features + q.kv_features), torch.bfloat16),
            (qw, (q.query_features,), getattr(torch, q.query_weight_dtype)),
            (kw, (q.kv_features,), getattr(torch, q.kv_weight_dtype)),
            (values_base, values_shape, torch.float8_e4m3fn),
            (scale_mma_base, mma_shape, torch.uint8),
        ]
        output_facts = [
            (values_base, values_shape, torch.float8_e4m3fn),
            (scale_mma_base, mma_shape, torch.uint8),
        ]
        if q.write_qbf or query is not None:
            if query is None:
                raise ValueError("MLA normalization with write_qbf=True requires query")
            fact = (query, (q.rows, q.query_features), torch.bfloat16)
            facts.append(fact)
            output_facts.append(fact)
        if q.write_kv_bf16 or kv is not None:
            if kv is None:
                raise ValueError(
                    "MLA normalization with write_kv_bf16=True requires kv"
                )
            fact = (kv, (q.rows, q.kv_features), torch.bfloat16)
            facts.append(fact)
            output_facts.append(fact)
        if q.write_scale_rows or scale_rows_base is not None:
            if scale_rows_base is None:
                raise ValueError(
                    "MLA normalization with write_scale_rows=True requires scale_rows_base"
                )
            fact = (scale_rows_base, rows_shape, torch.uint8)
            facts.append(fact)
            output_facts.append(fact)
        if q.quantize_swa_kv or kv_swa_out is not None:
            if not q.quantize_swa_kv:
                raise ValueError(
                    "MLA normalization kv_swa_out requires quantize_swa_kv=True in Query"
                )
            if kv_swa_out is None:
                raise ValueError(
                    "MLA normalization with quantize_swa_kv=True requires kv_swa_out"
                )
            fact = (kv_swa_out, (q.rows, 528), torch.uint8)
            facts.append(fact)
            output_facts.append(fact)
        if q.fuse_kv_rope:
            if angles is None:
                raise ValueError(
                    "MLA normalization with fuse_kv_rope=True requires angles"
                )
            angles_shape = (q.rows, 64) if q.split_angles else (q.rows, 32, 2)
            facts.append((angles, angles_shape, torch.float32))
        elif angles is not None:
            raise ValueError("MLA normalization angles require fuse_kv_rope=True")
        for tensor, shape, dtype in facts:
            if (
                tensor.device != self.device
                or tensor.dtype != dtype
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "MLA normalization operand differs from its declared device, dtype, shape or alignment"
                )
        for position, (left, _, _) in enumerate(facts):
            for right, _, _ in facts[position + 1 :]:
                a, b = left.data_ptr(), right.data_ptr()
                if (
                    a < b + right.numel() * right.element_size()
                    and b < a + left.numel() * left.element_size()
                ):
                    raise ValueError(
                        "MLA normalization requires disjoint projected input, affine weights and outputs"
                    )
        if q.kv_rope_dim > 0:
            if cos is None or sin is None:
                raise ValueError(
                    "MLA normalization with kv_rope_dim > 0 requires cos and sin tensors"
                )
            cos_stride, sin_stride = _validate_kv_rope_cos_sin(
                cos,
                sin,
                rows=q.rows,
                kv_rope_dim=q.kv_rope_dim,
                device=self.device,
                output_tensors=[tensor for tensor, _, _ in output_facts],
            )
        else:
            if cos is not None or sin is not None:
                raise ValueError(
                    "MLA normalization cos/sin requires kv_rope_dim > 0 in Query"
                )
            cos_stride = sin_stride = 0
        with torch.cuda.device(self.device):
            if self.fused_grid:
                from ._kernels import launch_fused_mla_norm_mxfp8

                launch_fused_mla_norm_mxfp8(
                    self.program,
                    projected,
                    qw,
                    kw,
                    query,
                    kv,
                    values_base,
                    scale_rows_base,
                    scale_mma_base,
                    angles=angles if q.fuse_kv_rope else None,
                    cos=cos,
                    sin=sin,
                    kv_rope_dim=q.kv_rope_dim,
                    kv_swa_out=kv_swa_out if q.quantize_swa_kv else None,
                )
                return
            self.program[(q.rows, 2, 1)](
                projected,
                qw,
                kw,
                query if query is not None else projected,
                kv if kv is not None else projected,
                values_base,
                scale_rows_base if scale_rows_base is not None else scale_mma_base,
                scale_mma_base,
                q.query_features,
                q.kv_features,
                q.epsilon,
                q.min_amax,
                self.programmatic_serialization,
                q.release_dependents,
                angles if q.fuse_kv_rope else projected,
                q.fuse_kv_rope,
                q.split_angles,
                q.write_qbf,
                q.write_scale_rows,
                cos,
                sin,
                cos_stride,
                sin_stride,
                q.kv_rope_dim,
                kv_swa_out if q.quantize_swa_kv else None,
                q.quantize_swa_kv,
                q.write_kv_bf16,
            )


def plan(query, *, invocation=FrozenMapping(), override=None):
    if not isinstance(query, Query):
        raise TypeError("MLA normalization requires Query")
    if invocation:
        raise ValueError("MLA normalization semantics belong in Query")

    def materialize(selection, device):
        if device.ordinal is None:
            raise RuntimeError("MLA normalization requires a CUDA device")
        target = torch.device("cuda", device.ordinal)
        with torch.cuda.device(target):
            program = compile_norm(
                TUNING.encode_query(query),
                selection.config.programmatic_serialization,
                device.ordinal,
                _DEFAULT_FUSED_GRID,
            )
            load_programs(program)
        return attach_programs(
            State(
                query,
                target,
                selection.config.programmatic_serialization,
                program,
                fused_grid=_DEFAULT_FUSED_GRID,
            ),
            program,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        shared=True,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.quantization.mla_norm_mxfp8._preparation:compile_norm",
                TUNING.encode_query(query),
                config.programmatic_serialization,
                CompileJob.DEVICE_ORDINAL,
                _DEFAULT_FUSED_GRID,
            ),
        ),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=materialize,
    )


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared",
    mutates_args=("query", "kv", "values_base", "scale_rows_base", "scale_mma_base"),
)
def _execute(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute.register_fake
def _fake(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_no_qbf",
    mutates_args=("kv", "values_base", "scale_rows_base", "scale_mma_base"),
)
def _execute_no_qbf(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        None,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_no_qbf.register_fake
def _fake_no_qbf(
    projected,
    qw,
    kw,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_no_scale_rows",
    mutates_args=("query", "kv", "values_base", "scale_mma_base"),
)
def _execute_no_scale_rows(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        None,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_no_scale_rows.register_fake
def _fake_no_scale_rows(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_opt",
    mutates_args=("kv", "values_base", "scale_mma_base"),
)
def _execute_opt(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        None,
        kv,
        values_base,
        None,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_opt.register_fake
def _fake_opt(
    projected,
    qw,
    kw,
    kv,
    values_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_swa",
    mutates_args=(
        "query",
        "kv",
        "values_base",
        "scale_rows_base",
        "scale_mma_base",
        "kv_swa_out",
    ),
)
def _execute_swa(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor | None,
    kv: torch.Tensor | None,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor | None,
    scale_mma_base: torch.Tensor,
    kv_swa_out: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
        kv_swa_out=kv_swa_out,
    )


@_execute_swa.register_fake
def _fake_swa(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    kv_swa_out,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


def run(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    *,
    plan,
    angles=None,
    cos=None,
    sin=None,
    kv_swa_out=None,
):
    if kv_swa_out is not None:
        _execute_swa(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            kv_swa_out,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if query is None and scale_rows_base is None:
        _execute_opt(
            projected,
            qw,
            kw,
            kv,
            values_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if query is None:
        _execute_no_qbf(
            projected,
            qw,
            kw,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if scale_rows_base is None:
        _execute_no_scale_rows(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    _execute(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        plan.handle,
        angles,
        cos,
        sin,
    )


def run_swa_quant(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    *,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    eps: float = 1e-20,
    min_amax: float = 1e-4,
    q_features: int = 1280,
    kv_features: int = 512,
    write_qbf: bool = False,
    write_scale_rows: bool = False,
    write_kv_bf16: bool = False,
    split_angles: bool | None = None,
    kv_rope_dim: int = 0,
    out_query: torch.Tensor | None = None,
    out_kv: torch.Tensor | None = None,
    out_swa_mxfp8: torch.Tensor | None = None,
    out_encoded_bases: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """Fused Q RMSNorm+MXFP8 + KV RMSNorm+RoPE + block-32 SWA MXFP8 quantization (528 B/row)."""
    from b12x.quantization import mxfp8
    from ._kernels import mla_norm_mxfp8_kernel

    if (
        type(q_features) is not int
        or not 0 < q_features <= 2048
        or q_features % 128 != 0
    ):
        raise ValueError(
            "run_swa_quant requires q_features to be a multiple of 128 in (0, 2048]"
        )
    if type(kv_features) is not int or kv_features != 512:
        raise ValueError("run_swa_quant requires kv_features == 512")
    if (
        not isinstance(projected, torch.Tensor)
        or projected.ndim != 2
        or not projected.is_cuda
        or projected.dtype != torch.bfloat16
        or int(projected.shape[0]) <= 0
        or int(projected.shape[1]) != q_features + kv_features
    ):
        raise ValueError(
            "run_swa_quant requires CUDA BF16 projected tensor with shape "
            f"[rows>0, {q_features + kv_features}]"
        )
    if angles is not None and (cos is not None or sin is not None):
        raise ValueError("angles and cos/sin are mutually exclusive")
    if (cos is None) != (sin is None):
        raise ValueError("cos and sin must both be provided or both None")
    if cos is not None:
        if (
            not isinstance(cos, torch.Tensor)
            or not isinstance(sin, torch.Tensor)
            or cos.ndim != 2
            or sin.ndim != 2
        ):
            raise ValueError(
                "cos and sin must be 2D FP32 [rows, kv_rope_dim/2] tensors"
            )
        if kv_rope_dim == 0:
            kv_rope_dim = int(cos.shape[1]) * 2
        if type(kv_rope_dim) is not int or kv_rope_dim != 64:
            raise ValueError("kv_rope_dim must be 64 when cos and sin are provided")
    elif type(kv_rope_dim) is not int or kv_rope_dim not in (0, 64):
        raise ValueError("kv_rope_dim must be 0 or 64")
    if kv_rope_dim > 0 and cos is None:
        raise ValueError("kv_rope_dim > 0 requires cos and sin tensors")
    if angles is not None and kv_rope_dim > 0:
        raise ValueError("angles and kv_rope_dim > 0 are mutually exclusive")
    if out_query is not None and not write_qbf:
        raise ValueError("run_swa_quant out_query requires write_qbf=True")
    if out_kv is not None and not write_kv_bf16:
        raise ValueError("run_swa_quant out_kv requires write_kv_bf16=True")

    rows = int(projected.shape[0])
    device = projected.device
    projected_c = projected.contiguous()
    if _has_real_storage(projected_c) and projected_c.data_ptr() % 16:
        raise ValueError("run_swa_quant projected tensor must be 16-byte aligned")

    _check_aligned_contiguous(
        qw,
        name="qw",
        device=device,
        shape=(q_features,),
        dtypes=(torch.bfloat16, torch.float32),
    )
    _check_aligned_contiguous(
        kw,
        name="kw",
        device=device,
        shape=(kv_features,),
        dtypes=(torch.bfloat16, torch.float32),
    )

    values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
        rows, q_features
    )
    mma_nbytes = ((rows + 127) // 128) * ((q_features // 32 + 3) // 4) * 512
    input_spans: list[tuple[int, int, str]] = [
        (*_tensor_byte_span(projected), "projected"),
        (*_tensor_byte_span(qw), "qw"),
        (*_tensor_byte_span(kw), "kw"),
    ]
    if projected_c is not projected:
        input_spans.append((*_tensor_byte_span(projected_c), "projected_c"))
    output_spans: list[tuple[int, int, str]] = []

    if out_query is not None:
        _check_aligned_contiguous(
            out_query,
            name="out_query",
            device=device,
            shape=(rows, q_features),
            dtypes=(torch.bfloat16,),
        )
        query_low = out_query
        output_spans.append((*_tensor_byte_span(query_low), "out_query"))
    elif write_qbf:
        query_low = torch.empty((rows, q_features), dtype=torch.bfloat16, device=device)
        output_spans.append((*_tensor_byte_span(query_low), "out_query"))
    else:
        query_low = projected_c.narrow(0, 0, 1).narrow(1, 0, 1)

    if out_kv is not None:
        _check_aligned_contiguous(
            out_kv,
            name="out_kv",
            device=device,
            shape=(rows, kv_features),
            dtypes=(torch.bfloat16,),
        )
        kv_bf16 = out_kv
        output_spans.append((*_tensor_byte_span(kv_bf16), "out_kv"))
    elif write_kv_bf16:
        kv_bf16 = torch.empty((rows, kv_features), dtype=torch.bfloat16, device=device)
        output_spans.append((*_tensor_byte_span(kv_bf16), "out_kv"))
    else:
        kv_bf16 = projected_c

    scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
    if out_encoded_bases is not None:
        if (
            not isinstance(out_encoded_bases, (tuple, list))
            or len(out_encoded_bases) != 3
        ):
            raise ValueError(
                "run_swa_quant out_encoded_bases must be a 3-tuple (values, scale_rows, scale_mma)"
            )
        values_base, scale_rows_base, scale_mma_base = out_encoded_bases
        _check_aligned_contiguous(
            values_base,
            name="values_base",
            device=device,
            shape=values_shape,
            dtypes=(torch.float8_e4m3fn,),
        )
        if not isinstance(scale_mma_base, torch.Tensor):
            raise ValueError("scale_mma_base must be a torch.Tensor")
        if scale_mma_base.device != device:
            raise ValueError(
                f"scale_mma_base device {scale_mma_base.device} differs from {device}"
            )
        if scale_mma_base.dtype not in scale_dtypes:
            raise ValueError(
                f"scale_mma_base dtype {scale_mma_base.dtype} not in {scale_dtypes}"
            )
        if not scale_mma_base.is_contiguous():
            raise ValueError("scale_mma_base must be contiguous")
        if _has_real_storage(scale_mma_base) and scale_mma_base.data_ptr() % 16:
            raise ValueError("scale_mma_base must be 16-byte aligned")
        if tuple(scale_mma_base.shape) != mma_shape and not (
            scale_mma_base.ndim == 1 and scale_mma_base.numel() >= mma_nbytes
        ):
            raise ValueError(
                f"scale_mma_base shape {tuple(scale_mma_base.shape)} differs from {mma_shape}"
            )
        if write_scale_rows:
            if not isinstance(scale_rows_base, torch.Tensor):
                raise ValueError("scale_rows_base must be a torch.Tensor")
            valid_sr_shapes = (rows_shape, (rows, q_features // 32))
            if scale_rows_base.device != device:
                raise ValueError(
                    f"scale_rows_base device {scale_rows_base.device} differs from {device}"
                )
            if scale_rows_base.dtype not in scale_dtypes:
                raise ValueError(
                    f"scale_rows_base dtype {scale_rows_base.dtype} not in {scale_dtypes}"
                )
            if tuple(scale_rows_base.shape) not in valid_sr_shapes:
                raise ValueError(
                    f"scale_rows_base shape {tuple(scale_rows_base.shape)} not in {valid_sr_shapes}"
                )
            if not scale_rows_base.is_contiguous():
                raise ValueError("scale_rows_base must be contiguous")
            if _has_real_storage(scale_rows_base) and scale_rows_base.data_ptr() % 16:
                raise ValueError("scale_rows_base must be 16-byte aligned")
        elif scale_rows_base is not None:
            if not isinstance(scale_rows_base, torch.Tensor):
                raise ValueError("scale_rows_base must be a torch.Tensor or None")
            if scale_rows_base.device != device:
                raise ValueError(
                    f"scale_rows_base device {scale_rows_base.device} differs from {device}"
                )
            if scale_rows_base.dtype not in scale_dtypes:
                raise ValueError(
                    f"scale_rows_base dtype {scale_rows_base.dtype} not in {scale_dtypes}"
                )
    else:
        values_base = torch.empty(
            values_shape, dtype=torch.float8_e4m3fn, device=device
        )
        scale_rows_base = (
            torch.empty(rows_shape, dtype=torch.uint8, device=device)
            if write_scale_rows
            else torch.empty((1,), dtype=torch.uint8, device=device)
        )
        scale_mma_base = torch.empty(mma_shape, dtype=torch.uint8, device=device)

    output_spans.append((*_tensor_byte_span(values_base), "values_base"))
    if _has_real_storage(scale_mma_base):
        sm_start = int(scale_mma_base.data_ptr())
        output_spans.append((sm_start, sm_start + mma_nbytes, "scale_mma_base"))
    if write_scale_rows:
        assert scale_rows_base is not None
        output_spans.append((*_tensor_byte_span(scale_rows_base), "scale_rows_base"))

    if out_swa_mxfp8 is not None:
        _check_aligned_contiguous(
            out_swa_mxfp8,
            name="out_swa_mxfp8",
            device=device,
            shape=(rows, 528),
            dtypes=(torch.uint8,),
        )
        swa_mxfp8_u8 = out_swa_mxfp8
    else:
        swa_mxfp8_u8 = torch.empty((rows, 528), dtype=torch.uint8, device=device)
    output_spans.append((*_tensor_byte_span(swa_mxfp8_u8), "out_swa_mxfp8"))

    fuse_kv_rope = angles is not None
    if fuse_kv_rope:
        if not isinstance(angles, torch.Tensor):
            raise ValueError(
                "MLA fused KV rotary expects 16-byte aligned contiguous [rows, 64] or [rows, 32, 2] FP32 angles"
            )
        angles_c = angles.contiguous()
        effective_split_angles = _validate_kv_rope_angles(
            angles_c, rows=rows, device=device, expected_split=split_angles
        )
        angles_arg = angles_c
        input_spans.append((*_tensor_byte_span(angles), "angles"))
        if angles_c is not angles:
            input_spans.append((*_tensor_byte_span(angles_c), "angles_c"))
    else:
        effective_split_angles = False if split_angles is None else bool(split_angles)
        angles_arg = projected_c.narrow(0, 0, 1).narrow(1, 0, 1)

    if kv_rope_dim > 0:
        assert cos is not None and sin is not None
        cos_stride, sin_stride = _validate_kv_rope_cos_sin(
            cos,
            sin,
            rows=rows,
            kv_rope_dim=kv_rope_dim,
            device=device,
            output_tensors=[],
        )
        input_spans.append((*_tensor_byte_span(cos), "cos"))
        input_spans.append((*_tensor_byte_span(sin), "sin"))
    else:
        cos_stride = sin_stride = 0

    _check_outputs_disjoint(
        output_spans,
        input_spans,
        output_message="run_swa_quant outputs must not overlap each other",
        input_message="run_swa_quant outputs must not overlap inputs",
    )

    scale_mma_kernel = (
        scale_mma_base.view(torch.uint8)
        if scale_mma_base.dtype == torch.float8_e8m0fnu
        else scale_mma_base
    )
    if write_scale_rows:
        assert scale_rows_base is not None
        scale_rows_kernel = (
            scale_rows_base.view(torch.uint8)
            if scale_rows_base.dtype == torch.float8_e8m0fnu
            else scale_rows_base
        )
    else:
        scale_rows_kernel = scale_mma_kernel

    with _launch_device_context(device, projected_c):
        torch.library.wrap_triton(mla_norm_mxfp8_kernel)[(rows, 2, 1)](
            projected_c,
            qw,
            kw,
            query_low,
            kv_bf16,
            values_base,
            scale_rows_kernel,
            scale_mma_kernel,
            Q_FEATURES=int(q_features),
            KV_FEATURES=int(kv_features),
            EPSILON=float(eps),
            MIN_AMAX=float(min_amax),
            INCOMING_PDL=False,
            RELEASE_DEPENDENTS=False,
            ANGLES=angles_arg,
            FUSE_KV_ROPE=bool(fuse_kv_rope),
            SPLIT_ANGLES=bool(effective_split_angles),
            WRITE_QBF=bool(write_qbf),
            WRITE_SCALE_ROWS=bool(write_scale_rows),
            COS=cos,
            SIN=sin,
            COS_STRIDE=cos_stride,
            SIN_STRIDE=sin_stride,
            KV_ROPE_DIM=int(kv_rope_dim),
            KV_SWA_OUT=swa_mxfp8_u8,
            QUANTIZE_SWA_KV=True,
            WRITE_KV_BF16=bool(write_kv_bf16),
            num_warps=8,
            enable_fp_fusion=False,
        )
    encoded_bases = (values_base, scale_rows_base, scale_mma_base)
    if write_kv_bf16:
        return query_low, kv_bf16, swa_mxfp8_u8, encoded_bases
    return query_low, swa_mxfp8_u8, encoded_bases
