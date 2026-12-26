"""Declarative MXFP8 dense GEMM prologue/epilogue contracts (SwiGLU+quant, residual, Q-RoPE)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace as _dc_replace
from types import MappingProxyType

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.dense_gemm._prefill_128x256 import prefill_128x256_pdl_enabled
from b12x._lib.dense_gemm.buffers import _cached_alpha_one
from b12x._lib.dense_gemm.compile import _get_compiled_dense_gemm
from b12x._lib.dense_gemm.config import _dense_gemm_policy_for
from b12x._lib.dense_gemm.policy import (
    _select_default_dense_gemm_plan,
    _select_mxfp8_tile_k,
    _validate_mxfp8_bk64_plan,
)
from b12x._lib.intrinsics.reference import as_grouped_scale_view_mx
from b12x._lib.quant.mxfp8_rows import (
    _get_compiled_swiglu_mxfp8_rows_quant,
    swiglu_mxfp8_rows_quant_launch_options,
)
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import cuda_stream_to_int, get_active_sm_count
from b12x._lib.utils.l2 import get_l2_cache_size
from b12x._lib.utils.dtypes import get_cutlass_dtype
from b12x.preparation import (
    BackendConfig,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    ParameterSpace,
    Plan,
    TuningContract,
)
from b12x.preparation.types import custom_plan, require_prepared

from ._a16 import _stream_context as _cuda_stream_context
from ._mxfp8_tc_gemv import compile_mxfp8_tc_gemv_rope

SUPPORTS_DENSE_RESIDUAL_EPILOGUE = True
SUPPORTS_DENSE_ROPE_EPILOGUE = True
SUPPORTS_K_ALIGNMENT_64 = True
SUPPORTS_SWIGLU_QUANTIZE_ROWS = True
SUPPORTS_SWIGLU_QUANT_MTAIL_127 = True

SWIGLU_DOWN_COMPONENT = "gemm.blockscaled_swiglu_down"


def should_fuse_dense_rope(rows: int, *, head_dim: int, rope_dim: int = 64) -> bool:
    """True when fusing tail Q-RoPE into the dense GEMM epilogue is supported."""
    return (
        int(rows) >= 1
        and int(rope_dim) == 64
        and int(head_dim) >= 64
        and int(head_dim) % 64 == 0
    )


def should_pack_unpadded_k64(in_features: int, device) -> bool:
    """True when an SM12x MXFP8 weight with K % 128 == 64 should pack with k_alignment=64."""
    if int(in_features) % 64 != 0 or int(in_features) % 128 == 0:
        return False
    if device is None or getattr(device, "type", None) != "cuda":
        return True
    cc = torch.cuda.get_device_capability(device)
    return cc in ((12, 0), (12, 1))


def _stream_to_int(stream) -> int | None:
    return cuda_stream_to_int(stream)


def _validate_quantized_epilogue_inputs(
    state,
    source: torch.Tensor,
    workspace: torch.Tensor,
    *live_operands: torch.Tensor,
) -> bool:
    q = state.query
    rows = int(source.shape[0])
    src_align = 16 if q.source_aligned else 2
    if (
        state.config.mode != "quantized"
        or state.config.fuse_swiglu
        or q.recipe != "mxfp8"
        or state.offsets is None
        or "quantize" not in state.programs
        or rows <= 0
        or rows > q.num_tokens
        or source.shape[1] != q.in_features
        or source.data_ptr() % src_align != 0
        or workspace.device != source.device
        or workspace.dtype != torch.uint8
        or workspace.ndim != 1
        or not workspace.is_contiguous()
        or workspace.data_ptr() % 16 != 0
        or workspace.numel() < state.required_workspace
        or _tensors_overlap(workspace, source)
    ):
        return False
    return not any(_tensors_overlap(workspace, operand) for operand in live_operands)


def _scale_mma_view_from_physical(scale_mma_base: torch.Tensor) -> torch.Tensor:
    return scale_mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or not a.numel() or not b.numel():
        return False
    a_ptr = a.data_ptr()
    a_elem = a.element_size()
    a_min = sum((d - 1) * s for d, s in zip(a.shape, a.stride()) if s < 0)
    a_max = sum((d - 1) * s for d, s in zip(a.shape, a.stride()) if s > 0)
    a_lo = a_ptr + a_min * a_elem
    a_hi = a_ptr + (a_max + 1) * a_elem

    b_ptr = b.data_ptr()
    b_elem = b.element_size()
    b_min = sum((d - 1) * s for d, s in zip(b.shape, b.stride()) if s < 0)
    b_max = sum((d - 1) * s for d, s in zip(b.shape, b.stride()) if s > 0)
    b_lo = b_ptr + b_min * b_elem
    b_hi = b_ptr + (b_max + 1) * b_elem
    return a_lo < b_hi and b_lo < a_hi


def _angles_valid_for_dense_rope(
    angles: torch.Tensor, rows: int, rope_dim: int
) -> bool:
    return (
        angles.dtype == torch.float32
        and angles.is_contiguous()
        and (angles.numel() == 0 or angles.data_ptr() % 16 == 0)
        and angles.shape in ((rows, rope_dim), (rows, rope_dim // 2, 2))
    )


def _extract_dense_rope_target(plan: Plan):
    prepared = getattr(plan, "prepared", None) or getattr(plan, "_prepared", None)
    if prepared is None:
        return None
    state = getattr(prepared, "state", prepared)
    if state is None:
        return None
    core = getattr(state, "core", None)
    if core is not None and getattr(core, "lowering", None) is not None:
        lowering = core.lowering
        return lowering, int(lowering.m), core.device, core.alpha_one
    config = getattr(state, "config", None)
    query = getattr(state, "query", None)
    dense = getattr(state, "dense", None)
    if (
        config is not None
        and query is not None
        and dense is not None
        and getattr(config, "mode", None) == "quantized"
        and getattr(query, "recipe", None) == "mxfp8"
        and getattr(dense, "lowering", None) is not None
    ):
        return dense.lowering, int(query.num_tokens), state.device, dense.alpha_one
    return None


def _compile_dense_gemm_from_lowering(
    lowering,
    device_ordinal: int,
    *,
    has_residual: bool = False,
    rope_head_dim: int = 0,
    rope_dim: int = 0,
    rope_split: bool = False,
    rope_inverse: bool = False,
):
    extra_kwargs = {"has_residual": True} if has_residual else {}
    with torch.cuda.device(device_ordinal):
        runner = _get_compiled_dense_gemm(
            n=lowering.n,
            k=lowering.k,
            l=lowering.l,
            c_l=lowering.kernel_c_l,
            a_major="k",
            b_major="k",
            c_major="n",
            ab_dtype=get_cutlass_dtype(lowering.ab_dtype),
            sf_dtype=get_cutlass_dtype(lowering.sf_dtype),
            c_dtype=get_cutlass_dtype(lowering.c_dtype),
            alpha_dtype=get_cutlass_dtype(lowering.alpha_dtype),
            sf_vec_size=lowering.sf_vec_size,
            mma_k=lowering.mma_k,
            tile_k=lowering.tile_k,
            mma_tiler_mn=lowering.mma_tiler_mn,
            cluster_shape_mn=lowering.cluster_shape_mn,
            policy=lowering.policy,
            sm_count=lowering.sm_count,
            sm_version="sm_120",
            load_path=lowering.load_path,
            swap_ab=lowering.swap_ab,
            sfb_k_reuse=False if lowering.plain_fp8 else lowering.sfb_k_reuse,
            b_tile_major=False if lowering.plain_fp8 else lowering.b_tile_major,
            quantize_c=False,
            alpha_is_one=True if rope_head_dim else lowering.alpha_is_one,
            direct_sfa_live16=False,
            direct_m1_wo_a_inputs=False,
            plain_fp8=lowering.plain_fp8,
            block_fp8=lowering.block_fp8,
            target_occupancy_override=lowering.target_occupancy_override,
            programmatic_serialization=lowering.programmatic_serialization,
            evict_first=lowering.evict_first,
            rope_head_dim=int(rope_head_dim),
            rope_dim=int(rope_dim),
            rope_split=bool(rope_split),
            rope_inverse=bool(rope_inverse),
            device_ordinal=device_ordinal,
            **extra_kwargs,
        )
    load_programs(runner)
    return runner


@dataclass(frozen=True)
class DenseRopeRunner:
    """Prepared MXFP8 DenseGemm runner with fused tail Q-RoPE epilogue."""

    runner: object
    alpha_one: torch.Tensor
    lowering: object
    rows: int
    head_dim: int
    rope_dim: int
    rope_split: bool
    rope_inverse: bool


def dense_rope_lowering(plan: Plan):
    """Return the active DenseGemm lowering of a prepared MXFP8 plan, or None."""
    target = _extract_dense_rope_target(plan)
    return None if target is None else target[0]


def prepare_dense_rope(
    plan: Plan,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> DenseRopeRunner | None:
    """Compile a fused Q-RoPE epilogue twin for a prepared MXFP8 dense GEMM plan."""
    head_dim, rope_dim = int(head_dim), int(rope_dim)
    target = _extract_dense_rope_target(plan)
    if target is None:
        return None
    lowering, rows, device, alpha_one = target
    if (
        lowering.ab_dtype != "float8_e4m3fn"
        or lowering.sf_dtype != "float8_e8m0fnu"
        or lowering.c_dtype != "bfloat16"
        or lowering.sf_vec_size != 32
        or lowering.l != 1
        or lowering.swap_ab
        or lowering.plain_fp8
        or lowering.block_fp8
        or lowering.is_mxfp6
        or lowering.policy.split_k_slices != 1
        or lowering.mma_tiler_mn == (128, 256)
        or lowering.n % head_dim != 0
    ):
        return None
    runner = _compile_dense_gemm_from_lowering(
        lowering,
        int(device.index or 0),
        rope_head_dim=head_dim,
        rope_dim=rope_dim,
        rope_split=rope_split,
        rope_inverse=rope_inverse,
    )
    if alpha_one is None:
        alpha_one = _cached_alpha_one(device)
    return DenseRopeRunner(
        runner=runner,
        alpha_one=alpha_one,
        lowering=lowering,
        rows=rows,
        head_dim=head_dim,
        rope_dim=rope_dim,
        rope_split=bool(rope_split),
        rope_inverse=bool(rope_inverse),
    )


def run_encoded_dense_rope(
    rope_runner: DenseRopeRunner,
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    angles: torch.Tensor,
    *,
    stream=None,
) -> bool:
    """Launch a fused Q-RoPE MXFP8 DenseGemm over pre-encoded MXFP8 row bases."""
    rows, k = int(values_base.shape[0]), int(values_base.shape[1])
    n = int(weight_values.shape[0])
    if (
        output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or output.shape != (rows, n)
        or not _angles_valid_for_dense_rope(angles, rows, rope_runner.rope_dim)
    ):
        return False
    sfa = _scale_mma_view_from_physical(mma_base)
    sfb = _scale_mma_view_from_physical(weight_mma_base)
    rope_runner.runner(
        a_tensor_gpu=values_base.view(rows, k, 1),
        b_tensor_gpu=weight_values.view(n, k, 1),
        sfa_tensor_gpu=sfa,
        sfb_tensor_gpu=sfb,
        c_tensor_gpu=output.view(rows, n, 1),
        alpha_tensor_gpu=rope_runner.alpha_one,
        stream_int=_stream_to_int(stream),
        rope_cos_sin_gpu=angles,
    )
    return True


def run_quantized_dense_rope(
    rope_runner: DenseRopeRunner,
    plan: Plan,
    source: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    angles: torch.Tensor,
    *,
    stream=None,
) -> bool:
    """Quantize BF16 rows on ``stream`` and launch fused Q-RoPE MXFP8 DenseGemm."""
    rows = int(source.shape[0])
    if (
        source.ndim != 2
        or source.dtype != torch.bfloat16
        or not source.is_contiguous()
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or not _angles_valid_for_dense_rope(angles, rows, rope_runner.rope_dim)
    ):
        return False
    state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
    if not _validate_quantized_epilogue_inputs(
        state, source, workspace, weight_values, weight_scales, output, angles
    ):
        return False
    q = state.query
    import triton

    sf_start, alpha_start, _, _ = state.offsets
    stored_k = q.padded_in_features
    packed_values = workspace[: rows * stored_k].view(torch.float8_e4m3fn)
    scale_size = triton.cdiv(rows, 128) * triton.cdiv(stored_k // 32, 4) * 512
    packed_scales = workspace[sf_start : sf_start + scale_size]
    alpha = workspace[alpha_start : alpha_start + 4].view(torch.float32)
    sfa = as_grouped_scale_view_mx(packed_scales.view(1, -1), rows, stored_k)
    sfb = (
        as_grouped_scale_view_mx(weight_scales.view(1, -1), q.out_features, stored_k)
        if weight_scales.ndim != 6
        else weight_scales.view(torch.float8_e8m0fnu)
    )
    stream_int = _stream_to_int(stream)
    with torch.cuda.device(source.device), _cuda_stream_context(stream, source.device):
        state.programs["quantize"](
            source,
            packed_values,
            packed_scales,
            alpha,
            alpha,
            alpha,
            rows,
        )
        rope_runner.runner(
            a_tensor_gpu=packed_values.view(rows, stored_k, 1),
            b_tensor_gpu=weight_values.view(q.out_features, stored_k, 1),
            sfa_tensor_gpu=sfa,
            sfb_tensor_gpu=sfb,
            c_tensor_gpu=output.view(rows, q.out_features, 1),
            alpha_tensor_gpu=rope_runner.alpha_one,
            stream_int=stream_int,
            rope_cos_sin_gpu=angles,
        )
    return True


@dataclass(frozen=True)
class DenseResidualRunner:
    """Prepared MXFP8 DenseGemm runner with fused BF16 residual-addend epilogue."""

    runner: object
    alpha_one: torch.Tensor
    lowering: object
    rows: int


def prepare_dense_residual(plan: Plan) -> DenseResidualRunner | None:
    """Compile a BF16 residual-addend epilogue twin for a prepared MXFP8 dense GEMM plan."""
    target = _extract_dense_rope_target(plan)
    if target is None:
        return None
    lowering, rows, device, alpha_one = target
    if (
        lowering.ab_dtype != "float8_e4m3fn"
        or lowering.sf_dtype != "float8_e8m0fnu"
        or lowering.c_dtype != "bfloat16"
        or lowering.sf_vec_size != 32
        or lowering.l != 1
        or lowering.swap_ab
        or lowering.plain_fp8
        or lowering.block_fp8
        or lowering.is_mxfp6
        or lowering.policy.split_k_slices != 1
        or lowering.mma_tiler_mn == (128, 256)
    ):
        return None
    runner = _compile_dense_gemm_from_lowering(
        lowering,
        int(device.index or 0),
        has_residual=True,
    )
    if alpha_one is None:
        alpha_one = _cached_alpha_one(device)
    return DenseResidualRunner(
        runner=runner,
        alpha_one=alpha_one,
        lowering=lowering,
        rows=rows,
    )


def run_quantized_dense_residual(
    residual_runner: DenseResidualRunner,
    plan: Plan,
    source: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor,
    workspace: torch.Tensor,
    *,
    stream=None,
) -> bool:
    """Quantize BF16 rows and launch DenseGemm with BF16 residual epilogue (supports output == residual)."""
    rows = int(source.shape[0])
    if (
        source.ndim != 2
        or source.dtype != torch.bfloat16
        or not source.is_contiguous()
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or not _can_fuse_residual(residual, output)
        or (residual.numel() > 0 and residual.data_ptr() % 16 != 0)
    ):
        return False
    state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
    if not _validate_quantized_epilogue_inputs(
        state, source, workspace, weight_values, weight_scales, output, residual
    ):
        return False
    q = state.query
    import triton

    sf_start, alpha_start, _, _ = state.offsets
    stored_k = q.padded_in_features
    packed_values = workspace[: rows * stored_k].view(torch.float8_e4m3fn)
    scale_size = triton.cdiv(rows, 128) * triton.cdiv(stored_k // 32, 4) * 512
    packed_scales = workspace[sf_start : sf_start + scale_size]
    alpha = workspace[alpha_start : alpha_start + 4].view(torch.float32)
    sfa = as_grouped_scale_view_mx(packed_scales.view(1, -1), rows, stored_k)
    sfb = (
        as_grouped_scale_view_mx(weight_scales.view(1, -1), q.out_features, stored_k)
        if weight_scales.ndim != 6
        else weight_scales.view(torch.float8_e8m0fnu)
    )
    stream_int = _stream_to_int(stream)
    with torch.cuda.device(source.device), _cuda_stream_context(stream, source.device):
        state.programs["quantize"](
            source,
            packed_values,
            packed_scales,
            alpha,
            alpha,
            alpha,
            rows,
        )
        residual_runner.runner(
            a_tensor_gpu=packed_values.view(rows, stored_k, 1),
            b_tensor_gpu=weight_values.view(q.out_features, stored_k, 1),
            sfa_tensor_gpu=sfa,
            sfb_tensor_gpu=sfb,
            c_tensor_gpu=output.view(rows, q.out_features, 1),
            alpha_tensor_gpu=residual_runner.alpha_one,
            stream_int=stream_int,
            residual_gpu=residual.view(rows, q.out_features, 1),
        )
    return True


@dataclass(frozen=True)
class TcGemvRopeRunner:
    """Prepared MXFP8 A16 TC-GEMV runner with fused Q-RoPE epilogue."""

    runner: object
    tc_flags: object
    head_dim: int
    rope_dim: int
    tc_flags_bytes: int = 0


def prepare_tc_gemv_rope(
    plan: Plan,
    *,
    head_dim: int,
    rope_dim: int = 64,
    flags: torch.Tensor | None = None,
    rhs_prefetch_ready: bool | None = None,
) -> TcGemvRopeRunner | None:
    """Compile a fused-RoPE MXFP8 TC-GEMV runner if ``plan`` selected ``tc_gemv``.

    When ``rhs_prefetch_ready`` is ``None``, inherits ``plan.query.rhs_prefetch_ready``
    (default ``False``). Set ``rhs_prefetch_ready=True`` only when RHS weights and
    scales are ready before a dependent launch and remain unchanged until completion.
    """
    if rhs_prefetch_ready is not None and type(rhs_prefetch_ready) is not bool:
        raise TypeError("RHS prefetch readiness must be a boolean or None")
    prepared = getattr(plan, "prepared", None) or getattr(plan, "_prepared", None)
    if prepared is None:
        return None
    state = getattr(prepared, "state", prepared)
    if state is None:
        return None
    config = getattr(state, "config", None)
    query = getattr(state, "query", None)
    if (
        config is None
        or query is None
        or config.mode != "a16"
        or getattr(config, "a16_backend", None) != "tc_gemv"
        or getattr(query, "recipe", None) != "mxfp8"
    ):
        return None
    head_dim, rope_dim = int(head_dim), int(rope_dim)
    if head_dim < 128 or (head_dim & (head_dim - 1)) != 0 or rope_dim != 64:
        return None
    if rhs_prefetch_ready is None:
        query_rhs = getattr(query, "rhs_prefetch_ready", False)
        if type(query_rhs) is not bool:
            raise TypeError("RHS prefetch readiness must be a boolean")
        resolved_rhs_prefetch = query_rhs
    else:
        resolved_rhs_prefetch = rhs_prefetch_ready
    device = state.device
    if flags is not None and flags.device != device:
        raise ValueError("packed flags must reside on the prepared device")
    runner = compile_mxfp8_tc_gemv_rope(
        int(device.index or 0),
        query.out_features,
        query.in_features,
        query.padded_in_features,
        query.num_tokens,
        config.split_k,
        config.mma_warps or 8,
        config.tile_n or 16,
        head_dim=head_dim,
        rope_dim=rope_dim,
        rhs_prefetch_ready=resolved_rhs_prefetch,
        use_dsmem=config.tc_gemv_dsmem,
    )
    load_programs(runner)
    tc_flags = None
    tc_flags_bytes = 0
    if config.split_k > 1 and not getattr(runner, "use_dsmem", False):
        from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
        from ._mxfp8_tc_gemv import (
            mxfp8_tc_gemv_flags_bytes,
            mxfp8_tc_gemv_persistent_flags_enabled,
        )

        if mxfp8_tc_gemv_persistent_flags_enabled():
            tc_flags_bytes = max(
                128,
                align_up(
                    mxfp8_tc_gemv_flags_bytes(
                        query.out_features, config.split_k, config.tile_n or 16
                    ),
                    SCRATCH_ALIGN_BYTES,
                ),
            )
        if flags is not None:
            if tc_flags_bytes > 0:
                if flags.dtype != torch.uint32 or not flags.is_contiguous():
                    raise ValueError("packed flags must be a contiguous uint32 tensor")
                actual_bytes = flags.numel() * flags.element_size()
                if actual_bytes < tc_flags_bytes:
                    raise ValueError(
                        f"split_k > 1 requires at least {tc_flags_bytes} flag bytes, "
                        f"got {actual_bytes}"
                    )
            tc_flags = flags
    return TcGemvRopeRunner(
        runner=runner,
        tc_flags=tc_flags,
        head_dim=head_dim,
        rope_dim=rope_dim,
        tc_flags_bytes=tc_flags_bytes,
    )


def run_tc_gemv_rope(
    tc_runner: TcGemvRopeRunner,
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    output: torch.Tensor,
    angles: torch.Tensor,
    workspace: torch.Tensor | None,
    *,
    flags: torch.Tensor | None = None,
    stream=None,
) -> None:
    """Launch a fused-RoPE MXFP8 A16 TC-GEMV runner."""
    tc_runner.runner(
        source,
        values,
        scales,
        output,
        angles,
        workspace if workspace is not None and workspace.numel() > 0 else None,
        tc_runner.tc_flags if flags is None else flags,
        _stream_to_int(stream),
    )


_SWIGLU_DOWN_TACTIC_SPECS: dict[str, tuple[tuple[int, int], int]] = {
    "cutedsl_128x128_k128": ((128, 128), 128),
    "cutedsl_128x128_k64": ((128, 128), 64),
    "cutedsl_128x128_k64_raster": ((128, 128), 64),
    "cutedsl_128x256_k64": ((128, 256), 64),
    "cutedsl_128x256_k64_raster": ((128, 256), 64),
    "cutedsl_128x256_k64_raster_dp": ((128, 256), 64),
    "cutedsl_128x64_k128": ((128, 64), 128),
    "cutedsl_64x128_k128": ((64, 128), 128),
}
_SWIGLU_DOWN_RASTER_TACTICS: frozenset[str] = frozenset(
    {
        "cutedsl_128x128_k64_raster",
        "cutedsl_128x256_k64_raster",
        "cutedsl_128x256_k64_raster_dp",
    }
)
_SWIGLU_DOWN_DP_TACTICS: frozenset[str] = frozenset({"cutedsl_128x256_k64_raster_dp"})
_SWIGLU_DOWN_ALL_TACTICS: tuple[str, ...] = (
    "cutedsl",
    *_SWIGLU_DOWN_TACTIC_SPECS.keys(),
)


def _swiglu_down_uses_128x256(
    rows: int,
    out_features: int,
    padded_k: int,
    sm_count: int,
    tactic: str,
) -> bool:
    spec = _SWIGLU_DOWN_TACTIC_SPECS.get(tactic)
    if spec is not None:
        return spec[0] == (128, 256)
    if tactic != "cutedsl":
        return False
    default_plan = _select_default_dense_gemm_plan(
        int(rows),
        int(out_features),
        int(padded_k),
        int(sm_count),
        is_mxfp8=True,
        expected_m=int(rows),
    )
    return default_plan.mma_tiler_mn == (128, 256) and not default_plan.swap_ab


def swiglu_down_streamk_bytes(
    rows: int,
    out_features: int,
    padded_k: int,
    sm_count: int,
    tactic: str = "cutedsl_128x256_k64",
) -> int:
    """Return extra Stream-K workspace bytes required when ``tactic`` uses 128x256."""
    if tactic in _SWIGLU_DOWN_DP_TACTICS or not _swiglu_down_uses_128x256(
        rows, out_features, padded_k, sm_count, tactic
    ):
        return 0
    try:
        from ..._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
        from ..._lib.dense_gemm.config import _prefill_128x256_streamk_enabled
    except ImportError:
        return 0
    if not _prefill_128x256_streamk_enabled():
        return 0
    return int(
        streamk_required_bytes(
            int(rows), int(out_features), 1, int(padded_k), int(sm_count)
        )
    )


def _resolve_swiglu_down_policy(
    rows: int,
    out_features: int,
    padded_k: int,
    sm_count: int,
    *,
    tactic: str = "cutedsl",
    l2_cache_bytes: int | None = None,
):
    import cutlass

    default_plan = _select_default_dense_gemm_plan(
        rows,
        out_features,
        padded_k,
        sm_count,
        is_mxfp8=True,
        expected_m=rows,
        l2_cache_bytes=l2_cache_bytes,
    )
    if tactic in _SWIGLU_DOWN_TACTIC_SPECS:
        tiler_mn, tile_k = _SWIGLU_DOWN_TACTIC_SPECS[tactic]
        default_plan = _dc_replace(default_plan, mma_tiler_mn=tiler_mn, swap_ab=False)
    else:
        tile_k = _select_mxfp8_tile_k(
            rows,
            out_features,
            padded_k,
            rows,
            sm_count,
            l2_cache_bytes=l2_cache_bytes,
        )
        if default_plan.mma_tiler_mn[0] != 128 and padded_k % 128 == 0:
            tile_k = 128
    _validate_mxfp8_bk64_plan(
        tile_k,
        default_plan.mma_tiler_mn,
        default_plan.swap_ab,
        allow_short_m=(padded_k % 128 != 0),
    )
    prefill_mxfp8 = rows >= 512
    policy = _dense_gemm_policy_for(
        m=rows,
        n=out_features,
        k=padded_k,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=default_plan.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=tile_k,
        expected_m=rows,
        generalize_mxfp8_split_k=prefill_mxfp8,
        allow_bf16_atomic_reduction=False,
        l2_cache_bytes=l2_cache_bytes,
    )
    if prefill_mxfp8 and policy.split_k_slices != 1:
        policy = _dc_replace(policy, split_k_slices=1)
    if tactic in _SWIGLU_DOWN_RASTER_TACTICS or (
        rows >= 8192 and policy.large_m_unroll
    ):
        policy = _dc_replace(policy, preserve_raster=True)
    return default_plan, tile_k, policy


def _swiglu_down_tactics(query: "SwiGLUDownQuery") -> tuple[str, ...]:
    tactics = ["cutedsl"]
    if query.rows < 256:
        return tuple(tactics)
    allow_128x256 = query.rows >= 512 and query.padded_k % 128 == 0
    allow_raster = query.rows >= 512 and query.padded_k % 128 == 0
    for name, (tiler_mn, tile_k) in _SWIGLU_DOWN_TACTIC_SPECS.items():
        if tile_k == 128 and query.padded_k % 128 != 0:
            continue
        if tile_k == 64 and tiler_mn[0] != 128:
            continue
        if tiler_mn == (128, 256) and not allow_128x256:
            continue
        if name in _SWIGLU_DOWN_RASTER_TACTICS and not allow_raster:
            continue
        tactics.append(name)
    return tuple(tactics)


def supports_swiglu_down_policy(
    rows: int,
    out_features: int,
    padded_k: int,
    *,
    device: torch.device | None = None,
    sm_count: int | None = None,
) -> bool:
    """Return True when SM12x MXFP8 SwiGLU+down selects a single-split-K dense plan."""
    if sm_count is None:
        if device is not None and device.type == "cuda":
            sm_count = int(get_active_sm_count(device))
        else:
            sm_count = 170
    l2_cache_bytes = (
        get_l2_cache_size(device) if getattr(device, "type", None) == "cuda" else None
    )
    try:
        _, _, policy = _resolve_swiglu_down_policy(
            int(rows),
            int(out_features),
            int(padded_k),
            int(sm_count),
            l2_cache_bytes=l2_cache_bytes,
        )
    except ValueError:
        return False
    return policy.split_k_slices == 1


@dataclass(frozen=True)
class SwiGLUDownQuery:
    rows: int
    width: int
    padded_k: int
    out_features: int
    limit_finite: bool
    limit: float
    round_silu: bool
    clamp_after_silu: bool
    swiglu_alpha: float
    swiglu_beta: float
    residual_capable: bool
    write_scale_rows: bool = True


FusedSwiGLUDownQuery = SwiGLUDownQuery


def _validate_swiglu_down_query(query, _device) -> None:
    if not isinstance(query, SwiGLUDownQuery):
        raise TypeError("SwiGLUDown plan requires SwiGLUDownQuery")
    if type(query.write_scale_rows) is not bool:
        raise TypeError("SwiGLUDownQuery.write_scale_rows must be a bool")


def _is_sm121(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        cap = getattr(getattr(device, "identity", None), "compute_capability", None)
    return cap == (12, 1)


def _default_swiglu_down_config(query: SwiGLUDownQuery, device=None) -> BackendConfig:
    if (
        _is_sm121(device)
        and not query.residual_capable
        and 1536 <= query.rows <= 8192
        and 12288 <= query.padded_k <= 24576
        and 2048 <= query.out_features <= 8192
        and query.padded_k % 128 == 0
    ):
        # On SM121 (48 SMs, 24 MiB L2, 273 GB/s LPDDR5X), large non-residual
        # dense MLP down-projections (12288 <= padded_k <= 24576,
        # 2048 <= out_features <= 8192, 1536 <= rows <= 8192) exceed L2
        # capacity and reload activations under the default 64x128/128x128
        # plans. Selecting the data-parallel rasterized 128x256 BK64 tactic
        # halves A-tile reloads across N with 0 B Stream-K scratch, avoiding
        # LPDDR5X partial-write regressions on high-remainder 48-SM tile grids.
        # Keep residual_capable=True on "cutedsl" so compile_swiglu_down
        # builds fused dense_residual and preserves in-place output/residual
        # aliasing.
        return BackendConfig(backend="cutedsl_128x256_k64_raster_dp")
    return BackendConfig(backend="cutedsl")


def _validate_swiglu_down_config(query, config, _device) -> None:
    if not isinstance(
        config, BackendConfig
    ) or config.backend not in _swiglu_down_tactics(query):
        raise ValueError(f"invalid SwiGLUDown tactic {config!r}")


SWIGLU_DOWN_CONTRACT = TuningContract(
    component_id=SWIGLU_DOWN_COMPONENT,
    query_schema_version=3,
    config_schema_version=2,
    query_fields=frozenset(f.name for f in fields(SwiGLUDownQuery)),
    config_fields=frozenset(("backend",)),
    encode_query=lambda query: {f.name: getattr(query, f.name) for f in fields(query)},
    encode_config=asdict,
    decode_config=lambda payload: BackendConfig(**dict(payload)),
    default_config=_default_swiglu_down_config,
    validate_query=_validate_swiglu_down_query,
    validate_config=_validate_swiglu_down_config,
    candidate_contract_version=3,
    knobs=(
        Knob(
            name="backend",
            values=_SWIGLU_DOWN_ALL_TACTICS,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=lambda query, _device: ParameterSpace.create(
        SWIGLU_DOWN_CONTRACT.knobs,
        values={"backend": _swiglu_down_tactics(query)},
    ),
    materialize=lambda _query, _device, choice: BackendConfig(
        backend=str(choice["backend"])
    ),
)


def _can_fuse_residual(residual: torch.Tensor, output: torch.Tensor) -> bool:
    return (
        residual.is_contiguous()
        and residual.dtype == output.dtype
        and residual.shape == output.shape
        and residual.device == output.device
    )


def _is_exact_inplace_alias(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a`` and ``b`` map every logical index to the exact same bytes."""
    return (
        a.is_contiguous()
        and b.is_contiguous()
        and a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.data_ptr() == b.data_ptr()
    )


def _contiguous_overlaps_row_strided_2d(
    contig_span: tuple[int, int], strided: torch.Tensor
) -> bool | None:
    """Exact byte overlap between a contiguous span and a positive row-strided 2D view."""
    if (
        strided.ndim != 2
        or strided.shape[0] <= 1
        or strided.stride(1) != 1
        or strided.stride(0) <= strided.shape[1]
    ):
        return None
    elem = strided.element_size()
    row_bytes = strided.shape[1] * elem
    step = strided.stride(0) * elem
    base = strided.data_ptr()
    c_start, c_end = contig_span
    first_row = max(0, (c_start - row_bytes - base) // step + 1)
    last_row = min(strided.shape[0] - 1, (c_end - 1 - base) // step)
    return first_row <= last_row


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if a is b:
        return True

    def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
        min_off = 0
        max_off = 0
        for size, stride in zip(tensor.shape, tensor.stride()):
            if size > 1:
                delta = (size - 1) * stride
                if delta < 0:
                    min_off += delta
                else:
                    max_off += delta
        elem = tensor.element_size()
        ptr = tensor.data_ptr()
        return ptr + min_off * elem, ptr + (max_off + 1) * elem

    a_span = _byte_span(a)
    b_span = _byte_span(b)
    if not (a_span[0] < b_span[1] and b_span[0] < a_span[1]):
        return False
    if a.is_contiguous():
        exact = _contiguous_overlaps_row_strided_2d(a_span, b)
        if exact is not None:
            return exact
    if b.is_contiguous():
        exact = _contiguous_overlaps_row_strided_2d(b_span, a)
        if exact is not None:
            return exact
    # For general non-contiguous views whose bounding byte spans intersect,
    # reject conservatively rather than risking a data race.
    return True


@dataclass(frozen=True)
class SwiGLUDownState:
    query: SwiGLUDownQuery
    device: torch.device
    swiglu_quant: object
    dense: object
    dense_residual: object | None
    alpha_one: torch.Tensor
    writes_scale_rows: bool | None = None
    uses_128x256: bool = False

    def run(
        self,
        gate_up: torch.Tensor,
        values: torch.Tensor,
        scale_rows: torch.Tensor | None,
        scale_mma: torch.Tensor,
        weight_values: torch.Tensor,
        weight_mma_base: torch.Tensor,
        output: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        stream=None,
        streamk_workspace: torch.Tensor | None = None,
    ) -> None:
        if not output.is_contiguous():
            raise ValueError("SwiGLUDownState.run requires a contiguous output tensor")
        rows = int(gate_up.shape[0])
        k = self.query.padded_k
        n = self.query.out_features
        sfa = _scale_mma_view_from_physical(scale_mma)
        sfb = _scale_mma_view_from_physical(weight_mma_base)
        stream_int = _stream_to_int(stream)
        write_scale_rows = (
            bool(self.query.write_scale_rows)
            if self.writes_scale_rows is None
            else bool(self.writes_scale_rows)
        )
        if write_scale_rows:
            if scale_rows is None:
                raise ValueError("scale_rows is required when write_scale_rows=True")
            expected_scale_cols = k // 32
            if scale_rows.numel() != rows * expected_scale_cols:
                raise ValueError(
                    f"scale_rows must have {rows * expected_scale_cols} elements "
                    f"when write_scale_rows=True, got shape {tuple(scale_rows.shape)}"
                )
            scale_rows_arg = scale_rows.view(rows, expected_scale_cols)
        else:
            # Kernel does not write scale_rows; pass scale_mma as an aligned
            # dummy buffer when omitted or a (1, 1) placeholder is supplied.
            scale_rows_arg = (
                scale_mma
                if scale_rows is None or scale_rows.shape == (1, 1)
                else scale_rows
            )
        can_fuse_residual = (
            residual is not None
            and self.dense_residual is not None
            and _can_fuse_residual(residual, output)
        )
        if residual is not None and _tensors_overlap(output, residual):
            if not _is_exact_inplace_alias(residual, output):
                raise ValueError(
                    "SwiGLUDown overlapping output and residual buffers must either "
                    "be disjoint or exact element-for-element in-place aliases"
                )
            if not can_fuse_residual:
                raise ValueError(
                    "SwiGLUDown in-place residual requires a fused dense_residual "
                    "kernel; pass a distinct output buffer or a non-128x256 backend"
                )
        dense_sk_kwargs = (
            {"streamk_workspace_gpu": streamk_workspace}
            if (self.uses_128x256 and streamk_workspace is not None)
            else {}
        )
        with _cuda_stream_context(stream, gate_up.device):
            self.swiglu_quant(
                gate_up,
                values,
                scale_rows_arg,
                scale_mma.view(-1),
            )
            if residual is not None:
                if not can_fuse_residual:
                    self.dense(
                        a_tensor_gpu=values.view(rows, k, 1),
                        b_tensor_gpu=weight_values.view(n, k, 1),
                        sfa_tensor_gpu=sfa,
                        sfb_tensor_gpu=sfb,
                        c_tensor_gpu=output.view(rows, n, 1),
                        alpha_tensor_gpu=self.alpha_one,
                        stream_int=stream_int,
                        **dense_sk_kwargs,
                    )
                    output.add_(residual)
                    return
                self.dense_residual(
                    a_tensor_gpu=values.view(rows, k, 1),
                    b_tensor_gpu=weight_values.view(n, k, 1),
                    sfa_tensor_gpu=sfa,
                    sfb_tensor_gpu=sfb,
                    c_tensor_gpu=output.view(rows, n, 1),
                    alpha_tensor_gpu=self.alpha_one,
                    stream_int=stream_int,
                    residual_gpu=residual.view(rows, n, 1),
                )
                return
            self.dense(
                a_tensor_gpu=values.view(rows, k, 1),
                b_tensor_gpu=weight_values.view(n, k, 1),
                sfa_tensor_gpu=sfa,
                sfb_tensor_gpu=sfb,
                c_tensor_gpu=output.view(rows, n, 1),
                alpha_tensor_gpu=self.alpha_one,
                stream_int=stream_int,
                **dense_sk_kwargs,
            )


def _swiglu_down_pdl_context_key(
    query_payload: dict[str, object],
    device_ordinal: int,
    sm_count: int,
    tactic: str = "cutedsl",
) -> tuple[bool]:
    del query_payload, sm_count, tactic
    return (prefill_128x256_pdl_enabled(int(device_ordinal)),)


@program_cache(scope="preparation", context_key=_swiglu_down_pdl_context_key)
def compile_swiglu_down(
    query_payload: dict[str, object],
    device_ordinal: int,
    sm_count: int,
    tactic: str = "cutedsl",
) -> Mapping[str, object]:
    """Compile SwiGLU+MXFP8 quantizer and DenseGemm programs for one fused down plan."""
    import cutlass

    query = SwiGLUDownQuery(**dict(query_payload))
    ordinal = int(device_ordinal)
    sm_count = int(sm_count)
    l2_cache_bytes = get_l2_cache_size(ordinal)
    default_plan, tile_k, policy = _resolve_swiglu_down_policy(
        query.rows,
        query.out_features,
        query.padded_k,
        sm_count,
        tactic=tactic,
        l2_cache_bytes=l2_cache_bytes,
    )
    if policy.split_k_slices != 1:
        raise ValueError(
            "fused SwiGLU+MXFP8 down projection requires split_k_slices == 1, "
            f"got {policy.split_k_slices}"
        )
    subgroup_width, threads = swiglu_mxfp8_rows_quant_launch_options(query.rows)
    limit = float(query.limit) if query.limit_finite else float("inf")
    with torch.cuda.device(ordinal):
        swiglu_quant = _get_compiled_swiglu_mxfp8_rows_quant(
            query.width,
            query.padded_k,
            subgroup_width,
            threads,
            limit,
            query.round_silu,
            query.clamp_after_silu,
            query.swiglu_alpha,
            query.swiglu_beta,
            0.0,
            False,
            write_scale_rows=bool(query.write_scale_rows),
            device_ordinal=ordinal,
            sm_count=sm_count,
        )
        common = {
            "n": query.out_features,
            "k": query.padded_k,
            "l": 1,
            "c_l": 1,
            "a_major": "k",
            "b_major": "k",
            "c_major": "n",
            "ab_dtype": cutlass.Float8E4M3FN,
            "sf_dtype": cutlass.Float8E8M0FNU,
            "c_dtype": cutlass.BFloat16,
            "alpha_dtype": cutlass.Float32,
            "sf_vec_size": 32,
            "mma_k": 32,
            "tile_k": tile_k,
            "mma_tiler_mn": default_plan.mma_tiler_mn,
            "cluster_shape_mn": (1, 1),
            "policy": policy,
            "sm_count": sm_count,
            "sm_version": "sm_120",
            "load_path": default_plan.load_path,
            "swap_ab": default_plan.swap_ab,
            "sfb_k_reuse": False,
            "b_tile_major": False,
            "alpha_is_one": True,
            "device_ordinal": ordinal,
            "prefill_streamk": False if tactic in _SWIGLU_DOWN_DP_TACTICS else None,
            "l2_cache_bytes": (
                l2_cache_bytes if default_plan.mma_tiler_mn == (128, 256) else None
            ),
        }
        if common["prefill_streamk"] is None and default_plan.mma_tiler_mn == (
            128,
            256,
        ):
            from b12x._lib.dense_gemm._prefill_128x256 import (
                streamk_should_auto_enable,
            )
            from b12x._lib.dense_gemm.config import _prefill_128x256_streamk_enabled

            common["prefill_streamk"] = (
                _prefill_128x256_streamk_enabled()
                and streamk_should_auto_enable(
                    query.rows,
                    query.out_features,
                    1,
                    query.padded_k,
                    sm_count,
                    tile_m=default_plan.mma_tiler_mn[0],
                    tile_n=default_plan.mma_tiler_mn[1],
                )
            )
        dense = _get_compiled_dense_gemm(**common)
        dense_residual = None
        if (
            query.residual_capable
            and not default_plan.swap_ab
            and default_plan.mma_tiler_mn != (128, 256)
            and policy.split_k_slices == 1
        ):
            dense_residual = _get_compiled_dense_gemm(**common, has_residual=True)
    programs: dict[str, object] = {
        "swiglu_quant": swiglu_quant,
        "dense": dense,
    }
    if dense_residual is not None:
        programs["dense_residual"] = dense_residual
    return MappingProxyType(programs)


def plan_swiglu_down(
    query: SwiGLUDownQuery,
    *,
    device: torch.device,
    scratch_bytes: int = 0,
) -> Plan:
    """Declare a first-class PreparationSession plan for fused SwiGLU+MXFP8 down GEMM."""
    payload = SWIGLU_DOWN_CONTRACT.encode_query(query)

    def compile_jobs(config, detected_device):
        tactic = "cutedsl" if config is None else config.backend
        return (
            CompileJob.create(
                "b12x.gemm.blockscaled._epilogues:compile_swiglu_down",
                payload,
                CompileJob.DEVICE_ORDINAL,
                detected_device.identity.sm_count,
                tactic,
            ),
        )

    def materialize(selection, detected_device):
        ordinal = int(detected_device.ordinal)
        sm_count = int(detected_device.identity.sm_count)
        tactic = "cutedsl" if selection.config is None else selection.config.backend
        programs = compile_swiglu_down(payload, ordinal, sm_count, tactic)
        swiglu_quant = programs["swiglu_quant"]
        dense = programs["dense"]
        dense_residual = programs.get("dense_residual")
        uses_128x256 = _swiglu_down_uses_128x256(
            query.rows, query.out_features, query.padded_k, sm_count, tactic
        )
        cuda_device = torch.device("cuda", ordinal)
        with torch.cuda.device(ordinal):
            alpha_one = _cached_alpha_one(cuda_device)
        load_programs(swiglu_quant)
        load_programs(dense)
        if dense_residual is not None:
            load_programs(dense_residual)
        state = SwiGLUDownState(
            query=query,
            device=cuda_device,
            swiglu_quant=swiglu_quant,
            dense=dense,
            dense_residual=dense_residual,
            alpha_one=alpha_one,
            writes_scale_rows=bool(query.write_scale_rows),
            uses_128x256=uses_128x256,
        )
        carriers = (
            (swiglu_quant, dense)
            if dense_residual is None
            else (swiglu_quant, dense, dense_residual)
        )
        return attach_programs(state, *carriers)

    def memory_requirements(config, detected_device):
        identity = getattr(detected_device, "identity", None)
        if identity is not None and getattr(identity, "sm_count", None) is not None:
            sm_count = int(identity.sm_count)
        elif torch.cuda.is_available():
            sm_count = int(
                get_active_sm_count(torch.device("cuda", detected_device.ordinal))
            )
        else:
            sm_count = 170
        extra = swiglu_down_streamk_bytes(
            query.rows,
            query.out_features,
            query.padded_k,
            sm_count,
            str(getattr(config, "backend", "cutedsl")),
        )
        total = int(scratch_bytes) + extra
        if total <= 0:
            return MemoryRequirements()
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    SWIGLU_DOWN_COMPONENT,
                    nbytes=total,
                    device=torch.device("cuda", detected_device.ordinal),
                ),
            )
        )

    return custom_plan(
        contract=SWIGLU_DOWN_CONTRACT,
        query=query,
        device=device,
        compile_jobs=compile_jobs,
        memory_requirements=memory_requirements,
        materialize=materialize,
    )


def run_swiglu_down(
    plan: Plan,
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor | None,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    stream=None,
    streamk_workspace: torch.Tensor | None = None,
) -> None:
    """Execute a prepared fused SwiGLU+MXFP8 down plan."""
    state = require_prepared(
        plan,
        SWIGLU_DOWN_COMPONENT,
        gate_up.device if gate_up.device.type == "cuda" else None,
    )
    if stream is None and gate_up.device.type == "cuda":
        stream = torch.cuda.current_stream(gate_up.device)
    state.run(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        residual=residual,
        stream=stream,
        streamk_workspace=streamk_workspace,
    )
