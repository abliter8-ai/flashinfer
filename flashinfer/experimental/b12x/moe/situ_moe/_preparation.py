# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared lifecycle for SM120/SM121 fused route-weighted SiTU MoE."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import (
    ScratchBufferSpec,
    require_disjoint,
    scratch_buffer_spec,
    scratch_tensor,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._scales import (
    PreparedCsfScales,
    PreparedMxfp8Scale,
    _validate_packed_aligned,
)
from ._tuning import (
    TUNING,
    SituMoeConfig,
    SituMoeQuery,
    use_small_prefill_build_tasks,
    validate_config,
    validate_query,
)
from .api import Binding, Caps

_COMPILE_VERSION = 6

_NVFP4_WEIGHT_DTYPES = tuple(
    d for d in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None)) if d is not None
)
_NVFP4_SCALE_DTYPES = tuple(
    d for d in (torch.uint8, getattr(torch, "float8_e4m3fn", None)) if d is not None
)
_MXFP8_WEIGHT_DTYPES = tuple(
    d for d in (torch.uint8, getattr(torch, "float8_e4m3fn", None)) if d is not None
)


def _fake_operand(dtype, rank: int, align: int):
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor

    shape = tuple(cute.sym_int(32) for _ in range(rank))
    strides = tuple(1 if i == rank - 1 else cute.sym_int(64) for i in range(rank))
    return make_fake_tensor(dtype, shape, strides, assumed_align=align)


def _kernel_operand(tensor: torch.Tensor, dtype, align: int):
    from cutlass.cute.runtime import from_dlpack

    if not tensor.is_contiguous():
        raise ValueError(
            f"situ_moe operands must be contiguous, got shape={tuple(tensor.shape)}, stride={tensor.stride()}"
        )
    if tensor.numel() and (tensor.data_ptr() % align) != 0:
        raise ValueError(
            f"situ_moe operand pointer {hex(tensor.data_ptr())} is not {align}-byte aligned"
        )
    converted = from_dlpack(tensor, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def _situ_pdl_default(config: SituMoeConfig | None) -> bool:
    if config is None:
        return True
    return bool(config.use_decode_kernel or config.prefill_tile_m <= 32)


def _situ_pdl_enabled(
    device: int | torch.device | str | None,
    config: SituMoeConfig | None = None,
) -> bool:
    return sm120_consumer_pdl_enabled(
        device,
        env_var="B12X_SITU_MOE_PDL",
        default=_situ_pdl_default(config),
    )


def _compile_key(
    query: SituMoeQuery, config: SituMoeConfig, *, use_pdl: bool = False
) -> tuple:
    fields = {**TUNING.encode_query(query), **config.to_dict(), "use_pdl": int(use_pdl)}
    excluded = {"sm_count", "autotune_effort"}
    if config.use_decode_kernel:
        excluded.add("prefill_tile_m")
    else:
        excluded.add("max_tokens")
    return tuple(sorted((k, v) for k, v in fields.items() if k not in excluded))


@program_cache(scope="preparation")
def compile_situ_moe(query_payload, config_payload, ordinal, use_pdl: bool = False):
    import cutlass

    from b12x._lib.utils.device import current_cuda_stream

    from ._decode_mxfp8 import SituDecodeFC1MXFP8Kernel, SituDecodeFC2MXFP8Kernel
    from ._decode_nvfp4 import SituDecodeFC1NVFP4Kernel, SituDecodeFC2NVFP4Kernel
    from ._prefill import (
        SituPrefillBuildTasksKernel,
        SituPrefillMXFP8Kernel,
        SituPrefillNVFP4Kernel,
        SituPrefillRouteClearKernel,
        SituPrefillRoutePackKernel,
        SituSmallPrefillBuildTasksKernel,
    )
    from ._quant import (
        SituInputQuantMXFP8Kernel,
        SituInputQuantNVFP4Kernel,
        SituRouteSumKernel,
        SituSmallRoutePackKernel,
    )

    query = SituMoeQuery(**dict(query_payload))
    config = SituMoeConfig.from_config(FrozenMapping(config_payload))
    validate_query(query)
    validate_config(query, config)
    use_pdl = bool(use_pdl)
    fc2_pdl = use_pdl and not config.fused_route_sum
    key = _compile_key(query, config, use_pdl=use_pdl)
    programs = {}
    is_nvfp4 = query.weight_format == "nvfp4"

    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        # 1. Input & intermediate quantizers
        if is_nvfp4:
            q1_args = (
                _fake_operand(cutlass.BFloat16, 2, 16),
                _fake_operand(cutlass.Uint8, 2, 16),
                _fake_operand(cutlass.Uint8, 2, 8),
                _fake_operand(cutlass.Float32, 1, 4),
            )
            programs["quant_fc1"] = b12x_compile(
                SituInputQuantNVFP4Kernel(
                    query.hidden, use_pdl=False, release_dependents=use_pdl
                ),
                *q1_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "moe.situ_moe.quant_nvfp4_fc1", _COMPILE_VERSION, key
                ),
            )
            programs["quant_fc2"] = b12x_compile(
                SituInputQuantNVFP4Kernel(
                    query.intermediate, use_pdl=use_pdl, release_dependents=fc2_pdl
                ),
                *q1_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "moe.situ_moe.quant_nvfp4_fc2", _COMPILE_VERSION, key
                ),
            )
        else:
            q_args = (
                _fake_operand(cutlass.BFloat16, 2, 16),
                _fake_operand(cutlass.Uint8, 2, 16),
                _fake_operand(cutlass.Uint8, 2, 8),
            )
            programs["quant_fc1"] = b12x_compile(
                SituInputQuantMXFP8Kernel(
                    query.hidden, use_pdl=False, release_dependents=use_pdl
                ),
                *q_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "moe.situ_moe.quant_mxfp8_fc1", _COMPILE_VERSION, key
                ),
            )
            programs["quant_fc2"] = b12x_compile(
                SituInputQuantMXFP8Kernel(
                    query.intermediate, use_pdl=use_pdl, release_dependents=fc2_pdl
                ),
                *q_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "moe.situ_moe.quant_mxfp8_fc2", _COMPILE_VERSION, key
                ),
            )

        # 2. Route reduction (only needed when FC2 does not fuse scatter-add)
        if not config.fused_route_sum:
            programs["route_sum"] = b12x_compile(
                SituRouteSumKernel(
                    query.hidden, query.top_k, query.num_experts, use_pdl=fc2_pdl
                ),
                _fake_operand(cutlass.BFloat16, 2, 16),
                _fake_operand(cutlass.Int32, 1, 4),
                _fake_operand(cutlass.BFloat16, 2, 16),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "moe.situ_moe.route_sum", _COMPILE_VERSION, key
                ),
            )

        # 3. Route grouping + FC1/FC2 compute kernels
        if config.use_decode_kernel:
            programs["small_pack"] = b12x_compile(
                SituSmallRoutePackKernel(
                    query.num_experts,
                    query.max_routes,
                    use_pdl=use_pdl,
                    release_dependents=use_pdl,
                ),
                _fake_operand(cutlass.Int32, 1, 4),
                _fake_operand(cutlass.Int32, 1, 4),
                _fake_operand(cutlass.Int32, 1, 4),
                _fake_operand(cutlass.Int32, 2, 4),
                cutlass.Int32(query.max_routes),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "moe.situ_moe.small_pack", _COMPILE_VERSION, key
                ),
            )
            if is_nvfp4:
                fc1_args = (
                    _fake_operand(cutlass.Uint8, 2, 16),
                    _fake_operand(cutlass.Uint8, 2, 8),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.BFloat16, 2, 16),
                )
                programs["fc1"] = b12x_compile(
                    SituDecodeFC1NVFP4Kernel(
                        hidden=query.hidden,
                        intermediate=query.intermediate,
                        num_experts=query.num_experts,
                        top_k=query.top_k,
                        max_tokens=query.max_tokens,
                        has_csf=query.has_csf,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    *fc1_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.decode_fc1_nvfp4", _COMPILE_VERSION, key
                    ),
                )
                fc2_args = (
                    _fake_operand(cutlass.Uint8, 2, 16),
                    _fake_operand(cutlass.Uint8, 2, 8),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.BFloat16, 2, 16),
                )
                programs["fc2"] = b12x_compile(
                    SituDecodeFC2NVFP4Kernel(
                        hidden=query.hidden,
                        intermediate=query.intermediate,
                        num_experts=query.num_experts,
                        max_tokens=query.max_tokens,
                        has_csf=query.has_csf,
                        use_pdl=fc2_pdl,
                        release_dependents=fc2_pdl,
                    ),
                    *fc2_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.decode_fc2_nvfp4", _COMPILE_VERSION, key
                    ),
                )
            else:
                fc1_args = (
                    _fake_operand(cutlass.Uint8, 2, 16),
                    _fake_operand(cutlass.Uint8, 2, 8),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint8, 3, 8),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.BFloat16, 2, 16),
                )
                programs["fc1"] = b12x_compile(
                    SituDecodeFC1MXFP8Kernel(
                        hidden=query.hidden,
                        intermediate=query.intermediate,
                        num_experts=query.num_experts,
                        top_k=query.top_k,
                        max_tokens=query.max_tokens,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    *fc1_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.decode_fc1_mxfp8", _COMPILE_VERSION, key
                    ),
                )
                fc2_args = (
                    _fake_operand(cutlass.Uint8, 2, 16),
                    _fake_operand(cutlass.Uint8, 2, 8),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint8, 3, 8),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.BFloat16, 2, 16),
                )
                programs["fc2"] = b12x_compile(
                    SituDecodeFC2MXFP8Kernel(
                        hidden=query.hidden,
                        intermediate=query.intermediate,
                        num_experts=query.num_experts,
                        max_tokens=query.max_tokens,
                        use_pdl=fc2_pdl,
                        release_dependents=fc2_pdl,
                    ),
                    *fc2_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.decode_fc2_mxfp8", _COMPILE_VERSION, key
                    ),
                )
        else:
            bm = config.prefill_tile_m
            max_tasks = (query.max_routes + bm - 1) // bm + query.num_experts
            if use_small_prefill_build_tasks(query.num_experts, query.max_routes):
                programs["small_build_tasks"] = b12x_compile(
                    SituSmallPrefillBuildTasksKernel(
                        query.num_experts,
                        query.max_routes,
                        bm,
                        max_tasks,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    cutlass.Int32(query.max_routes),
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.small_build_tasks",
                        _COMPILE_VERSION,
                        (
                            query.num_experts,
                            query.max_routes,
                            bm,
                            max_tasks,
                            int(use_pdl),
                        ),
                    ),
                )
            else:
                programs["route_clear"] = b12x_compile(
                    SituPrefillRouteClearKernel(
                        query.num_experts,
                        max_tasks,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.route_clear",
                        _COMPILE_VERSION,
                        (query.num_experts, max_tasks, int(use_pdl)),
                    ),
                )
                programs["route_pack"] = b12x_compile(
                    SituPrefillRoutePackKernel(
                        query.num_experts,
                        query.max_routes,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    cutlass.Int32(query.max_routes),
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.route_pack",
                        _COMPILE_VERSION,
                        (query.num_experts, query.max_routes, int(use_pdl)),
                    ),
                )
                programs["build_tasks"] = b12x_compile(
                    SituPrefillBuildTasksKernel(
                        query.num_experts,
                        bm,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.build_tasks",
                        _COMPILE_VERSION,
                        (query.num_experts, bm, int(use_pdl)),
                    ),
                )
            if is_nvfp4:
                prefill_args = (
                    _fake_operand(cutlass.Uint8, 2, 16),
                    _fake_operand(cutlass.Uint8, 2, 8),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.BFloat16, 2, 16),
                )
                programs["fc1"] = b12x_compile(
                    SituPrefillNVFP4Kernel(
                        n_dim=2 * query.intermediate,
                        k_dim=query.hidden,
                        num_experts=query.num_experts,
                        top_k=query.top_k,
                        is_fc1=True,
                        has_csf=query.has_csf,
                        tile_m=bm,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    *prefill_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.prefill_fc1_nvfp4", _COMPILE_VERSION, key
                    ),
                )
                programs["fc2"] = b12x_compile(
                    SituPrefillNVFP4Kernel(
                        n_dim=query.hidden,
                        k_dim=query.intermediate,
                        num_experts=query.num_experts,
                        top_k=query.top_k,
                        is_fc1=False,
                        has_csf=query.has_csf,
                        tile_m=bm,
                        fused_route_sum=config.fused_route_sum,
                        use_pdl=fc2_pdl,
                        release_dependents=fc2_pdl,
                    ),
                    *prefill_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.prefill_fc2_nvfp4", _COMPILE_VERSION, key
                    ),
                )
            else:
                prefill_args = (
                    _fake_operand(cutlass.Uint8, 2, 16),
                    _fake_operand(cutlass.Uint8, 2, 8),
                    _fake_operand(cutlass.Uint8, 1, 16),
                    _fake_operand(cutlass.Uint8, 3, 8),
                    _fake_operand(cutlass.Float32, 1, 4),
                    _fake_operand(cutlass.Int32, 2, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.Int32, 1, 4),
                    _fake_operand(cutlass.BFloat16, 2, 16),
                )
                programs["fc1"] = b12x_compile(
                    SituPrefillMXFP8Kernel(
                        n_dim=2 * query.intermediate,
                        k_dim=query.hidden,
                        num_experts=query.num_experts,
                        top_k=query.top_k,
                        is_fc1=True,
                        tile_m=bm,
                        use_pdl=use_pdl,
                        release_dependents=use_pdl,
                    ),
                    *prefill_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.prefill_fc1_mxfp8", _COMPILE_VERSION, key
                    ),
                )
                programs["fc2"] = b12x_compile(
                    SituPrefillMXFP8Kernel(
                        n_dim=query.hidden,
                        k_dim=query.intermediate,
                        num_experts=query.num_experts,
                        top_k=query.top_k,
                        is_fc1=False,
                        tile_m=bm,
                        fused_route_sum=config.fused_route_sum,
                        use_pdl=fc2_pdl,
                        release_dependents=fc2_pdl,
                    ),
                    *prefill_args,
                    stream,
                    compile_spec=KernelCompileSpec.from_key(
                        "moe.situ_moe.prefill_fc2_mxfp8", _COMPILE_VERSION, key
                    ),
                )

    return programs


def _scratch_layout(
    query: SituMoeQuery, config: SituMoeConfig
) -> tuple[dict[str, tuple[int, tuple[int, ...], torch.dtype]], int]:
    """Compute 256B-aligned byte offsets inside one single flat uint8 scratch arena."""
    m = query.max_tokens
    r = query.max_routes
    h = query.hidden
    i = query.intermediate
    e = query.num_experts
    is_nvfp4 = query.weight_format == "nvfp4"

    entries: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        ("aq1", (m, h // 2 if is_nvfp4 else h), torch.uint8),
        ("as1", (m, h // (16 if is_nvfp4 else 32)), torch.uint8),
        ("inter", (r, i), torch.bfloat16),
        ("aq2", (r, i // 2 if is_nvfp4 else i), torch.uint8),
        ("as2", (r, i // (16 if is_nvfp4 else 32)), torch.uint8),
    ]
    if not config.fused_route_sum:
        entries.append(("route_out", (r, h), torch.bfloat16))
    if is_nvfp4:
        entries.append(("aouter1", (m,), torch.float32))
        entries.append(("aouter2", (r,), torch.float32))
    if config.use_decode_kernel:
        max_slots = min(e, r)
        entries.extend(
            [
                ("active_experts", (max_slots,), torch.int32),
                ("active_counts", (max_slots,), torch.int32),
                ("active_routes", (max_slots, r), torch.int32),
            ]
        )
    else:
        bm = config.prefill_tile_m
        max_tasks = (r + bm - 1) // bm + e
        entries.extend(
            [
                ("counts", (e,), torch.int32),
                ("rows", (e, r), torch.int32),
                ("task_expert", (max_tasks,), torch.int32),
                ("task_begin", (max_tasks,), torch.int32),
            ]
        )

    layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
    offset = 0
    for name, shape, dtype in entries:
        numel = 1
        for dim in shape:
            numel *= int(dim)
        nbytes = numel * dtype.itemsize
        layout[name] = (offset, shape, dtype)
        offset = ((offset + nbytes + 255) // 256) * 256
    return layout, max(offset, 256)


def scratch_specs(
    query: SituMoeQuery, config: SituMoeConfig, device: torch.device
) -> tuple[ScratchBufferSpec, ...]:
    """Caller-owned scratch specification (16B aligned; zero scale_scratch even with CSF)."""
    _, total_bytes = _scratch_layout(query, config)
    return (
        scratch_buffer_spec(
            "situ_moe_workspace",
            nbytes=total_bytes,
            device=device,
            alignment=16,
        ),
    )


def _slice_scratch(
    arena: torch.Tensor, layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]]
) -> dict[str, torch.Tensor]:
    views: dict[str, torch.Tensor] = {}
    for name, (offset, shape, dtype) in layout.items():
        numel = 1
        for dim in shape:
            numel *= int(dim)
        nbytes = numel * dtype.itemsize
        views[name] = arena[offset : offset + nbytes].view(dtype).view(shape)
    return views


@dataclass(frozen=True)
class _BoundOperands:
    """Pre-built CuTe operand tuples owned by a ``Binding`` (avoids per-run DLPack rebuilds)."""

    quant_fc1: tuple
    quant_fc2: tuple
    fc1: tuple
    fc2: tuple
    small_pack: tuple | None = None
    small_build_tasks: tuple | None = None
    route_clear: tuple | None = None
    route_pack: tuple | None = None
    build_tasks: tuple | None = None
    route_sum: tuple | None = None


def _check_tensor_device_dtype(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")


class PreparedSituMoe:
    """Compiled runtime state for one prepared SiTU MoE family."""

    def __init__(
        self,
        *,
        query: SituMoeQuery,
        config: SituMoeConfig,
        device: torch.device,
        programs: dict,
        dummy_u32: torch.Tensor,
        dummy_i32: torch.Tensor,
    ):
        self.query = query
        self.config = config
        self.device = device
        self.programs = programs
        self.dummy_u32 = dummy_u32
        self.dummy_i32 = dummy_i32
        self._specs = scratch_specs(query, config, device)
        self._layout, _ = _scratch_layout(query, config)

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._specs

    def _build_cached_operands(
        self,
        *,
        x: torch.Tensor,
        ids_flat: torch.Tensor,
        weights_flat: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        output: torch.Tensor,
        g13: torch.Tensor | None,
        g2: torch.Tensor | None,
        s13_exc: torch.Tensor | None,
        s13_slab_offsets: torch.Tensor | None,
        s2_exc: torch.Tensor | None,
        s2_slab_offsets: torch.Tensor | None,
        arena: torch.Tensor,
        sv: dict[str, torch.Tensor],
    ) -> tuple[_BoundOperands | None, tuple[torch.Tensor, ...]]:
        import cutlass

        m = int(x.shape[0])
        if m == 0:
            return None, (arena,)
        q = self.query
        cfg = self.config
        r = m * q.top_k
        is_nvfp4 = q.weight_format == "nvfp4"

        aq1 = sv["aq1"][:m]
        as1 = sv["as1"][:m]
        inter = sv["inter"][:r]
        aq2 = sv["aq2"][:r]
        as2 = sv["as2"][:r]
        route_out = None if cfg.fused_route_sum else sv["route_out"][:r]
        fc2_out = output if cfg.fused_route_sum else route_out

        w13_flat = w13.view(torch.uint8).reshape(-1)
        w2_flat = w2.view(torch.uint8).reshape(-1)

        retained: list[torch.Tensor] = [
            arena,
            aq1,
            as1,
            inter,
            aq2,
            as2,
            w13_flat,
            w2_flat,
        ]
        if route_out is not None:
            retained.append(route_out)

        op_x = _kernel_operand(x, cutlass.BFloat16, 16)
        op_aq1 = _kernel_operand(aq1, cutlass.Uint8, 16)
        op_as1 = _kernel_operand(as1, cutlass.Uint8, 8)
        op_inter = _kernel_operand(inter, cutlass.BFloat16, 16)
        op_aq2 = _kernel_operand(aq2, cutlass.Uint8, 16)
        op_as2 = _kernel_operand(as2, cutlass.Uint8, 8)
        op_w13 = _kernel_operand(w13_flat, cutlass.Uint8, 16)
        op_w2 = _kernel_operand(w2_flat, cutlass.Uint8, 16)
        op_ids = _kernel_operand(ids_flat, cutlass.Int32, 4)
        op_weights = _kernel_operand(weights_flat, cutlass.Float32, 4)
        op_fc2_out = _kernel_operand(fc2_out, cutlass.BFloat16, 16)
        op_output = _kernel_operand(output, cutlass.BFloat16, 16)

        if is_nvfp4:
            aouter1 = sv["aouter1"][:m]
            aouter2 = sv["aouter2"][:r]
            s13_flat = s13.view(torch.uint8).reshape(-1)
            s2_flat = s2.view(torch.uint8).reshape(-1)
            g13_flat = g13.reshape(-1)
            g2_flat = g2.reshape(-1)
            retained.extend([aouter1, aouter2, s13_flat, s2_flat, g13_flat, g2_flat])

            op_aouter1 = _kernel_operand(aouter1, cutlass.Float32, 4)
            op_aouter2 = _kernel_operand(aouter2, cutlass.Float32, 4)
            op_s13 = _kernel_operand(s13_flat, cutlass.Uint8, 16)
            op_s2 = _kernel_operand(s2_flat, cutlass.Uint8, 16)
            op_g13 = _kernel_operand(g13_flat, cutlass.Float32, 4)
            op_g2 = _kernel_operand(g2_flat, cutlass.Float32, 4)
            exc1 = s13_exc if q.has_csf and s13_exc.numel() > 0 else self.dummy_u32
            off1 = s13_slab_offsets if q.has_csf else self.dummy_i32
            exc2 = s2_exc if q.has_csf and s2_exc.numel() > 0 else self.dummy_u32
            off2 = s2_slab_offsets if q.has_csf else self.dummy_i32
            op_exc1 = _kernel_operand(exc1, cutlass.Uint32, 4)
            op_off1 = _kernel_operand(off1, cutlass.Int32, 4)
            op_exc2 = _kernel_operand(exc2, cutlass.Uint32, 4)
            op_off2 = _kernel_operand(off2, cutlass.Int32, 4)

            quant_fc1_ops = (op_x, op_aq1, op_as1, op_aouter1)
            quant_fc2_ops = (op_inter, op_aq2, op_as2, op_aouter2)
        else:
            s13_u8 = s13.view(torch.uint8)
            s2_u8 = s2.view(torch.uint8)
            retained.extend([s13_u8, s2_u8])
            op_s13 = _kernel_operand(s13_u8, cutlass.Uint8, 8)
            op_s2 = _kernel_operand(s2_u8, cutlass.Uint8, 8)

            quant_fc1_ops = (op_x, op_aq1, op_as1)
            quant_fc2_ops = (op_inter, op_aq2, op_as2)

        small_pack_ops = None
        small_build_tasks_ops = None
        route_clear_ops = None
        route_pack_ops = None
        build_tasks_ops = None

        if cfg.use_decode_kernel:
            max_slots = min(q.num_experts, r)
            act_exp = sv["active_experts"][:max_slots]
            act_cnt = sv["active_counts"][:max_slots]
            act_rts = sv["active_routes"][:max_slots, : q.max_routes]
            retained.extend([act_exp, act_cnt, act_rts])

            op_act_exp = _kernel_operand(act_exp, cutlass.Int32, 4)
            op_act_cnt = _kernel_operand(act_cnt, cutlass.Int32, 4)
            op_act_rts = _kernel_operand(act_rts, cutlass.Int32, 4)
            small_pack_ops = (
                op_ids,
                op_act_exp,
                op_act_cnt,
                op_act_rts,
                cutlass.Int32(r),
            )

            if is_nvfp4:
                fc1_ops = (
                    op_aq1,
                    op_as1,
                    op_aouter1,
                    op_w13,
                    op_s13,
                    op_exc1,
                    op_off1,
                    op_g13,
                    op_weights,
                    op_act_exp,
                    op_act_cnt,
                    op_act_rts,
                    op_inter,
                )
                fc2_ops = (
                    op_aq2,
                    op_as2,
                    op_aouter2,
                    op_w2,
                    op_s2,
                    op_exc2,
                    op_off2,
                    op_g2,
                    op_act_exp,
                    op_act_cnt,
                    op_act_rts,
                    op_fc2_out,
                )
            else:
                fc1_ops = (
                    op_aq1,
                    op_as1,
                    op_w13,
                    op_s13,
                    op_weights,
                    op_act_exp,
                    op_act_cnt,
                    op_act_rts,
                    op_inter,
                )
                fc2_ops = (
                    op_aq2,
                    op_as2,
                    op_w2,
                    op_s2,
                    op_act_exp,
                    op_act_cnt,
                    op_act_rts,
                    op_fc2_out,
                )
        else:
            counts = sv["counts"]
            rows = sv["rows"]
            bm = cfg.prefill_tile_m
            cur_tasks = (r + bm - 1) // bm + q.num_experts
            task_exp = sv["task_expert"][:cur_tasks]
            task_beg = sv["task_begin"][:cur_tasks]
            retained.extend([counts, rows, task_exp, task_beg])

            op_counts = _kernel_operand(counts, cutlass.Int32, 4)
            op_rows = _kernel_operand(rows, cutlass.Int32, 4)
            op_task_exp_full = _kernel_operand(sv["task_expert"], cutlass.Int32, 4)
            op_task_beg_full = _kernel_operand(sv["task_begin"], cutlass.Int32, 4)
            op_task_exp = _kernel_operand(task_exp, cutlass.Int32, 4)
            op_task_beg = _kernel_operand(task_beg, cutlass.Int32, 4)

            if "small_build_tasks" in self.programs:
                small_build_tasks_ops = (
                    op_ids,
                    op_counts,
                    op_rows,
                    op_task_exp_full,
                    op_task_beg_full,
                    cutlass.Int32(r),
                )
            else:
                route_clear_ops = (op_counts, op_task_exp_full)
                route_pack_ops = (op_ids, op_counts, op_rows, cutlass.Int32(r))
                build_tasks_ops = (op_counts, op_task_exp, op_task_beg)

            if is_nvfp4:
                fc1_ops = (
                    op_aq1,
                    op_as1,
                    op_aouter1,
                    op_w13,
                    op_s13,
                    op_exc1,
                    op_off1,
                    op_g13,
                    op_weights,
                    op_rows,
                    op_counts,
                    op_task_exp,
                    op_task_beg,
                    op_inter,
                )
                fc2_ops = (
                    op_aq2,
                    op_as2,
                    op_aouter2,
                    op_w2,
                    op_s2,
                    op_exc2,
                    op_off2,
                    op_g2,
                    op_weights,
                    op_rows,
                    op_counts,
                    op_task_exp,
                    op_task_beg,
                    op_fc2_out,
                )
            else:
                fc1_ops = (
                    op_aq1,
                    op_as1,
                    op_w13,
                    op_s13,
                    op_weights,
                    op_rows,
                    op_counts,
                    op_task_exp,
                    op_task_beg,
                    op_inter,
                )
                fc2_ops = (
                    op_aq2,
                    op_as2,
                    op_w2,
                    op_s2,
                    op_weights,
                    op_rows,
                    op_counts,
                    op_task_exp,
                    op_task_beg,
                    op_fc2_out,
                )

        route_sum_ops = None
        if not cfg.fused_route_sum:
            route_sum_ops = (op_fc2_out, op_ids, op_output)

        return (
            _BoundOperands(
                quant_fc1=quant_fc1_ops,
                quant_fc2=quant_fc2_ops,
                fc1=fc1_ops,
                fc2=fc2_ops,
                small_pack=small_pack_ops,
                small_build_tasks=small_build_tasks_ops,
                route_clear=route_clear_ops,
                route_pack=route_pack_ops,
                build_tasks=build_tasks_ops,
                route_sum=route_sum_ops,
            ),
            tuple(retained),
        )

    def bind(
        self,
        *,
        plan: Plan,
        scratch,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor | PreparedCsfScales | PreparedMxfp8Scale,
        w2: torch.Tensor,
        s2: torch.Tensor | PreparedCsfScales | PreparedMxfp8Scale,
        output: torch.Tensor,
        g13: torch.Tensor | None = None,
        g2: torch.Tensor | None = None,
    ) -> Binding:
        """Bind live contiguous, aligned operands and scratch with zero syncs for execution or CUDA-graph capture."""
        q = self.query
        _check_tensor_device_dtype("x", x, device=self.device, dtypes=(torch.bfloat16,))
        _check_tensor_device_dtype(
            "output", output, device=self.device, dtypes=(torch.bfloat16,)
        )
        if x.ndim != 2 or x.shape[1] != q.hidden:
            raise ValueError(f"x must have shape [M, {q.hidden}], got {tuple(x.shape)}")
        if x.shape[0] > q.max_tokens:
            raise ValueError(
                f"x rows {x.shape[0]} exceed planned max_tokens {q.max_tokens}"
            )
        if output.shape != x.shape:
            raise ValueError(
                f"output shape {tuple(output.shape)} must match x {tuple(x.shape)}"
            )
        _validate_packed_aligned("x", x, 16)
        _validate_packed_aligned("output", output, 16)
        _check_tensor_device_dtype(
            "ids", ids, device=self.device, dtypes=(torch.int32,)
        )
        _check_tensor_device_dtype(
            "weights", weights, device=self.device, dtypes=(torch.float32,)
        )
        if (
            ids.numel() != x.shape[0] * q.top_k
            or weights.numel() != x.shape[0] * q.top_k
        ):
            raise ValueError("ids and weights must have M * top_k elements")
        _validate_packed_aligned("ids", ids, 4)
        _validate_packed_aligned("weights", weights, 4)

        e, h, inter = q.num_experts, q.hidden, q.intermediate
        s13_exc: torch.Tensor | None = None
        s13_slab_offsets: torch.Tensor | None = None
        s2_exc: torch.Tensor | None = None
        s2_slab_offsets: torch.Tensor | None = None
        if q.weight_format == "nvfp4":
            _check_tensor_device_dtype(
                "w13", w13, device=self.device, dtypes=_NVFP4_WEIGHT_DTYPES
            )
            _check_tensor_device_dtype(
                "w2", w2, device=self.device, dtypes=_NVFP4_WEIGHT_DTYPES
            )
            _validate_packed_aligned("w13", w13, 16)
            _validate_packed_aligned("w2", w2, 16)
            if g13 is None or g2 is None:
                raise ValueError(
                    "nvfp4 situ_moe requires g13 and g2 global scale tensors"
                )
            _check_tensor_device_dtype(
                "g13", g13, device=self.device, dtypes=(torch.float32,)
            )
            _check_tensor_device_dtype(
                "g2", g2, device=self.device, dtypes=(torch.float32,)
            )
            _validate_packed_aligned("g13", g13, 4)
            _validate_packed_aligned("g2", g2, 4)
            if g13.numel() != 2 * e or g2.numel() != 2 * e:
                raise ValueError(f"g13 and g2 must have {2 * e} elements")
            expected_w13 = (e, 2 * inter, h // 2)
            expected_w2 = (e, h, inter // 2)
            if tuple(w13.shape) != expected_w13:
                raise ValueError(
                    f"nvfp4 w13 must have shape {expected_w13}, got {tuple(w13.shape)}"
                )
            if tuple(w2.shape) != expected_w2:
                raise ValueError(
                    f"nvfp4 w2 must have shape {expected_w2}, got {tuple(w2.shape)}"
                )
            if q.has_csf:
                if not isinstance(s13, PreparedCsfScales):
                    raise TypeError(
                        "CSF situ_moe requires PreparedCsfScales for s13 "
                        "(call prepare_csf_scales() at weight-load time)"
                    )
                if s13.device != self.device:
                    raise ValueError(
                        f"s13 PreparedCsfScales must be on {self.device}, got {s13.device}"
                    )
                if (s13.num_experts, s13.rows, s13.cols) != (e, 2 * inter, h // 16):
                    raise ValueError(
                        f"s13 PreparedCsfScales geometry {(s13.num_experts, s13.rows, s13.cols)} "
                        f"does not match {(e, 2 * inter, h // 16)}"
                    )
                s13_tensor = s13.fixed
                s13_exc = s13.exceptions
                s13_slab_offsets = s13.slab_offsets

                if not isinstance(s2, PreparedCsfScales):
                    raise TypeError(
                        "CSF situ_moe requires PreparedCsfScales for s2 "
                        "(call prepare_csf_scales() at weight-load time)"
                    )
                if s2.device != self.device:
                    raise ValueError(
                        f"s2 PreparedCsfScales must be on {self.device}, got {s2.device}"
                    )
                if (s2.num_experts, s2.rows, s2.cols) != (e, h, inter // 16):
                    raise ValueError(
                        f"s2 PreparedCsfScales geometry {(s2.num_experts, s2.rows, s2.cols)} "
                        f"does not match {(e, h, inter // 16)}"
                    )
                s2_tensor = s2.fixed
                s2_exc = s2.exceptions
                s2_slab_offsets = s2.slab_offsets
            else:
                if isinstance(s13, PreparedCsfScales) or isinstance(
                    s2, PreparedCsfScales
                ):
                    raise ValueError(
                        "CSF scale operands require a plan with has_csf=True"
                    )
                _check_tensor_device_dtype(
                    "s13", s13, device=self.device, dtypes=_NVFP4_SCALE_DTYPES
                )
                _check_tensor_device_dtype(
                    "s2", s2, device=self.device, dtypes=_NVFP4_SCALE_DTYPES
                )
                expected_s13 = (e, 2 * inter, h // 16)
                expected_s2 = (e, h, inter // 16)
                if tuple(s13.shape) != expected_s13:
                    raise ValueError(
                        f"nvfp4 s13 must have shape {expected_s13}, got {tuple(s13.shape)}"
                    )
                if tuple(s2.shape) != expected_s2:
                    raise ValueError(
                        f"nvfp4 s2 must have shape {expected_s2}, got {tuple(s2.shape)}"
                    )
                _validate_packed_aligned("s13", s13, 16)
                _validate_packed_aligned("s2", s2, 16)
                s13_tensor = s13
                s2_tensor = s2
        else:
            if g13 is not None or g2 is not None:
                raise ValueError("mxfp8 situ_moe does not accept NVFP4 gain tensors")
            _check_tensor_device_dtype(
                "w13", w13, device=self.device, dtypes=_MXFP8_WEIGHT_DTYPES
            )
            _check_tensor_device_dtype(
                "w2", w2, device=self.device, dtypes=_MXFP8_WEIGHT_DTYPES
            )
            _validate_packed_aligned("w13", w13, 16)
            _validate_packed_aligned("w2", w2, 16)
            expected_w13 = (e, 2 * inter, h)
            expected_w2 = (e, h, inter)
            if tuple(w13.shape) != expected_w13:
                raise ValueError(
                    f"mxfp8 w13 must have shape {expected_w13}, got {tuple(w13.shape)}"
                )
            if tuple(w2.shape) != expected_w2:
                raise ValueError(
                    f"mxfp8 w2 must have shape {expected_w2}, got {tuple(w2.shape)}"
                )
            if not isinstance(s13, PreparedMxfp8Scale):
                raise TypeError(
                    "mxfp8 situ_moe requires PreparedMxfp8Scale for s13 "
                    "(call prepare_mxfp8_scale() at weight-load time)"
                )
            if s13.device != self.device:
                raise ValueError(
                    f"s13 PreparedMxfp8Scale must be on {self.device}, got {s13.device}"
                )
            if (s13.num_experts, s13.rows, s13.k) != (e, 2 * inter, h):
                raise ValueError(
                    f"s13 PreparedMxfp8Scale geometry {(s13.num_experts, s13.rows, s13.k)} "
                    f"does not match {(e, 2 * inter, h)}"
                )
            s13_tensor = s13.scales

            if not isinstance(s2, PreparedMxfp8Scale):
                raise TypeError(
                    "mxfp8 situ_moe requires PreparedMxfp8Scale for s2 "
                    "(call prepare_mxfp8_scale() at weight-load time)"
                )
            if s2.device != self.device:
                raise ValueError(
                    f"s2 PreparedMxfp8Scale must be on {self.device}, got {s2.device}"
                )
            if (s2.num_experts, s2.rows, s2.k) != (e, h, inter):
                raise ValueError(
                    f"s2 PreparedMxfp8Scale geometry {(s2.num_experts, s2.rows, s2.k)} "
                    f"does not match {(e, h, inter)}"
                )
            s2_tensor = s2.scales

        arena = scratch_tensor(scratch, self._specs, owner="situ_moe")
        require_disjoint(output, (arena,), owner="situ_moe output")
        require_disjoint(x, (arena,), owner="situ_moe x")
        require_disjoint(ids, (arena,), owner="situ_moe ids")
        require_disjoint(weights, (arena,), owner="situ_moe weights")
        views = _slice_scratch(arena, self._layout)
        ids_flat = ids.view(-1)
        weights_flat = weights.view(-1)
        operands, retained = self._build_cached_operands(
            x=x,
            ids_flat=ids_flat,
            weights_flat=weights_flat,
            w13=w13,
            s13=s13_tensor,
            w2=w2,
            s2=s2_tensor,
            output=output,
            g13=g13,
            g2=g2,
            s13_exc=s13_exc,
            s13_slab_offsets=s13_slab_offsets,
            s2_exc=s2_exc,
            s2_slab_offsets=s2_slab_offsets,
            arena=arena,
            sv=views,
        )
        return Binding(
            plan=plan,
            x=x,
            ids=ids_flat,
            weights=weights_flat,
            w13=w13,
            s13=s13_tensor,
            w2=w2,
            s2=s2_tensor,
            output=output,
            g13=g13,
            g2=g2,
            s13_exc=s13_exc,
            s13_slab_offsets=s13_slab_offsets,
            s2_exc=s2_exc,
            s2_slab_offsets=s2_slab_offsets,
            scratch_views=views,
            _operands=operands,
            _retained_tensors=retained,
        )

    def run(self, binding: Binding) -> torch.Tensor:
        cfg = self.config
        ops: _BoundOperands | None = binding._operands
        if ops is None:
            return binding.output

        from b12x._lib.utils.device import current_cuda_stream

        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            # 1. Quantize input [M, H]
            run_compiled(self.programs["quant_fc1"], (*ops.quant_fc1, stream))

            # 2. Group routes + FC1 (fused SiTU) + quantize inter + FC2
            if cfg.use_decode_kernel:
                run_compiled(self.programs["small_pack"], (*ops.small_pack, stream))
            elif ops.small_build_tasks is not None:
                run_compiled(
                    self.programs["small_build_tasks"],
                    (*ops.small_build_tasks, stream),
                )
            else:
                run_compiled(self.programs["route_clear"], (*ops.route_clear, stream))
                run_compiled(self.programs["route_pack"], (*ops.route_pack, stream))
                run_compiled(self.programs["build_tasks"], (*ops.build_tasks, stream))

            run_compiled(self.programs["fc1"], (*ops.fc1, stream))
            run_compiled(self.programs["quant_fc2"], (*ops.quant_fc2, stream))
            if cfg.fused_route_sum:
                binding.output.zero_()
            run_compiled(self.programs["fc2"], (*ops.fc2, stream))

            # 3. Deterministic FP32 sum across top-K routes -> BF16 [M, H]
            if ops.route_sum is not None:
                run_compiled(self.programs["route_sum"], (*ops.route_sum, stream))

        return binding.output


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    if not isinstance(caps, Caps):
        raise TypeError("caps must be situ_moe.Caps")
    if invocation:
        raise ValueError("situ_moe declarations carry no invocation metadata")
    device = torch.device(caps.device)
    if device.type != "cuda":
        raise ValueError(f"situ_moe requires a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    from b12x._lib.utils.device import get_active_sm_count

    sm_count = int(get_active_sm_count(device))
    query = SituMoeQuery(
        weight_format=caps.weight_format,
        hidden=int(caps.hidden),
        intermediate=int(caps.intermediate),
        num_experts=int(caps.num_experts),
        top_k=int(caps.top_k),
        max_tokens=int(caps.max_tokens),
        has_csf=bool(caps.has_csf),
        deterministic_output=bool(caps.deterministic_output),
        sm_count=int(sm_count),
    )
    validate_query(query)

    def jobs(config, detected):
        use_pdl = _situ_pdl_enabled(torch.device("cuda", detected.ordinal), config)
        return (
            CompileJob.create(
                "b12x.moe.situ_moe._preparation:compile_situ_moe",
                TUNING.encode_query(query),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
                use_pdl,
            ),
        )

    def mem_reqs(config, detected):
        specs = scratch_specs(query, config, torch.device("cuda", detected.ordinal))
        return MemoryRequirements(scratch=specs)

    def materialize(selection, detected):
        cfg = selection.config
        dev = torch.device("cuda", detected.ordinal)
        use_pdl = _situ_pdl_enabled(dev, cfg)
        programs = compile_situ_moe(
            TUNING.encode_query(query), cfg.to_dict(), detected.ordinal, use_pdl
        )
        load_programs(programs)
        state = PreparedSituMoe(
            query=query,
            config=cfg,
            device=dev,
            programs=programs,
            dummy_u32=allocate_constant((1,), dtype=torch.uint32, device=dev).zero_(),
            dummy_i32=allocate_constant((1,), dtype=torch.int32, device=dev).zero_(),
        )
        return attach_programs(state, *programs.values())

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=mem_reqs,
        _materialize=materialize,
    )
