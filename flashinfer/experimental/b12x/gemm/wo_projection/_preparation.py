"""WO projection declarations and ready-plan lowering."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.dsmem import (
    _is_no_compile_phase,
    get_active_sm_count,
    sm120_dsmem_context_key,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan

from .._shared.wo_mxfp8 import (
    WOProjectionScratchCaps,
    _materialize_wo_projection_scratch,
)
from ._tuning import TUNING, WoProjectionQuery


def _wo_a16_context_key(ordinal, *, pdl_env_var, explicit_dsmem: bool = False):
    dsmem_key = sm120_dsmem_context_key(ordinal, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
    if explicit_dsmem and not dsmem_key[0]:
        dsmem_key = (True, get_active_sm_count(ordinal))
    return (
        sm120_consumer_pdl_enabled(ordinal, env_var=pdl_env_var),
        dsmem_key,
        _is_no_compile_phase() if dsmem_key[0] else False,
    )


def _wo_a16_woa_context_key(ordinal, *args, **kwargs):
    use_dsmem = kwargs.get("use_dsmem", args[11] if len(args) > 11 else None)
    return _wo_a16_context_key(
        ordinal,
        pdl_env_var="B12X_WO_TC_GEMV_PDL",
        explicit_dsmem=use_dsmem is True,
    )


@program_cache(scope="preparation", context_key=_wo_a16_woa_context_key)
def compile_a16_wo_a(
    ordinal,
    groups,
    rank,
    group_width,
    max_tokens,
    split_k,
    warps,
    fuse_inv_rope,
    head_dim,
    nope_dim,
    rope_dim,
    positions_dtype,
    use_dsmem=None,
):
    from ._tc_gemv import compile_grouped_woa_tc_gemv

    kwargs = {"use_dsmem": use_dsmem} if use_dsmem is not None else {}
    return compile_grouped_woa_tc_gemv(
        ordinal,
        groups,
        rank,
        group_width,
        max_tokens,
        split_k,
        warps,
        fuse_inv_rope,
        head_dim,
        nope_dim,
        rope_dim,
        positions_dtype,
        **kwargs,
    )


def _wo_a16_wob_context_key(ordinal, *args, **kwargs):
    use_dsmem = kwargs.get("use_dsmem", args[7] if len(args) > 7 else None)
    return _wo_a16_context_key(
        ordinal,
        pdl_env_var="B12X_MXFP8_TC_GEMV_PDL",
        explicit_dsmem=use_dsmem is True,
    )


@program_cache(scope="preparation", context_key=_wo_a16_wob_context_key)
def compile_a16_wo_b(
    ordinal,
    hidden,
    in_features,
    padded_k,
    max_tokens,
    split_k,
    warps,
    tile_n,
    use_dsmem=None,
    *,
    rhs_prefetch_ready: bool = False,
):
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import compile_mxfp8_tc_gemv

    if type(rhs_prefetch_ready) is not bool:
        raise TypeError("WO rhs_prefetch_ready must be a boolean")
    kwargs = {"use_dsmem": use_dsmem} if use_dsmem is not None else {}
    return compile_mxfp8_tc_gemv(
        ordinal,
        hidden,
        in_features,
        padded_k,
        max_tokens,
        split_k,
        warps,
        tile_n,
        rhs_prefetch_ready=rhs_prefetch_ready,
        **kwargs,
    )


def _fused_tile_override():
    value = os.environ.get("B12X_WO_B_FUSED_TILE", "").strip().lower()
    if value and value not in ("16x64", "16x128"):
        raise ValueError("B12X_WO_B_FUSED_TILE must be 16x64 or 16x128")
    return value


def _query(
    caps: WOProjectionScratchCaps, invocation: FrozenMapping
) -> WoProjectionQuery:
    operation = invocation.get("operation", "plain")
    if operation not in ("plain", "inv_rope", "prequantized"):
        raise ValueError(
            "WO invocation operation must be 'plain', 'inv_rope', or 'prequantized'"
        )
    inv_rope = operation == "inv_rope"
    fields = ("heads_per_group", "nope_dim", "rope_dim") if inv_rope else ()
    if any(name not in invocation for name in fields):
        raise ValueError(
            "inverse-RoPE WO declaration requires heads_per_group, nope_dim, and rope_dim"
        )
    allowed = {
        "operation",
        "heads_per_group",
        "nope_dim",
        "rope_dim",
        "return_3d",
        "positions_dtype",
        "cos_sin_dtype",
        "dynamic_tokens",
        "sfb_k_replicated",
        "wo_a_tiled",
        "wo_b_tiled",
        "rhs_prefetch_ready",
    }
    if set(invocation) - allowed:
        raise ValueError("unknown WO invocation field")
    dtype_names = {"bfloat16", "float16"}
    if str(caps.dtype).removeprefix("torch.") not in dtype_names:
        raise ValueError("WO projection supports bfloat16 or float16 inputs")
    if inv_rope and (
        str(invocation.get("positions_dtype", "int64")).removeprefix("torch.")
        not in {"int32", "int64"}
        or str(invocation.get("cos_sin_dtype", "bfloat16")).removeprefix("torch.")
        not in dtype_names | {"float32"}
    ):
        raise ValueError(
            "inverse-RoPE WO requires int32/int64 positions and BF16/FP16/FP32 cos/sin"
        )
    rhs_prefetch_ready = invocation.get("rhs_prefetch_ready", False)
    if type(rhs_prefetch_ready) is not bool:
        raise TypeError("WO rhs_prefetch_ready must be a boolean")
    from .._shared.wo_mxfp8 import _WO_QUANT_CHUNKS_PER_PROGRAM

    return WoProjectionQuery(
        dtype=str(caps.dtype).removeprefix("torch."),
        max_tokens=caps.max_tokens,
        dynamic_tokens=invocation.get("dynamic_tokens", False),
        groups=caps.groups,
        group_width=caps.group_width,
        rank=caps.rank,
        hidden=caps.hidden,
        operation=operation,
        heads_per_group=int(invocation["heads_per_group"]) if inv_rope else None,
        nope_dim=int(invocation["nope_dim"]) if inv_rope else None,
        rope_dim=int(invocation["rope_dim"]) if inv_rope else None,
        return_3d=bool(invocation.get("return_3d", False)),
        positions_dtype=str(invocation.get("positions_dtype", "int64")),
        cos_sin_dtype=str(invocation.get("cos_sin_dtype", "bfloat16")),
        sfb_k_replicated=invocation.get("sfb_k_replicated", False),
        wo_a_tiled=invocation.get("wo_a_tiled", False),
        wo_b_tiled=invocation.get("wo_b_tiled", False),
        rhs_prefetch_ready=rhs_prefetch_ready,
        codegen=FrozenMapping(
            {
                "quant_chunks_per_program": _WO_QUANT_CHUNKS_PER_PROGRAM,
                "wo_b_fused_tile": _fused_tile_override(),
            }
        ),
    )


def _fused_b_tile(query: WoProjectionQuery, config, device):
    override = query.codegen["wo_b_fused_tile"]
    if override:
        return tuple(map(int, override.split("x")))
    if config.decode_tile_n:
        return (16, config.decode_tile_n)
    if query.wo_b_tiled:
        from b12x._lib.dense_gemm.policy import _select_default_dense_gemm_plan

        selected = _select_default_dense_gemm_plan(
            query.max_tokens,
            query.hidden,
            query.rank * query.groups,
            device.identity.sm_count,
            is_mxfp8=True,
            expected_m=query.max_tokens,
        )
        tile = selected.mma_tiler_mn
        return tile if tile in ((16, 64), (16, 128)) else (16, 128)
    return None


def _compile_query_payload(query: WoProjectionQuery):
    return FrozenMapping(
        {
            name: value
            for name, value in TUNING.encode_query(query).items()
            if name != "autotune_effort"
        }
    )


def plan(caps: WOProjectionScratchCaps, *, invocation=FrozenMapping(), override=None):
    """Declare WO projection at a planned token count.

    ``invocation["dynamic_tokens"]=True`` allows any positive live count up to
    ``caps.max_tokens`` using the capacity's launch configuration. The default
    requires the exact planned count and preserves decode specialization.
    Packed loaders may declare ``sfb_k_replicated``, ``wo_a_tiled`` and ``wo_b_tiled`` in
    ``invocation``; binding verifies those weight-layout contracts.
    ``invocation["rhs_prefetch_ready"]=True`` declares that WO-B weights and
    scales are ready before a dependent launch and remain unchanged until
    completion, opting A16 TC-GEMV WO-B into pre-wait RHS prefetch when
    consumer PDL is enabled.
    """
    if not isinstance(caps, WOProjectionScratchCaps):
        raise TypeError("caps must be WOProjectionScratchCaps")
    invocation = FrozenMapping(invocation)
    query = _query(caps, invocation)
    # _lower_dense_gemm_fused_quant_a currently quantizes rows 0..7 per M-tile
    # (row_local = lane // 4) and validates 1 <= M <= 8.
    use_fused_b = caps.max_tokens <= 8 and not query.dynamic_tokens
    fused = {}

    def fused_b(config, device):
        if not use_fused_b:
            return None
        key = (device.identity, config)
        if key not in fused:
            from b12x._lib.dense_gemm.preparation import _lower_dense_gemm_fused_quant_a
            from b12x.gemm._preparation import _metadata_operands
            from b12x.gemm._tuning import DenseGemmQuery

            width = caps.rank * caps.groups
            dense_query = DenseGemmQuery(
                recipe="mxfp8",
                entry_point="gemm.mm",
                weight_storage="native",
                output_dtype="bfloat16",
                batch=1,
                max_rows=caps.max_tokens,
                in_features=width,
                out_features=caps.hidden,
                output_mode="provided",
                alpha_mode="unit",
                expected_m=caps.max_tokens,
            )
            _, rhs, _, _, _ = _metadata_operands(dense_query)
            output = torch.empty_strided(
                (caps.max_tokens, caps.hidden, 1),
                (caps.hidden, 1, caps.max_tokens * caps.hidden),
                dtype=torch.bfloat16,
                device="meta",
            )
            if caps.groups == 1:
                source = torch.empty(
                    (caps.max_tokens, caps.rank), dtype=torch.bfloat16, device="meta"
                )
                span = 0
            else:
                source = torch.empty_strided(
                    (caps.max_tokens, caps.rank, caps.groups),
                    (caps.rank, 1, caps.max_tokens * caps.rank),
                    dtype=torch.bfloat16,
                    device="meta",
                )
                span = caps.rank
            fused[key] = _lower_dense_gemm_fused_quant_a(
                source,
                rhs[0],
                rhs[1],
                sm_count=device.identity.sm_count,
                out=output,
                expected_m=caps.max_tokens,
                sfb_k_replicated=query.sfb_k_replicated,
                rhs_values_tiled=(
                    torch.empty(
                        (1, 32, 32, 128, 128), dtype=torch.float8_e4m3fn, device="meta"
                    )
                    if query.wo_b_tiled
                    else None
                ),
                a_inner_span=span,
                mma_tiler_mn=_fused_b_tile(query, config, device),
            )
        return fused[key]

    ordinary = {}
    planned_a16_bytes = {}

    def ordinary_states(config, device):
        key = (
            device.identity,
            getattr(device, "l2_cache_size", None),
            config.wo_a_mma_tiler_mn,
            config.wo_b_mma_tiler_mn,
            config.wo_a_tile_k,
            config.wo_b_tile_k,
            config.wo_a_swap_ab,
            config.wo_b_swap_ab,
            config.wo_a_evict_first,
            config.wo_b_evict_first,
            config.wo_a_large_m_unroll,
            config.wo_b_large_m_unroll,
            config.wo_a_preserve_raster,
            config.wo_b_preserve_raster,
            config.wo_a_prefill_variant,
            config.wo_b_prefill_variant,
            config.programmatic_serialization,
        )
        if key not in ordinary:
            from b12x._lib.dense_gemm.config import _PREFILL_128X256_QUANTIZE_C
            from b12x.gemm._preparation import _default_lowering, _lower_query
            from b12x.gemm._tuning import DenseGemmQuery
            from .._shared.wo_mxfp8 import _wo_a_mma_tiler

            a_tile = (
                config.wo_a_mma_tiler_mn
                if config.wo_a_mma_tiler_mn is not None
                else (
                    None
                    if query.dynamic_tokens
                    else _wo_a_mma_tiler(
                        caps.max_tokens,
                        rank=caps.rank,
                        group_width=caps.group_width,
                        groups=caps.groups,
                    )
                )
            )
            a_query = DenseGemmQuery(
                recipe="mxfp8",
                entry_point="gemm.mm",
                weight_storage="native",
                output_dtype="bfloat16",
                batch=caps.groups,
                max_rows=caps.max_tokens,
                in_features=caps.group_width,
                out_features=caps.rank,
                output_mode="provided",
                alpha_mode="unit",
                expected_m=caps.max_tokens,
                sfb_k_replicated=query.sfb_k_replicated,
            )
            b_query = DenseGemmQuery(
                recipe="mxfp8",
                entry_point="gemm.mm",
                weight_storage="native",
                output_dtype="bfloat16",
                batch=1,
                max_rows=caps.max_tokens,
                in_features=caps.rank * caps.groups,
                out_features=caps.hidden,
                output_mode="provided",
                alpha_mode="unit",
                expected_m=caps.max_tokens,
                sfb_k_replicated=query.sfb_k_replicated,
            )
            a_options = {"mma_tiler_mn": a_tile}
            if query.wo_a_tiled and a_tile in ((16, 64), (32, 64), (64, 64)):
                a_options["rhs_values_tiled"] = torch.empty(
                    (4, 16, 32, 64, 128),
                    dtype=torch.float8_e4m3fn,
                    device="meta",
                )
            if config.wo_a_tile_k is not None:
                a_options["_tile_k_override"] = config.wo_a_tile_k
            if config.wo_a_swap_ab:
                a_options["swap_ab"] = True
            if config.wo_a_large_m_unroll is not None:
                a_options["_large_m_unroll_override"] = config.wo_a_large_m_unroll
            if config.wo_a_preserve_raster is not None:
                a_options["_preserve_raster_override"] = config.wo_a_preserve_raster
            if config.wo_a_evict_first:
                a_options["_evict_first"] = True
            if config.programmatic_serialization:
                a_options["_programmatic_serialization"] = True
            if config.wo_a_prefill_variant is not None:
                from ..blockscaled._tuning import prefill_variant_flags

                a_241, a_sk = prefill_variant_flags(config.wo_a_prefill_variant)
                a_options["_prefill_atom_241_override"] = a_241
                a_options["_prefill_streamk_override"] = a_sk
            a_lowering = _lower_query(a_query, device, a_options)
            if (
                not use_fused_b
                and caps.dtype == torch.bfloat16
                and caps.rank % 32 == 0
                and (caps.rank * caps.groups) % 128 == 0
                and a_lowering.policy.split_k_slices == 1
                and not a_lowering.swap_ab
                and not a_lowering.plain_fp8
                and not a_lowering.is_mxfp6
                and a_lowering.mma_tiler_mn[1] % 32 == 0
                and (
                    a_lowering.mma_tiler_mn != (128, 256) or _PREFILL_128X256_QUANTIZE_C
                )
            ):
                quant_width = caps.rank * caps.groups
                a_quant_options = dict(a_options)
                a_quant_options["_quantized_c"] = (
                    torch.empty(
                        (caps.max_tokens, quant_width),
                        dtype=torch.float8_e4m3fn,
                        device="meta",
                    ),
                    None,
                    torch.empty(
                        (
                            32,
                            4,
                            (caps.max_tokens + 127) // 128,
                            4,
                            quant_width // 128,
                            1,
                        ),
                        dtype=torch.float8_e8m0fnu,
                        device="meta",
                    ),
                )
                a_lowering = _lower_query(a_query, device, a_quant_options)
            b_options = {}
            if config.wo_b_mma_tiler_mn is not None:
                b_options["mma_tiler_mn"] = config.wo_b_mma_tiler_mn
            if config.wo_b_tile_k is not None:
                b_options["_tile_k_override"] = config.wo_b_tile_k
            if config.wo_b_swap_ab:
                b_options["swap_ab"] = True
            if config.wo_b_large_m_unroll is not None:
                b_options["_large_m_unroll_override"] = config.wo_b_large_m_unroll
            if config.wo_b_preserve_raster is not None:
                b_options["_preserve_raster_override"] = config.wo_b_preserve_raster
            if config.wo_b_evict_first:
                b_options["_evict_first"] = True
            if config.programmatic_serialization:
                b_options["_programmatic_serialization"] = True
            if config.wo_b_prefill_variant is not None:
                from ..blockscaled._tuning import prefill_variant_flags

                b_241, b_sk = prefill_variant_flags(config.wo_b_prefill_variant)
                b_options["_prefill_atom_241_override"] = b_241
                b_options["_prefill_streamk_override"] = b_sk
            b_lowering = (
                _lower_query(b_query, device, b_options)
                if b_options
                else _default_lowering(b_query, device)
            )
            ordinary[key] = (a_lowering, b_lowering)
        return ordinary[key]

    def _a16_planned_dsmem(config, ordinal):
        from b12x.gemm.blockscaled._mxfp8_tc_gemv import _mxfp8_tc_gemv_auto_dsmem
        from ._tc_gemv import grouped_woa_auto_dsmem

        woa_uses_dsmem = config.wo_a_split_k > 1 and (
            bool(config.wo_a_dsmem)
            if config.wo_a_dsmem is not None
            else grouped_woa_auto_dsmem(
                ordinal,
                caps.groups,
                caps.rank,
                caps.group_width,
                caps.max_tokens,
                config.wo_a_split_k,
                config.wo_a_warps,
            )
        )
        k_b = caps.groups * caps.rank
        wob_uses_dsmem = config.wo_b_split_k > 1 and (
            bool(config.wo_b_dsmem)
            if config.wo_b_dsmem is not None
            else _mxfp8_tc_gemv_auto_dsmem(
                ordinal,
                caps.hidden,
                config.wo_b_split_k,
                config.decode_tile_n,
                max_rows=caps.max_tokens,
                warps=config.wo_b_warps,
                in_features=k_b,
                padded_k=k_b,
            )
        )
        return woa_uses_dsmem, wob_uses_dsmem

    def memory(config, device):
        if config.backend == "a16_tc_gemv":
            from b12x._lib.scratch import scratch_buffer_spec

            woa_uses_dsmem, wob_uses_dsmem = _a16_planned_dsmem(config, device.ordinal)
            layout = _a16_wo_scratch_layout(
                caps,
                config,
                woa_use_dsmem=woa_uses_dsmem,
                wob_use_dsmem=wob_uses_dsmem,
            )
            planned_a16_bytes[(config, device.ordinal)] = layout.total_bytes
            scratch = (
                scratch_buffer_spec(
                    "wo_projection.a16_scratch",
                    nbytes=layout.total_bytes,
                    device=torch.device("cuda", device.ordinal),
                ),
            )
            return MemoryRequirements(scratch=scratch, persistent=())
        a_lowering, b_lowering = ordinary_states(config, device)
        base_scratch_state = _materialize_wo_projection_scratch(
            caps,
            config=config,
            include_x_q=query.operation != "prequantized",
            quantize_c=a_lowering.quantize_c,
            include_scale_rows=False,
        )
        sk_nbytes = _wo_streamk_bytes(
            a_lowering, b_lowering, dynamic_tokens=query.dynamic_tokens
        )
        scratch_state = (
            _WOScratchWithStreamK(base_scratch_state, sk_nbytes=sk_nbytes)
            if sk_nbytes > 0
            else base_scratch_state
        )
        scratch = scratch_state.scratch_specs()
        # Fused dense retains alpha-one; only its state may allocate that scalar.
        from b12x._lib.dense_gemm.buffers import alpha_one_resident

        alpha = alpha_one_resident(torch.device("cuda", device.ordinal))
        resident = 0 if alpha is None else alpha.numel() * alpha.element_size()
        persistent = (
            PersistentMemory(("dense.alpha_one", device.ordinal), 4, resident),
        )
        return MemoryRequirements(scratch=scratch, persistent=persistent)

    def _a16_woa_args(config):
        inv_rope = query.operation == "inv_rope"
        head_dim = (query.nope_dim + query.rope_dim) if inv_rope else 512
        return (
            caps.groups,
            caps.rank,
            caps.group_width,
            caps.max_tokens,
            config.wo_a_split_k,
            config.wo_a_warps,
            inv_rope,
            head_dim,
            query.nope_dim if inv_rope else 448,
            query.rope_dim if inv_rope else 64,
            query.positions_dtype,
            config.wo_a_dsmem,
        )

    def _a16_wob_args(config):
        k_b = caps.groups * caps.rank
        return (
            caps.hidden,
            k_b,
            k_b,
            caps.max_tokens,
            config.wo_b_split_k,
            config.wo_b_warps,
            config.decode_tile_n,
            config.wo_b_dsmem,
        )

    def _a16_wob_kwargs():
        return {"rhs_prefetch_ready": True} if query.rhs_prefetch_ready else {}

    def compile_jobs(config, device):
        if config.backend == "a16_tc_gemv":
            return (
                CompileJob.create(
                    "b12x.gemm.wo_projection._preparation:compile_a16_wo_a",
                    CompileJob.DEVICE_ORDINAL,
                    *_a16_woa_args(config),
                ),
                CompileJob.create(
                    "b12x.gemm.wo_projection._preparation:compile_a16_wo_b",
                    CompileJob.DEVICE_ORDINAL,
                    *_a16_wob_args(config),
                    **_a16_wob_kwargs(),
                ),
            )
        a_lowering, b_lowering = ordinary_states(config, device)
        need_quantizers = query.operation != "prequantized" or (
            not use_fused_b and not a_lowering.quantize_c
        )
        return (
            CompileJob.create(
                "b12x._lib.dense_gemm.preparation:_compile_dense_lowering",
                a_lowering.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
            CompileJob.create(
                "b12x._lib.dense_gemm.preparation:_compile_dense_lowering",
                b_lowering.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
            *(
                (
                    CompileJob.create(
                        "b12x._lib.dense_gemm.preparation:_compile_dense_fused_quant_lowering",
                        fused_b(config, device).to_dict(),
                        CompileJob.DEVICE_ORDINAL,
                    ),
                )
                if use_fused_b
                else ()
            ),
            *(
                (
                    CompileJob.create(
                        "b12x.gemm._shared.wo_mxfp8:compile_wo_quantizers",
                        _compile_query_payload(query),
                        CompileJob.DEVICE_ORDINAL,
                    ),
                )
                if need_quantizers
                else ()
            ),
        )

    def materialize(selection, device):
        config = selection.config
        if config.backend == "a16_tc_gemv":
            a_fn = compile_a16_wo_a(device.ordinal, *_a16_woa_args(config))
            b_fn = compile_a16_wo_b(
                device.ordinal, *_a16_wob_args(config), **_a16_wob_kwargs()
            )
            load_programs(a_fn)
            load_programs(b_fn)
            woa_uses_dsmem = bool(
                config.wo_a_split_k > 1 and getattr(a_fn, "use_dsmem", False)
            )
            wob_uses_dsmem = bool(
                config.wo_b_split_k > 1 and getattr(b_fn, "use_dsmem", False)
            )
            actual_layout = _a16_wo_scratch_layout(
                caps,
                config,
                woa_use_dsmem=woa_uses_dsmem,
                wob_use_dsmem=wob_uses_dsmem,
            )
            planned_budget = planned_a16_bytes.get((config, device.ordinal))
            if planned_budget is None and (
                config.wo_a_split_k > 1 or config.wo_b_split_k > 1
            ):
                planned_woa_dsmem, planned_wob_dsmem = _a16_planned_dsmem(
                    config, device.ordinal
                )
                planned_budget = _a16_wo_scratch_layout(
                    caps,
                    config,
                    woa_use_dsmem=planned_woa_dsmem,
                    wob_use_dsmem=planned_wob_dsmem,
                ).total_bytes
            if (
                planned_budget is not None
                and actual_layout.total_bytes > planned_budget
            ):
                raise RuntimeError(
                    "WO A16 TC-GEMV DSMEM cluster launch failed live occupancy "
                    f"validation and requires {actual_layout.total_bytes} scratch bytes "
                    f"after planning {planned_budget}; retry with "
                    "B12X_TC_GEMV_DSMEM_SPLIT=0"
                )
            return _PreparedWO(
                _A16WOScratchState(
                    caps,
                    config,
                    use_dsmem=woa_uses_dsmem,
                    wob_use_dsmem=wob_uses_dsmem,
                ),
                query,
                None,
                None,
                None,
                None,
                a16_wo_a=a_fn,
                a16_wo_b=b_fn,
                a16_split_k=config.wo_a_split_k,
            )
        from b12x._lib.dense_gemm.preparation import (
            _materialize_dense,
            _materialize_dense_fused_quant,
        )
        from .._shared.wo_mxfp8 import compile_wo_quantizers

        a_lowering, b_lowering = ordinary_states(config, device)
        need_quantizers = query.operation != "prequantized" or (
            not use_fused_b and not a_lowering.quantize_c
        )
        quantizers = (
            compile_wo_quantizers(_compile_query_payload(query), device.ordinal)
            if need_quantizers
            else None
        )
        if quantizers is not None:
            load_programs(quantizers)
        base_scratch_state = _materialize_wo_projection_scratch(
            caps,
            config=config,
            include_x_q=query.operation != "prequantized",
            quantize_c=a_lowering.quantize_c,
            include_scale_rows=False,
        )
        sk_nbytes = _wo_streamk_bytes(
            a_lowering, b_lowering, dynamic_tokens=query.dynamic_tokens
        )
        scratch_state = (
            _WOScratchWithStreamK(base_scratch_state, sk_nbytes=sk_nbytes)
            if sk_nbytes > 0
            else base_scratch_state
        )
        return _PreparedWO(
            scratch_state,
            query,
            _materialize_dense(a_lowering, torch.device("cuda", device.ordinal)),
            _materialize_dense(b_lowering, torch.device("cuda", device.ordinal)),
            (
                _materialize_dense_fused_quant(
                    fused_b(config, device),
                    torch.device("cuda", device.ordinal),
                )
                if use_fused_b
                else None
            ),
            quantizers,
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


def _wo_streamk_bytes(
    a_lowering,
    b_lowering,
    *,
    dynamic_tokens: bool = False,
) -> int:
    """Return transient FP32 Stream-K partial + lock scratch bytes across WO-A and WO-B."""
    from b12x._lib.dense_gemm._prefill_128x256 import (
        STREAMK_2WAVE_MAX_REM,
        STREAMK_LOCKS_BYTES,
        STREAMK_LOCKS_WORDS,
        STREAMK_MIN_K_TILES,
        STREAMK_SLOT_BYTES,
        streamk_required_bytes,
        streamk_should_auto_enable,
        streamk_tail_max_tiles,
    )
    from b12x._lib.dense_gemm.config import (
        _prefill_128x256_streamk_enabled,
        _prefill_128x256_v15_enabled,
    )

    if not (_prefill_128x256_v15_enabled() and _prefill_128x256_streamk_enabled()):
        return 0
    needed = 0
    for p in (a_lowering, b_lowering):
        if p is None or p.mma_tiler_mn != (128, 256):
            continue
        if p.prefill_streamk is False:
            continue
        if dynamic_tokens:
            if (p.k % 128) != 0 or (p.k // 64) < STREAMK_MIN_K_TILES:
                continue
            max_tiles = ((p.m + 127) // 128) * ((p.n + 255) // 256) * p.l
            if max_tiles > p.sm_count:
                max_sk = min(
                    STREAMK_LOCKS_WORDS,
                    p.sm_count + STREAMK_2WAVE_MAX_REM,
                    max_tiles,
                )
            else:
                max_sk = min(
                    streamk_tail_max_tiles(), max(p.sm_count - 1, 0), max_tiles
                )
            if max_sk > 0:
                needed = max(needed, max_sk * STREAMK_SLOT_BYTES + STREAMK_LOCKS_BYTES)
        else:
            if p.prefill_streamk is None and not streamk_should_auto_enable(
                p.m, p.n, p.l, p.k, p.sm_count
            ):
                continue
            needed = max(needed, streamk_required_bytes(p.m, p.n, p.l, p.k, p.sm_count))
    return needed


class _WOScratchWithStreamK:
    """Extends ``_WOProjectionState``'s single scratch spec with a transient Stream-K tail."""

    def __init__(self, base_state, *, sk_nbytes: int):
        from b12x._lib.scratch import scratch_buffer_spec

        self._base = base_state
        base_spec = base_state.scratch_specs()[0]
        self.base_aligned = (int(base_spec.nbytes) + 255) & ~255
        self.sk_nbytes = int(sk_nbytes)
        self._specs = (
            scratch_buffer_spec(
                base_spec.name,
                nbytes=self.base_aligned + self.sk_nbytes,
                device=base_spec.device,
            ),
        )

    def scratch_specs(self):
        return self._specs

    def shapes_and_dtypes(self):
        return tuple((spec.shape, spec.dtype) for spec in self._specs)

    def bind(self, **kwargs):
        return self._base.bind(**kwargs)

    def bind_inv_rope(self, **kwargs):
        return self._base.bind_inv_rope(**kwargs)

    def _views_from_scratch(self, **kwargs):
        return self._base._views_from_scratch(**kwargs)

    def _check_live_capacity(self, **kwargs):
        return self._base._check_live_capacity(**kwargs)

    def __getattr__(self, name):
        return getattr(self._base, name)

    def streamk_workspace(self, scratch) -> torch.Tensor | None:
        if self.sk_nbytes <= 0:
            return None
        from b12x._lib.scratch import scratch_tensor

        storage = scratch_tensor(scratch, self._specs, owner="WO projection")
        return storage[self.base_aligned : self.base_aligned + self.sk_nbytes].view(
            torch.float32
        )

    def streamk_workspace_from_binding(self, binding) -> torch.Tensor | None:
        if self.sk_nbytes <= 0:
            return None
        anchor = binding.x_q.values
        storage = anchor.untyped_storage()
        base_off = int(anchor.storage_offset()) - int(
            self._base.layout.x_q_values_offset_bytes
        )
        sk_off = base_off + self.base_aligned
        if base_off < 0 or sk_off + self.sk_nbytes > int(storage.size()):
            return None
        buf = torch.empty(0, dtype=torch.uint8, device=anchor.device)
        buf.set_(storage, sk_off, (self.sk_nbytes,), (1,))
        return buf.view(torch.float32)


def _validate_inv_rope_aux_tensors(
    *,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    tokens: int,
    nope_dim: int,
    rope_dim: int,
    require_a16_alignment: bool = True,
) -> None:
    if (
        positions.device != o.device
        or positions.ndim != 1
        or not positions.is_contiguous()
        or positions.shape[0] < tokens
    ):
        raise ValueError(
            "WO inverse-RoPE positions must be a contiguous 1D tensor on the input device with at least tokens entries"
        )
    if (
        cos_sin_cache.device != o.device
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[0] <= 0
        or cos_sin_cache.shape[1] < rope_dim
        or cos_sin_cache.stride(1) != 1
        or (
            require_a16_alignment
            and (
                cos_sin_cache.data_ptr() % 16 != 0
                or (cos_sin_cache.stride(0) * cos_sin_cache.element_size()) % 16 != 0
                or rope_dim % 8 != 0
                or nope_dim % 8 != 0
            )
        )
    ):
        raise ValueError(
            "WO inverse-RoPE cos_sin_cache must be a non-empty 16-byte aligned 2D tensor with unit inner stride and 16-byte aligned row stride on the input device"
            if require_a16_alignment
            else "WO inverse-RoPE cos_sin_cache must be a non-empty 2D tensor with unit inner stride and at least rope_dim columns on the input device"
        )


@dataclass(frozen=True)
class _A16WOScratchLayout:
    tmp_bytes: int
    woa_splitk_bytes: int
    woa_flags_bytes: int
    wob_partials_bytes: int
    wob_flags_bytes: int
    total_bytes: int


def _a16_wo_scratch_layout(
    caps: WOProjectionScratchCaps,
    config,
    *,
    woa_use_dsmem: bool,
    wob_use_dsmem: bool,
) -> _A16WOScratchLayout:
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        mxfp8_tc_gemv_flags_bytes,
        mxfp8_tc_gemv_partials_bytes,
        mxfp8_tc_gemv_workspace_bytes,
    )
    from ._tc_gemv import (
        wo_a16_tc_gemv_flags_bytes,
        wo_a16_tc_gemv_scratch_bytes,
        wo_a16_tc_gemv_splitk_bytes,
        wo_a16_tc_gemv_tmp_bytes,
    )

    tmp_bytes = wo_a16_tc_gemv_tmp_bytes(caps.max_tokens, caps.groups, caps.rank)
    if config.wo_a_split_k > 1 and not woa_use_dsmem:
        woa_splitk_bytes = wo_a16_tc_gemv_splitk_bytes(
            caps.max_tokens, caps.groups, caps.rank, config.wo_a_split_k
        )
        woa_flags_bytes = wo_a16_tc_gemv_flags_bytes(
            caps.groups, caps.rank, config.wo_a_split_k
        )
        woa_tail = (
            wo_a16_tc_gemv_scratch_bytes(
                caps.max_tokens, caps.groups, caps.rank, config.wo_a_split_k
            )
            - tmp_bytes
        )
    else:
        woa_splitk_bytes = 0
        woa_flags_bytes = 0
        woa_tail = 0

    wo_b_split_k = getattr(config, "wo_b_split_k", 1)
    decode_tile_n = getattr(config, "decode_tile_n", 16)
    if wo_b_split_k > 1 and not wob_use_dsmem:
        wob_partials_bytes = mxfp8_tc_gemv_partials_bytes(
            caps.max_tokens, caps.hidden, wo_b_split_k, decode_tile_n
        )
        wob_flags_bytes = mxfp8_tc_gemv_flags_bytes(
            caps.hidden, wo_b_split_k, decode_tile_n
        )
        wob_tail = mxfp8_tc_gemv_workspace_bytes(
            caps.max_tokens, caps.hidden, wo_b_split_k, decode_tile_n
        )
    else:
        wob_partials_bytes = 0
        wob_flags_bytes = 0
        wob_tail = 0

    return _A16WOScratchLayout(
        tmp_bytes=tmp_bytes,
        woa_splitk_bytes=woa_splitk_bytes,
        woa_flags_bytes=woa_flags_bytes,
        wob_partials_bytes=wob_partials_bytes,
        wob_flags_bytes=wob_flags_bytes,
        total_bytes=tmp_bytes + max(woa_tail, wob_tail),
    )


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _validate_persistent_flags(
    flags: torch.Tensor,
    *,
    expected_bytes: int,
    device: torch.device,
    owner: str,
) -> torch.Tensor:
    if flags.device != device:
        raise ValueError(f"{owner} flags must reside on the prepared device")
    if expected_bytes <= 0:
        return flags
    if flags.dtype != torch.uint32 or not flags.is_contiguous():
        raise ValueError(f"{owner} flags must be a contiguous uint32 tensor")
    actual_bytes = flags.numel() * flags.element_size()
    if actual_bytes < expected_bytes:
        raise ValueError(
            f"{owner} requires at least {expected_bytes} flag bytes, got {actual_bytes}"
        )
    return flags


class _A16WOScratchState:
    """Minimal scratch state for the A16 TC-GEMV WO backend."""

    def __init__(
        self,
        caps: WOProjectionScratchCaps,
        config,
        *,
        use_dsmem: bool = False,
        wob_use_dsmem: bool = False,
    ):
        from b12x._lib.scratch import scratch_buffer_spec

        self.caps = caps
        self.config = config
        self.use_dsmem = bool(use_dsmem)
        self.wob_use_dsmem = bool(wob_use_dsmem)
        self._layout = _a16_wo_scratch_layout(
            caps,
            config,
            woa_use_dsmem=self.use_dsmem,
            wob_use_dsmem=self.wob_use_dsmem,
        )
        self._specs = (
            scratch_buffer_spec(
                "wo_projection.a16_scratch",
                nbytes=self._layout.total_bytes,
                device=caps.device,
            ),
        )

    def scratch_specs(self):
        return self._specs

    def allocate_persistent_flags(
        self, *, device: torch.device | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Allocate dedicated pre-zeroed self-resetting split-K flags for one call site."""
        from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
        from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
            mxfp8_tc_gemv_persistent_flags_enabled,
        )
        from ._tc_gemv import wo_a16_tc_gemv_persistent_flags_enabled

        target_device = self.caps.device if device is None else device
        woa_flags = None
        if (
            self._layout.woa_flags_bytes > 0
            and wo_a16_tc_gemv_persistent_flags_enabled()
        ):
            nbytes = max(
                128, align_up(self._layout.woa_flags_bytes, SCRATCH_ALIGN_BYTES)
            )
            woa_flags = torch.zeros(
                nbytes // 4, dtype=torch.uint32, device=target_device
            )
        wob_flags = None
        if (
            self._layout.wob_flags_bytes > 0
            and mxfp8_tc_gemv_persistent_flags_enabled()
        ):
            nbytes = max(
                128, align_up(self._layout.wob_flags_bytes, SCRATCH_ALIGN_BYTES)
            )
            wob_flags = torch.zeros(
                nbytes // 4, dtype=torch.uint32, device=target_device
            )
        return woa_flags, wob_flags

    def _resolve_persistent_flags(
        self,
        *,
        device: torch.device,
        woa_flags: torch.Tensor | None,
        wob_flags: torch.Tensor | None,
        persistent_flags: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
        from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
            mxfp8_tc_gemv_persistent_flags_enabled,
        )
        from ._tc_gemv import wo_a16_tc_gemv_persistent_flags_enabled

        if woa_flags is not None:
            _validate_persistent_flags(
                woa_flags,
                expected_bytes=self._layout.woa_flags_bytes,
                device=device,
                owner="WO-A",
            )
            resolved_woa = woa_flags if self._layout.woa_flags_bytes > 0 else None
        elif (
            persistent_flags
            and self._layout.woa_flags_bytes > 0
            and wo_a16_tc_gemv_persistent_flags_enabled()
            and not _is_cuda_stream_capturing(device)
        ):
            nbytes = max(
                128, align_up(self._layout.woa_flags_bytes, SCRATCH_ALIGN_BYTES)
            )
            resolved_woa = torch.zeros(nbytes // 4, dtype=torch.uint32, device=device)
        else:
            resolved_woa = None

        if wob_flags is not None:
            _validate_persistent_flags(
                wob_flags,
                expected_bytes=self._layout.wob_flags_bytes,
                device=device,
                owner="WO-B",
            )
            resolved_wob = wob_flags if self._layout.wob_flags_bytes > 0 else None
        elif (
            persistent_flags
            and self._layout.wob_flags_bytes > 0
            and mxfp8_tc_gemv_persistent_flags_enabled()
            and not _is_cuda_stream_capturing(device)
        ):
            nbytes = max(
                128, align_up(self._layout.wob_flags_bytes, SCRATCH_ALIGN_BYTES)
            )
            resolved_wob = torch.zeros(nbytes // 4, dtype=torch.uint32, device=device)
        else:
            resolved_wob = None

        return resolved_woa, resolved_wob

    def _check_caps(self, weights):
        if (
            weights.groups != self.caps.groups
            or weights.group_width != self.caps.group_width
            or weights.rank != self.caps.rank
            or weights.hidden != self.caps.hidden
        ):
            raise ValueError(
                "WO weights geometry differs from prepared caps: "
                f"got {(weights.groups, weights.group_width, weights.rank, weights.hidden)}, "
                f"expected {(self.caps.groups, self.caps.group_width, self.caps.rank, self.caps.hidden)}"
            )

    def _slice_a16_views(self, scratch, tokens, out, *, allocate_output: bool = True):
        from b12x._lib.scratch import scratch_tensor

        storage = scratch_tensor(scratch, self._specs, owner="WO A16 projection")
        layout = self._layout
        tmp = (
            storage[: tokens * self.caps.groups * self.caps.rank * 2]
            .view(torch.bfloat16)
            .view(tokens, self.caps.groups * self.caps.rank)
        )
        if layout.woa_splitk_bytes > 0:
            splitk_scratch = storage[
                layout.tmp_bytes : layout.tmp_bytes + layout.woa_splitk_bytes
            ].view(torch.float32)
            flags_offset = layout.tmp_bytes + layout.woa_splitk_bytes
            splitk_flags = storage[
                flags_offset : flags_offset + layout.woa_flags_bytes
            ].view(torch.uint32)
        else:
            splitk_scratch = None
            splitk_flags = None
        if layout.wob_partials_bytes > 0:
            wob_scratch = storage[
                layout.tmp_bytes : layout.tmp_bytes + layout.wob_partials_bytes
            ].view(torch.float32)
            wob_flags_offset = layout.tmp_bytes + layout.wob_partials_bytes
            wob_flags = storage[
                wob_flags_offset : wob_flags_offset + layout.wob_flags_bytes
            ].view(torch.uint32)
        else:
            wob_scratch = None
            wob_flags = None
        if out is None and not allocate_output:
            output = None
        else:
            if out is None:
                out = torch.empty(
                    (tokens, self.caps.hidden),
                    dtype=torch.bfloat16,
                    device=storage.device,
                )
            if out.dtype != torch.bfloat16:
                raise ValueError(f"WO output must be torch.bfloat16, got {out.dtype}")
            if out.device != storage.device or not out.is_contiguous():
                raise ValueError("WO output must be contiguous on the scratch device")
            if out.shape not in (
                (tokens, self.caps.hidden),
                (tokens, self.caps.hidden, 1),
            ):
                raise ValueError(
                    "WO output must have shape [tokens, hidden] or [tokens, hidden, 1]"
                )
            output = out.as_strided(
                (tokens, self.caps.hidden, 1),
                (self.caps.hidden, 1, tokens * self.caps.hidden),
            )
        return tmp, splitk_scratch, splitk_flags, wob_scratch, wob_flags, output

    def _slice_scratch(self, scratch, tokens, out, *, allocate_output: bool = True):
        tmp, splitk_scratch, splitk_flags, _, _, output = self._slice_a16_views(
            scratch, tokens, out, allocate_output=allocate_output
        )
        return tmp, splitk_scratch, splitk_flags, output

    def bind(
        self,
        *,
        scratch,
        source_tgd,
        weights,
        out=None,
        return_3d=False,
        expected_m=None,
        woa_flags=None,
        wob_flags=None,
        persistent_flags: bool = True,
    ):
        from .._shared.wo_mxfp8 import (
            WOProjectionBinding,
            _validate_wo_projection_inputs,
        )

        from ._tc_gemv import validate_a16_tc_gemv_source_strides

        self._check_caps(weights)
        tokens = _validate_wo_projection_inputs(source_tgd, weights)
        validate_a16_tc_gemv_source_strides(
            source_tgd,
            groups=weights.groups,
            group_width=weights.group_width,
            fuse_inv_rope=False,
        )
        tmp, splitk_scratch, splitk_flags, wob_scratch, wob_scratch_flags, output = (
            self._slice_a16_views(scratch, tokens, out)
        )
        woa_persistent_flags, wob_persistent_flags = self._resolve_persistent_flags(
            device=tmp.device,
            woa_flags=woa_flags,
            wob_flags=wob_flags,
            persistent_flags=persistent_flags,
        )
        return WOProjectionBinding(
            source_tgd=source_tgd,
            weights=weights,
            x_q=splitk_scratch,
            tmp=tmp,
            tmp_q=splitk_flags,
            output=output,
            wob_scratch=wob_scratch,
            wob_flags=wob_scratch_flags,
            woa_persistent_flags=woa_persistent_flags,
            wob_persistent_flags=wob_persistent_flags,
            return_3d=return_3d,
            expected_m=expected_m,
        )

    def bind_inv_rope(
        self,
        *,
        scratch,
        o,
        positions,
        cos_sin_cache,
        weights,
        heads_per_group,
        out=None,
        nope_dim=448,
        rope_dim=64,
        return_3d=False,
        expected_m=None,
        woa_flags=None,
        wob_flags=None,
        persistent_flags: bool = True,
    ):
        from .._shared.wo_mxfp8 import (
            WOProjectionInvRopeBinding,
            _validate_wo_projection_inv_rope_inputs,
        )

        self._check_caps(weights)
        from ._tc_gemv import validate_a16_tc_gemv_source_strides

        tokens = _validate_wo_projection_inv_rope_inputs(
            o=o,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
        validate_a16_tc_gemv_source_strides(
            o,
            groups=weights.groups,
            group_width=weights.group_width,
            fuse_inv_rope=True,
            head_dim=int(nope_dim) + int(rope_dim),
        )
        _validate_inv_rope_aux_tensors(
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            tokens=tokens,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            require_a16_alignment=True,
        )
        tmp, splitk_scratch, splitk_flags, wob_scratch, wob_scratch_flags, output = (
            self._slice_a16_views(scratch, tokens, out)
        )
        woa_persistent_flags, wob_persistent_flags = self._resolve_persistent_flags(
            device=tmp.device,
            woa_flags=woa_flags,
            wob_flags=wob_flags,
            persistent_flags=persistent_flags,
        )
        return WOProjectionInvRopeBinding(
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            x_q=splitk_scratch,
            tmp=tmp,
            tmp_q=splitk_flags,
            output=output,
            heads_per_group=heads_per_group,
            wob_scratch=wob_scratch,
            wob_flags=wob_scratch_flags,
            woa_persistent_flags=woa_persistent_flags,
            wob_persistent_flags=wob_persistent_flags,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            return_3d=return_3d,
            expected_m=expected_m,
        )


@dataclass(frozen=True)
class _PreparedWO:
    """Private ready WO state; public callers receive a prepared Plan only."""

    _scratch_state: object
    query: WoProjectionQuery
    ordinary_a: object
    ordinary_b: object
    fused_b: object
    quantizers: object
    a16_wo_a: object = None
    a16_wo_b: object = None
    a16_split_k: int = 1

    def scratch_specs(self):
        return self._scratch_state.scratch_specs()

    def allocate_persistent_flags(
        self,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Allocate dedicated pre-zeroed split-K flags ``(woa_flags, wob_flags)`` for one call site."""
        alloc = getattr(self._scratch_state, "allocate_persistent_flags", None)
        if alloc is None:
            return None, None
        return alloc()

    def bind(self, **kwargs):
        if self.query.operation != "plain":
            raise ValueError(
                "prequantized WO declaration requires run_prequantized"
                if self.query.operation == "prequantized"
                else "inverse-RoPE declaration requires bind_inv_rope"
            )
        if kwargs.get("return_3d", False) != self.query.return_3d:
            raise ValueError("WO output form differs from declaration")
        source = kwargs["source_tgd"]
        if str(source.dtype).removeprefix("torch.") != self.query.dtype:
            raise ValueError("WO source dtype differs from declaration")
        self._check_tokens(source.shape[0])
        self._check_weights(kwargs["weights"])
        if self.a16_wo_a is None:
            woa_flags = kwargs.pop("woa_flags", None)
            wob_flags = kwargs.pop("wob_flags", None)
            kwargs.pop("persistent_flags", None)
            for name, fl in (("WO-A", woa_flags), ("WO-B", wob_flags)):
                if fl is not None:
                    _validate_persistent_flags(
                        fl, expected_bytes=0, device=source.device, owner=name
                    )
        return self._scratch_state.bind(**kwargs)

    def bind_inv_rope(self, **kwargs):
        if self.query.operation != "inv_rope":
            raise ValueError(
                "prequantized WO declaration requires run_prequantized"
                if self.query.operation == "prequantized"
                else "plain WO declaration requires bind"
            )
        actual = (
            kwargs.get("heads_per_group"),
            kwargs.get("nope_dim", 448),
            kwargs.get("rope_dim", 64),
        )
        expected = (
            self.query.heads_per_group,
            self.query.nope_dim,
            self.query.rope_dim,
        )
        if actual != expected or kwargs.get("return_3d", False) != self.query.return_3d:
            raise ValueError("inverse-RoPE WO invocation differs from declaration")
        o, positions, cos_sin_cache = (
            kwargs[name] for name in ("o", "positions", "cos_sin_cache")
        )
        if (
            str(o.dtype).removeprefix("torch.") != self.query.dtype
            or str(positions.dtype).removeprefix("torch.") != self.query.positions_dtype
            or str(cos_sin_cache.dtype).removeprefix("torch.")
            != self.query.cos_sin_dtype
        ):
            raise ValueError("inverse-RoPE WO tensor dtypes differ from declaration")
        self._check_tokens(o.shape[0])
        self._check_weights(kwargs["weights"])
        if self.a16_wo_a is None:
            woa_flags = kwargs.pop("woa_flags", None)
            wob_flags = kwargs.pop("wob_flags", None)
            kwargs.pop("persistent_flags", None)
            for name, fl in (("WO-A", woa_flags), ("WO-B", wob_flags)):
                if fl is not None:
                    _validate_persistent_flags(
                        fl, expected_bytes=0, device=o.device, owner=name
                    )
        return self._scratch_state.bind_inv_rope(**kwargs)

    def _check_wo_a(self, wo_a):
        if self.query.wo_a_tiled and wo_a.values_tiled is None:
            raise ValueError("WO weights do not provide the declared tiled WO-A layout")

    def _check_wo_b(self, wo_b):
        if self.query.wo_b_tiled and wo_b.values_tiled is None:
            raise ValueError("WO weights do not provide the declared tiled WO-B layout")

    def _check_weights(self, weights):
        if self.query.sfb_k_replicated and not weights.sfb_k_replicated:
            raise ValueError("WO weights do not guarantee replicated block scales")
        if self.query.wo_a_tiled:
            self._check_wo_a(weights.wo_a)
        if self.query.wo_b_tiled:
            self._check_wo_b(weights.wo_b)

    def _check_tokens(self, tokens):
        if not 1 <= int(tokens) <= self.query.max_tokens:
            raise ValueError("WO execution exceeds its planned token capacity")
        if not self.query.dynamic_tokens and int(tokens) != self.query.max_tokens:
            raise ValueError("WO plan requires its exact prepared token count")

    def _get_quantizers(self, device):
        if self.quantizers is not None:
            return self.quantizers
        from .._shared.wo_mxfp8 import compile_wo_quantizers

        return compile_wo_quantizers(_compile_query_payload(self.query), device.index)

    def quantize_a(self, source_tgd, *, out=None):
        if self.query.operation == "prequantized":
            raise ValueError("prequantized WO plan does not compile quantize_a")
        from .._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

        self._check_tokens(source_tgd.shape[0])
        if out is None:
            out = empty_mxfp8_rows_for_dense_gemm(
                source_tgd.shape[0],
                self.query.group_width,
                num_groups=self.query.groups,
                device=source_tgd.device,
            )
        self._get_quantizers(source_tgd.device).quantize_a(
            source_tgd, out, write_scale_rows=out.scale_rows is not None
        )
        return out

    def quantize_a_inv_rope(
        self,
        o,
        positions,
        cos_sin_cache,
        *,
        groups,
        heads_per_group,
        nope_dim,
        rope_dim,
        out=None,
    ):
        from .._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

        self._check_tokens(o.shape[0])
        if (groups, heads_per_group, nope_dim, rope_dim) != (
            self.query.groups,
            self.query.heads_per_group,
            self.query.nope_dim,
            self.query.rope_dim,
        ):
            raise ValueError("inverse-RoPE WO quantization differs from declaration")
        if out is None:
            out = empty_mxfp8_rows_for_dense_gemm(
                o.shape[0],
                self.query.group_width,
                num_groups=self.query.groups,
                device=o.device,
            )
        self._get_quantizers(o.device).quantize_a_inv_rope(
            o,
            positions,
            cos_sin_cache,
            out,
            groups=groups,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            write_scale_rows=out.scale_rows is not None,
        )
        return out

    def quantize_b(self, tmp_trg, *, out=None):
        from .._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

        self._check_tokens(tmp_trg.shape[0])
        if out is None:
            out = empty_mxfp8_rows_for_dense_gemm(
                tmp_trg.shape[0],
                self.query.rank * self.query.groups,
                num_groups=1,
                device=tmp_trg.device,
            )
        self._get_quantizers(tmp_trg.device).quantize_b(
            tmp_trg, out, write_scale_rows=out.scale_rows is not None
        )
        return out

    def _streamk_workspace(self, scratch) -> torch.Tensor | None:
        fn = getattr(self._scratch_state, "streamk_workspace", None)
        return None if fn is None else fn(scratch)

    def _streamk_workspace_from_binding(self, binding) -> torch.Tensor | None:
        fn = getattr(self._scratch_state, "streamk_workspace_from_binding", None)
        return None if fn is None else fn(binding)

    def run(self, binding, *, stream=None):
        if self.a16_wo_a is not None:
            from b12x._lib.utils.device import cuda_stream_to_int, zero_u32_async

            stream_int = cuda_stream_to_int(stream)
            if self.a16_split_k > 1:
                woa_persistent = getattr(binding, "woa_persistent_flags", None)
                if woa_persistent is not None:
                    flags = woa_persistent
                else:
                    flags = binding.tmp_q
                    if flags is not None:
                        zero_u32_async(flags, stream_int)
            else:
                flags = None
            self.a16_wo_a(
                binding.source_tgd,
                None,
                None,
                binding.weights.wo_a.values,
                binding.weights.wo_a.scale_mma,
                binding.tmp,
                binding.x_q if self.a16_split_k > 1 else None,
                flags,
                stream_int,
            )
            wob_persistent = getattr(binding, "wob_persistent_flags", None)
            if wob_persistent is not None:
                wob_fl = wob_persistent
            else:
                wob_fl = getattr(binding, "wob_flags", None)
                if wob_fl is not None:
                    zero_u32_async(wob_fl, stream_int)
            self.a16_wo_b(
                binding.tmp,
                binding.weights.wo_b.values,
                binding.weights.wo_b.scale_mma,
                binding.output[:, :, 0],
                getattr(binding, "wob_scratch", None),
                wob_fl,
                stream_int,
            )
            return binding.output if binding.return_3d else binding.output[:, :, 0]
        tokens = binding.source_tgd.shape[0]
        self.quantizers.quantize_a(
            binding.source_tgd,
            binding.x_q,
            write_scale_rows=binding.x_q.scale_rows is not None,
        )
        sk_ws = self._streamk_workspace_from_binding(binding)
        self._run_ordinary_wo_a(
            x_q_values=binding.x_q.values,
            x_q_scale_mma=binding.x_q.scale_mma,
            wo_a=binding.weights.wo_a,
            views=binding,
            tokens=tokens,
            stream=stream,
            streamk_workspace=sk_ws,
        )
        return self._run_ordinary_wo_b(
            wo_b=binding.weights.wo_b,
            views=binding,
            tokens=tokens,
            return_3d=binding.return_3d,
            stream=stream,
            streamk_workspace=sk_ws,
        )

    def run_inv_rope(self, binding, *, stream=None, skip_quantize_a: bool = False):
        if self.a16_wo_a is not None:
            if skip_quantize_a:
                raise ValueError(
                    "skip_quantize_a=True requires an MXFP8-input WO plan (not A16)"
                )
            from b12x._lib.utils.device import cuda_stream_to_int, zero_u32_async

            stream_int = cuda_stream_to_int(stream)
            if self.a16_split_k > 1:
                woa_persistent = getattr(binding, "woa_persistent_flags", None)
                if woa_persistent is not None:
                    flags = woa_persistent
                else:
                    flags = binding.tmp_q
                    if flags is not None:
                        zero_u32_async(flags, stream_int)
            else:
                flags = None
            self.a16_wo_a(
                binding.o,
                binding.positions,
                binding.cos_sin_cache,
                binding.weights.wo_a.values,
                binding.weights.wo_a.scale_mma,
                binding.tmp,
                binding.x_q if self.a16_split_k > 1 else None,
                flags,
                stream_int,
            )
            wob_persistent = getattr(binding, "wob_persistent_flags", None)
            if wob_persistent is not None:
                wob_fl = wob_persistent
            else:
                wob_fl = getattr(binding, "wob_flags", None)
                if wob_fl is not None:
                    zero_u32_async(wob_fl, stream_int)
            self.a16_wo_b(
                binding.tmp,
                binding.weights.wo_b.values,
                binding.weights.wo_b.scale_mma,
                binding.output[:, :, 0],
                getattr(binding, "wob_scratch", None),
                wob_fl,
                stream_int,
            )
            return binding.output if binding.return_3d else binding.output[:, :, 0]
        tokens = binding.o.shape[0]
        if not skip_quantize_a:
            self.quantizers.quantize_a_inv_rope(
                binding.o,
                binding.positions,
                binding.cos_sin_cache,
                binding.x_q,
                groups=binding.weights.groups,
                heads_per_group=binding.heads_per_group,
                nope_dim=binding.nope_dim,
                rope_dim=binding.rope_dim,
                write_scale_rows=binding.x_q.scale_rows is not None,
            )
        sk_ws = self._streamk_workspace_from_binding(binding)
        self._run_ordinary_wo_a(
            x_q_values=binding.x_q.values,
            x_q_scale_mma=binding.x_q.scale_mma,
            wo_a=binding.weights.wo_a,
            views=binding,
            tokens=tokens,
            stream=stream,
            streamk_workspace=sk_ws,
        )
        return self._run_ordinary_wo_b(
            wo_b=binding.weights.wo_b,
            views=binding,
            tokens=tokens,
            return_3d=binding.return_3d,
            stream=stream,
            streamk_workspace=sk_ws,
        )

    @property
    def supports_prequantized(self) -> bool:
        """True when WO-A uses the MXFP8 dense GEMM path (not A16 TC-GEMV)."""
        return self.a16_wo_a is None

    def prequantized_x_q_views(
        self, *, scratch, tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Carve the MXFP8 (x_q.values, x_q.scale_mma) views directly from WO scratch."""
        if self.a16_wo_a is not None:
            raise ValueError(
                "prequantized_x_q_views requires MXFP8 WO-A path, not A16 TC-GEMV"
            )
        self._check_tokens(tokens)
        views = self._scratch_state._views_from_scratch(
            scratch=scratch,
            tokens=int(tokens),
            out=None,
            allocate_output=False,
        )
        return views.x_q.values, views.x_q.scale_mma

    def _run_ordinary_wo_a(
        self,
        *,
        x_q_values: torch.Tensor,
        x_q_scale_mma: torch.Tensor,
        wo_a,
        views,
        tokens: int,
        stream=None,
        streamk_workspace=None,
    ) -> None:
        x_q_val_3d = x_q_values.view(tokens, self.query.group_width, self.query.groups)
        x_q_sc_mma = (
            x_q_scale_mma.view(torch.float8_e8m0fnu)
            if x_q_scale_mma.dtype == torch.uint8
            else x_q_scale_mma
        )
        if (
            x_q_sc_mma.ndim == 6
            and x_q_sc_mma.shape[0] == self.query.groups
            and x_q_sc_mma.shape[3:] == (32, 4, 4)
        ):
            x_q_sc_mma = x_q_sc_mma.permute(3, 4, 1, 5, 2, 0)
        a_values = wo_a.values
        if a_values.ndim == 2:
            a_values = a_values.unsqueeze(-1)
        quantized_c = (
            (
                views.tmp_q.values,
                (
                    None
                    if views.tmp_q.scale_rows is None
                    else views.tmp_q.scale_rows.reshape(tokens, -1)
                ),
                views.tmp_q.scale_mma,
            )
            if self.ordinary_a.lowering.quantize_c
            else None
        )
        self.ordinary_a.run(
            (x_q_val_3d, x_q_sc_mma),
            (a_values, wo_a.scale_mma),
            out=None if self.ordinary_a.lowering.quantize_c else views.tmp,
            alpha=None,
            stream=stream,
            split_k_workspace=(
                streamk_workspace
                if self.ordinary_a.lowering.mma_tiler_mn == (128, 256)
                else None
            ),
            rhs_values_tiled=(
                wo_a.values_tiled if self.ordinary_a.lowering.b_tile_major else None
            ),
            quantized_c=quantized_c,
        )
        if self.fused_b is None and quantized_c is None:
            self.quantizers.quantize_b(
                views.tmp,
                views.tmp_q,
                write_scale_rows=views.tmp_q.scale_rows is not None,
            )

    def _run_ordinary_wo_b(
        self,
        *,
        wo_b,
        views,
        tokens: int,
        return_3d: bool = False,
        stream=None,
        streamk_workspace=None,
    ) -> torch.Tensor:
        if self.fused_b is not None:
            source = (
                views.tmp
                if self.query.groups != 1
                else views.tmp.as_strided(
                    (tokens, self.query.rank), (self.query.rank, 1)
                )
            )
            self.fused_b.run(
                source,
                wo_b.values.reshape(self.query.hidden, -1, 1),
                wo_b.scale_mma,
                out=views.output,
                stream=stream,
                rhs_values_tiled=(wo_b.values_tiled if self.query.wo_b_tiled else None),
            )
        else:
            self.ordinary_b.run(
                (views.tmp_q.values.unsqueeze(-1), views.tmp_q.scale_mma),
                (
                    wo_b.values.unsqueeze(-1),
                    wo_b.scale_mma,
                ),
                out=views.output,
                alpha=None,
                stream=stream,
                split_k_workspace=(
                    streamk_workspace
                    if self.ordinary_b.lowering.mma_tiler_mn == (128, 256)
                    else None
                ),
            )
        return views.output if return_3d else views.output[:, :, 0]

    def run_prequantized_wo_a(
        self,
        *,
        x_q_values: torch.Tensor,
        x_q_scale_mma: torch.Tensor,
        wo_a,
        scratch,
        tokens: int | None = None,
        stream=None,
    ) -> None:
        """Run ONLY WO-A (plus quantize_b if needed) from pre-quantized MXFP8 into ``scratch``."""
        if self.a16_wo_a is not None:
            raise ValueError(
                "run_prequantized_wo_a requires MXFP8 WO-A path, not A16 TC-GEMV"
            )
        live_tokens = int(x_q_values.shape[0]) if tokens is None else int(tokens)
        self._check_tokens(live_tokens)
        self._check_wo_a(wo_a)
        views = self._scratch_state._views_from_scratch(
            scratch=scratch,
            tokens=live_tokens,
            out=None,
            allocate_output=False,
        )
        self._run_ordinary_wo_a(
            x_q_values=x_q_values,
            x_q_scale_mma=x_q_scale_mma,
            wo_a=wo_a,
            views=views,
            tokens=live_tokens,
            stream=stream,
            streamk_workspace=self._streamk_workspace(scratch),
        )

    def run_prequantized_wo_b(
        self,
        *,
        wo_b,
        out: torch.Tensor,
        scratch,
        return_3d: bool = False,
        stream=None,
    ) -> torch.Tensor:
        """Run ONLY WO-B consuming intermediate state written by ``run_prequantized_wo_a`` in ``scratch``."""
        if self.a16_wo_a is not None:
            raise ValueError(
                "run_prequantized_wo_b requires MXFP8 WO-A path, not A16 TC-GEMV"
            )
        tokens = int(out.shape[0])
        self._check_tokens(tokens)
        self._check_wo_b(wo_b)
        views = self._scratch_state._views_from_scratch(
            scratch=scratch, tokens=tokens, out=out
        )
        return self._run_ordinary_wo_b(
            wo_b=wo_b,
            views=views,
            tokens=tokens,
            return_3d=return_3d,
            stream=stream,
            streamk_workspace=self._streamk_workspace(scratch),
        )

    def run_wo_a(
        self,
        *,
        source_tgd: torch.Tensor,
        wo_a,
        scratch,
        stream=None,
        flags: torch.Tensor | None = None,
    ) -> None:
        """Run ONLY WO-A (plus input quantization / quantize_b) into ``scratch``."""
        if self.query.operation != "plain":
            raise ValueError("inverse-RoPE declaration requires run_inv_rope_wo_a")
        expected_device = self._scratch_state.scratch_specs()[0].device
        if source_tgd.device != expected_device:
            raise ValueError("WO source device differs from declaration")
        if str(source_tgd.dtype).removeprefix("torch.") != self.query.dtype:
            raise ValueError("WO source dtype differs from declaration")
        if source_tgd.ndim != 3 or tuple(source_tgd.shape[1:]) != (
            self.query.groups,
            self.query.group_width,
        ):
            raise ValueError(
                "WO source shape must match prepared geometry "
                f"(tokens, {self.query.groups}, {self.query.group_width}), "
                f"got {tuple(source_tgd.shape)}"
            )
        tokens = int(source_tgd.shape[0])
        self._check_tokens(tokens)
        self._check_wo_a(wo_a)
        if self.a16_wo_a is not None:
            from b12x._lib.utils.device import cuda_stream_to_int, zero_u32_async

            tmp, splitk_scratch, splitk_flags, _ = self._scratch_state._slice_scratch(
                scratch, tokens, None, allocate_output=False
            )
            stream_int = cuda_stream_to_int(stream)
            woa_flags_bytes = self._scratch_state._layout.woa_flags_bytes
            if flags is not None:
                _validate_persistent_flags(
                    flags,
                    expected_bytes=woa_flags_bytes,
                    device=expected_device,
                    owner="WO-A",
                )
            if self.a16_split_k > 1 and splitk_flags is not None:
                if flags is not None:
                    call_flags = flags
                else:
                    call_flags = splitk_flags
                    zero_u32_async(call_flags, stream_int)
            else:
                call_flags = None
            self.a16_wo_a(
                source_tgd,
                None,
                None,
                wo_a.values,
                wo_a.scale_mma,
                tmp,
                splitk_scratch if self.a16_split_k > 1 else None,
                call_flags,
                stream_int,
            )
            return
        if flags is not None:
            _validate_persistent_flags(
                flags, expected_bytes=0, device=expected_device, owner="WO-A"
            )
        views = self._scratch_state._views_from_scratch(
            scratch=scratch, tokens=tokens, out=None, allocate_output=False
        )
        self.quantizers.quantize_a(
            source_tgd,
            views.x_q,
            write_scale_rows=views.x_q.scale_rows is not None,
        )
        self._run_ordinary_wo_a(
            x_q_values=views.x_q.values,
            x_q_scale_mma=views.x_q.scale_mma,
            wo_a=wo_a,
            views=views,
            tokens=tokens,
            stream=stream,
            streamk_workspace=self._streamk_workspace(scratch),
        )

    def run_inv_rope_wo_a(
        self,
        *,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        wo_a,
        heads_per_group: int,
        nope_dim: int = 448,
        rope_dim: int = 64,
        scratch,
        stream=None,
        flags: torch.Tensor | None = None,
    ) -> None:
        """Run ONLY inverse-RoPE WO-A (plus quantize_a_inv_rope / quantize_b) into ``scratch``."""
        if self.query.operation != "inv_rope":
            raise ValueError("plain WO declaration requires run_wo_a")
        if (heads_per_group, nope_dim, rope_dim) != (
            self.query.heads_per_group,
            self.query.nope_dim,
            self.query.rope_dim,
        ):
            raise ValueError("inverse-RoPE WO invocation differs from declaration")
        expected_device = self._scratch_state.scratch_specs()[0].device
        if (
            o.device != expected_device
            or positions.device != expected_device
            or cos_sin_cache.device != expected_device
        ):
            raise ValueError("inverse-RoPE WO tensor devices differ from declaration")
        if (
            str(o.dtype).removeprefix("torch.") != self.query.dtype
            or str(positions.dtype).removeprefix("torch.") != self.query.positions_dtype
            or str(cos_sin_cache.dtype).removeprefix("torch.")
            != self.query.cos_sin_dtype
        ):
            raise ValueError("inverse-RoPE WO tensor dtypes differ from declaration")
        head_dim = int(nope_dim) + int(rope_dim)
        expected_heads = self.query.groups * int(heads_per_group)
        if o.ndim != 3 or tuple(o.shape[1:]) != (expected_heads, head_dim):
            raise ValueError(
                "inverse-RoPE WO source shape must match prepared geometry "
                f"(tokens, {expected_heads}, {head_dim}), got {tuple(o.shape)}"
            )
        tokens = int(o.shape[0])
        self._check_tokens(tokens)
        self._check_wo_a(wo_a)
        _validate_inv_rope_aux_tensors(
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            tokens=tokens,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            require_a16_alignment=self.a16_wo_a is not None,
        )
        if self.a16_wo_a is not None:
            from b12x._lib.utils.device import cuda_stream_to_int, zero_u32_async

            tmp, splitk_scratch, splitk_flags, _ = self._scratch_state._slice_scratch(
                scratch, tokens, None, allocate_output=False
            )
            stream_int = cuda_stream_to_int(stream)
            woa_flags_bytes = self._scratch_state._layout.woa_flags_bytes
            if flags is not None:
                _validate_persistent_flags(
                    flags,
                    expected_bytes=woa_flags_bytes,
                    device=expected_device,
                    owner="WO-A",
                )
            if self.a16_split_k > 1 and splitk_flags is not None:
                if flags is not None:
                    call_flags = flags
                else:
                    call_flags = splitk_flags
                    zero_u32_async(call_flags, stream_int)
            else:
                call_flags = None
            self.a16_wo_a(
                o,
                positions,
                cos_sin_cache,
                wo_a.values,
                wo_a.scale_mma,
                tmp,
                splitk_scratch if self.a16_split_k > 1 else None,
                call_flags,
                stream_int,
            )
            return
        if flags is not None:
            _validate_persistent_flags(
                flags, expected_bytes=0, device=expected_device, owner="WO-A"
            )
        views = self._scratch_state._views_from_scratch(
            scratch=scratch, tokens=tokens, out=None, allocate_output=False
        )
        self.quantizers.quantize_a_inv_rope(
            o,
            positions,
            cos_sin_cache,
            views.x_q,
            groups=self.query.groups,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            write_scale_rows=views.x_q.scale_rows is not None,
        )
        self._run_ordinary_wo_a(
            x_q_values=views.x_q.values,
            x_q_scale_mma=views.x_q.scale_mma,
            wo_a=wo_a,
            views=views,
            tokens=tokens,
            stream=stream,
            streamk_workspace=self._streamk_workspace(scratch),
        )

    def run_wo_b(
        self,
        *,
        wo_b,
        out: torch.Tensor,
        scratch,
        return_3d: bool = False,
        stream=None,
        flags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run ONLY WO-B (supports both MXFP8 dense GEMM and A16 TC-GEMV) into ``out``."""
        tokens = int(out.shape[0])
        self._check_tokens(tokens)
        self._check_wo_b(wo_b)
        if self.a16_wo_b is not None:
            from b12x._lib.utils.device import cuda_stream_to_int, zero_u32_async

            tmp, _, _, wob_sc, wob_fl, output = self._scratch_state._slice_a16_views(
                scratch, tokens, out
            )
            stream_int = cuda_stream_to_int(stream)
            wob_flags_bytes = self._scratch_state._layout.wob_flags_bytes
            if flags is not None:
                _validate_persistent_flags(
                    flags,
                    expected_bytes=wob_flags_bytes,
                    device=tmp.device,
                    owner="WO-B",
                )
            if wob_fl is not None:
                if flags is not None:
                    call_wob_fl = flags
                else:
                    call_wob_fl = wob_fl
                    zero_u32_async(call_wob_fl, stream_int)
            else:
                call_wob_fl = None
            self.a16_wo_b(
                tmp,
                wo_b.values,
                wo_b.scale_mma,
                output[:, :, 0],
                wob_sc,
                call_wob_fl,
                stream_int,
            )
            return output if return_3d else output[:, :, 0]
        if flags is not None:
            _validate_persistent_flags(
                flags, expected_bytes=0, device=out.device, owner="WO-B"
            )
        views = self._scratch_state._views_from_scratch(
            scratch=scratch, tokens=tokens, out=out
        )
        return self._run_ordinary_wo_b(
            wo_b=wo_b,
            views=views,
            tokens=tokens,
            return_3d=return_3d,
            stream=stream,
            streamk_workspace=self._streamk_workspace(scratch),
        )

    def run_prequantized(
        self,
        *,
        x_q=None,
        x_q_values: torch.Tensor | None = None,
        x_q_scale_mma: torch.Tensor | None = None,
        weights,
        scratch,
        out: torch.Tensor | None = None,
        return_3d: bool = False,
        stream=None,
    ):
        """Run WO-A + WO-B directly from pre-quantized MXFP8Rows or (values, scale_mma)."""
        if self.a16_wo_a is not None:
            raise ValueError(
                "run_prequantized requires MXFP8 WO-A path, not A16 TC-GEMV"
            )
        if x_q is not None:
            if return_3d != self.query.return_3d:
                raise ValueError("WO output form differs from declaration")
            x_q_values = x_q.values
            x_q_scale_mma = x_q.scale_mma
            if x_q_values.ndim not in (2, 3):
                raise ValueError(
                    f"WO prequantized x_q.values must be 2D or 3D, got shape {tuple(x_q_values.shape)}"
                )
            tokens = int(x_q_values.shape[0])
            expected_shapes = (
                ((tokens, self.query.group_width), (tokens, self.query.group_width, 1))
                if self.query.groups == 1
                else ((tokens, self.query.group_width, self.query.groups),)
            )
            if tuple(x_q_values.shape) not in expected_shapes:
                raise ValueError(
                    f"WO prequantized x_q.values shape {tuple(x_q_values.shape)} does not match "
                    f"plan (tokens={tokens}, group_width={self.query.group_width}, "
                    f"groups={self.query.groups})"
                )
            self._scratch_state._check_live_capacity(tokens=tokens, weights=weights)
        else:
            if x_q_values is None or x_q_scale_mma is None or out is None:
                raise ValueError(
                    "run_prequantized requires either x_q or (x_q_values, x_q_scale_mma, out)"
                )
            tokens = int(out.shape[0])
        self._check_tokens(tokens)
        self._check_weights(weights)
        views = self._scratch_state._views_from_scratch(
            scratch=scratch, tokens=tokens, out=out
        )
        sk_ws = self._streamk_workspace(scratch)
        self._run_ordinary_wo_a(
            x_q_values=x_q_values,
            x_q_scale_mma=x_q_scale_mma,
            wo_a=weights.wo_a,
            views=views,
            tokens=tokens,
            stream=stream,
            streamk_workspace=sk_ws,
        )
        return self._run_ordinary_wo_b(
            wo_b=weights.wo_b,
            views=views,
            tokens=tokens,
            return_3d=return_3d,
            stream=stream,
            streamk_workspace=sk_ws,
        )


__all__ = ["plan"]
