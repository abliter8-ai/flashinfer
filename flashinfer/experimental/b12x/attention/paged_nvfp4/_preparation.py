# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared lifecycle for SM120 standalone paged NVFP4 FP8-MMA prefill."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from cutlass.cute.runtime import from_dlpack, make_fake_tensor

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._prefill_kernel import (
    MSA_TOPK,
    REL_RANK,
    msa_max_union_blocks,
    prefill_grid_geometry,
)
from ._tuning import (
    TUNING,
    PagedNVFP4Config,
    PagedNVFP4Query,
    validate_config,
    validate_query,
)

_PREFILL_ID = "attention.paged_nvfp4.prefill"
_MERGE_ID = "attention.paged_nvfp4.split_merge"
_MSA_UNION_ID = "attention.paged_nvfp4.msa_union"
_COMPILE_VERSION = 13

_MSA_UNION_OPERANDS = (
    ("q2k_indices", 3, cutlass.Int32, 4),
    ("page_table", 2, cutlass.Int32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("msa_union_blocks", 4, cutlass.Int32, 4),
    ("msa_union_masks", 4, cutlass.Int32, 4),
    ("msa_union_counts", 3, cutlass.Int32, 4),
)

_MERGE_OPERANDS = (
    ("split_o", 3, cutlass.BFloat16, 16),
    ("split_lse", 2, cutlass.Float32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("output", 3, cutlass.BFloat16, 16),
)

_PREFILL_OPERANDS = (
    ("q", 3, cutlass.BFloat16, 16),
    ("k_cache", 4, cutlass.Uint8, 16),
    ("k_scales", 4, cutlass.Uint8, 8),
    ("v_cache", 4, cutlass.Uint8, 16),
    ("v_scales", 4, cutlass.Uint8, 8),
    ("page_table", 2, cutlass.Int32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("output", 3, cutlass.BFloat16, 16),
    ("sinks", "sinks", cutlass.Float32, 4),
    ("relative_bias_factors", 3, cutlass.BFloat16, 4),
    ("relative_bias_projection", 2, cutlass.BFloat16, 4),
)


def _operand_rank(rank, query: PagedNVFP4Query) -> int:
    if rank == "sinks":
        return 2 if query.sink_layout == "row" else 1
    return rank


def _fake_operand(dtype, rank: int, align: int):
    shape = tuple(cute.sym_int(32) for _ in range(rank))
    strides = tuple(1 if i == rank - 1 else cute.sym_int(64) for i in range(rank))
    return make_fake_tensor(dtype, shape, strides, assumed_align=align)


def _kernel_operand(tensor: torch.Tensor, dtype, align: int):
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"paged_nvfp4 operands require unit inner stride, got {tensor.stride()}"
        )
    converted = from_dlpack(tensor, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def _pack_operands(spec, tensors: dict[str, torch.Tensor]) -> list:
    return [_kernel_operand(tensors[name], dt, align) for name, _, dt, align in spec]


def _as_u8_operand(
    name: str, tensor: torch.Tensor, allowed: tuple[torch.dtype, ...]
) -> torch.Tensor:
    if tensor.dtype not in allowed:
        raise ValueError(f"{name} must have dtype in {allowed}, got {tensor.dtype}")
    return tensor if tensor.dtype == torch.uint8 else tensor.view(torch.uint8)


def _validate_operand(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    align: int,
    dtype: torch.dtype | None = None,
):
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if dtype is not None and tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.ndim != rank or tensor.stride(-1) != 1:
        raise ValueError(f"{name} must have rank {rank} and unit inner stride")
    if tensor.numel() and tensor.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")
    elem = tensor.element_size()
    for d in range(rank - 1):
        if tensor.shape[d] > 1 and (tensor.stride(d) * elem) % align:
            raise ValueError(
                f"{name} dim {d} byte stride {tensor.stride(d) * elem} must be {align}-byte aligned"
            )


def _slice_scratch(buf: torch.Tensor, spec: ScratchBufferSpec) -> torch.Tensor:
    if buf.device != spec.device:
        raise ValueError(f"{spec.name} scratch device {buf.device} != {spec.device}")
    if not buf.is_contiguous():
        raise ValueError(f"{spec.name} scratch must be contiguous")
    nbytes = buf.numel() * buf.element_size()
    if nbytes < spec.nbytes:
        raise ValueError(
            f"{spec.name} scratch has {nbytes} bytes, requires {spec.nbytes}"
        )
    if buf.data_ptr() % 16:
        raise ValueError(f"{spec.name} scratch must be 16-byte aligned")
    return (
        buf.view(torch.uint8)
        .reshape(-1)[: spec.nbytes]
        .view(spec.dtype)
        .view(spec.shape)
    )


def _compile_key(query: PagedNVFP4Query, config: PagedNVFP4Config) -> tuple:
    fields = {**TUNING.encode_query(query), **config.to_dict()}
    excluded = {
        "max_batch",
        "max_q_per_req",
        "autotune_effort",
        "caller_owned_placeholders",
        "work_slots",
        "partial_rows_capacity",
    }
    return tuple(sorted((k, v) for k, v in fields.items() if k not in excluded))


@program_cache(scope="preparation")
def compile_paged_nvfp4(query_payload, config_payload, ordinal):
    from ._prefill_kernel import (
        PagedNVFP4MsaUnionKernel,
        PagedNVFP4PrefillKernel,
        PagedNVFP4SplitMergeKernel,
    )

    query = PagedNVFP4Query(**dict(query_payload))
    config = PagedNVFP4Config.from_config(FrozenMapping(config_payload))
    validate_query(query)
    validate_config(query, config)
    key = _compile_key(query, config)
    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        args = [
            _fake_operand(dt, _operand_rank(rank, query), align)
            for _, rank, dt, align in _PREFILL_OPERANDS
        ]
        partial_lse_arg = (
            _fake_operand(cutlass.Float32, 2, 4) if config.split_kv else None
        )
        union_blocks_arg = (
            _fake_operand(cutlass.Int32, 4, 4) if query.msa_block_sparse else None
        )
        union_masks_arg = (
            _fake_operand(cutlass.Int32, 4, 4) if query.msa_block_sparse else None
        )
        union_counts_arg = (
            _fake_operand(cutlass.Int32, 3, 4) if query.msa_block_sparse else None
        )
        kernel = PagedNVFP4PrefillKernel(
            group_size=query.group_size,
            window_left=query.window_left,
            has_sinks=query.has_sinks,
            sink_layout=query.sink_layout,
            stage_rows=config.stage_rows,
            num_stages=config.num_stages,
            head_dim_qk=query.head_dim_qk,
            head_dim_vo=query.head_dim_vo,
            page_size=query.page_size,
            has_factored_relative_bias=query.has_factored_relative_bias,
            split_kv=config.split_kv,
            msa_block_sparse=query.msa_block_sparse,
        )
        programs = {
            "forward": b12x_compile(
                kernel,
                *args,
                partial_lse_arg,
                union_blocks_arg,
                union_masks_arg,
                union_counts_arg,
                Int32(1),
                Int32(max(config.work_slots, 1)),
                Int32(max(config.partial_rows_capacity, 1)),
                Float32(1.0),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _PREFILL_ID, _COMPILE_VERSION, key
                ),
            )
        }
        if query.msa_block_sparse:
            _, q_tokens_per_cta, _ = prefill_grid_geometry(
                query.group_size, query.num_kv_heads
            )
            union_args = [
                _fake_operand(dt, rank, align)
                for _, rank, dt, align in _MSA_UNION_OPERANDS
            ]
            union_key = (
                ("page_size", query.page_size),
                ("q_tokens_per_cta", q_tokens_per_cta),
            )
            union_kernel = PagedNVFP4MsaUnionKernel(
                q_tokens_per_cta=q_tokens_per_cta,
                page_size=query.page_size,
            )
            programs["msa_union"] = b12x_compile(
                union_kernel,
                *union_args,
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MSA_UNION_ID, _COMPILE_VERSION, union_key
                ),
            )
        if config.split_kv:
            merge_args = [
                _fake_operand(dt, rank, align) for _, rank, dt, align in _MERGE_OPERANDS
            ]
            merge_key = (
                ("group_size", query.group_size),
                ("head_dim_qk", query.head_dim_qk),
                ("head_dim_vo", query.head_dim_vo),
                ("page_size", query.page_size),
                ("stage_rows", config.stage_rows),
                ("window_left", query.window_left),
            )
            merge_kernel = PagedNVFP4SplitMergeKernel(
                group_size=query.group_size,
                window_left=query.window_left,
                page_size=query.page_size,
                stage_rows=config.stage_rows,
                head_dim_qk=query.head_dim_qk,
                head_dim_vo=query.head_dim_vo,
            )
            programs["merge"] = b12x_compile(
                merge_kernel,
                *merge_args,
                Int32(max(config.work_slots, 1)),
                Int32(max(config.partial_rows_capacity, 1)),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MERGE_ID, _COMPILE_VERSION, merge_key
                ),
            )
        return programs


def scratch_specs(
    query: PagedNVFP4Query, config: PagedNVFP4Config, device
) -> tuple[ScratchBufferSpec, ...]:
    specs: list[ScratchBufferSpec] = []
    heads = query.num_q_heads
    if config.split_kv:
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.split_o",
                shape=(config.partial_rows_capacity, heads, query.head_dim_vo),
                dtype=torch.bfloat16,
                device=device,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.split_lse",
                shape=(config.partial_rows_capacity, heads),
                dtype=torch.float32,
                device=device,
            )
        )
    if query.msa_block_sparse:
        _, q_tokens_per_cta, _ = prefill_grid_geometry(
            query.group_size, query.num_kv_heads
        )
        max_q_tiles_per_req = (
            query.max_q_per_req + q_tokens_per_cta - 1
        ) // q_tokens_per_cta
        max_union = msa_max_union_blocks(q_tokens_per_cta)
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.msa_union_blocks",
                shape=(
                    query.max_batch,
                    max_q_tiles_per_req,
                    query.num_kv_heads,
                    max_union,
                ),
                dtype=torch.int32,
                device=device,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.msa_union_masks",
                shape=(
                    query.max_batch,
                    max_q_tiles_per_req,
                    query.num_kv_heads,
                    max_union,
                ),
                dtype=torch.int32,
                device=device,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.msa_union_counts",
                shape=(query.max_batch, max_q_tiles_per_req, query.num_kv_heads),
                dtype=torch.int32,
                device=device,
            )
        )
    if query.caller_owned_placeholders:
        if not query.has_sinks:
            sink_shape = (1, heads) if query.sink_layout == "row" else (heads,)
            specs.append(
                ScratchBufferSpec(
                    name="paged_nvfp4.dummy_sinks",
                    shape=sink_shape,
                    dtype=torch.float32,
                    device=device,
                )
            )
        if not query.has_factored_relative_bias:
            specs.append(
                ScratchBufferSpec(
                    name="paged_nvfp4.dummy_rel_proj",
                    shape=(1, REL_RANK),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )
    return tuple(specs)


@dataclass(frozen=True)
class Binding:
    """Bound tensors for one prepared ``paged_nvfp4`` prefill invocation."""

    plan: Plan
    q: torch.Tensor
    k_cache: torch.Tensor
    k_scales: torch.Tensor
    v_cache: torch.Tensor
    v_scales: torch.Tensor
    output: torch.Tensor
    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    sinks: torch.Tensor
    relative_bias_factors: torch.Tensor
    relative_bias_projection: torch.Tensor
    softmax_scale: float
    split_o: torch.Tensor | None = None
    split_lse: torch.Tensor | None = None
    q2k_indices: torch.Tensor | None = None
    msa_union_blocks: torch.Tensor | None = None
    msa_union_masks: torch.Tensor | None = None
    msa_union_counts: torch.Tensor | None = None


@dataclass(frozen=True)
class PreparedPagedNVFP4:
    query: PagedNVFP4Query
    config: PagedNVFP4Config
    device: torch.device
    programs: dict
    dummy_sinks: torch.Tensor | None
    dummy_rel_proj: torch.Tensor | None

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return scratch_specs(self.query, self.config, self.device)

    def bind(
        self,
        *,
        plan: Plan,
        scratch,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        k_scales: torch.Tensor,
        v_cache: torch.Tensor,
        v_scales: torch.Tensor,
        output: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        attention_sink_bias: torch.Tensor | None = None,
        relative_bias_factors: torch.Tensor | None = None,
        relative_bias_projection: torch.Tensor | None = None,
        q2k_indices: torch.Tensor | None = None,
        softmax_scale: float | None = None,
    ) -> Binding:
        query = self.query
        _validate_operand(
            "q", q, device=self.device, rank=3, align=16, dtype=torch.bfloat16
        )
        _validate_operand(
            "output", output, device=self.device, rank=3, align=16, dtype=torch.bfloat16
        )
        _validate_operand(
            "page_table",
            page_table,
            device=self.device,
            rank=2,
            align=4,
            dtype=torch.int32,
        )
        _validate_operand(
            "cache_seqlens",
            cache_seqlens,
            device=self.device,
            rank=1,
            align=4,
            dtype=torch.int32,
        )
        _validate_operand(
            "cu_seqlens_q",
            cu_seqlens_q,
            device=self.device,
            rank=1,
            align=4,
            dtype=torch.int32,
        )

        batch = int(cache_seqlens.shape[0])
        total_q = int(q.shape[0])
        if batch <= 0 or batch > query.max_batch:
            raise ValueError(f"batch {batch} out of range (1..{query.max_batch})")
        if total_q <= 0 or total_q > query.max_total_q:
            raise ValueError(f"total_q {total_q} out of range (1..{query.max_total_q})")
        if tuple(q.shape[1:]) != (query.num_q_heads, query.head_dim_qk):
            raise ValueError(f"q shape mismatch: {tuple(q.shape)}")
        if tuple(output.shape) != (total_q, query.num_q_heads, query.head_dim_vo):
            raise ValueError(f"output shape mismatch: {tuple(output.shape)}")
        if int(page_table.shape[0]) != batch:
            raise ValueError(f"page_table batch {page_table.shape[0]} != {batch}")
        if int(cu_seqlens_q.shape[0]) != batch + 1:
            raise ValueError(f"cu_seqlens_q len {cu_seqlens_q.shape[0]} != {batch + 1}")

        k_cache_u8 = _as_u8_operand("k_cache", k_cache, (torch.uint8,))
        k_scales_u8 = _as_u8_operand(
            "k_scales", k_scales, (torch.uint8, torch.float8_e4m3fn)
        )
        v_cache_u8 = _as_u8_operand("v_cache", v_cache, (torch.uint8,))
        v_scales_u8 = _as_u8_operand(
            "v_scales", v_scales, (torch.uint8, torch.float8_e4m3fn)
        )
        _validate_operand("k_cache", k_cache_u8, device=self.device, rank=4, align=16)
        _validate_operand("k_scales", k_scales_u8, device=self.device, rank=4, align=8)
        _validate_operand("v_cache", v_cache_u8, device=self.device, rank=4, align=16)
        _validate_operand("v_scales", v_scales_u8, device=self.device, rank=4, align=8)

        pages = int(k_cache_u8.shape[0])
        if (
            int(k_scales_u8.shape[0]) != pages
            or int(v_cache_u8.shape[0]) != pages
            or int(v_scales_u8.shape[0]) != pages
        ):
            raise ValueError(
                "k_cache, k_scales, v_cache, and v_scales must have identical page counts"
            )
        if tuple(k_cache_u8.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_qk // 2,
        ):
            raise ValueError(f"k_cache shape mismatch: {tuple(k_cache_u8.shape)}")
        if tuple(k_scales_u8.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_qk // 16,
        ):
            raise ValueError(f"k_scales shape mismatch: {tuple(k_scales_u8.shape)}")
        if tuple(v_cache_u8.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_vo // 2,
        ):
            raise ValueError(f"v_cache shape mismatch: {tuple(v_cache_u8.shape)}")
        if tuple(v_scales_u8.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_vo // 16,
        ):
            raise ValueError(f"v_scales shape mismatch: {tuple(v_scales_u8.shape)}")

        specs = self.scratch_specs()
        buffers = tuple(scratch)
        if len(buffers) != len(specs):
            raise ValueError(
                f"scratch buffer count mismatch: expected {len(specs)}, got {len(buffers)}"
            )
        sliced = {
            spec.name: _slice_scratch(buf, spec)
            for spec, buf in zip(specs, buffers, strict=True)
        }

        if query.has_sinks:
            if attention_sink_bias is None:
                raise ValueError("plan requires attention_sink_bias")
            _validate_operand(
                "attention_sink_bias",
                attention_sink_bias,
                device=self.device,
                rank=_operand_rank("sinks", query),
                align=4,
                dtype=torch.float32,
            )
            expected_sink_shape = (
                (total_q, query.num_q_heads)
                if query.sink_layout == "row"
                else (query.num_q_heads,)
            )
            if tuple(attention_sink_bias.shape) != expected_sink_shape:
                raise ValueError(
                    f"attention_sink_bias shape {tuple(attention_sink_bias.shape)} != {expected_sink_shape}"
                )
            sinks = attention_sink_bias
        else:
            if attention_sink_bias is not None:
                raise ValueError(
                    "attention_sink_bias passed to plan with has_sinks=False"
                )
            sinks = sliced.get("paged_nvfp4.dummy_sinks", self.dummy_sinks)

        if query.has_factored_relative_bias:
            if relative_bias_factors is None or relative_bias_projection is None:
                raise ValueError(
                    "factored relative bias requires both factors and projection"
                )
            _validate_operand(
                "relative_bias_factors",
                relative_bias_factors,
                device=self.device,
                rank=3,
                align=4,
                dtype=torch.bfloat16,
            )
            _validate_operand(
                "relative_bias_projection",
                relative_bias_projection,
                device=self.device,
                rank=2,
                align=4,
                dtype=torch.bfloat16,
            )
            if tuple(relative_bias_factors.shape) != (
                total_q,
                query.num_q_heads,
                REL_RANK,
            ):
                raise ValueError(
                    f"relative_bias_factors shape mismatch: {tuple(relative_bias_factors.shape)}"
                )
            if int(relative_bias_projection.shape[1]) != REL_RANK:
                raise ValueError(
                    f"relative_bias_projection rank {relative_bias_projection.shape[1]} != {REL_RANK}"
                )
            rel_fac, rel_proj = relative_bias_factors, relative_bias_projection
        else:
            if (
                relative_bias_factors is not None
                or relative_bias_projection is not None
            ):
                raise ValueError(
                    "factored relative bias passed to plan with has_factored_relative_bias=False"
                )
            rel_fac = q
            rel_proj = sliced.get("paged_nvfp4.dummy_rel_proj", self.dummy_rel_proj)

        if query.msa_block_sparse:
            if q2k_indices is None:
                raise ValueError("MSA block-sparse paged_nvfp4 requires q2k_indices")
            _validate_operand(
                "q2k_indices",
                q2k_indices,
                device=self.device,
                rank=3,
                align=4,
                dtype=torch.int32,
            )
            if not q2k_indices.is_contiguous():
                raise ValueError("q2k_indices must be contiguous")
            if (
                int(q2k_indices.shape[0]) != query.num_kv_heads
                or int(q2k_indices.shape[2]) != MSA_TOPK
            ):
                raise ValueError(
                    "q2k_indices must have shape "
                    f"({query.num_kv_heads}, >=total_q, {MSA_TOPK}), "
                    f"got {tuple(q2k_indices.shape)}"
                )
            if int(q2k_indices.shape[1]) < total_q:
                raise ValueError(
                    "q2k_indices total_q_capacity is smaller than the query tensor"
                )
        elif q2k_indices is not None:
            raise ValueError(
                "q2k_indices can only be supplied for MSA block-sparse plans"
            )

        scale = (
            float(softmax_scale)
            if softmax_scale is not None
            else query.head_dim_qk**-0.5
        )
        return Binding(
            plan=plan,
            q=q,
            k_cache=k_cache_u8,
            k_scales=k_scales_u8,
            v_cache=v_cache_u8,
            v_scales=v_scales_u8,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            sinks=sinks,
            relative_bias_factors=rel_fac,
            relative_bias_projection=rel_proj,
            softmax_scale=scale,
            split_o=sliced.get("paged_nvfp4.split_o"),
            split_lse=sliced.get("paged_nvfp4.split_lse"),
            q2k_indices=q2k_indices,
            msa_union_blocks=sliced.get("paged_nvfp4.msa_union_blocks"),
            msa_union_masks=sliced.get("paged_nvfp4.msa_union_masks"),
            msa_union_counts=sliced.get("paged_nvfp4.msa_union_counts"),
        )

    def run(self, binding: Binding) -> torch.Tensor:
        max_q = min(int(binding.q.shape[0]), self.query.max_q_per_req)
        if max_q <= 0:
            return binding.output
        split_kv = self.config.split_kv
        forward_output = binding.split_o if split_kv else binding.output
        tensors = {
            "q": binding.q,
            "k_cache": binding.k_cache,
            "k_scales": binding.k_scales,
            "v_cache": binding.v_cache,
            "v_scales": binding.v_scales,
            "page_table": binding.page_table,
            "cache_seqlens": binding.cache_seqlens,
            "cu_seqlens_q": binding.cu_seqlens_q,
            "output": forward_output,
            "sinks": binding.sinks,
            "relative_bias_factors": binding.relative_bias_factors,
            "relative_bias_projection": binding.relative_bias_projection,
        }
        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            if self.query.msa_block_sparse:
                union_tensors = {
                    "q2k_indices": binding.q2k_indices,
                    "page_table": binding.page_table,
                    "cache_seqlens": binding.cache_seqlens,
                    "cu_seqlens_q": binding.cu_seqlens_q,
                    "msa_union_blocks": binding.msa_union_blocks,
                    "msa_union_masks": binding.msa_union_masks,
                    "msa_union_counts": binding.msa_union_counts,
                }
                union_args = _pack_operands(_MSA_UNION_OPERANDS, union_tensors)
                run_compiled(
                    self.programs["msa_union"],
                    (*union_args, Int32(max_q), stream),
                )
            args = _pack_operands(_PREFILL_OPERANDS, tensors)
            partial_lse_arg = (
                _kernel_operand(binding.split_lse, cutlass.Float32, 4)
                if split_kv
                else None
            )
            union_blocks_arg = (
                _kernel_operand(binding.msa_union_blocks, cutlass.Int32, 4)
                if self.query.msa_block_sparse
                else None
            )
            union_masks_arg = (
                _kernel_operand(binding.msa_union_masks, cutlass.Int32, 4)
                if self.query.msa_block_sparse
                else None
            )
            union_counts_arg = (
                _kernel_operand(binding.msa_union_counts, cutlass.Int32, 4)
                if self.query.msa_block_sparse
                else None
            )
            work_slots = Int32(max(self.config.work_slots, 1))
            partial_rows_cap = Int32(max(self.config.partial_rows_capacity, 1))
            run_compiled(
                self.programs["forward"],
                (
                    *args,
                    partial_lse_arg,
                    union_blocks_arg,
                    union_masks_arg,
                    union_counts_arg,
                    Int32(max_q),
                    work_slots,
                    partial_rows_cap,
                    Float32(binding.softmax_scale),
                    stream,
                ),
            )
            if split_kv:
                merge_tensors = {
                    "split_o": binding.split_o,
                    "split_lse": binding.split_lse,
                    "cache_seqlens": binding.cache_seqlens,
                    "cu_seqlens_q": binding.cu_seqlens_q,
                    "output": binding.output,
                }
                merge_args = _pack_operands(_MERGE_OPERANDS, merge_tensors)
                run_compiled(
                    self.programs["merge"],
                    (*merge_args, work_slots, partial_rows_cap, stream),
                )
        return binding.output


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be paged_nvfp4.Caps")
    if invocation:
        raise ValueError("paged_nvfp4 declarations carry no invocation metadata")
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    query = PagedNVFP4Query(
        kv_format=caps.kv_format,
        num_q_heads=int(caps.num_q_heads),
        num_kv_heads=int(caps.num_kv_heads),
        head_dim_qk=int(caps.head_dim_qk),
        head_dim_vo=int(caps.head_dim_vo),
        page_size=int(caps.page_size),
        max_batch=int(caps.max_batch),
        max_q_per_req=int(caps.max_q_per_req),
        window_left=int(caps.window_left),
        causal=bool(caps.causal),
        has_sinks=bool(caps.has_sinks),
        sink_layout=caps.sink_layout,
        has_factored_relative_bias=bool(caps.has_factored_relative_bias),
        msa_block_sparse=bool(caps.msa_block_sparse),
        caller_owned_placeholders=bool(caps.caller_owned_placeholders),
    )
    validate_query(query)
    compile_query = replace(query, autotune_effort="default")

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.paged_nvfp4._preparation:compile_paged_nvfp4",
                TUNING.encode_query(compile_query),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def mem_reqs(config, detected):
        specs = scratch_specs(query, config, torch.device("cuda", detected.ordinal))
        return MemoryRequirements(scratch=specs)

    def materialize(selection, detected):
        cfg = selection.config
        programs = compile_paged_nvfp4(
            TUNING.encode_query(compile_query), cfg.to_dict(), detected.ordinal
        )
        load_programs(programs)
        dev = torch.device("cuda", detected.ordinal)
        if query.caller_owned_placeholders:
            d_sinks = d_rel_proj = None
        else:
            s_shape = (
                (1, query.num_q_heads)
                if query.sink_layout == "row"
                else (query.num_q_heads,)
            )
            d_sinks = (
                allocate_constant(s_shape, dtype=torch.float32, device=dev).zero_()
                if not query.has_sinks
                else None
            )
            d_rel_proj = (
                allocate_constant(
                    (1, REL_RANK), dtype=torch.bfloat16, device=dev
                ).zero_()
                if not query.has_factored_relative_bias
                else None
            )
        state = PreparedPagedNVFP4(
            query=query,
            config=cfg,
            device=dev,
            programs=programs,
            dummy_sinks=d_sinks,
            dummy_rel_proj=d_rel_proj,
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
