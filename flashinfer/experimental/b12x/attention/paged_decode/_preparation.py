"""Prepared paged decode/verify attention: declaration, compilation, execution."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32
from cutlass.cute.runtime import from_dlpack

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x.attention._shared._relative_prep import make_dummy_part
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from .._shared.nvfp4 import is_nvfp4_kv_format
from ._kernel import MSA_TOPK
from ._kv_write import compile_paged_kv_write, kv_write_operands
from ._tuning import TUNING, PagedDecodeConfig, PagedDecodeQuery, _consumer_warps

_FORWARD_ID = "attention.paged_decode.forward"
_MERGE_ID = "attention.paged_decode.merge"
_COMPILE_VERSION = 12
_KV_CUTE_DTYPE = {
    "bfloat16": cutlass.BFloat16,
    "float8_e4m3fn": cutlass.Uint8,
    "nvfp4_4o6k": cutlass.Uint8,
    "nvfp4_4o6kv": cutlass.Uint8,
}

# (name, rank, cutlass dtype or marker, assumed alignment or marker) in launch order.
_FORWARD_OPERANDS = (
    ("q", 3, cutlass.BFloat16, 16),
    ("k_cache", 4, "kv", 16),
    ("v_cache", 4, "kv", 16),
    ("page_table", 2, cutlass.Int32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("output", 3, cutlass.BFloat16, 16),
    ("o_part", 4, cutlass.Float32, 16),
    ("lse_part", 3, cutlass.Float32, 4),
    ("sinks", "sinks", cutlass.Float32, 4),
    ("k_descale", "descale", "descale", "k_scale"),
    ("v_descale", "descale", "descale", "v_scale"),
    ("relative_bias", 3, cutlass.BFloat16, 2),
    ("tail_k_cache", 4, "kv", 16),
    ("tail_v_cache", 4, "kv", 16),
    ("tail_k_scales", "descale", "descale", "k_scale"),
    ("tail_v_scales", "descale", "descale", "v_scale"),
)
_MERGE_OPERANDS = (
    ("o_part", 4, cutlass.Float32, 16),
    ("lse_part", 3, cutlass.Float32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("output", 3, cutlass.BFloat16, 16),
    ("sinks", "sinks", cutlass.Float32, 4),
)


def _operand_dtype(dtype, query: PagedDecodeQuery):
    if dtype == "kv":
        return _KV_CUTE_DTYPE[query.kv_dtype]
    if dtype == "descale":
        return cutlass.Uint8 if is_nvfp4_kv_format(query.kv_dtype) else cutlass.Float32
    return dtype


def _operand_rank(rank, query: PagedDecodeQuery) -> int:
    if rank == "descale":
        if is_nvfp4_kv_format(query.kv_dtype):
            return 4
        return 2 if query.descale_layout == "head" else 1
    if rank == "sinks":
        return 2 if query.sink_layout == "row" else 1
    return rank


def _nvfp4_scale_align(head_dim: int) -> int:
    return 8 if (head_dim // 16) % 8 == 0 else 4


def _operand_align(align, query: PagedDecodeQuery) -> int:
    if align == "k_scale":
        return (
            _nvfp4_scale_align(query.head_dim_qk)
            if is_nvfp4_kv_format(query.kv_dtype)
            else 4
        )
    if align == "v_scale":
        return (
            _nvfp4_scale_align(query.head_dim_vo)
            if is_nvfp4_kv_format(query.kv_dtype)
            else 4
        )
    return align


def _fake_operand(dtype, rank: int, align: int):
    """Compile-time stand-in: every extent dynamic, innermost stride 1."""
    from cutlass.cute.runtime import make_fake_tensor

    shape = tuple(cute.sym_int(32) for _ in range(rank))
    strides = tuple(1 if idx == rank - 1 else cute.sym_int(64) for idx in range(rank))
    return make_fake_tensor(dtype, shape, strides, assumed_align=align)


def _kernel_operand(tensor: torch.Tensor, dtype, align: int):
    """Launch-time operand matching ``_fake_operand``'s dynamic layout."""
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"paged_decode operands must be contiguous in the last dim, got {tensor.stride()}"
        )
    converted = from_dlpack(tensor, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def _validate_operand(name, tensor, *, device, rank, align, aligned_strides=False):
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.ndim != rank or tensor.stride(-1) != 1:
        raise ValueError(f"{name} must have rank {rank} and a unit inner stride")
    if tensor.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")
    if aligned_strides and any(
        stride * tensor.element_size() % align for stride in tensor.stride()[:-1]
    ):
        raise ValueError(f"{name} outer strides must be {align}-byte aligned")


def _forward_kernel(query: PagedDecodeQuery, config: PagedDecodeConfig):
    from ._kernel import PagedDecodeKernel

    return PagedDecodeKernel(
        group_size=query.group_size,
        max_q_per_req=query.max_q_per_req,
        window_left=query.window_left,
        has_sinks=query.has_sinks,
        split_kv=config.split_kv,
        stage_rows=config.stage_rows,
        num_stages=config.num_stages,
        min_tiles_per_split=config.min_tiles_per_split,
        num_consumer_warps=_consumer_warps(query),
        head_dim_qk=query.head_dim_qk,
        head_dim_vo=query.head_dim_vo,
        page_size=query.page_size,
        head_splits=config.head_splits,
        causal=query.causal,
        kv_format=query.kv_dtype,
        descale_layout=query.descale_layout,
        has_relative_bias=query.has_relative_bias,
        sink_layout=query.sink_layout,
        tail_pages_per_request=query.tail_pages_per_request,
        msa_block_sparse=query.msa_block_sparse,
        has_tree_mask=query.has_tree_mask,
    )


def _merge_kernel(query: PagedDecodeQuery, config: PagedDecodeConfig):
    from ._kernel import PagedDecodeMergeKernel

    heads_per_cta = next(h for h in (4, 2, 1) if query.num_q_heads % h == 0)
    return PagedDecodeMergeKernel(
        num_q_heads=query.num_q_heads,
        max_q_per_req=query.max_q_per_req,
        min_tiles_per_split=config.min_tiles_per_split,
        stage_rows=config.stage_rows,
        head_dim_vo=query.head_dim_vo,
        window_left=query.window_left,
        heads_per_cta=heads_per_cta,
        has_sinks=query.has_sinks,
        sink_layout=query.sink_layout,
        msa_block_sparse=query.msa_block_sparse,
    )


# Batch capacity, SM count and the split budget size scratch and the launch
# grid only (the kernels read the split extent from the partial buffers), so
# every batch bucket of a layer family shares one pair of programs.
_LAUNCH_ONLY_FIELDS = frozenset(("max_batch", "sm_count", "max_splits"))


def _compile_key(query: PagedDecodeQuery, config: PagedDecodeConfig) -> tuple:
    fields = {
        **TUNING.encode_query(query),
        **config.to_dict(),
        "num_consumer_warps": _consumer_warps(query),
    }
    excluded = _LAUNCH_ONLY_FIELDS | {"autotune_effort"}
    return tuple(sorted((k, v) for k, v in fields.items() if k not in excluded))


@program_cache(scope="preparation")
def compile_paged_decode(query_payload, config_payload, ordinal):
    """Compile the selected forward kernel (and split merge) from metadata only."""
    query = PagedDecodeQuery(**dict(query_payload))
    config = PagedDecodeConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    key = _compile_key(query, config)
    programs = {}
    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        fwd_args = [
            _fake_operand(
                _operand_dtype(dt, query),
                _operand_rank(rank, query),
                _operand_align(align, query),
            )
            for _, rank, dt, align in _FORWARD_OPERANDS
        ]
        q2k_arg = _fake_operand(cutlass.Int32, 3, 4) if query.msa_block_sparse else None
        tree_mask_arg = (
            _fake_operand(cutlass.Int32, 1, 4) if query.has_tree_mask else None
        )
        programs["forward"] = b12x_compile(
            _forward_kernel(query, config),
            *fwd_args,
            q2k_arg,
            tree_mask_arg,
            Float32(1.0),
            stream,
            compile_spec=KernelCompileSpec.from_key(_FORWARD_ID, _COMPILE_VERSION, key),
        )
        if config.split_kv:
            merge_args = [
                _fake_operand(dt, _operand_rank(rank, query), align)
                for _, rank, dt, align in _MERGE_OPERANDS
            ]
            programs["merge"] = b12x_compile(
                _merge_kernel(query, config),
                *merge_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MERGE_ID, _COMPILE_VERSION, key
                ),
            )
        programs["kv_write"] = compile_paged_kv_write(
            kv_dtype=query.kv_dtype,
            num_kv_heads=query.num_kv_heads,
            head_dim_k=query.head_dim_qk,
            head_dim_v=query.head_dim_vo,
            page_size=query.page_size,
            stream=stream,
        )
    return programs


def scratch_specs(query: PagedDecodeQuery, config: PagedDecodeConfig, device):
    """FP32 split partials for the full row capacity (one set per device,
    reused by every layer that shares the geometry)."""
    if not config.split_kv and not query.caller_owned_placeholders:
        return ()
    rows = query.max_total_q if config.split_kv else 1
    heads = query.num_q_heads
    splits = config.max_splits if config.split_kv else 1
    partials = (
        ScratchBufferSpec(
            name="paged_decode.o_part",
            shape=(rows, heads, splits, query.head_dim_vo),
            dtype=torch.float32,
            device=device,
        ),
        ScratchBufferSpec(
            name="paged_decode.lse_part",
            shape=(rows, heads, splits),
            dtype=torch.float32,
            device=device,
        ),
    )
    if not query.caller_owned_placeholders:
        return partials
    return (
        *partials,
        ScratchBufferSpec(
            name="paged_decode.unused_sinks",
            shape=(query.num_q_heads,),
            dtype=torch.float32,
            device=device,
        ),
        ScratchBufferSpec(
            name="paged_decode.unused_descale",
            shape=(1, query.num_kv_heads) if query.descale_layout == "head" else (1,),
            dtype=torch.float32,
            device=device,
        ),
    )


@dataclass(frozen=True, kw_only=True)
class Binding:
    plan: Plan
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    output: torch.Tensor
    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    o_part: torch.Tensor
    lse_part: torch.Tensor
    sinks: torch.Tensor
    k_descale: torch.Tensor
    v_descale: torch.Tensor
    relative_bias: torch.Tensor
    tail_k_cache: torch.Tensor
    tail_v_cache: torch.Tensor
    tail_k_scales: torch.Tensor
    tail_v_scales: torch.Tensor
    softmax_scale: float
    q2k_indices: torch.Tensor | None = None
    tree_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class PreparedPagedDecode:
    query: PagedDecodeQuery
    config: PagedDecodeConfig
    device: torch.device
    programs: dict
    dummy_part: tuple[torch.Tensor, torch.Tensor]
    dummy_sinks: torch.Tensor
    dummy_descale: torch.Tensor

    def bind(
        self,
        *,
        plan: Plan,
        scratch,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        output: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        attention_sink_bias: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        relative_attention_bias: torch.Tensor | None = None,
        tail_k_cache: torch.Tensor | None = None,
        tail_v_cache: torch.Tensor | None = None,
        tail_k_scales: torch.Tensor | None = None,
        tail_v_scales: torch.Tensor | None = None,
        q2k_indices: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        softmax_scale: float | None = None,
    ) -> Binding:
        """Validate caller tensors against the prepared contract (no allocation,
        so binding inside CUDA graph capture is safe)."""
        query, cfg = self.query, self.config
        nvfp4 = is_nvfp4_kv_format(query.kv_dtype)
        tensors = {
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "output": output,
            "page_table": page_table,
            "cache_seqlens": cache_seqlens,
            "cu_seqlens_q": cu_seqlens_q,
        }
        for name, rank, _, align in _FORWARD_OPERANDS:
            if name in tensors:
                _validate_operand(
                    name,
                    tensors[name],
                    device=self.device,
                    rank=_operand_rank(rank, query),
                    align=_operand_align(align, query),
                    aligned_strides=name in ("q", "k_cache", "v_cache"),
                )
        kv_dtype = (
            torch.bfloat16
            if query.kv_dtype == "bfloat16"
            else (torch.uint8 if nvfp4 else torch.float8_e4m3fn)
        )
        batch = int(cache_seqlens.shape[0])
        if not 0 < batch <= query.max_batch:
            raise ValueError(
                f"batch {batch} exceeds the planned capacity {query.max_batch}"
            )
        if tuple(cu_seqlens_q.shape) != (batch + 1,) or page_table.shape[0] != batch:
            raise ValueError("page_table / cu_seqlens_q disagree with cache_seqlens")
        for name, tensor in (
            ("page_table", page_table),
            ("cache_seqlens", cache_seqlens),
            ("cu_seqlens_q", cu_seqlens_q),
        ):
            if tensor.dtype != torch.int32 or tensor.stride(-1) != 1:
                raise ValueError(f"{name} must be int32 with a unit inner stride")
        total_q = int(q.shape[0])
        if total_q > query.max_total_q or q.dtype != torch.bfloat16:
            raise ValueError("q exceeds the planned rows or is not BF16")
        if tuple(q.shape[1:]) != (query.num_q_heads, query.head_dim_qk):
            raise ValueError(f"q must be [T, {query.num_q_heads}, {query.head_dim_qk}]")
        if tuple(output.shape) != (total_q, query.num_q_heads, query.head_dim_vo):
            raise ValueError("output must be [T, Hq, head_dim_vo]")
        if output.dtype != torch.bfloat16 or output.stride(-1) != 1:
            raise ValueError("output must be BF16 with a unit inner stride")
        for name, cache, dim in (
            (
                "k_cache",
                k_cache,
                query.head_dim_qk // 2 if nvfp4 else query.head_dim_qk,
            ),
            (
                "v_cache",
                v_cache,
                query.head_dim_vo // 2 if nvfp4 else query.head_dim_vo,
            ),
        ):
            if cache.ndim != 4 or tuple(cache.shape[1:]) != (
                query.page_size,
                query.num_kv_heads,
                dim,
            ):
                raise ValueError(
                    f"{name} must be [pages, {query.page_size}, {query.num_kv_heads}, {dim}]"
                )
            allowed = (
                (kv_dtype, torch.uint8)
                if query.kv_dtype == "float8_e4m3fn"
                else (kv_dtype,)
            )
            if cache.dtype not in allowed:
                raise ValueError(f"{name} dtype {cache.dtype} differs from {kv_dtype}")
            if any(stride <= 0 for stride in cache.stride()[:-1]) or (
                not nvfp4 and cache.stride(0) % (cfg.stage_rows * cache.stride(1))
            ):
                raise ValueError(
                    f"{name} must have positive outer strides and a page stride "
                    "divisible by the KV stage stride"
                )
        if query.tail_pages_per_request:
            for name, tail, dim in (
                (
                    "tail_k_cache",
                    tail_k_cache,
                    query.head_dim_qk // 2 if nvfp4 else query.head_dim_qk,
                ),
                (
                    "tail_v_cache",
                    tail_v_cache,
                    query.head_dim_vo // 2 if nvfp4 else query.head_dim_vo,
                ),
            ):
                if tail is None:
                    raise ValueError(f"{name} is required by the private-tail plan")
                _validate_operand(
                    name,
                    tail,
                    device=self.device,
                    rank=4,
                    align=16,
                    aligned_strides=True,
                )
                allowed_tail = (
                    (kv_dtype, torch.uint8)
                    if query.kv_dtype == "float8_e4m3fn"
                    else (kv_dtype,)
                )
                if (
                    tuple(tail.shape)
                    != (
                        batch * query.tail_pages_per_request,
                        query.page_size,
                        query.num_kv_heads,
                        dim,
                    )
                    or tail.dtype not in allowed_tail
                    or any(s <= 0 for s in tail.stride()[:-1])
                    or (
                        not nvfp4 and tail.stride(0) % (cfg.stage_rows * tail.stride(1))
                    )
                ):
                    raise ValueError(
                        f"{name} must match the private page capacity, dtype and head geometry"
                    )
        elif (
            tail_k_cache is not None
            or tail_v_cache is not None
            or tail_k_scales is not None
            or tail_v_scales is not None
        ):
            raise ValueError("the plan was declared without private tail pages")
        else:
            tail_k_cache, tail_v_cache = k_cache, v_cache
        if k_cache.shape[0] != v_cache.shape[0]:
            raise ValueError("k_cache and v_cache must have the same page count")
        if query.caller_owned_placeholders:
            specs = scratch_specs(query, cfg, self.device)
            buffers = tuple(scratch)
            if len(buffers) != len(specs):
                raise ValueError(
                    "paged_decode scratch must match its prepared specifications"
                )
            for spec, buf in zip(specs, buffers, strict=True):
                if (
                    buf.device != self.device
                    or not buf.is_contiguous()
                    or buf.nbytes < spec.nbytes
                ):
                    raise ValueError(
                        f"{spec.name} scratch must cover its prepared capacity on the device"
                    )
                if buf.data_ptr() % (16 if spec.name == "paged_decode.o_part" else 4):
                    raise ValueError(f"{spec.name} scratch is not aligned")
            placeholders = tuple(
                buf.view(torch.uint8)
                .view(-1)[: spec.nbytes]
                .view(torch.float32)
                .view(spec.shape)
                for spec, buf in zip(specs, buffers, strict=True)
            )
        else:
            placeholders = None
        if nvfp4:
            if k_descale is not None or v_descale is not None:
                raise ValueError(
                    "NVFP4 KV uses k_scales/v_scales, not FP8 k_descale/v_descale"
                )
            if k_scales is None or v_scales is None:
                raise ValueError("NVFP4 KV requires k_scales and v_scales")
            scales_u8 = []
            for name, scale, head_dim in (
                ("k_scales", k_scales, query.head_dim_qk),
                ("v_scales", v_scales, query.head_dim_vo),
            ):
                dim = head_dim // 16
                if scale.dtype not in (torch.uint8, torch.float8_e4m3fn):
                    raise ValueError(
                        f"{name} dtype must be torch.uint8 or torch.float8_e4m3fn, got {scale.dtype}"
                    )
                scale_u8 = (
                    scale if scale.dtype == torch.uint8 else scale.view(torch.uint8)
                )
                _validate_operand(
                    name,
                    scale_u8,
                    device=self.device,
                    rank=4,
                    align=_nvfp4_scale_align(head_dim),
                    aligned_strides=True,
                )
                if scale_u8.shape[0] != k_cache.shape[0]:
                    raise ValueError(
                        "k_cache, k_scales, v_cache, and v_scales must have the same page count"
                    )
                if tuple(scale_u8.shape[1:]) != (
                    query.page_size,
                    query.num_kv_heads,
                    dim,
                ) or any(s <= 0 for s in scale_u8.stride()[:-1]):
                    raise ValueError(
                        f"{name} must be [pages, {query.page_size}, {query.num_kv_heads}, {dim}] with positive outer strides"
                    )
                scales_u8.append(scale_u8)
            k_descale, v_descale = scales_u8
            if query.tail_pages_per_request:
                if tail_k_scales is None or tail_v_scales is None:
                    raise ValueError(
                        "NVFP4 private-tail plans require tail_k_scales and tail_v_scales"
                    )
                tail_scales_u8 = []
                for name, scale, head_dim in (
                    ("tail_k_scales", tail_k_scales, query.head_dim_qk),
                    ("tail_v_scales", tail_v_scales, query.head_dim_vo),
                ):
                    dim = head_dim // 16
                    if scale.dtype not in (torch.uint8, torch.float8_e4m3fn):
                        raise ValueError(
                            f"{name} dtype must be torch.uint8 or torch.float8_e4m3fn, got {scale.dtype}"
                        )
                    scale_u8 = (
                        scale if scale.dtype == torch.uint8 else scale.view(torch.uint8)
                    )
                    _validate_operand(
                        name,
                        scale_u8,
                        device=self.device,
                        rank=4,
                        align=_nvfp4_scale_align(head_dim),
                        aligned_strides=True,
                    )
                    if tuple(scale_u8.shape) != (
                        batch * query.tail_pages_per_request,
                        query.page_size,
                        query.num_kv_heads,
                        dim,
                    ) or any(s <= 0 for s in scale_u8.stride()[:-1]):
                        raise ValueError(
                            f"{name} must match the private page capacity and scale geometry"
                        )
                    tail_scales_u8.append(scale_u8)
                tail_k_scales_bound, tail_v_scales_bound = tail_scales_u8
            else:
                tail_k_scales_bound, tail_v_scales_bound = k_descale, v_descale
        elif query.kv_dtype == "float8_e4m3fn":
            if (
                k_scales is not None
                or v_scales is not None
                or tail_k_scales is not None
                or tail_v_scales is not None
            ):
                raise ValueError("k_scales/v_scales are only valid for NVFP4 KV")
            k_cache, v_cache = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
            tail_k_cache, tail_v_cache = (
                tail_k_cache.view(torch.uint8),
                tail_v_cache.view(torch.uint8),
            )
            if k_descale is None or v_descale is None:
                raise ValueError("FP8 KV requires k_descale and v_descale")
            want = {
                "tensor": (1,),
                "request": (batch,),
                "head": (batch, query.num_kv_heads),
            }[query.descale_layout]
            scales = []
            for name, scale in (("k_descale", k_descale), ("v_descale", v_descale)):
                if query.descale_layout == "tensor":
                    scale = scale.reshape(1)
                _validate_operand(
                    name,
                    scale,
                    device=self.device,
                    rank=len(want),
                    align=4,
                )
                if (
                    scale.dtype != torch.float32
                    or tuple(scale.shape) != want
                    or (scale.stride(-1) != 1)
                ):
                    raise ValueError(
                        f"{name} must be float32 {want} with a unit inner stride"
                    )
                scales.append(scale)
            k_descale, v_descale = scales
            tail_k_scales_bound, tail_v_scales_bound = k_descale, v_descale
        else:
            if (
                k_scales is not None
                or v_scales is not None
                or tail_k_scales is not None
                or tail_v_scales is not None
            ):
                raise ValueError("k_scales/v_scales are only valid for NVFP4 KV")
            k_descale = v_descale = (
                self.dummy_descale if placeholders is None else placeholders[3]
            )
            tail_k_scales_bound, tail_v_scales_bound = k_descale, v_descale
        if query.has_sinks:
            per_row = query.sink_layout == "row"
            if (
                attention_sink_bias is None
                or attention_sink_bias.dtype != torch.float32
                or attention_sink_bias.ndim != (2 if per_row else 1)
                or attention_sink_bias.shape[-1] != query.num_q_heads
                or (per_row and attention_sink_bias.shape[0] < total_q)
            ):
                raise ValueError(
                    "attention_sink_bias must be float32 "
                    + (
                        f"[at least {total_q}, {query.num_q_heads}]"
                        if per_row
                        else f"[{query.num_q_heads}]"
                    )
                )
            sinks = attention_sink_bias
            _validate_operand(
                "attention_sink_bias",
                sinks,
                device=self.device,
                rank=2 if per_row else 1,
                align=4,
            )
        elif attention_sink_bias is not None:
            raise ValueError("the plan was declared without attention sinks")
        else:
            sinks = self.dummy_sinks if placeholders is None else placeholders[2]
        if query.has_relative_bias:
            bias = relative_attention_bias
            if bias is None or bias.dtype != torch.bfloat16:
                raise ValueError(
                    "relative_attention_bias must be BF16 [rows, num_q_heads, extent]"
                )
            _validate_operand(
                "relative_attention_bias", bias, device=self.device, rank=3, align=2
            )
            if (
                bias.shape[0] < total_q
                or bias.shape[1] != query.num_q_heads
                or bias.shape[2] < 1
            ):
                raise ValueError(
                    "relative_attention_bias must be "
                    f"[at least {total_q}, {query.num_q_heads}, extent], "
                    f"got {tuple(bias.shape)}"
                )
        elif relative_attention_bias is not None:
            raise ValueError("the plan was declared without a relative bias")
        else:
            # Never read; q satisfies the operand's rank, dtype and alignment.
            bias = q
        if placeholders is not None:
            o_part, lse_part = placeholders[:2]
        elif cfg.split_kv:
            # Full-capacity partial buffers: the split extent is read from them.
            buffers = tuple(scratch)
            specs = scratch_specs(query, cfg, self.device)
            if len(buffers) != 2:
                raise ValueError("split paged_decode binds two scratch buffers")
            for spec, buf in zip(specs, buffers, strict=True):
                if (
                    buf.device != self.device
                    or not buf.is_contiguous()
                    or buf.nbytes < spec.nbytes
                ):
                    raise ValueError(
                        f"{spec.name} scratch must be contiguous, on {self.device}, and cover its prepared capacity"
                    )
                if buf.data_ptr() % (16 if spec.name == "paged_decode.o_part" else 4):
                    raise ValueError(f"{spec.name} scratch is not aligned")
            o_part, lse_part = (
                buf.view(torch.uint8)
                .reshape(-1)[: spec.nbytes]
                .view(torch.float32)
                .view(spec.shape)
                for spec, buf in zip(specs, buffers, strict=True)
            )
        else:
            o_part, lse_part = self.dummy_part
        if query.msa_block_sparse:
            if q2k_indices is None:
                raise ValueError("MSA block-sparse paged_decode requires q2k_indices")
            _validate_operand(
                "q2k_indices", q2k_indices, device=self.device, rank=3, align=4
            )
            if q2k_indices.dtype != torch.int32:
                raise ValueError(
                    f"q2k_indices must have dtype torch.int32, got {q2k_indices.dtype}"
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
        if query.has_tree_mask:
            if tree_mask is None:
                raise ValueError("tree-mask paged_decode requires tree_mask")
            _validate_operand(
                "tree_mask", tree_mask, device=self.device, rank=1, align=4
            )
            if tree_mask.dtype != torch.int32:
                raise ValueError(
                    f"tree_mask must have dtype torch.int32, got {tree_mask.dtype}"
                )
            if not tree_mask.is_contiguous():
                raise ValueError("tree_mask must be contiguous")
            if int(tree_mask.shape[0]) < total_q:
                raise ValueError(
                    f"tree_mask length {int(tree_mask.shape[0])} is smaller than query rows {total_q}"
                )
        elif tree_mask is not None:
            raise ValueError("the plan was declared without tree_mask")
        scale = (
            float(softmax_scale)
            if softmax_scale is not None
            else query.head_dim_qk**-0.5
        )
        return Binding(
            plan=plan,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            o_part=o_part,
            lse_part=lse_part,
            sinks=sinks,
            k_descale=k_descale,
            v_descale=v_descale,
            relative_bias=bias,
            tail_k_cache=tail_k_cache,
            tail_v_cache=tail_v_cache,
            tail_k_scales=tail_k_scales_bound,
            tail_v_scales=tail_v_scales_bound,
            softmax_scale=scale,
            q2k_indices=q2k_indices,
            tree_mask=tree_mask,
        )

    def write_kv(
        self,
        *,
        key: torch.Tensor,
        value: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        dummy_scale: torch.Tensor | None = None,
    ) -> None:
        """Append each token's K/V rows to its cache slot (capture-safe)."""
        query = self.query
        fp8 = query.kv_dtype == "float8_e4m3fn"
        nvfp4 = is_nvfp4_kv_format(query.kv_dtype)
        ops = kv_write_operands(query.kv_dtype)
        tensors = {
            "key": key,
            "value": value,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "slot_mapping": slot_mapping,
        }
        for name, rank, _, align in ops[:5]:
            _validate_operand(
                name,
                tensors[name],
                device=self.device,
                rank=rank,
                align=align,
                aligned_strides=name != "slot_mapping",
            )
        num_tokens = int(slot_mapping.shape[0])
        if num_tokens == 0:
            return
        kv_dtype = (
            torch.uint8 if nvfp4 else (torch.float8_e4m3fn if fp8 else torch.bfloat16)
        )
        heads = query.num_kv_heads
        for name, rows, dim in (
            ("key", key, query.head_dim_qk),
            ("value", value, query.head_dim_vo),
        ):
            if (
                rows.dtype != torch.bfloat16
                or rows.ndim != 3
                or tuple(rows.shape[1:]) != (heads, dim)
            ):
                raise ValueError(f"{name} must be BF16 [T, {heads}, {dim}]")
            if int(rows.shape[0]) < num_tokens:
                raise ValueError(f"{name} has fewer rows than slot_mapping")
        for name, cache, dim in (
            (
                "k_cache",
                k_cache,
                query.head_dim_qk // 2 if nvfp4 else query.head_dim_qk,
            ),
            (
                "v_cache",
                v_cache,
                query.head_dim_vo // 2 if nvfp4 else query.head_dim_vo,
            ),
        ):
            if cache.ndim != 4 or tuple(cache.shape[1:]) != (
                query.page_size,
                heads,
                dim,
            ):
                raise ValueError(
                    f"{name} must be [pages, {query.page_size}, {heads}, {dim}]"
                )
            if cache.dtype not in ((kv_dtype, torch.uint8) if fp8 else (kv_dtype,)):
                raise ValueError(f"{name} dtype {cache.dtype} differs from {kv_dtype}")
        if k_cache.shape[0] != v_cache.shape[0]:
            raise ValueError("k_cache and v_cache must have the same page count")
        if (
            slot_mapping.dtype != torch.int64
            or slot_mapping.ndim != 1
            or (slot_mapping.stride(0) != 1)
        ):
            raise ValueError("slot_mapping must be a contiguous int64 [T] tensor")
        if nvfp4:
            if k_scale is not None or v_scale is not None:
                raise ValueError(
                    f"{query.kv_dtype} KV write uses k_scales/v_scales, not FP8 k_scale/v_scale"
                )
            if k_scales is None or v_scales is None:
                raise ValueError(
                    f"{query.kv_dtype} KV write requires k_scales and v_scales"
                )
            for name, scale, dim in (
                ("k_scales", k_scales, query.head_dim_qk // 16),
                ("v_scales", v_scales, query.head_dim_vo // 16),
            ):
                if scale.dtype not in (torch.uint8, torch.float8_e4m3fn):
                    raise ValueError(
                        f"{name} dtype must be torch.uint8 or torch.float8_e4m3fn, got {scale.dtype}"
                    )
                scale_u8 = (
                    scale if scale.dtype == torch.uint8 else scale.view(torch.uint8)
                )
                _validate_operand(
                    name,
                    scale_u8,
                    device=self.device,
                    rank=4,
                    align=1,
                )
                if scale_u8.shape[0] != k_cache.shape[0]:
                    raise ValueError(
                        "k_cache, k_scales, v_cache, and v_scales must have the same page count"
                    )
                if tuple(scale_u8.shape[1:]) != (query.page_size, heads, dim):
                    raise ValueError(
                        f"{name} must be [pages, {query.page_size}, {heads}, {dim}]"
                    )
                tensors[name] = scale_u8
        elif fp8:
            if k_scales is not None or v_scales is not None:
                raise ValueError("k_scales/v_scales are only valid for NVFP4 KV")
            if k_scale is None or v_scale is None:
                raise ValueError("FP8 KV requires k_scale and v_scale")
            k_scale, v_scale = k_scale.reshape(1), v_scale.reshape(1)
            if k_scale.dtype != torch.float32 or v_scale.dtype != torch.float32:
                raise ValueError("k_scale and v_scale must be float32")
            for name, scale in (("k_scale", k_scale), ("v_scale", v_scale)):
                _validate_operand(name, scale, device=self.device, rank=1, align=4)
            tensors["k_cache"] = k_cache.view(torch.uint8)
            tensors["v_cache"] = v_cache.view(torch.uint8)
            tensors["k_scale"] = k_scale
            tensors["v_scale"] = v_scale
        else:
            if k_scales is not None or v_scales is not None:
                raise ValueError("k_scales/v_scales are only valid for NVFP4 KV")
            unused = self.dummy_descale if dummy_scale is None else dummy_scale
            if unused is None or unused.dtype != torch.float32 or unused.numel() < 1:
                raise ValueError(
                    "BF16 cache write requires a caller-owned float32 placeholder"
                )
            k_scale = v_scale = unused.reshape(-1)[:1]
            _validate_operand(
                "dummy_scale", k_scale, device=self.device, rank=1, align=4
            )
            tensors["k_scale"] = k_scale
            tensors["v_scale"] = v_scale
        with torch.cuda.device(self.device):
            run_compiled(
                self.programs["kv_write"],
                (
                    *(
                        _kernel_operand(tensors[name], dt, align)
                        for name, _, dt, align in ops
                    ),
                    cutlass.Int32(num_tokens),
                    current_cuda_stream(),
                ),
            )

    def run(self, binding: Binding) -> torch.Tensor:
        query, cfg = self.query, self.config
        tensors = {
            "q": binding.q,
            "k_cache": binding.k_cache,
            "v_cache": binding.v_cache,
            "page_table": binding.page_table,
            "cache_seqlens": binding.cache_seqlens,
            "cu_seqlens_q": binding.cu_seqlens_q,
            "output": binding.output,
            "o_part": binding.o_part,
            "lse_part": binding.lse_part,
            "sinks": binding.sinks,
            "k_descale": binding.k_descale,
            "v_descale": binding.v_descale,
            "relative_bias": binding.relative_bias,
            "tail_k_cache": binding.tail_k_cache,
            "tail_v_cache": binding.tail_v_cache,
            "tail_k_scales": binding.tail_k_scales,
            "tail_v_scales": binding.tail_v_scales,
        }
        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            q2k_arg = (
                _kernel_operand(binding.q2k_indices, cutlass.Int32, 4)
                if query.msa_block_sparse
                else None
            )
            tree_mask_arg = (
                _kernel_operand(binding.tree_mask, cutlass.Int32, 4)
                if query.has_tree_mask
                else None
            )
            run_compiled(
                self.programs["forward"],
                (
                    *(
                        _kernel_operand(
                            tensors[name],
                            _operand_dtype(dt, query),
                            _operand_align(align, query),
                        )
                        for name, _, dt, align in _FORWARD_OPERANDS
                    ),
                    q2k_arg,
                    tree_mask_arg,
                    Float32(binding.softmax_scale),
                    stream,
                ),
            )
            if cfg.split_kv:
                run_compiled(
                    self.programs["merge"],
                    (
                        *(
                            _kernel_operand(tensors[name], dt, align)
                            for name, _, dt, align in _MERGE_OPERANDS
                        ),
                        stream,
                    ),
                )
        return binding.output


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be paged_decode.Caps")
    invocation = FrozenMapping(invocation or {})
    if invocation:
        raise ValueError("paged_decode declarations carry no invocation metadata")
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    sm_count = int(get_active_sm_count(device))
    query = PagedDecodeQuery(
        kv_dtype=str(caps.kv_dtype).removeprefix("torch."),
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
        descale_layout=str(caps.descale_layout),
        sm_count=int(sm_count),
        caller_owned_placeholders=bool(caps.caller_owned_placeholders),
        has_relative_bias=bool(caps.has_relative_bias),
        sink_layout=str(caps.sink_layout),
        tail_pages_per_request=int(caps.tail_pages_per_request),
        msa_block_sparse=bool(caps.msa_block_sparse),
        has_tree_mask=bool(caps.has_tree_mask),
    )
    TUNING.validate_query(query, None)
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.paged_decode._preparation:compile_paged_decode",
                compile_query,
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, detected):
        TUNING.validate_config(query, config, None)
        return MemoryRequirements(
            scratch=scratch_specs(query, config, torch.device("cuda", detected.ordinal))
        )

    def materialize(selection, detected):
        config = selection.config
        dev = torch.device("cuda", detected.ordinal)
        programs = compile_paged_decode(
            compile_query, config.to_dict(), detected.ordinal
        )
        load_programs(programs)
        dummy_part = (
            None
            if query.caller_owned_placeholders
            else make_dummy_part(query.num_q_heads, query.head_dim_vo, dev)
        )
        descale_shape = (
            (1, query.num_kv_heads) if query.descale_layout == "head" else (1,)
        )
        state = PreparedPagedDecode(
            query=query,
            config=config,
            device=dev,
            programs=programs,
            dummy_part=dummy_part,
            dummy_sinks=None
            if query.caller_owned_placeholders
            else allocate_constant(
                (query.num_q_heads,), dtype=torch.float32, device=dev
            ).zero_(),
            dummy_descale=None
            if query.caller_owned_placeholders
            else allocate_constant(
                descale_shape, dtype=torch.float32, device=dev
            ).fill_(1.0),
        )
        return attach_programs(state, *programs.values())

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=device,
    )


__all__ = [
    "Binding",
    "PreparedPagedDecode",
    "compile_paged_decode",
    "make_plan",
    "scratch_specs",
]
