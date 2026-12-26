"""Prepared declaration and native compiler extraction for compressed sparse MLA."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches,
    load_programs,
    program_keys,
)
from b12x._lib.compiler import observe_launchers
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import (
    wo_mxfp8_row_storage_shapes,
    wo_mxfp8_row_views_from_bases,
)
from b12x._lib.utils.device import get_active_sm_count
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.attention._shared.mla.compressed_reference import (
    COMPRESSED_SPARSE_MLA_HEAD_DIM,
)
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import require_prepared

from ._scratch import (
    B12XCompressedSparseMLABinding,
    B12XCompressedSparseMLAScratchCaps,
    plan_compressed_sparse_mla_scratch,
)
from ._tuning import (
    SparseMlaConfig,
    SparseMlaQuery,
    TUNING,
    _fused_mxfp8_wo_q_angles_supported,
    contract_for_query,
)


def _alignment(tensor: torch.Tensor) -> int:
    pointer = tensor.data_ptr()
    return min(16, pointer & -pointer) if pointer else 16


def _tensor_metadata(tensor: torch.Tensor) -> dict[str, object]:
    return {
        "shape": tuple(int(value) for value in tensor.shape),
        "stride": tuple(int(value) for value in tensor.stride()),
        "alignment": _alignment(tensor),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    }


def invocation_from_descriptors(
    *,
    q: FrozenMapping,
    swa_cache: FrozenMapping,
    indexed_cache: FrozenMapping | None = None,
    attn_sink_present: bool = False,
    return_lse: bool = False,
    lse_scale: str = "base2",
    output_mode: str = "internal",
    mxfp8_heads_per_group: int | None = None,
    positions_dtype: str | None = None,
    cos_sin_dtype: str | None = None,
    cos_sin_stride: int | None = None,
    q_angles_present: bool = False,
    swa_history_present: bool = False,
    kv_ready_before_pdl: bool = False,
    mxfp8_inv_rope_heads_per_group: int = 0,
) -> FrozenMapping:
    """Freeze the complete caller-owned storage ABI without allocating tensors."""
    if lse_scale not in ("base2", "natural"):
        raise ValueError("lse_scale must be 'base2' or 'natural'")
    if output_mode not in ("internal", "provided", "mxfp8_wo"):
        raise ValueError("output_mode must be 'internal', 'provided', or 'mxfp8_wo'")
    mxfp8_fields = (
        mxfp8_heads_per_group,
        positions_dtype,
        cos_sin_dtype,
        cos_sin_stride,
    )
    if output_mode == "mxfp8_wo":
        if any(value is None for value in mxfp8_fields):
            raise ValueError(
                "output_mode='mxfp8_wo' requires mxfp8_heads_per_group, positions_dtype, "
                "cos_sin_dtype, and cos_sin_stride"
            )
        if type(mxfp8_heads_per_group) is not int or mxfp8_heads_per_group <= 0:
            raise ValueError("mxfp8_heads_per_group must be a positive integer")
        positions_dtype = str(positions_dtype).removeprefix("torch.")
        cos_sin_dtype = str(cos_sin_dtype).removeprefix("torch.")
        if positions_dtype not in ("int32", "int64"):
            raise ValueError("mxfp8_wo positions_dtype must be 'int32' or 'int64'")
        if cos_sin_dtype not in ("float32", "bfloat16"):
            raise ValueError("mxfp8_wo cos_sin_dtype must be 'float32' or 'bfloat16'")
        if type(cos_sin_stride) is not int or cos_sin_stride < 64:
            raise ValueError("mxfp8_wo cos_sin_stride must be an integer >= 64")
    elif any(value is not None for value in mxfp8_fields):
        raise ValueError(
            "mxfp8_heads_per_group, positions_dtype, cos_sin_dtype, and cos_sin_stride "
            "require output_mode='mxfp8_wo'"
        )

    def descriptor(value: FrozenMapping, name: str) -> FrozenMapping:
        value = FrozenMapping(value)
        if set(value) != {"shape", "stride", "alignment", "dtype"}:
            raise ValueError(f"compressed MLA {name} descriptor is incomplete")
        shape = value["shape"]
        stride = value["stride"]
        alignment = value["alignment"]
        dtype = value["dtype"]
        if (
            not isinstance(shape, tuple)
            or not isinstance(stride, tuple)
            or len(shape) != len(stride)
            or any(type(size) is not int or size < 0 for size in shape)
            or any(type(value) is not int for value in stride)
            or type(alignment) is not int
            or alignment <= 0
            or not isinstance(dtype, str)
        ):
            raise TypeError(f"compressed MLA {name} descriptor has invalid metadata")
        return value

    payload: dict[str, object] = {
        "q": descriptor(q, "q"),
        "swa_k_cache": descriptor(swa_cache, "swa_cache"),
        "indexed_k_cache": (
            None
            if indexed_cache is None
            else descriptor(indexed_cache, "indexed_cache")
        ),
        "attn_sink_present": bool(attn_sink_present),
        "return_lse": bool(return_lse),
        "lse_scale": lse_scale,
        "output_mode": output_mode,
    }
    if output_mode == "mxfp8_wo":
        payload.update(
            {
                "mxfp8_heads_per_group": mxfp8_heads_per_group,
                "mxfp8_positions_dtype": positions_dtype,
                "mxfp8_cos_sin_dtype": cos_sin_dtype,
                "mxfp8_cos_sin_stride": cos_sin_stride,
            }
        )
    if q_angles_present:
        payload["q_angles_present"] = True
    if swa_history_present:
        payload["swa_history_present"] = True
    if kv_ready_before_pdl:
        payload["kv_ready_before_pdl"] = True
    if mxfp8_inv_rope_heads_per_group:
        payload["mxfp8_inv_rope_heads_per_group"] = int(mxfp8_inv_rope_heads_per_group)
    return FrozenMapping(payload)


def invocation_from_tensors(
    *,
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    indexed_k_cache: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    lse_scale: str = "base2",
    mxfp8_wo_out: object | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
    q_angles_present: bool = False,
    swa_history_present: bool = False,
    kv_ready_before_pdl: bool = False,
    mxfp8_inv_rope_heads_per_group: int = 0,
) -> FrozenMapping:
    """Capture storage ABI from the actual caller-owned tensor owners."""
    mxfp8_kwargs: dict[str, object] = {}
    if mxfp8_wo_out is not None:
        if out is not None:
            raise ValueError(
                "output and mxfp8_wo_out are mutually exclusive; pass out=None "
                "when using fused MLA->MXFP8 WO output"
            )
        if positions is None or cos_sin_cache is None:
            raise ValueError(
                "fused MLA->MXFP8 WO invocation requires positions and cos_sin_cache"
            )
        values = getattr(mxfp8_wo_out, "values", None)
        if not isinstance(values, torch.Tensor) or values.ndim not in (2, 3):
            raise ValueError("mxfp8_wo_out must provide a 2D or 3D values tensor")
        group_width = int(values.shape[1])
        if group_width <= 0 or group_width % COMPRESSED_SPARSE_MLA_HEAD_DIM != 0:
            raise ValueError(
                f"mxfp8_wo_out group_width must be a positive multiple of "
                f"{COMPRESSED_SPARSE_MLA_HEAD_DIM}, got {group_width}"
            )
        inferred_hpg = group_width // COMPRESSED_SPARSE_MLA_HEAD_DIM
        hpg = (
            inferred_hpg
            if mxfp8_heads_per_group is None
            else int(mxfp8_heads_per_group)
        )
        if hpg != inferred_hpg:
            raise ValueError(
                f"mxfp8_heads_per_group ({hpg}) does not match mxfp8_wo_out group_width ({group_width})"
            )
        if (
            cos_sin_cache.ndim != 2
            or int(cos_sin_cache.shape[1]) < 64
            or cos_sin_cache.stride(1) != 1
        ):
            raise ValueError(
                "fused MLA->MXFP8 cos_sin_cache must be 2D with width >= 64 and unit inner stride"
            )
        output_mode = "mxfp8_wo"
        mxfp8_kwargs = {
            "mxfp8_heads_per_group": hpg,
            "positions_dtype": str(positions.dtype).removeprefix("torch."),
            "cos_sin_dtype": str(cos_sin_cache.dtype).removeprefix("torch."),
            "cos_sin_stride": int(cos_sin_cache.stride(0)),
        }
    else:
        if (
            positions is not None
            or cos_sin_cache is not None
            or mxfp8_heads_per_group is not None
        ):
            raise ValueError(
                "positions, cos_sin_cache, and mxfp8_heads_per_group require mxfp8_wo_out"
            )
        output_mode = "provided" if out is not None else "internal"
    return invocation_from_descriptors(
        q=FrozenMapping(_tensor_metadata(q)),
        swa_cache=FrozenMapping(_tensor_metadata(swa_k_cache)),
        indexed_cache=(
            None
            if indexed_k_cache is None
            else FrozenMapping(_tensor_metadata(indexed_k_cache))
        ),
        attn_sink_present=attn_sink is not None,
        return_lse=return_lse,
        lse_scale=lse_scale,
        output_mode=output_mode,
        q_angles_present=bool(q_angles_present),
        swa_history_present=bool(swa_history_present),
        kv_ready_before_pdl=bool(kv_ready_before_pdl),
        mxfp8_inv_rope_heads_per_group=int(mxfp8_inv_rope_heads_per_group),
        **mxfp8_kwargs,
    )


def _metadata(invocation: FrozenMapping, name: str) -> FrozenMapping:
    value = invocation[name]
    if not isinstance(value, FrozenMapping):
        raise TypeError(
            f"compressed MLA invocation field {name!r} must be tensor metadata"
        )
    expected = {"shape", "stride", "alignment", "dtype"}
    if set(value) != expected:
        raise ValueError(
            f"compressed MLA invocation field {name!r} has incomplete tensor metadata"
        )
    return value


def _query(
    caps: B12XCompressedSparseMLAScratchCaps, invocation: FrozenMapping
) -> SparseMlaQuery:
    base_expected = {
        "q",
        "swa_k_cache",
        "indexed_k_cache",
        "attn_sink_present",
        "return_lse",
        "lse_scale",
        "output_mode",
    }
    mxfp8_expected = {
        "mxfp8_heads_per_group",
        "mxfp8_positions_dtype",
        "mxfp8_cos_sin_dtype",
        "mxfp8_cos_sin_stride",
    }
    expected = base_expected | mxfp8_expected if caps.fused_mxfp8_wo else base_expected
    optional = {
        "q_angles_present",
        "swa_history_present",
        "kv_ready_before_pdl",
        "mxfp8_inv_rope_heads_per_group",
    }
    keys = set(invocation)
    if not expected.issubset(keys) or not keys.issubset(expected | optional):
        raise ValueError(
            "compressed MLA plan requires invocation_from_descriptors metadata"
        )
    if bool(invocation["output_mode"] == "mxfp8_wo") != bool(caps.fused_mxfp8_wo):
        raise ValueError(
            "compressed MLA fused_mxfp8_wo capability differs from invocation output_mode"
        )
    q = _metadata(invocation, "q")
    swa = _metadata(invocation, "swa_k_cache")
    indexed_value = invocation["indexed_k_cache"]
    indexed = (
        None
        if indexed_value is None
        else _metadata(FrozenMapping({"indexed": indexed_value}), "indexed")
    )
    if bool(indexed is not None) != bool(caps.indexed_width):
        raise ValueError(
            "compressed MLA indexed-cache presence differs from declared capacity"
        )
    q_shape = tuple(q["shape"])
    q_stride = tuple(q["stride"])
    if q["dtype"] != "bfloat16":
        raise TypeError("compressed MLA q metadata must be bfloat16")
    if tuple(q_shape[-2:]) != (caps.num_q_heads, caps.head_dim):
        raise ValueError(
            "compressed MLA q shape differs from declared local-head layout"
        )
    if len(q_shape) == 3:
        q_rows = int(q_shape[0])
    elif len(q_shape) == 4 and int(q_shape[1]) == 1:
        q_rows = int(q_shape[0])
    else:
        raise ValueError(
            "compressed MLA q metadata must be [rows, heads, 512] or [rows, 1, heads, 512]"
        )
    if q_rows > caps.max_q_rows:
        raise ValueError("compressed MLA q metadata exceeds declared row capacity")
    return SparseMlaQuery(
        cache_format=caps.cache_format,
        layout=caps.layout,
        mode=caps.mode,
        q_dtype=str(q["dtype"]),
        kv_dtype=str(caps.kv_dtype).removeprefix("torch."),
        num_q_heads=caps.num_q_heads,
        qk_head_dim=caps.head_dim,
        v_head_dim=caps.v_head_dim,
        swa_width=caps.swa_width,
        swa_page_size=caps.swa_page_size,
        indexed_width=caps.indexed_width,
        indexed_page_size=caps.indexed_page_size,
        query_rows=caps.max_q_rows,
        max_batch=caps.max_batch,
        max_kv_rows=caps.max_kv_rows,
        max_page_table_width=caps.max_page_table_width,
        max_q_chunks=caps.max_q_chunks,
        decode_row_capacity=caps.decode_row_capacity,
        use_cuda_graph=caps.use_cuda_graph,
        q_shape=q_shape,
        q_stride=q_stride,
        q_alignment=int(q["alignment"]),
        swa_cache_shape=tuple(swa["shape"]),
        swa_cache_stride=tuple(swa["stride"]),
        swa_cache_alignment=int(swa["alignment"]),
        indexed_cache_present=indexed is not None,
        indexed_cache_shape=None if indexed is None else tuple(indexed["shape"]),
        indexed_cache_stride=None if indexed is None else tuple(indexed["stride"]),
        indexed_cache_alignment=None if indexed is None else int(indexed["alignment"]),
        attn_sink_present=bool(invocation["attn_sink_present"]),
        return_lse=bool(invocation["return_lse"]),
        lse_scale=str(invocation["lse_scale"]),
        output_mode=str(invocation["output_mode"]),
        compute_mode=caps.compute_mode,
        fused_mxfp8_wo=caps.fused_mxfp8_wo,
        mxfp8_heads_per_group=(
            int(invocation["mxfp8_heads_per_group"]) if caps.fused_mxfp8_wo else None
        ),
        mxfp8_positions_dtype=(
            str(invocation["mxfp8_positions_dtype"]) if caps.fused_mxfp8_wo else None
        ),
        mxfp8_cos_sin_dtype=(
            str(invocation["mxfp8_cos_sin_dtype"]) if caps.fused_mxfp8_wo else None
        ),
        mxfp8_cos_sin_stride=(
            int(invocation["mxfp8_cos_sin_stride"]) if caps.fused_mxfp8_wo else None
        ),
        q_angles_present=bool(invocation.get("q_angles_present", False)),
        swa_history_present=bool(invocation.get("swa_history_present", False)),
        kv_ready_before_pdl=bool(invocation.get("kv_ready_before_pdl", False)),
        mxfp8_inv_rope_heads_per_group=int(
            invocation.get("mxfp8_inv_rope_heads_per_group", 0)
        ),
    )


def _caps(
    query: SparseMlaQuery, config: SparseMlaConfig, ordinal: int
) -> B12XCompressedSparseMLAScratchCaps:
    return B12XCompressedSparseMLAScratchCaps(
        device=torch.device("cuda", ordinal),
        num_q_heads=query.num_q_heads,
        max_q_rows=query.query_rows,
        max_width=query.swa_width + query.indexed_width,
        max_page_table_width=query.max_page_table_width,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        head_dim=query.qk_head_dim,
        v_head_dim=query.v_head_dim,
        max_batch=query.max_batch,
        max_kv_rows=query.max_kv_rows,
        max_chunks_per_row=config.max_chunks_per_row,
        max_q_chunks=query.max_q_chunks,
        decode_row_capacity=query.decode_row_capacity,
        page_size=query.swa_page_size,
        layout=query.layout,
        cache_format=query.cache_format,
        mode=query.mode,
        swa_width=query.swa_width,
        indexed_width=query.indexed_width,
        swa_page_size=query.swa_page_size,
        indexed_page_size=query.indexed_page_size,
        use_cuda_graph=query.use_cuda_graph,
        compute_mode=query.compute_mode,
        fused_mxfp8_wo=query.fused_mxfp8_wo,
        output_mode=(
            "provided"
            if (
                query.fused_mxfp8_wo
                or (query.mxfp8_inv_rope_heads_per_group > 0 and config.single_pass)
            )
            else query.output_mode
        ),
    )


def _fake(shape, *, dtype, device, stride=None):
    if stride is None:
        return torch.empty(shape, dtype=dtype, device=device)
    return torch.empty_strided(shape, stride, dtype=dtype, device=device)


def _fake_binding(query: SparseMlaQuery, config: SparseMlaConfig, ordinal: int):
    caps = _caps(query, config, ordinal)
    device = torch.device("cuda", ordinal)
    scratch_plan = plan_compressed_sparse_mla_scratch(caps, execution_config=config)
    (spec,) = scratch_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    q = _fake(
        (query.query_rows, *query.q_shape[1:]),
        dtype=torch.bfloat16,
        device=device,
        stride=query.q_stride,
    )
    # The public ABI also admits [rows, 1, heads, D]; native MLA launch
    # lowering always consumes its non-copying [rows, heads, D] view.
    if q.ndim == 4:
        q = q.squeeze(1)
    indices = _fake(
        (query.query_rows, query.swa_width), dtype=torch.int32, device=device
    )
    lengths = _fake((query.query_rows,), dtype=torch.int32, device=device)
    indexed_indices = (
        _fake((query.query_rows, query.indexed_width), dtype=torch.int32, device=device)
        if query.indexed_cache_present
        else None
    )
    indexed_lengths = (
        _fake((query.query_rows,), dtype=torch.int32, device=device)
        if query.indexed_cache_present
        else None
    )
    binding = scratch_plan.bind(
        scratch=scratch,
        q=q,
        swa_indices=indices,
        swa_lengths=lengths,
        indexed_indices=indexed_indices,
        indexed_lengths=indexed_lengths,
    )
    swa = _fake(
        query.swa_cache_shape,
        dtype=torch.uint8,
        device=device,
        stride=query.swa_cache_stride,
    )
    indexed = (
        _fake(
            query.indexed_cache_shape,
            dtype=torch.uint8,
            device=device,
            stride=query.indexed_cache_stride,
        )
        if query.indexed_cache_present
        else None
    )
    return device, binding, swa, indexed


def _lower_launch(
    query: SparseMlaQuery,
    config: SparseMlaConfig,
    ordinal: int,
    *,
    sm_count: int | None = None,
):
    """Resolve and retain the exact native route selected by this declaration."""
    if config.single_pass:
        return _lower_prefill_launch(query, config, ordinal, sm_count=sm_count)

    from b12x.attention._shared.mla.kernel import (
        compile_unified_decode_launch,
        prepare_unified_decode_launch,
    )
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    traits = (
        replace(
            make_unified_traits(
                ModelType.DSV41,
                ComputeMode.FP8
                if config.v41_compute_mode == "fp8"
                else ComputeMode.BF16,
                ScaleFormat.NVFP4_E4M3,
                fp8_rope=False,
            ),
            fp8_internal=config.v41_compute_mode == "fp8",
        )
        if query.cache_format == "deepseek_v41"
        else None
    )

    with torch.cuda.device(ordinal), FakeTensorMode():
        device, binding, swa, indexed = _fake_binding(query, config, ordinal)
        sink = (
            _fake((query.num_q_heads,), dtype=torch.float32, device=device)
            if query.attn_sink_present
            else None
        )
        out = (
            _fake(
                (query.query_rows, query.num_q_heads, query.v_head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            if query.output_mode == "provided"
            else None
        )
        launch = prepare_unified_decode_launch(
            q_all=binding.q,
            q_alignment=query.q_alignment,
            swa_k_cache=swa,
            swa_indices=binding.swa_indices,
            swa_page_size=query.swa_page_size,
            workspace=binding.scratch,
            sm_count=(
                int(get_active_sm_count(device)) if sm_count is None else sm_count
            ),
            indexed_k_cache=indexed,
            indexed_indices=binding.indexed_indices,
            indexed_page_size=query.indexed_page_size if indexed is not None else None,
            attn_sink=sink,
            return_lse=query.return_lse,
            v41_compute_mode=config.v41_compute_mode,
            traits_override=traits,
            v41_heads_per_block=config.v41_heads_per_block
            if query.cache_format == "deepseek_v41"
            else None,
            q_angles_present=query.q_angles_present,
            split_swa_present=query.swa_history_present,
            kv_ready_before_pdl=query.kv_ready_before_pdl,
        )
        if query.swa_history_present and not launch.h24_split_swa:
            raise ValueError(
                "swa_history_present=True requires an H24 split-SWA eligible decode launch"
            )
        if query.kv_ready_before_pdl and not launch.h24_kv_ready_before_pdl:
            raise ValueError(
                "kv_ready_before_pdl=True requires a pure-SWA H24 split-SWA decode launch"
            )
        decode_q_angles = (
            _fake((query.query_rows, 64), dtype=torch.float32, device=device)
            if (launch.native_dsv41_h24 and query.q_angles_present)
            else None
        )
        if launch.h24_split_swa:
            from b12x.attention._shared.mla.h24_decode import SPLIT_SWA_HISTORY_TOKENS

            decode_swa_history = _fake(
                (1, SPLIT_SWA_HISTORY_TOKENS * 528), dtype=torch.uint8, device=device
            )
            decode_swa_history_rows = _fake((1,), dtype=torch.int64, device=device)
        else:
            decode_swa_history = None
            decode_swa_history_rows = None
        return compile_unified_decode_launch(
            prepared=launch,
            q_all=binding.q,
            swa_k_cache=swa,
            swa_indices=binding.swa_indices,
            swa_topk_lengths=binding.swa_lengths,
            workspace=binding.scratch,
            sm_scale=1.0,
            latent_scale=1.0,
            swa_page_size=query.swa_page_size,
            indexed_k_cache=indexed,
            indexed_indices=binding.indexed_indices,
            indexed_topk_lengths=binding.indexed_lengths,
            indexed_page_size=query.indexed_page_size if indexed is not None else None,
            attn_sink=sink,
            return_lse=query.return_lse,
            lse_scale=query.lse_scale,
            out=out,
            q_angles=decode_q_angles,
            swa_history=decode_swa_history,
            swa_history_rows=decode_swa_history_rows,
            kv_ready_before_pdl=launch.h24_kv_ready_before_pdl,
            v41_compute_mode=config.v41_compute_mode,
            v41_heads_per_block=config.v41_heads_per_block
            if query.cache_format == "deepseek_v41"
            else None,
        )


@dataclass(frozen=True)
class _FakeMxfp8WoOut:
    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor


def _fake_mxfp8_wo_out(query: SparseMlaQuery, device: torch.device) -> _FakeMxfp8WoOut:
    hpg = int(query.mxfp8_heads_per_group)
    groups = int(query.num_q_heads) // hpg
    group_width = hpg * COMPRESSED_SPARSE_MLA_HEAD_DIM
    tokens = int(query.query_rows)
    values_shape, scale_rows_shape, scale_mma_shape = wo_mxfp8_row_storage_shapes(
        tokens=tokens, groups=groups, group_width=group_width
    )
    values_base = _fake(values_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows_base = _fake(scale_rows_shape, dtype=torch.uint8, device=device)
    scale_phys = _fake(scale_mma_shape, dtype=torch.uint8, device=device)
    values, scale_rows, scale_mma = wo_mxfp8_row_views_from_bases(
        values_base,
        scale_rows_base,
        scale_phys,
        m=tokens,
        k=group_width,
        num_groups=groups,
    )
    return _FakeMxfp8WoOut(values=values, scale_rows=scale_rows, scale_mma=scale_mma)


def _lower_prefill_launch(
    query: SparseMlaQuery,
    config: SparseMlaConfig,
    ordinal: int,
    *,
    sm_count: int | None = None,
) -> tuple[object, ...]:
    """Compile and retain every MG head partition for a single-pass route."""
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    traits = (
        replace(
            make_unified_traits(
                ModelType.DSV41,
                ComputeMode.BF16,
                ScaleFormat.NVFP4_E4M3,
                fp8_rope=False,
            ),
            fp8_internal=config.v41_compute_mode == "fp8",
        )
        if query.cache_format == "deepseek_v41"
        else None
    )

    with torch.cuda.device(ordinal), FakeTensorMode(), compile_only_launches():
        device, binding, swa, indexed = _fake_binding(query, config, ordinal)
        sink = (
            _fake((query.num_q_heads,), dtype=torch.float32, device=device)
            if query.attn_sink_present
            else None
        )
        q_angles = (
            _fake((query.query_rows, 64), dtype=torch.float32, device=device)
            if query.q_angles_present
            and (not query.fused_mxfp8_wo or _fused_mxfp8_wo_q_angles_supported(query))
            else None
        )
        mxfp8_kw: dict[str, object] = {}
        if query.fused_mxfp8_wo:
            out = None
            mxfp8_wo_out = _fake_mxfp8_wo_out(query, device)
            pos_dtype = (
                torch.int64 if query.mxfp8_positions_dtype == "int64" else torch.int32
            )
            cs_dtype = (
                torch.bfloat16
                if query.mxfp8_cos_sin_dtype == "bfloat16"
                else torch.float32
            )
            positions = _fake((query.query_rows,), dtype=pos_dtype, device=device)
            cos_sin_cache = _fake(
                (query.query_rows, 64),
                dtype=cs_dtype,
                device=device,
                stride=(int(query.mxfp8_cos_sin_stride), 1),
            )
            mxfp8_heads_per_group = int(query.mxfp8_heads_per_group)
        else:
            out = (
                _fake(
                    (query.query_rows, query.num_q_heads, query.v_head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if query.output_mode == "provided"
                else None
            )
            mxfp8_wo_out = None
            positions = None
            cos_sin_cache = None
            mxfp8_heads_per_group = None
            if query.mxfp8_inv_rope_heads_per_group > 0:
                hpg = int(query.mxfp8_inv_rope_heads_per_group)
                groups = query.num_q_heads // hpg
                group_width = hpg * query.v_head_dim
                m_tiles = (query.query_rows + 127) // 128
                k_tiles = hpg * 4
                mxfp8_vals = (
                    _fake(
                        (query.query_rows, group_width),
                        dtype=torch.float8_e4m3fn,
                        device=device,
                    )
                    if groups == 1
                    else _fake(
                        (groups, query.query_rows, group_width),
                        dtype=torch.float8_e4m3fn,
                        device=device,
                    )
                )
                mxfp8_sc = _fake(
                    (groups, m_tiles, k_tiles, 32, 4, 4),
                    dtype=torch.uint8,
                    device=device,
                )
                inv_angles = (
                    q_angles
                    if q_angles is not None
                    else _fake(
                        (query.query_rows, 64), dtype=torch.float32, device=device
                    )
                )
                mxfp8_kw = dict(
                    out_mxfp8_values=mxfp8_vals,
                    out_mxfp8_scale_mma=mxfp8_sc,
                    inv_rope_angles=inv_angles,
                )
                mxfp8_heads_per_group = hpg
                out = None
        retained = run_unified_prefill(
            q=binding.q,
            kv_cache=swa,
            topk_indices=binding.swa_indices,
            sm_scale=1.0,
            page_block_size=query.swa_page_size,
            topk_length=binding.swa_lengths,
            attn_sink=sink,
            output=out,
            extra_kv_cache=indexed,
            extra_indices=binding.indexed_indices,
            extra_topk_length=binding.indexed_lengths,
            extra_page_block_size=(
                query.indexed_page_size if indexed is not None else None
            ),
            mg_enabled=True,
            traits_override=traits,
            mxfp8_wo_out=mxfp8_wo_out,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            mxfp8_heads_per_group=mxfp8_heads_per_group,
            q_angles=q_angles,
            swa32_pipe=bool(config.swa32_pipe),
            h24_mid_out=binding.scratch.h24_mid_out,
            h24_mid_lse=binding.scratch.h24_mid_lse,
            planned_q_rows=query.query_rows,
            sm_count=sm_count,
            **mxfp8_kw,
        )
    if not isinstance(retained, tuple) or any(
        isinstance(value, torch.Tensor) for value in retained
    ):
        raise RuntimeError("compressed MLA prefill did not retain native launchers")
    return tuple(retained)


def _lower_indexed_mapper(
    query: SparseMlaQuery, config: SparseMlaConfig, ordinal: int
) -> object | None:
    if query.cache_format != "deepseek_v41" or not query.indexed_cache_present:
        return None
    if not config.single_pass and config.v41_compute_mode == "bf16":
        return None
    from b12x.attention.compressed_sparse_mla._metadata import map_indexed_pages

    with (
        torch.cuda.device(ordinal),
        FakeTensorMode(),
        compile_only_launches(),
        observe_launchers() as observed,
    ):
        device, binding, _swa, indexed = _fake_binding(query, config, ordinal)
        if indexed is None or binding.scratch.mapped_indices is None:
            raise RuntimeError(
                "V4.1 indexed mapper is missing prepared carrier storage"
            )
        page_table = _fake(
            (query.query_rows, query.max_page_table_width),
            dtype=torch.int32,
            device=device,
        )
        map_indexed_pages(
            binding.indexed_indices,
            binding.indexed_lengths,
            page_table,
            binding.scratch.mapped_indices,
            page_size=query.indexed_page_size,
            num_pages=int(indexed.shape[0]),
        )
    if len(observed) != 1:
        raise RuntimeError("V4.1 indexed mapper did not resolve exactly one launcher")
    return observed[0]


@dataclass(frozen=True)
class _CompressedSparseMlaPrograms:
    """Actual native launch owners returned by the compile factory.

    The compiler pool uses their attached program identities for admission, while
    materialization retains the same executable launch objects for replay.
    """

    launch: object
    mapper: object | None = None

    @property
    def __b12x_dependencies__(self):
        if isinstance(self.launch, tuple):
            return (*self.launch, self.mapper)
        return (
            *self.launch.grid_programs,
            self.launch.merge_program,
            self.launch.lse_program,
            self.mapper,
        )

    @property
    def __b12x_programs__(self):
        launch = self.launch
        programs = (
            program_keys(launch)
            if isinstance(launch, tuple)
            else program_keys(
                (*launch.grid_programs, launch.merge_program, launch.lse_program)
            )
        )
        return (
            *programs,
            *(() if self.mapper is None else program_keys(self.mapper)),
        )


def _compressed_sparse_mla_pdl_key(
    query_payload, config_payload, ordinal, sm_count=None
):
    del sm_count
    mode = query_payload.get("mode") if isinstance(query_payload, Mapping) else None
    single_pass = (
        bool(config_payload.get("single_pass"))
        if isinstance(config_payload, Mapping)
        else False
    )
    is_prefill = mode in ("extend", "verify", "draft_extend") or single_pass
    return (
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_DECODE_PDL", default=True
        ),
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_DECODE_PDL", default=False
        ),
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MLA_MERGE_PDL", default=True),
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_PREFILL_PDL", default=True
        )
        if is_prefill
        else False,
    )


@program_cache(scope="preparation", context_key=_compressed_sparse_mla_pdl_key)
def compile_compressed_sparse_mla(
    query_payload, config_payload, ordinal, sm_count=None
):
    """Compile and retain the selected native decode or MG prefill launchers."""
    query = SparseMlaQuery(**dict(query_payload))
    config = SparseMlaConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    if query.compute_mode != "auto" or query.swa_history_present:
        from b12x.preparation.device import detect_device

        device_identity = detect_device(torch.device("cuda", ordinal)).identity
        TUNING.validate_config(query, config, device_identity)
    launch = (
        _lower_launch(query, config, ordinal)
        if sm_count is None
        else _lower_launch(query, config, ordinal, sm_count=sm_count)
    )
    mapper = _lower_indexed_mapper(query, config, ordinal)
    programs = _CompressedSparseMlaPrograms(launch, mapper)
    if not programs.__b12x_programs__:
        raise RuntimeError("compressed MLA preparation produced no native programs")
    return programs


@dataclass(frozen=True)
class _PreparedCompressedSparseMla:
    query: SparseMlaQuery
    config: SparseMlaConfig
    scratch_plan: object
    launch: object
    mapper: object | None
    split_arrive: torch.Tensor | None = None
    sm_count: int | None = None

    def _h24_prefill_launch(self) -> object | None:
        from b12x.attention._shared.mla.h24_prefill import H24PrefillLaunch

        if isinstance(self.launch, H24PrefillLaunch):
            return self.launch
        if (
            isinstance(self.launch, tuple)
            and len(self.launch) == 1
            and isinstance(self.launch[0], H24PrefillLaunch)
        ):
            return self.launch[0]
        return None

    @property
    def uses_q_angles(self) -> bool:
        if not self.query.q_angles_present:
            return False
        if self.query.fused_mxfp8_wo:
            h24_launch = self._h24_prefill_launch()
            return bool(
                self.config.single_pass
                and h24_launch is not None
                and h24_launch.fuse_rope
            )
        return bool(
            self.config.single_pass or bool(getattr(self.launch, "h24_q_rope", False))
        )

    @property
    def uses_swa_history(self) -> bool:
        return bool(
            self.query.swa_history_present
            and not self.config.single_pass
            and bool(getattr(self.launch, "h24_split_swa", False))
        )

    @property
    def uses_kv_ready_before_pdl(self) -> bool:
        return bool(
            self.query.kv_ready_before_pdl
            and self.uses_swa_history
            and not self.query.indexed_cache_present
            and bool(getattr(self.launch, "h24_kv_ready_before_pdl", False))
        )

    @property
    def uses_mxfp8_inv_rope_out(self) -> bool:
        return bool(
            self.query.mxfp8_inv_rope_heads_per_group > 0 and self.config.single_pass
        )

    @property
    def h24_prefill_splits(self) -> int:
        if isinstance(self.launch, tuple) and len(self.launch) == 1:
            return int(getattr(self.launch[0], "num_splits", 1))
        return 1

    def scratch_specs(self):
        return self.scratch_plan.scratch_specs()

    def _validate_single_pass_index_widths(
        self, binding: B12XCompressedSparseMLABinding
    ) -> None:
        if not self.config.single_pass:
            return
        if int(binding.swa_indices.shape[1]) != self.query.swa_width:
            raise ValueError(
                "compressed MLA single-pass swa_indices width "
                f"{int(binding.swa_indices.shape[1])} must match prepared "
                f"swa_width {self.query.swa_width}"
            )
        if (
            bool(binding.indexed_indices is not None)
            != self.query.indexed_cache_present
        ):
            raise ValueError(
                "compressed MLA single-pass indexed_indices presence differs from the prepared plan"
            )
        if (
            self.query.indexed_cache_present
            and int(binding.indexed_indices.shape[1]) != self.query.indexed_width
        ):
            raise ValueError(
                "compressed MLA single-pass indexed_indices width "
                f"{int(binding.indexed_indices.shape[1])} must match prepared "
                f"indexed_width {self.query.indexed_width}"
            )

    @staticmethod
    def _validate_retained_angles(
        angles: torch.Tensor, *, rows: int, name: str
    ) -> None:
        if angles.dtype != torch.float32:
            raise TypeError(
                f"compressed MLA {name} must be float32, got {angles.dtype}"
            )
        if angles.ndim == 3 and tuple(angles.shape) == (rows, 2, 32):
            if not angles.is_contiguous() or tuple(int(s) for s in angles.stride()) != (
                64,
                32,
                1,
            ):
                raise ValueError(
                    f"compressed MLA retained {name} must be contiguous with "
                    f"shape ({rows}, 2, 32) and stride (64, 32, 1), got "
                    f"shape {tuple(angles.shape)} and stride {tuple(angles.stride())}"
                )
            from torch._subclasses.fake_tensor import FakeTensor

            if (
                angles.numel()
                and not (
                    isinstance(angles, FakeTensor)
                    or getattr(angles, "is_meta", False)
                    or hasattr(angles, "fake_mode")
                )
                and int(angles.data_ptr()) % 16 != 0
            ):
                raise ValueError(
                    f"compressed MLA retained {name} requires 16-byte aligned storage"
                )
            return
        if angles.ndim != 2 or tuple(angles.shape) != (rows, 64):
            raise ValueError(
                f"compressed MLA retained {name} must have shape "
                f"({rows}, 64) or ({rows}, 2, 32), got {tuple(angles.shape)}"
            )
        if not angles.is_contiguous() or tuple(int(s) for s in angles.stride()) != (
            64,
            1,
        ):
            raise ValueError(
                f"compressed MLA retained {name} must be contiguous with "
                f"shape ({rows}, 64) and stride (64, 1), got "
                f"shape {tuple(angles.shape)} and stride {tuple(angles.stride())}"
            )
        from torch._subclasses.fake_tensor import FakeTensor

        if (
            angles.numel()
            and not (
                isinstance(angles, FakeTensor)
                or getattr(angles, "is_meta", False)
                or hasattr(angles, "fake_mode")
            )
            and int(angles.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                f"compressed MLA retained {name} requires 16-byte aligned storage"
            )

    def _validate_q_angles(self, q_angles: torch.Tensor | None, *, rows: int) -> None:
        if q_angles is None or not self.uses_q_angles:
            return
        self._validate_retained_angles(q_angles, rows=rows, name="q_angles")

    def bind_for_preparation(self, **kwargs) -> B12XCompressedSparseMLABinding:
        raw_q = kwargs.get("q")
        raw_q_angles = kwargs.get("q_angles")
        if (
            self.query.fused_mxfp8_wo
            and not self.uses_q_angles
            and raw_q_angles is not None
        ):
            raise ValueError(
                "fused MLA->MXFP8 WO output does not support fused Q-RoPE (q_angles)"
            )
        if raw_q is not None and raw_q_angles is not None:
            self._validate_q_angles(raw_q_angles, rows=int(raw_q.shape[0]))
        binding = self.scratch_plan.bind(**kwargs)
        if binding.q.numel() and _alignment(binding.q) < self.query.q_alignment:
            raise ValueError(
                "compressed MLA Q alignment differs from the prepared plan"
            )
        self._validate_single_pass_index_widths(binding)
        self._validate_q_angles(binding.q_angles, rows=int(binding.q.shape[0]))
        return binding

    def bind(self, plan: Plan, **kwargs) -> B12XCompressedSparseMLABinding:
        binding = self.bind_for_preparation(**kwargs)
        return replace(binding, plan=plan)

    def run(self, binding: B12XCompressedSparseMLABinding, **kwargs):
        from b12x.attention._shared.mla.compressed_api import (
            compressed_sparse_mla_decode_forward,
        )

        self._validate_single_pass_index_widths(binding)
        kwargs.setdefault("swa_page_size", self.query.swa_page_size)
        if self.query.indexed_cache_present:
            kwargs.setdefault("indexed_page_size", self.query.indexed_page_size)
        if (
            kwargs.pop("cache_format", self.query.cache_format)
            != self.query.cache_format
        ):
            raise ValueError(
                "compressed MLA cache_format differs from the prepared plan"
            )

        if bool(kwargs.get("return_lse", False)) != self.query.return_lse:
            raise ValueError("compressed MLA return_lse differs from the prepared plan")
        if kwargs.get("lse_scale", "base2") != self.query.lse_scale:
            raise ValueError("compressed MLA lse_scale differs from the prepared plan")
        mxfp8_wo_out = kwargs.get("mxfp8_wo_out")
        if (mxfp8_wo_out is not None) != self.query.fused_mxfp8_wo:
            raise ValueError(
                "compressed MLA fused MXFP8 WO route differs from the prepared plan"
            )
        out_mxfp8_values = kwargs.pop("out_mxfp8_values", None)
        out_mxfp8_scale_mma = kwargs.pop("out_mxfp8_scale_mma", None)
        inv_rope_angles = kwargs.pop("inv_rope_angles", None)
        if self.query.fused_mxfp8_wo:
            if kwargs.get("out") is not None:
                raise ValueError(
                    "output and mxfp8_wo_out are mutually exclusive; pass out=None "
                    "for fused MLA->MXFP8 WO plans"
                )
            if out_mxfp8_values is not None or out_mxfp8_scale_mma is not None:
                raise ValueError(
                    "mxfp8_wo_out and out_mxfp8_values/out_mxfp8_scale_mma are mutually exclusive"
                )
            positions = kwargs.get("positions")
            cos_sin_cache = kwargs.get("cos_sin_cache")
            if positions is None or cos_sin_cache is None:
                raise ValueError(
                    "fused MLA->MXFP8 WO execution requires positions and cos_sin_cache"
                )
            if (
                str(positions.dtype).removeprefix("torch.")
                != self.query.mxfp8_positions_dtype
            ):
                raise ValueError(
                    "compressed MLA fused MXFP8 positions dtype differs from the prepared plan"
                )
            if (
                str(cos_sin_cache.dtype).removeprefix("torch.")
                != self.query.mxfp8_cos_sin_dtype
            ):
                raise ValueError(
                    "compressed MLA fused MXFP8 cos_sin_cache dtype differs from the prepared plan"
                )
            if (
                cos_sin_cache.ndim != 2
                or int(cos_sin_cache.stride(0)) != self.query.mxfp8_cos_sin_stride
            ):
                raise ValueError(
                    "compressed MLA fused MXFP8 cos_sin_cache stride differs from the prepared plan"
                )
            hpg = kwargs.get("mxfp8_heads_per_group")
            if hpg is None:
                kwargs["mxfp8_heads_per_group"] = self.query.mxfp8_heads_per_group
            elif int(hpg) != self.query.mxfp8_heads_per_group:
                raise ValueError(
                    "compressed MLA fused MXFP8 heads_per_group differs from the prepared plan"
                )
        else:
            if (
                kwargs.get("positions") is not None
                or kwargs.get("cos_sin_cache") is not None
                or (
                    kwargs.get("mxfp8_heads_per_group") is not None
                    and not self.uses_mxfp8_inv_rope_out
                )
            ):
                raise ValueError(
                    "positions, cos_sin_cache, and mxfp8_heads_per_group require a fused_mxfp8_wo plan"
                )
            if (kwargs.get("out") is not None) != (
                self.query.output_mode == "provided"
                and not self.uses_mxfp8_inv_rope_out
            ):
                raise ValueError(
                    "compressed MLA output ownership differs from the prepared plan"
                )
            if self.uses_mxfp8_inv_rope_out:
                if out_mxfp8_values is None or out_mxfp8_scale_mma is None:
                    raise ValueError(
                        "compressed MLA fused MXFP8 inv-RoPE plan requires out_mxfp8_values and out_mxfp8_scale_mma"
                    )
                if inv_rope_angles is not None:
                    self._validate_retained_angles(
                        inv_rope_angles,
                        rows=int(binding.q.shape[0]),
                        name="inv_rope_angles",
                    )
            elif out_mxfp8_values is not None or out_mxfp8_scale_mma is not None:
                raise ValueError(
                    "out_mxfp8_values/out_mxfp8_scale_mma require a plan declared with mxfp8_inv_rope_heads_per_group"
                )
        if (kwargs.get("attn_sink") is not None) != self.query.attn_sink_present:
            raise ValueError(
                "compressed MLA attention-sink route differs from the prepared plan"
            )
        indexed = kwargs.get("indexed_k_cache") is not None
        if indexed != self.query.indexed_cache_present:
            raise ValueError(
                "compressed MLA indexed-cache route differs from the prepared plan"
            )
        if (
            int(kwargs.get("swa_page_size", self.query.swa_page_size))
            != self.query.swa_page_size
        ):
            raise ValueError(
                "compressed MLA SWA page size differs from the prepared plan"
            )
        if (
            indexed
            and int(kwargs.get("indexed_page_size", 0)) != self.query.indexed_page_size
        ):
            raise ValueError(
                "compressed MLA indexed page size differs from the prepared plan"
            )
        q_angles = kwargs.pop("q_angles", None)
        bound_q_angles = getattr(binding, "q_angles", None)
        if q_angles is None:
            q_angles = bound_q_angles
        if self.uses_q_angles:
            if q_angles is None:
                raise ValueError(
                    "compressed MLA fused Q-RoPE plan requires q_angles at run time"
                )
            self._validate_q_angles(q_angles, rows=int(binding.q.shape[0]))
        else:
            if self.query.fused_mxfp8_wo and (
                q_angles is not None or bound_q_angles is not None
            ):
                raise ValueError(
                    "fused MLA->MXFP8 WO output does not support fused Q-RoPE (q_angles)"
                )
            q_angles = None
            if bound_q_angles is not None:
                binding = replace(binding, q_angles=None)
        if self.query.fused_mxfp8_wo:
            wo_scale_rows = getattr(mxfp8_wo_out, "scale_rows", None)
            wo_scale_mma = getattr(mxfp8_wo_out, "scale_mma", None)
            if wo_scale_rows is None:
                raise ValueError(
                    "prepared fused MLA->MXFP8 WO plan requires mxfp8_wo_out.scale_rows"
                )
            if isinstance(wo_scale_rows, torch.Tensor) and isinstance(
                wo_scale_mma, torch.Tensor
            ):
                from b12x.attention._shared.mla.prefill_mg import (
                    _require_disjoint_storage,
                )

                _require_disjoint_storage(
                    "mxfp8_wo_out.scale_rows",
                    wo_scale_rows,
                    "mxfp8_wo_out.scale_mma",
                    wo_scale_mma,
                )
        swa_history = kwargs.pop("swa_history", None)
        swa_history_rows = kwargs.pop("swa_history_rows", None)
        if self.uses_swa_history:
            if swa_history is None or swa_history_rows is None:
                raise ValueError(
                    "compressed MLA split-SWA plan requires swa_history and "
                    "swa_history_rows at run time"
                )
        elif swa_history is not None or swa_history_rows is not None:
            raise ValueError(
                "swa_history and swa_history_rows require a plan declared with "
                "swa_history_present=True"
            )
        kv_ready_before_pdl = bool(kwargs.pop("kv_ready_before_pdl", False))
        if self.uses_kv_ready_before_pdl:
            if not kv_ready_before_pdl:
                raise ValueError(
                    "compressed MLA plan prepared with kv_ready_before_pdl=True requires "
                    "kv_ready_before_pdl=True at run time"
                )
        elif kv_ready_before_pdl:
            raise ValueError(
                "kv_ready_before_pdl=True requires a plan declared with "
                "kv_ready_before_pdl=True"
            )
        if self.split_arrive is not None and kwargs.get("split_arrive") is None:
            kwargs["split_arrive"] = self.split_arrive
        caller_mxfp8_heads_per_group = kwargs.pop("mxfp8_heads_per_group", None)
        if self.uses_mxfp8_inv_rope_out:
            if caller_mxfp8_heads_per_group is not None and int(
                caller_mxfp8_heads_per_group
            ) != int(self.query.mxfp8_inv_rope_heads_per_group):
                raise ValueError(
                    "mxfp8_heads_per_group contradicts the prepared "
                    "mxfp8_inv_rope_heads_per_group"
                )
            mxfp8_heads_per_group = self.query.mxfp8_inv_rope_heads_per_group
        else:
            mxfp8_heads_per_group = caller_mxfp8_heads_per_group
        return compressed_sparse_mla_decode_forward(
            binding=binding,
            prepared=self.launch,
            mapper_launcher=self.mapper,
            cache_format=self.query.cache_format,
            q_angles=q_angles,
            swa_history=swa_history,
            swa_history_rows=swa_history_rows,
            kv_ready_before_pdl=self.uses_kv_ready_before_pdl,
            out_mxfp8_values=out_mxfp8_values,
            out_mxfp8_scale_mma=out_mxfp8_scale_mma,
            inv_rope_angles=inv_rope_angles,
            mxfp8_heads_per_group=mxfp8_heads_per_group,
            sm_count=self.sm_count,
            **kwargs,
        )


def plan(
    caps: B12XCompressedSparseMLAScratchCaps,
    *,
    invocation=FrozenMapping(),
    override=None,
) -> Plan:
    if not isinstance(caps, B12XCompressedSparseMLAScratchCaps):
        raise TypeError("caps must be compressed_sparse_mla.Caps")
    invocation = FrozenMapping(invocation)
    query = _query(caps, invocation)
    contract = contract_for_query(query)
    contract.validate_query(query, None)

    def state_caps(config, device):
        return _caps(query, config, device.ordinal)

    def scratch_plan(config, device):
        return plan_compressed_sparse_mla_scratch(
            state_caps(config, device),
            execution_config=config,
        )

    def compile_jobs(config, device):
        from b12x.attention._shared.mla.prefill import resolve_active_sm_count

        payload = contract.encode_query(query)
        del payload["autotune_effort"]
        return (
            CompileJob.create(
                "b12x.attention.compressed_sparse_mla._preparation:compile_compressed_sparse_mla",
                payload,
                contract.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
                resolve_active_sm_count(device),
            ),
        )

    def memory(config, device):
        return MemoryRequirements(scratch=scratch_plan(config, device).scratch_specs())

    def materialize(selection, device):
        from b12x.attention._shared.mla.prefill import resolve_active_sm_count

        # Resolve process-local executable owners only after the pool has made
        # their artifacts available.  The returned launch is the sole runtime
        # dispatcher; program keys are never used as an execution surrogate.
        payload = contract.encode_query(query)
        del payload["autotune_effort"]
        sm_count = resolve_active_sm_count(device)
        programs = compile_compressed_sparse_mla(
            payload,
            contract.encode_config(selection.config),
            device.ordinal,
            sm_count,
        )
        load_programs(programs)
        split_arrive = None
        needs_h24_arrive = (
            bool(getattr(programs.launch, "native_dsv41_h24", False))
            and bool(getattr(programs.launch, "h24_fused_merge", False))
        ) or (
            isinstance(programs.launch, tuple)
            and len(programs.launch) == 1
            and int(getattr(programs.launch[0], "num_splits", 1)) > 1
        )
        needs_unified_arrive = bool(
            getattr(programs.launch, "unified_fused_merge", False)
        )
        if needs_h24_arrive and needs_unified_arrive:
            raise RuntimeError(
                "compressed MLA preparation cannot enable both H24 and unified fused_merge"
            )
        if needs_h24_arrive:
            from b12x.attention._shared.mla.h24_decode import shared_split_arrive

            split_arrive = shared_split_arrive(
                torch.device("cuda", device.ordinal),
                min_rows=query.query_rows,
            )
        elif needs_unified_arrive:
            from b12x.attention._shared.mla.kernel import (
                shared_unified_split_arrive,
            )

            split_arrive = shared_unified_split_arrive(
                torch.device("cuda", device.ordinal),
                min_slots=query.query_rows
                * int(getattr(programs.launch, "h_blocks", 1)),
            )
        return attach_programs(
            _PreparedCompressedSparseMla(
                query=query,
                config=selection.config,
                scratch_plan=scratch_plan(selection.config, device),
                launch=programs.launch,
                mapper=programs.mapper,
                split_arrive=split_arrive,
                sm_count=sm_count,
            ),
            programs,
        )

    return Plan(
        contract=contract,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


def bind(plan: Plan, **kwargs) -> B12XCompressedSparseMLABinding:
    state = require_prepared(plan, "attention.compressed_sparse_mla", None)
    return state.bind(plan, **kwargs)


def run(
    *,
    plan: Plan | None = None,
    binding: B12XCompressedSparseMLABinding,
    **kwargs,
):
    if plan is None:
        plan = binding.plan
    if plan is None:
        raise TypeError("compressed MLA run requires a prepared Plan")
    if binding.plan is not plan:
        raise ValueError("compressed MLA binding belongs to another prepared plan")
    state = require_prepared(
        plan,
        "attention.compressed_sparse_mla",
        binding.q.device,
    )
    return state.run(binding, **kwargs)


__all__ = [
    "bind",
    "compile_compressed_sparse_mla",
    "invocation_from_descriptors",
    "invocation_from_tensors",
    "plan",
    "run",
]
