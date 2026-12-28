# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared lifecycle, scratch planning, and device-scoped dispatch for IsoCast v3."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparedCall,
)

from ._tuning import (
    HEAD_DIMS,
    PAGE_CELLS,
    PAGE_TOKENS,
    TUNING,
    IsoCastConfig,
    IsoCastQuery,
    _MAX_K_LOC,
    _MAX_M1_SPLITS,
    _device_sm_count,
    bytes_per_page,
    max_split_caps,
    mode_routing_params,
    plane_specs,
    resolve_pass2_grid,
    resolve_splits,
    validate_config,
    validate_query,
)
import b12x._lib.utils.device as _device_utils
import b12x.preparation as _b12x_prep

from .reference import bisect_axis_raw_cpu, make_rademacher_signs

_DECODE_PASS1_ID = "attention.isocast.pass1"
_DECODE_REDUCE_ID = "attention.isocast.reduce_p1"
_DECODE_PASS2_ID = "attention.isocast.pass2"
_DECODE_MERGE_ID = "attention.isocast.merge"
_PACK_SB0_ID = "attention.isocast.sb0_gauge"
_PACK_TRANSFORM_ID = "attention.isocast.transform_exact"
_PACK_BISECT_ID = "attention.isocast.bisect"
_PACK_FUSED_ID = "attention.isocast.pack_fused"
_PACK_VREF_ID = "attention.isocast.finalize_vref"
_COMPILE_VERSION = 2

_S_ACC = 16


_TORCH_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
}


class PagedIsoCastPool:
    """Zero-copy 128 B-aligned plane-major physical KV page pool for IsoCast v3.

    Each page stores ``PAGE_CELLS == 16`` cells (``PAGE_TOKENS == 512`` tokens)
    across 6 contiguous page-major tensors compatible directly with Helios
    opaque ``PAGED_KEY_VALUE`` cache regions.
    """

    PAGE_CELLS = PAGE_CELLS
    PAGE_TOKENS = PAGE_TOKENS

    def __init__(
        self,
        plane_p1: torch.Tensor,
        cell_stats: torch.Tensor,
        plane_mo: torch.Tensor,
        plane_v: torch.Tensor,
        s_V: torch.Tensor,
        plane_k_lsb: torch.Tensor,
    ) -> None:
        num_pages = int(plane_p1.shape[0])
        num_kv_heads = int(plane_p1.shape[1])
        head_dim = int(plane_mo.shape[3])
        if num_pages <= 0 or num_kv_heads <= 0 or head_dim not in HEAD_DIMS:
            raise ValueError(
                f"Invalid PagedIsoCastPool dims (num_pages={num_pages}, "
                f"num_kv_heads={num_kv_heads}, head_dim={head_dim})"
            )
        dev = plane_p1.device
        planes = {
            "plane_p1": plane_p1,
            "cell_stats": cell_stats,
            "plane_mo": plane_mo,
            "plane_v": plane_v,
            "s_V": s_V,
            "plane_k_lsb": plane_k_lsb,
        }
        for name, expected_shape, dtype_name in plane_specs(
            num_pages, num_kv_heads, head_dim
        ):
            t = planes[name]
            expected_dtype = _TORCH_DTYPE_BY_NAME[dtype_name]
            if t.requires_grad:
                raise ValueError(
                    f"PagedIsoCastPool plane {name!r} must not require grad"
                )
            if (
                t.device != dev
                or t.dtype != expected_dtype
                or tuple(t.shape) != expected_shape
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"PagedIsoCastPool plane {name!r} mismatch: got "
                    f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
                    f"contiguous={t.is_contiguous()}, expected "
                    f"shape={expected_shape} dtype={expected_dtype} device={dev}"
                )
            req_align = (
                8 if name in ("plane_p1", "cell_stats", "plane_mo", "s_V") else 4
            )
            if t.numel() > 0 and (t.data_ptr() % req_align != 0):
                raise ValueError(
                    f"PagedIsoCastPool plane {name!r} must be {req_align}-byte aligned "
                    f"(got data_ptr={t.data_ptr():#x})"
                )
        self.num_pages = num_pages
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = dev
        self.plane_p1 = plane_p1
        self.cell_stats = cell_stats
        self.plane_mo = plane_mo
        self.plane_v = plane_v
        self.s_V = s_V
        self.plane_k_lsb = plane_k_lsb

    @classmethod
    def allocate(
        cls,
        num_pages: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str,
    ) -> "PagedIsoCastPool":
        """Allocate a fresh static 6-plane physical page pool on ``device``."""
        dev = torch.device(device)
        tensors = {
            name: torch.empty(shape, device=dev, dtype=_TORCH_DTYPE_BY_NAME[dtype_name])
            for name, shape, dtype_name in plane_specs(
                num_pages, num_kv_heads, head_dim
            )
        }
        return cls(
            tensors["plane_p1"],
            tensors["cell_stats"],
            tensors["plane_mo"],
            tensors["plane_v"],
            tensors["s_V"],
            tensors["plane_k_lsb"],
        )

    def bytes_per_page(self) -> int:
        return bytes_per_page(self.num_kv_heads, self.head_dim)

    def nbytes(self) -> int:
        return self.num_pages * self.bytes_per_page()


@program_cache(scope="preparation")
def compile_isocast_decode(query_payload, config_payload, ordinal):
    from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8

    from ._kernels import (
        MergeV3Kernel,
        Pass1V3Kernel,
        Pass2V3Kernel,
        ReduceP1V3Kernel,
        compile_ptr,
    )

    query = IsoCastQuery(**dict(query_payload))
    config = IsoCastConfig.from_config(FrozenMapping(config_payload))
    validate_query(query)
    validate_config(query, config)

    d = query.head_dim
    paged = query.paged
    page_tiled = config.page_tiled
    red_bx = config.reduce_block_size
    with torch.cuda.device(ordinal):
        from b12x._lib.utils.device import current_cuda_stream

        stream = current_cuda_stream()
        p1_ptrs = (
            compile_ptr(BFloat16),  # q_raw
            compile_ptr(BFloat16),  # k_ex
            compile_ptr(BFloat16),  # v_ex
            compile_ptr(Uint8),  # plane_p1
            compile_ptr(Float32),  # signs
            compile_ptr(Float32),  # signs_q
            compile_ptr(Float32),  # signs_k
            compile_ptr(BFloat16),  # k_new_raw
            compile_ptr(BFloat16),  # v_new_raw
            compile_ptr(Int32),  # t_ex_dev
            compile_ptr(Int32),  # page_table
            compile_ptr(Int32),  # num_cells_per_req
            compile_ptr(Int32),  # k_ex_slot_ids
            compile_ptr(Float16),  # ws_q_g
            compile_ptr(Float32),  # ws_q_norm
            compile_ptr(Float32),  # ws_m_chunk
            compile_ptr(Float32),  # ws_l_chunk
            compile_ptr(Float32),  # ws_u_chunk
            compile_ptr(Float32),  # ws_m_ex
            compile_ptr(Float32),  # ws_l_ex
            compile_ptr(Float32),  # ws_o_ex
            compile_ptr(Float32),  # ws_meta
            compile_ptr(Uint8),  # ws_q_u8
            compile_ptr(Float32),  # ws_l_acc
            compile_ptr(Float32),  # ws_o_acc
        )
        p1_key = (("head_dim", d), ("paged", paged))
        pass1 = b12x_compile(
            Pass1V3Kernel(d, paged=paged),
            p1_ptrs,
            Int32(1),
            Int32(1),
            Int32(4),
            Int32(16),
            Int32(1),
            Int32(4),
            Int32(4),
            Int32(1),
            Int32(4),
            Int32(4),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(d**-0.5),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _DECODE_PASS1_ID, _COMPILE_VERSION, p1_key
            ),
        )

        red_ptrs = (
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
        )
        red_key = (("block_size", red_bx),)
        reduce_p1 = b12x_compile(
            ReduceP1V3Kernel(block_size=red_bx),
            red_ptrs,
            Int32(1),
            Int32(1),
            Int32(4),
            Int32(4),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _DECODE_REDUCE_ID, _COMPILE_VERSION, red_key
            ),
        )

        p2_ptrs = (
            compile_ptr(Uint8),  # plane_p1
            compile_ptr(Float16),  # cell_stats
            compile_ptr(BFloat16),  # plane_mo
            compile_ptr(Int32),  # plane_v
            compile_ptr(Float16),  # s_V
            compile_ptr(Int32),  # plane_k_lsb
            compile_ptr(Int32),  # page_table
            compile_ptr(Int32),  # num_cells_per_req
            compile_ptr(Float16),  # ws_q_g
            compile_ptr(Float32),  # ws_head_stats
            compile_ptr(Float32),  # ws_head_om
            compile_ptr(Float32),  # ws_m_ex
            compile_ptr(Float32),  # ws_l_ex
            compile_ptr(Float32),  # ws_o_ex
            compile_ptr(Float32),  # ws_meta
            compile_ptr(Uint8),  # ws_q_u8
            compile_ptr(Float32),  # ws_l_acc
            compile_ptr(Float32),  # ws_o_acc
            compile_ptr(Int64),  # ws_tier_cnt
        )
        p2_key = (("head_dim", d), ("paged", paged), ("page_tiled", page_tiled))
        pass2 = b12x_compile(
            Pass2V3Kernel(d, paged=paged, page_tiled=page_tiled),
            p2_ptrs,
            Int32(1),
            Int32(1),
            Int32(4),
            Int32(16),
            Int32(1),
            Int32(4),
            Int32(4),
            Int32(0),
            Int32(1),
            Int32(4 if page_tiled else 1),
            Float32(0.1),
            Float32(5.2655),
            Float32(0.5),
            Float32(2.0),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _DECODE_PASS2_ID, _COMPILE_VERSION, p2_key
            ),
        )

        m_ptrs = (
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(BFloat16),
            compile_ptr(Float32),
        )
        m_key = (("head_dim", d),)
        merge = b12x_compile(
            MergeV3Kernel(d),
            m_ptrs,
            Int32(1),
            Int32(4),
            Int32(1),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _DECODE_MERGE_ID, _COMPILE_VERSION, m_key
            ),
        )
        return {
            "pass1": pass1,
            "reduce_p1": reduce_p1,
            "pass2": pass2,
            "merge": merge,
        }


@program_cache(scope="preparation")
def compile_isocast_pack(query_payload, config_payload, ordinal):
    from cutlass import BFloat16, Float16, Float32, Int32, Uint8, Uint16

    from ._kernels import (
        BisectSuperblockV3Kernel,
        ComputeSb0GaugeV3Kernel,
        FinalizeVrefV3Kernel,
        PackCellsFusedV3Kernel,
        TransformExactV3Kernel,
        compile_ptr,
    )

    query = IsoCastQuery(**dict(query_payload))
    config = IsoCastConfig.from_config(FrozenMapping(config_payload))
    validate_query(query)
    validate_config(query, config)

    d = query.head_dim
    paged = query.paged
    cap_1cta = config.bisect_cap_1cta_sm
    with torch.cuda.device(ordinal):
        from b12x._lib.utils.device import current_cuda_stream

        stream = current_cuda_stream()
        sb0_ptrs = (
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
        )
        sb0_gauge = b12x_compile(
            ComputeSb0GaugeV3Kernel(d),
            sb0_ptrs,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(512),
            Int32(d),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(512),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _PACK_SB0_ID, _COMPILE_VERSION, (("head_dim", d),)
            ),
        )

        tx_ptrs = (
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
        )
        transform_exact = b12x_compile(
            TransformExactV3Kernel(d),
            tx_ptrs,
            Int32(1),
            Int32(1),
            Int32(4),
            Int32(0),
            Int32(0),
            Int32(1),
            Int32(0),
            Int32(4),
            Int32(1),
            Int32(0),
            Int32(4),
            Int32(1),
            Int32(4),
            Int32(0),
            Int32(0),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _PACK_TRANSFORM_ID, _COMPILE_VERSION, (("head_dim", d),)
            ),
        )

        bis_ptrs = (
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Uint16),
        )
        bisect = b12x_compile(
            BisectSuperblockV3Kernel(d, cap_1cta_sm=cap_1cta),
            bis_ptrs,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(512),
            Int32(1),
            Int32(0),
            Int32(512),
            Int32(1),
            Int32(0),
            Int32(0),
            Float32(0.75),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _PACK_BISECT_ID,
                _COMPILE_VERSION,
                (("head_dim", d), ("cap_1cta_sm", cap_1cta)),
            ),
        )

        pf_ptrs = (
            compile_ptr(BFloat16),
            compile_ptr(BFloat16),
            compile_ptr(Uint16),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Int32),
            compile_ptr(Uint8),
            compile_ptr(BFloat16),
            compile_ptr(Int32),
            compile_ptr(Float16),
            compile_ptr(Int32),
            compile_ptr(Float32),
            compile_ptr(Float32),
        )
        pack_fused = b12x_compile(
            PackCellsFusedV3Kernel(d, paged=paged),
            pf_ptrs,
            Int32(16),
            Int32(1),
            Int32(16),
            Int32(0),
            Int32(512),
            Int32(1),
            Int32(0),
            Int32(512),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _PACK_FUSED_ID, _COMPILE_VERSION, (("head_dim", d), ("paged", paged))
            ),
        )

        vref_ptrs = (
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Float16),
            compile_ptr(Float32),
            compile_ptr(Float32),
            compile_ptr(Int32),
        )
        finalize_vref = b12x_compile(
            FinalizeVrefV3Kernel(paged=paged),
            vref_ptrs,
            Int32(1),
            Int32(1),
            Int32(16),
            Int32(16),
            Int32(0),
            Int32(1),
            Int32(0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                _PACK_VREF_ID, _COMPILE_VERSION, (("paged", paged),)
            ),
        )
        return {
            "sb0_gauge": sb0_gauge,
            "transform_exact": transform_exact,
            "bisect": bisect,
            "pack_fused": pack_fused,
            "finalize_vref": finalize_vref,
        }


def scratch_specs(
    query: IsoCastQuery,
    config: IsoCastConfig,
    device: torch.device,
    *,
    num_sms: int | None = None,
) -> tuple[ScratchBufferSpec, ...]:
    """Return exact scratch buffer specs for zero-allocation decode (and optional pack)."""
    bh = query.max_bh
    g = query.group_size
    d = query.head_dim
    c_cap = max(1, query.max_cells_per_req)
    m_cap, k_cap = max_split_caps(query, config, num_sms)

    specs: list[ScratchBufferSpec] = [
        ScratchBufferSpec(
            name="isocast.q_g",
            shape=(bh, 8, d),
            dtype=torch.float16,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.q_norm",
            shape=(bh, 8),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.m_chunk",
            shape=(bh, g, m_cap),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.l_chunk",
            shape=(bh, g, m_cap),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.u_chunk",
            shape=(bh, g, m_cap),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.m_ex",
            shape=(bh, k_cap, g),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.l_ex",
            shape=(bh, k_cap, g),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.o_ex",
            shape=(bh, k_cap, g, d),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.meta",
            shape=(bh, c_cap, g, 4),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.q_u8",
            shape=(bh, c_cap, g, 32),
            dtype=torch.uint8,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.head_stats",
            shape=(bh, 8, 4),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.head_om",
            shape=(bh, 8),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.l_acc",
            shape=(bh, _S_ACC, g),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.o_acc",
            shape=(bh, _S_ACC, g, d),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isocast.tier_cnt",
            shape=(4,),
            dtype=torch.int64,
            device=device,
            alignment=16,
        ),
    ]
    if query.include_pack:
        specs.extend(
            (
                ScratchBufferSpec(
                    name="isocast.pack_perm",
                    shape=(bh, query.max_pages_per_req, PAGE_TOKENS),
                    dtype=torch.uint16,
                    device=device,
                    alignment=16,
                ),
                ScratchBufferSpec(
                    name="isocast.pack_raw_stats",
                    shape=(bh, c_cap, 3),
                    dtype=torch.float32,
                    device=device,
                    alignment=16,
                ),
                ScratchBufferSpec(
                    name="isocast.pack_v_tot2",
                    shape=(bh, c_cap),
                    dtype=torch.float32,
                    device=device,
                    alignment=16,
                ),
            )
        )
    return tuple(specs)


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


def _unpack_scratch(
    scratch, specs: tuple[ScratchBufferSpec, ...]
) -> dict[str, torch.Tensor]:
    if not scratch:
        return {
            spec.name: torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in specs
        }
    if len(scratch) != len(specs):
        raise ValueError(
            f"Expected {len(specs)} scratch buffers for isocast, got {len(scratch)}"
        )
    return {
        spec.name: _slice_scratch(buf, spec)
        for buf, spec in zip(scratch, specs, strict=True)
    }


def _storage_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = int(tensor.data_ptr())
    max_offset = 0
    for dim_size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if dim_size > 1:
            max_offset += (int(dim_size) - 1) * abs(int(stride))
    end = start + (max_offset + 1) * tensor.element_size()
    return (start, end)


def _check_no_alias(
    out_name: str,
    out_tensor: torch.Tensor,
    operands: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    out_span = _storage_span(out_tensor)
    if out_span is None:
        return
    o_lo, o_hi = out_span
    for op_name, op_tensor in operands:
        if op_tensor is None or op_tensor.device != out_tensor.device:
            continue
        op_span = _storage_span(op_tensor)
        if op_span is None:
            continue
        if o_lo < op_span[1] and op_span[0] < o_hi:
            raise ValueError(f"{out_name} must not alias {op_name}")


def _check_device_dtype(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    align: int = 4,
    contiguous: bool = True,
) -> None:
    if tensor.requires_grad:
        raise ValueError(f"{name} must not require grad")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.numel() and tensor.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")


@dataclass(frozen=True)
class Binding:
    """Bound tensors for one prepared IsoCast v3 decode invocation."""

    plan: Plan
    q: torch.Tensor
    k_exact: torch.Tensor
    v_exact: torch.Tensor
    pool: PagedIsoCastPool
    page_table: torch.Tensor
    num_cells_per_req: torch.Tensor
    t_ex_per_req: torch.Tensor
    max_cells: int
    signs: torch.Tensor
    output: torch.Tensor
    output_lse: torch.Tensor | None
    ws: dict[str, torch.Tensor]
    softmax_scale: float
    k_new: torch.Tensor | None = None
    v_new: torch.Tensor | None = None
    signs_q: torch.Tensor | None = None
    signs_k: torch.Tensor | None = None
    omega_rms: torch.Tensor | None = None
    k_ex_slot_ids: torch.Tensor | None = None
    record_tiers: bool = False
    pass1_args: tuple | None = None
    reduce_p1_args: tuple | None = None
    pass2_args: tuple | None = None
    merge_args: tuple | None = None


@dataclass(frozen=True)
class PreparedIsoCast:
    query: IsoCastQuery
    config: IsoCastConfig
    device: torch.device
    num_sms: int | None
    decode_programs: dict
    pack_programs: dict | None
    dummy_buf: torch.Tensor
    zero_bh: torch.Tensor | None
    bisect_ax_plain: torch.Tensor | None
    bisect_ax_phase: torch.Tensor | None

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return scratch_specs(self.query, self.config, self.device, num_sms=self.num_sms)

    def _opt_ptr(self, tensor: torch.Tensor | None, ctype):
        from ._kernels import tensor_ptr

        return tensor_ptr(self.dummy_buf if tensor is None else tensor, ctype)

    def bind(
        self,
        *,
        plan: Plan,
        scratch=(),
        q: torch.Tensor,
        k_exact: torch.Tensor,
        v_exact: torch.Tensor,
        pool: PagedIsoCastPool,
        page_table: torch.Tensor,
        num_cells_per_req: torch.Tensor,
        t_ex_per_req: torch.Tensor,
        max_cells: int,
        signs: torch.Tensor,
        output: torch.Tensor,
        output_lse: torch.Tensor | None = None,
        k_new: torch.Tensor | None = None,
        v_new: torch.Tensor | None = None,
        signs_q: torch.Tensor | None = None,
        signs_k: torch.Tensor | None = None,
        omega_rms: torch.Tensor | None = None,
        k_ex_slot_ids: torch.Tensor | None = None,
        softmax_scale: float | None = None,
        record_tiers: bool = False,
    ) -> Binding:
        query = self.query
        dev = self.device
        if not isinstance(pool, PagedIsoCastPool):
            raise TypeError("pool must be PagedIsoCastPool")
        if (
            pool.device != dev
            or pool.num_kv_heads != query.num_kv_heads
            or pool.head_dim != query.head_dim
        ):
            raise ValueError(
                f"pool ({pool.device}, H_kv={pool.num_kv_heads}, D={pool.head_dim}) "
                f"does not match plan ({dev}, H_kv={query.num_kv_heads}, D={query.head_dim})"
            )
        _check_device_dtype("q", q, device=dev, dtype=torch.bfloat16, align=4)
        if (
            q.ndim != 4
            or q.shape[1] != query.num_q_heads
            or q.shape[2] != 1
            or q.shape[3] != query.head_dim
        ):
            raise ValueError(
                f"q must have shape (B, {query.num_q_heads}, 1, {query.head_dim}), got {tuple(q.shape)}"
            )
        batch = int(q.shape[0])
        if not (1 <= batch <= query.max_batch):
            raise ValueError(f"batch={batch} exceeds max_batch={query.max_batch}")

        kex_align = 8 if query.head_dim == 128 else 4
        _check_device_dtype(
            "k_exact",
            k_exact,
            device=dev,
            dtype=torch.bfloat16,
            align=kex_align,
            contiguous=False,
        )
        _check_device_dtype(
            "v_exact",
            v_exact,
            device=dev,
            dtype=torch.bfloat16,
            align=kex_align,
            contiguous=False,
        )
        if k_exact.shape != v_exact.shape or k_exact.ndim != 4:
            raise ValueError(
                "k_exact and v_exact must share 4D shape (slots, H_kv, T_ex, D)"
            )
        if k_exact.shape[1] != query.num_kv_heads or k_exact.shape[3] != query.head_dim:
            raise ValueError("k_exact/v_exact head count or head_dim mismatch")
        if k_exact.shape[2] > query.max_exact_tokens:
            raise ValueError(
                f"k_exact tokens {k_exact.shape[2]} exceeds max_exact_tokens={query.max_exact_tokens}"
            )
        if (
            k_exact.stride(2) != query.head_dim
            or k_exact.stride(3) != 1
            or k_exact.stride(1) % query.head_dim != 0
            or v_exact.stride(1) != k_exact.stride(1)
            or v_exact.stride(2) != query.head_dim
            or v_exact.stride(3) != 1
        ):
            raise ValueError("k_exact/v_exact stride layout violates IsoCast v3 ABI")
        if k_exact.shape[0] > 1 and (
            k_exact.stride(0) != query.num_kv_heads * k_exact.stride(1)
            or v_exact.stride(0) != query.num_kv_heads * v_exact.stride(1)
        ):
            raise ValueError(
                "k_exact/v_exact slot stride must equal H_kv * head_stride"
            )

        if k_ex_slot_ids is not None:
            _check_device_dtype(
                "k_ex_slot_ids", k_ex_slot_ids, device=dev, dtype=torch.int32
            )
            if k_ex_slot_ids.shape != (batch,):
                raise ValueError(f"k_ex_slot_ids must have shape ({batch},)")
        elif k_exact.shape[0] != batch:
            raise ValueError(
                f"k_exact dim 0 ({k_exact.shape[0]}) must equal batch ({batch}) without k_ex_slot_ids"
            )

        _check_device_dtype("page_table", page_table, device=dev, dtype=torch.int32)
        if page_table.ndim != 2 or page_table.shape[0] != batch:
            raise ValueError(f"page_table must have shape ({batch}, max_pages)")
        if page_table.shape[1] > query.max_pages_per_req:
            raise ValueError(
                f"page_table pages {page_table.shape[1]} exceeds max_pages_per_req={query.max_pages_per_req}"
            )
        max_c_i = int(max_cells)
        if max_c_i < 0 or max_c_i > int(page_table.shape[1]) * PAGE_CELLS:
            raise ValueError(
                f"max_cells={max_c_i} out of [0, {int(page_table.shape[1]) * PAGE_CELLS}]"
            )

        _check_device_dtype(
            "num_cells_per_req", num_cells_per_req, device=dev, dtype=torch.int32
        )
        if num_cells_per_req.shape != (batch,):
            raise ValueError(f"num_cells_per_req must have shape ({batch},)")
        _check_device_dtype("t_ex_per_req", t_ex_per_req, device=dev, dtype=torch.int32)
        if t_ex_per_req.shape != (batch,):
            raise ValueError(f"t_ex_per_req must have shape ({batch},)")

        _check_device_dtype("signs", signs, device=dev, dtype=torch.float32, align=8)
        if signs.shape != (query.head_dim,):
            raise ValueError(f"signs must have shape ({query.head_dim},)")

        _check_device_dtype("output", output, device=dev, dtype=torch.bfloat16, align=4)
        if output.shape != (batch, 1, query.num_q_heads, query.head_dim):
            raise ValueError(
                f"output must have shape ({batch}, 1, {query.num_q_heads}, {query.head_dim})"
            )

        if query.return_lse:
            if output_lse is None:
                raise ValueError("output_lse is required when return_lse=True")
            _check_device_dtype(
                "output_lse", output_lse, device=dev, dtype=torch.float32
            )
            if output_lse.shape != (batch, query.num_q_heads):
                raise ValueError(
                    f"output_lse must have shape ({batch}, {query.num_q_heads})"
                )
        elif output_lse is not None:
            raise ValueError("output_lse must be None when return_lse=False")

        if (k_new is None) != (v_new is None):
            raise ValueError(
                "k_new and v_new must be provided together or both omitted"
            )
        if k_new is not None:
            _check_device_dtype(
                "k_new", k_new, device=dev, dtype=torch.bfloat16, align=4
            )
            _check_device_dtype(
                "v_new", v_new, device=dev, dtype=torch.bfloat16, align=4
            )
            if (
                k_new.shape != (batch, query.num_kv_heads, 1, query.head_dim)
                or v_new.shape != k_new.shape
            ):
                raise ValueError("k_new/v_new shape mismatch")

        n_slots = int(k_exact.shape[0]) if k_ex_slot_ids is not None else batch
        if signs_q is not None:
            _check_device_dtype(
                "signs_q", signs_q, device=dev, dtype=torch.float32, align=8
            )
            if signs_q.shape != (n_slots, query.num_kv_heads, query.head_dim):
                raise ValueError("signs_q shape mismatch")
        if signs_k is not None:
            _check_device_dtype(
                "signs_k", signs_k, device=dev, dtype=torch.float32, align=8
            )
            if signs_k.shape != (n_slots, query.num_kv_heads, query.head_dim):
                raise ValueError("signs_k shape mismatch")
        if omega_rms is not None:
            _check_device_dtype("omega_rms", omega_rms, device=dev, dtype=torch.float32)
            if omega_rms.shape != (query.num_kv_heads, query.group_size):
                raise ValueError("omega_rms shape mismatch")

        ws = _unpack_scratch(scratch, self.scratch_specs())
        alias_inputs: tuple[tuple[str, torch.Tensor | None], ...] = (
            ("q", q),
            ("k_exact", k_exact),
            ("v_exact", v_exact),
            ("pool.plane_p1", pool.plane_p1),
            ("pool.cell_stats", pool.cell_stats),
            ("pool.plane_mo", pool.plane_mo),
            ("pool.plane_v", pool.plane_v),
            ("pool.s_V", pool.s_V),
            ("pool.plane_k_lsb", pool.plane_k_lsb),
            ("page_table", page_table),
            ("num_cells_per_req", num_cells_per_req),
            ("t_ex_per_req", t_ex_per_req),
            ("signs", signs),
            ("k_new", k_new),
            ("v_new", v_new),
            ("signs_q", signs_q),
            ("signs_k", signs_k),
            ("omega_rms", omega_rms),
            ("k_ex_slot_ids", k_ex_slot_ids),
            *tuple((f"scratch[{k}]", v) for k, v in ws.items()),
        )
        _check_no_alias("output", output, alias_inputs)
        if output_lse is not None:
            _check_no_alias(
                "output_lse", output_lse, (("output", output), *alias_inputs)
            )
        scale = (
            (query.head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
        )
        base = Binding(
            plan=plan,
            q=q,
            k_exact=k_exact,
            v_exact=v_exact,
            pool=pool,
            page_table=page_table,
            num_cells_per_req=num_cells_per_req,
            t_ex_per_req=t_ex_per_req,
            max_cells=max_c_i,
            signs=signs,
            output=output,
            output_lse=output_lse,
            ws=ws,
            softmax_scale=scale,
            k_new=k_new,
            v_new=v_new,
            signs_q=signs_q,
            signs_k=signs_k,
            omega_rms=omega_rms,
            k_ex_slot_ids=k_ex_slot_ids,
            record_tiers=bool(record_tiers),
        )
        p1_args, red_args, p2_args, m_args = self._build_launch_args(base)
        return Binding(
            plan=base.plan,
            q=base.q,
            k_exact=base.k_exact,
            v_exact=base.v_exact,
            pool=base.pool,
            page_table=base.page_table,
            num_cells_per_req=base.num_cells_per_req,
            t_ex_per_req=base.t_ex_per_req,
            max_cells=base.max_cells,
            signs=base.signs,
            output=base.output,
            output_lse=base.output_lse,
            ws=base.ws,
            softmax_scale=base.softmax_scale,
            k_new=base.k_new,
            v_new=base.v_new,
            signs_q=base.signs_q,
            signs_k=base.signs_k,
            omega_rms=base.omega_rms,
            k_ex_slot_ids=base.k_ex_slot_ids,
            record_tiers=base.record_tiers,
            pass1_args=p1_args,
            reduce_p1_args=red_args,
            pass2_args=p2_args,
            merge_args=m_args,
        )

    def _build_launch_args(
        self, binding: Binding, *, stream=None
    ) -> tuple[tuple, tuple, tuple, tuple]:
        from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8

        from ._kernels import tensor_ptr

        query = self.query
        cfg = self.config
        b = int(binding.q.shape[0])
        h_kv = query.num_kv_heads
        g = query.group_size
        d = query.head_dim
        bh = b * h_kv
        c_ws = max(1, binding.max_cells)
        max_pages = int(binding.page_table.shape[1])
        t_ex_cap = int(binding.k_exact.shape[2])
        k_ex_tok_stride = int(binding.k_exact.stride(1) // d)
        num_ex_slots = int(binding.k_exact.shape[0])

        ws = binding.ws
        m_cap_ws = int(ws["isocast.m_chunk"].shape[2])
        k_cap_ws = int(ws["isocast.m_ex"].shape[1])

        if stream is None:
            with torch.cuda.device(self.device):
                st = _device_utils.current_cuda_stream()
                active_sms = max(
                    1, int(_b12x_prep.get_active_sm_count(self.device, stream=st))
                )
        else:
            active_sms = max(
                1, int(_b12x_prep.get_active_sm_count(self.device, stream=stream))
            )

        m1, m_far, ex_start_split, k_loc = resolve_splits(
            bh=bh,
            cells=c_ws,
            t_ex=t_ex_cap,
            head_dim=d,
            num_sms=active_sms,
            config=cfg,
        )
        if k_loc > k_cap_ws:
            k_loc = k_cap_ws
        if cfg.decouple_exact and k_loc > 0:
            if m_far + k_loc > m_cap_ws:
                m_far = max(1, m_cap_ws - k_loc)
                if m_far + k_loc > m_cap_ws:
                    k_loc = max(1, m_cap_ws - m_far)
            m1 = m_far + k_loc
            ex_start_split = m_far
        else:
            if m_far > m_cap_ws:
                m_far = m_cap_ws
            m1 = max(m_far, k_loc)
            ex_start_split = m1 - k_loc
        m2, m2_far, ex_start_p2, p2_step = resolve_pass2_grid(
            bh=bh,
            cells=c_ws,
            head_dim=d,
            num_sms=active_sms,
            k_loc=k_loc,
            page_tiled=cfg.page_tiled,
        )
        eps, kappa_t2, alpha_mo, eps_mo_mult = mode_routing_params(query.mode)

        k_ex_t = binding.k_exact if binding.k_exact.numel() > 0 else self.dummy_buf
        v_ex_t = binding.v_exact if binding.v_exact.numel() > 0 else self.dummy_buf
        p1_ptrs = (
            tensor_ptr(binding.q, BFloat16),
            tensor_ptr(k_ex_t, BFloat16),
            tensor_ptr(v_ex_t, BFloat16),
            tensor_ptr(binding.pool.plane_p1, Uint8),
            tensor_ptr(binding.signs, Float32),
            self._opt_ptr(binding.signs_q, Float32),
            self._opt_ptr(binding.signs_k, Float32),
            self._opt_ptr(binding.k_new, BFloat16),
            self._opt_ptr(binding.v_new, BFloat16),
            tensor_ptr(binding.t_ex_per_req, Int32),
            tensor_ptr(binding.page_table, Int32),
            tensor_ptr(binding.num_cells_per_req, Int32),
            self._opt_ptr(binding.k_ex_slot_ids, Int32),
            tensor_ptr(ws["isocast.q_g"], Float16),
            tensor_ptr(ws["isocast.q_norm"], Float32),
            tensor_ptr(ws["isocast.m_chunk"], Float32),
            tensor_ptr(ws["isocast.l_chunk"], Float32),
            tensor_ptr(ws["isocast.u_chunk"], Float32),
            tensor_ptr(ws["isocast.m_ex"], Float32),
            tensor_ptr(ws["isocast.l_ex"], Float32),
            tensor_ptr(ws["isocast.o_ex"], Float32),
            tensor_ptr(ws["isocast.meta"], Float32),
            tensor_ptr(ws["isocast.q_u8"], Uint8),
            tensor_ptr(ws["isocast.l_acc"], Float32),
            tensor_ptr(ws["isocast.o_acc"], Float32),
        )
        p1_args = (
            p1_ptrs,
            Int32(bh),
            Int32(h_kv),
            Int32(g),
            Int32(binding.max_cells),
            Int32(max_pages),
            Int32(t_ex_cap),
            Int32(k_ex_tok_stride),
            Int32(num_ex_slots),
            Int32(m1),
            Int32(m_far),
            Int32(ex_start_split),
            Int32(k_loc),
            Int32(query.stride_m),
            Int32(1 if binding.signs_q is not None else 0),
            Int32(1 if binding.signs_k is not None else 0),
            Int32(1 if binding.k_new is not None else 0),
            Int32(1),
            Int32(1 if binding.k_ex_slot_ids is not None else 0),
            Float32(binding.softmax_scale),
        )

        red_ptrs = (
            tensor_ptr(ws["isocast.m_chunk"], Float32),
            tensor_ptr(ws["isocast.l_chunk"], Float32),
            tensor_ptr(ws["isocast.u_chunk"], Float32),
            tensor_ptr(ws["isocast.q_norm"], Float32),
            self._opt_ptr(binding.omega_rms, Float32),
            tensor_ptr(ws["isocast.head_stats"], Float32),
            tensor_ptr(ws["isocast.head_om"], Float32),
        )
        red_args = (
            red_ptrs,
            Int32(bh),
            Int32(h_kv),
            Int32(g),
            Int32(m1),
            Int32(1 if binding.omega_rms is not None else 0),
        )

        p2_ptrs = (
            tensor_ptr(binding.pool.plane_p1, Uint8),
            tensor_ptr(binding.pool.cell_stats, Float16),
            tensor_ptr(binding.pool.plane_mo, BFloat16),
            tensor_ptr(binding.pool.plane_v, Int32),
            tensor_ptr(binding.pool.s_V, Float16),
            tensor_ptr(binding.pool.plane_k_lsb, Int32),
            tensor_ptr(binding.page_table, Int32),
            tensor_ptr(binding.num_cells_per_req, Int32),
            tensor_ptr(ws["isocast.q_g"], Float16),
            tensor_ptr(ws["isocast.head_stats"], Float32),
            tensor_ptr(ws["isocast.head_om"], Float32),
            tensor_ptr(ws["isocast.m_ex"], Float32),
            tensor_ptr(ws["isocast.l_ex"], Float32),
            tensor_ptr(ws["isocast.o_ex"], Float32),
            tensor_ptr(ws["isocast.meta"], Float32),
            tensor_ptr(ws["isocast.q_u8"], Uint8),
            tensor_ptr(ws["isocast.l_acc"], Float32),
            tensor_ptr(ws["isocast.o_acc"], Float32),
            tensor_ptr(ws["isocast.tier_cnt"], Int64),
        )
        p2_args = (
            p2_ptrs,
            Int32(bh),
            Int32(h_kv),
            Int32(g),
            Int32(binding.max_cells),
            Int32(max_pages),
            Int32(m2),
            Int32(m2_far),
            Int32(ex_start_p2),
            Int32(k_loc),
            Int32(p2_step),
            Float32(eps),
            Float32(kappa_t2),
            Float32(alpha_mo),
            Float32(eps_mo_mult),
            Int32(1 if binding.record_tiers else 0),
        )

        m_ptrs = (
            tensor_ptr(ws["isocast.l_acc"], Float32),
            tensor_ptr(ws["isocast.o_acc"], Float32),
            tensor_ptr(ws["isocast.head_stats"], Float32),
            tensor_ptr(binding.signs, Float32),
            tensor_ptr(binding.output, BFloat16),
            self._opt_ptr(binding.output_lse, Float32),
        )
        m_args = (
            m_ptrs,
            Int32(bh),
            Int32(g),
            Int32(query.stride_m),
            Int32(1 if binding.output_lse is not None else 0),
        )
        return p1_args, red_args, p2_args, m_args

    def run(self, binding: Binding) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        progs = self.decode_programs
        with torch.cuda.device(self.device):
            stream = _device_utils.current_cuda_stream()
            if binding.pass1_args is None:
                p1_args, red_args, p2_args, m_args = self._build_launch_args(
                    binding, stream=stream
                )
            else:
                p1_args = binding.pass1_args
                red_args = binding.reduce_p1_args
                p2_args = binding.pass2_args
                m_args = binding.merge_args
            if binding.record_tiers:
                binding.ws["isocast.tier_cnt"].zero_()
            run_compiled(progs["pass1"], (*p1_args, stream))
            run_compiled(progs["reduce_p1"], (*red_args, stream))
            run_compiled(progs["pass2"], (*p2_args, stream))
            run_compiled(progs["merge"], (*m_args, stream))
        if binding.output_lse is not None:
            return binding.output, binding.output_lse
        return binding.output

    def _require_pack(self) -> dict:
        if self.pack_programs is None:
            raise ValueError(
                "Pack kernels are not compiled on this plan; set Caps(include_pack=True)"
            )
        return self.pack_programs

    def compute_sb0_gauge(
        self,
        *,
        k_sb0: torch.Tensor,
        signs: torch.Tensor,
        lam_d_out: torch.Tensor,
        signs_q_out: torch.Tensor,
        signs_k_out: torch.Tensor,
        q_sb0: torch.Tensor | None = None,
        d_rot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from cutlass import BFloat16, Float32, Int32

        from ._kernels import tensor_ptr

        pack = self._require_pack()
        query = self.query
        dev = self.device
        d = query.head_dim
        vec_align = 2 * (d // 32)
        _check_device_dtype(
            "k_sb0",
            k_sb0,
            device=dev,
            dtype=torch.bfloat16,
            align=vec_align,
            contiguous=False,
        )
        if k_sb0.ndim != 4:
            raise ValueError(f"k_sb0 must be 4D, got {k_sb0.ndim}D")
        b, h_kv, sb, d_in = k_sb0.shape
        if h_kv != query.num_kv_heads or d_in != d or sb <= 0 or b <= 0:
            raise ValueError("k_sb0 shape mismatch")
        if (
            k_sb0.stride(3) != 1
            or k_sb0.stride(2) % d != 0
            or k_sb0.stride(1) % d != 0
            or (b > 1 and k_sb0.stride(0) % d != 0)
        ):
            raise ValueError("k_sb0 stride layout violates IsoCast v3 ABI")
        _check_device_dtype("signs", signs, device=dev, dtype=torch.float32, align=8)
        if signs.shape != (d,):
            raise ValueError(f"signs must have shape ({d},), got {tuple(signs.shape)}")
        for nm, out_t in (
            ("lam_d_out", lam_d_out),
            ("signs_q_out", signs_q_out),
            ("signs_k_out", signs_k_out),
        ):
            _check_device_dtype(nm, out_t, device=dev, dtype=torch.float32, align=8)
            if out_t.shape != (b, h_kv, d):
                raise ValueError(f"{nm} must have shape ({b}, {h_kv}, {d})")
        dr = d if d_rot is None else int(d_rot)
        if not (0 <= dr <= d and dr % 2 == 0):
            raise ValueError(f"Invalid d_rot={dr} for head_dim={d}")

        g = 1
        q_b_str = q_h_str = q_t_str = 0
        has_q = 0
        if q_sb0 is not None:
            _check_device_dtype(
                "q_sb0",
                q_sb0,
                device=dev,
                dtype=torch.bfloat16,
                align=vec_align,
                contiguous=False,
            )
            if (
                q_sb0.ndim != 4
                or q_sb0.shape[0] != b
                or q_sb0.shape[1] <= 0
                or q_sb0.shape[2] != sb
                or q_sb0.shape[3] != d
                or q_sb0.shape[1] % h_kv != 0
            ):
                raise ValueError("q_sb0 shape mismatch")
            if (
                q_sb0.stride(3) != 1
                or q_sb0.stride(2) % d != 0
                or q_sb0.stride(1) % d != 0
                or (b > 1 and q_sb0.stride(0) % d != 0)
            ):
                raise ValueError("q_sb0 stride layout violates IsoCast v3 ABI")
            g = int(q_sb0.shape[1] // h_kv)
            q_b_str = int(q_sb0.stride(0) // d) if b > 1 else 0
            q_h_str = int(q_sb0.stride(1) // d)
            q_t_str = int(q_sb0.stride(2) // d)
            has_q = 1

        with torch.cuda.device(dev):
            from b12x._lib.utils.device import current_cuda_stream

            stream = current_cuda_stream()
            ptrs = (
                tensor_ptr(k_sb0, BFloat16),
                self._opt_ptr(q_sb0, BFloat16),
                tensor_ptr(signs, Float32),
                tensor_ptr(lam_d_out, Float32),
                tensor_ptr(signs_q_out, Float32),
                tensor_ptr(signs_k_out, Float32),
            )
            run_compiled(
                pack["sb0_gauge"],
                (
                    ptrs,
                    Int32(b * h_kv),
                    Int32(h_kv),
                    Int32(g),
                    Int32(sb),
                    Int32(dr),
                    Int32(query.stride_m),
                    Int32(has_q),
                    Int32(int(k_sb0.stride(0) // d) if b > 1 else 0),
                    Int32(int(k_sb0.stride(1) // d)),
                    Int32(int(k_sb0.stride(2) // d)),
                    Int32(q_b_str),
                    Int32(q_h_str),
                    Int32(q_t_str),
                    stream,
                ),
            )
        return lam_d_out, signs_q_out, signs_k_out

    def transform_exact(
        self,
        *,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        signs: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        signs_k: torch.Tensor | None = None,
        k_raw_out: torch.Tensor | None = None,
        v_raw_out: torch.Tensor | None = None,
        out_tok_off: int = 0,
        raw_tok_off: int = 0,
    ) -> None:
        from cutlass import BFloat16, Float32, Int32

        from ._kernels import tensor_ptr

        pack = self._require_pack()
        query = self.query
        dev = self.device
        d = query.head_dim
        vec_align = 2 * (d // 32)
        _check_device_dtype(
            "k_in",
            k_in,
            device=dev,
            dtype=torch.bfloat16,
            align=vec_align,
            contiguous=False,
        )
        _check_device_dtype(
            "v_in",
            v_in,
            device=dev,
            dtype=torch.bfloat16,
            align=vec_align,
            contiguous=False,
        )
        if k_in.ndim != 4 or v_in.ndim != 4:
            raise ValueError("k_in and v_in must be 4D")
        b, h_kv, t_ex, d_in = k_in.shape
        if (
            b <= 0
            or v_in.shape != k_in.shape
            or h_kv != query.num_kv_heads
            or d_in != d
        ):
            raise ValueError("k_in/v_in shape mismatch")
        for nm, tin in (("k_in", k_in), ("v_in", v_in)):
            if (
                tin.stride(3) != 1
                or tin.stride(2) % d != 0
                or tin.stride(1) % d != 0
                or (b > 1 and tin.stride(0) % d != 0)
            ):
                raise ValueError(f"{nm} stride layout violates IsoCast v3 ABI")
        if t_ex == 0:
            return
        _check_device_dtype("signs", signs, device=dev, dtype=torch.float32, align=8)
        if signs.shape != (d,):
            raise ValueError(f"signs must have shape ({d},), got {tuple(signs.shape)}")
        _check_device_dtype(
            "k_out", k_out, device=dev, dtype=torch.bfloat16, align=4, contiguous=False
        )
        _check_device_dtype(
            "v_out", v_out, device=dev, dtype=torch.bfloat16, align=4, contiguous=False
        )
        out_off = int(out_tok_off)
        if (
            k_out.ndim != 4
            or v_out.shape != k_out.shape
            or k_out.shape[0] < b
            or k_out.shape[1] != h_kv
            or k_out.shape[3] != d
            or out_off < 0
            or out_off + t_ex > k_out.shape[2]
        ):
            raise ValueError("k_out/v_out shape or out_tok_off bounds mismatch")
        if (
            k_out.stride(3) != 1
            or v_out.stride(3) != 1
            or k_out.stride(2) != d
            or v_out.stride(2) != d
            or k_out.stride(1) % d != 0
            or v_out.stride(1) != k_out.stride(1)
            or (
                b > 1
                and (
                    k_out.stride(0) != h_kv * k_out.stride(1)
                    or v_out.stride(0) != h_kv * v_out.stride(1)
                )
            )
        ):
            raise ValueError("k_out/v_out stride layout violates IsoCast v3 ABI")
        out_tok_stride = int(k_out.stride(1) // d)
        if signs_k is not None:
            _check_device_dtype(
                "signs_k", signs_k, device=dev, dtype=torch.float32, align=8
            )
            if signs_k.shape not in ((b, h_kv, d), (b * h_kv, d)):
                raise ValueError(
                    f"signs_k must have shape ({b}, {h_kv}, {d}) or ({b * h_kv}, {d}), got {tuple(signs_k.shape)}"
                )

        has_raw = 0
        raw_tok_stride = 0
        raw_off = int(raw_tok_off)
        if (k_raw_out is None) != (v_raw_out is None):
            raise ValueError(
                "k_raw_out and v_raw_out must be both provided or both None"
            )
        if k_raw_out is not None:
            _check_device_dtype(
                "k_raw_out",
                k_raw_out,
                device=dev,
                dtype=torch.bfloat16,
                align=4,
                contiguous=False,
            )
            _check_device_dtype(
                "v_raw_out",
                v_raw_out,
                device=dev,
                dtype=torch.bfloat16,
                align=4,
                contiguous=False,
            )
            if (
                k_raw_out.ndim != 4
                or v_raw_out.shape != k_raw_out.shape
                or k_raw_out.shape[0] < b
                or k_raw_out.shape[1] != h_kv
                or k_raw_out.shape[3] != d
                or raw_off < 0
                or raw_off + t_ex > k_raw_out.shape[2]
            ):
                raise ValueError(
                    "k_raw_out/v_raw_out shape or raw_tok_off bounds mismatch"
                )
            if (
                k_raw_out.stride(3) != 1
                or v_raw_out.stride(3) != 1
                or k_raw_out.stride(2) != d
                or v_raw_out.stride(2) != d
                or k_raw_out.stride(1) % d != 0
                or v_raw_out.stride(1) != k_raw_out.stride(1)
                or (
                    b > 1
                    and (
                        k_raw_out.stride(0) != h_kv * k_raw_out.stride(1)
                        or v_raw_out.stride(0) != h_kv * v_raw_out.stride(1)
                    )
                )
            ):
                raise ValueError(
                    "k_raw_out/v_raw_out stride layout violates IsoCast v3 ABI"
                )
            raw_tok_stride = int(k_raw_out.stride(1) // d)
            has_raw = 1

        with torch.cuda.device(dev):
            from b12x._lib.utils.device import current_cuda_stream

            stream = current_cuda_stream()
            ptrs = (
                tensor_ptr(k_in, BFloat16),
                tensor_ptr(v_in, BFloat16),
                tensor_ptr(signs, Float32),
                self._opt_ptr(signs_k, Float32),
                tensor_ptr(k_out, BFloat16),
                tensor_ptr(v_out, BFloat16),
                self._opt_ptr(k_raw_out, BFloat16),
                self._opt_ptr(v_raw_out, BFloat16),
            )
            run_compiled(
                pack["transform_exact"],
                (
                    ptrs,
                    Int32(b * h_kv),
                    Int32(h_kv),
                    Int32(t_ex),
                    Int32(1 if signs_k is not None else 0),
                    Int32(has_raw),
                    Int32(query.stride_m),
                    Int32(int(k_in.stride(0) // d) if b > 1 else 0),
                    Int32(int(k_in.stride(1) // d)),
                    Int32(int(k_in.stride(2) // d)),
                    Int32(int(v_in.stride(0) // d) if b > 1 else 0),
                    Int32(int(v_in.stride(1) // d)),
                    Int32(int(v_in.stride(2) // d)),
                    Int32(out_tok_stride),
                    Int32(int(out_tok_off)),
                    Int32(raw_tok_stride),
                    Int32(int(raw_tok_off)),
                    stream,
                ),
            )

    def bisect_and_pack_paged(
        self,
        *,
        scratch=(),
        k_far_raw: torch.Tensor,
        v_far_raw: torch.Tensor,
        signs: torch.Tensor,
        pool: PagedIsoCastPool,
        page_table: torch.Tensor,
        out_vref_sum: torch.Tensor,
        page_off: int = 0,
        prev_vref_sum: torch.Tensor | None = None,
        prev_vref_count: int = 0,
        lam_d: torch.Tensor | None = None,
        signs_k: torch.Tensor | None = None,
        w_d: torch.Tensor | None = None,
        lam_v: float = 0.75,
        phase_cluster: bool = False,
    ) -> tuple[torch.Tensor, int]:
        from cutlass import BFloat16, Float16, Float32, Int32, Uint8, Uint16

        from ._kernels import tensor_ptr

        pack = self._require_pack()
        query = self.query
        dev = self.device
        d = query.head_dim
        vec_align = 2 * (d // 32)
        _check_device_dtype(
            "k_far_raw",
            k_far_raw,
            device=dev,
            dtype=torch.bfloat16,
            align=vec_align,
            contiguous=False,
        )
        _check_device_dtype(
            "v_far_raw",
            v_far_raw,
            device=dev,
            dtype=torch.bfloat16,
            align=vec_align,
            contiguous=False,
        )
        if not isinstance(pool, PagedIsoCastPool):
            raise TypeError("pool must be a PagedIsoCastPool")
        if (
            pool.device != dev
            or pool.num_kv_heads != query.num_kv_heads
            or pool.head_dim != d
        ):
            raise ValueError("pool device/geometry does not match plan")
        if k_far_raw.ndim != 4 or v_far_raw.ndim != 4:
            raise ValueError("k_far_raw and v_far_raw must be 4D")
        b, h_kv, far_span, d_in = k_far_raw.shape
        if (
            v_far_raw.shape != k_far_raw.shape
            or h_kv != query.num_kv_heads
            or d_in != d
            or far_span <= 0
            or far_span % PAGE_TOKENS != 0
        ):
            raise ValueError(
                "k_far_raw/v_far_raw shape or 512-token divisibility mismatch"
            )
        for nm, tin in (("k_far_raw", k_far_raw), ("v_far_raw", v_far_raw)):
            if (
                tin.stride(3) != 1
                or tin.stride(2) % d != 0
                or tin.stride(1) % d != 0
                or (b > 1 and tin.stride(0) % d != 0)
            ):
                raise ValueError(f"{nm} stride layout violates IsoCast v3 ABI")
        num_sb = far_span // PAGE_TOKENS
        if b <= 0 or b > query.max_batch or num_sb > query.max_pages_per_req:
            raise ValueError("bisect_and_pack_paged batch/pages out of plan capacity")
        if int(prev_vref_count) < 0:
            raise ValueError(
                f"prev_vref_count must be nonnegative, got {prev_vref_count}"
            )
        if phase_cluster and w_d is None:
            raise ValueError("phase_cluster=True requires explicit w_d")
        if (lam_d is None) != (signs_k is None):
            raise ValueError("lam_d and signs_k must be both provided or both None")
        _check_device_dtype("signs", signs, device=dev, dtype=torch.float32, align=8)
        if signs.shape != (d,):
            raise ValueError(f"signs must have shape ({d},), got {tuple(signs.shape)}")
        _check_device_dtype("page_table", page_table, device=dev, dtype=torch.int32)
        _check_device_dtype(
            "out_vref_sum", out_vref_sum, device=dev, dtype=torch.float32
        )
        if prev_vref_sum is not None:
            _check_device_dtype(
                "prev_vref_sum", prev_vref_sum, device=dev, dtype=torch.float32
            )
            if prev_vref_sum.numel() != b * h_kv:
                raise ValueError(
                    f"prev_vref_sum must have {b * h_kv} elements, got {prev_vref_sum.numel()}"
                )
        if page_table.ndim != 2 or page_table.shape[0] != b:
            raise ValueError("page_table shape mismatch")
        max_pages = int(page_table.shape[1])
        page_off_i = int(page_off)
        if page_off_i < 0 or page_off_i + num_sb > max_pages:
            raise ValueError("page_off + num_sb exceeds page_table width")
        if out_vref_sum.numel() != b * h_kv:
            raise ValueError(f"out_vref_sum must have {b * h_kv} elements")
        if lam_d is not None:
            _check_device_dtype("lam_d", lam_d, device=dev, dtype=torch.float32)
            _check_device_dtype(
                "signs_k", signs_k, device=dev, dtype=torch.float32, align=8
            )
            if lam_d.shape not in ((b, h_kv, d), (b * h_kv, d)):
                raise ValueError(
                    f"lam_d must have shape ({b}, {h_kv}, {d}) or ({b * h_kv}, {d})"
                )
            if signs_k.shape not in ((b, h_kv, d), (b * h_kv, d)):
                raise ValueError(
                    f"signs_k must have shape ({b}, {h_kv}, {d}) or ({b * h_kv}, {d})"
                )
        if w_d is not None:
            _check_device_dtype("w_d", w_d, device=dev, dtype=torch.float32)
            if w_d.shape != (d,):
                raise ValueError(f"w_d must have shape ({d},), got {tuple(w_d.shape)}")

        if not scratch:
            pack_specs = tuple(
                spec
                for spec in self.scratch_specs()
                if spec.name.startswith("isocast.pack_")
            )
            ws = _unpack_scratch((), pack_specs)
        else:
            ws = _unpack_scratch(scratch, self.scratch_specs())
        perm_buf = ws["isocast.pack_perm"]
        raw_stats = ws["isocast.pack_raw_stats"]
        v_tot2 = ws["isocast.pack_v_tot2"]
        ax_base = self.bisect_ax_phase if phase_cluster else self.bisect_ax_plain
        assert ax_base is not None
        prev_sum = self.zero_bh if prev_vref_sum is None else prev_vref_sum
        assert prev_sum is not None

        bh = b * h_kv
        c = num_sb * PAGE_CELLS
        k_b_str = int(k_far_raw.stride(0) // d) if b > 1 else 0
        k_h_str = int(k_far_raw.stride(1) // d)
        k_t_str = int(k_far_raw.stride(2) // d)
        v_b_str = int(v_far_raw.stride(0) // d) if b > 1 else 0
        v_h_str = int(v_far_raw.stride(1) // d)
        v_t_str = int(v_far_raw.stride(2) // d)

        with torch.cuda.device(dev):
            from b12x._lib.utils.device import current_cuda_stream

            stream = current_cuda_stream()
            run_compiled(
                pack["bisect"],
                (
                    (
                        tensor_ptr(k_far_raw, BFloat16),
                        tensor_ptr(v_far_raw, BFloat16),
                        self._opt_ptr(lam_d, Float32),
                        self._opt_ptr(w_d, Float32),
                        tensor_ptr(ax_base, Float32),
                        tensor_ptr(perm_buf, Uint16),
                    ),
                    Int32(bh),
                    Int32(h_kv),
                    Int32(num_sb),
                    Int32(k_b_str),
                    Int32(k_h_str),
                    Int32(k_t_str),
                    Int32(v_b_str),
                    Int32(v_h_str),
                    Int32(v_t_str),
                    Int32(1 if lam_d is not None else 0),
                    Int32(1 if w_d is not None else 0),
                    Float32(float(lam_v)),
                    stream,
                ),
            )
            run_compiled(
                pack["pack_fused"],
                (
                    (
                        tensor_ptr(k_far_raw, BFloat16),
                        tensor_ptr(v_far_raw, BFloat16),
                        tensor_ptr(perm_buf, Uint16),
                        tensor_ptr(signs, Float32),
                        self._opt_ptr(signs_k, Float32),
                        tensor_ptr(page_table, Int32),
                        tensor_ptr(pool.plane_p1, Uint8),
                        tensor_ptr(pool.plane_mo, BFloat16),
                        tensor_ptr(pool.plane_v, Int32),
                        tensor_ptr(pool.s_V, Float16),
                        tensor_ptr(pool.plane_k_lsb, Int32),
                        tensor_ptr(raw_stats, Float32),
                        tensor_ptr(v_tot2, Float32),
                    ),
                    Int32(bh * c),
                    Int32(h_kv),
                    Int32(c),
                    Int32(k_b_str),
                    Int32(k_h_str),
                    Int32(k_t_str),
                    Int32(v_b_str),
                    Int32(v_h_str),
                    Int32(v_t_str),
                    Int32(1 if signs_k is not None else 0),
                    Int32(query.stride_m),
                    Int32(max_pages),
                    Int32(page_off_i),
                    stream,
                ),
            )
            run_compiled(
                pack["finalize_vref"],
                (
                    (
                        tensor_ptr(raw_stats, Float32),
                        tensor_ptr(v_tot2, Float32),
                        tensor_ptr(pool.cell_stats, Float16),
                        tensor_ptr(prev_sum, Float32),
                        tensor_ptr(out_vref_sum, Float32),
                        tensor_ptr(page_table, Int32),
                    ),
                    Int32(bh),
                    Int32(h_kv),
                    Int32(c),
                    Int32(PAGE_CELLS),
                    Int32(int(prev_vref_count)),
                    Int32(max_pages),
                    Int32(page_off_i),
                    stream,
                ),
            )
        return out_vref_sum.view(b, h_kv, 1), int(prev_vref_count) + num_sb


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be isocast.Caps")
    if invocation:
        raise ValueError("isocast declarations carry no invocation metadata")
    device = torch.device(caps.device)
    if device.type != "cuda":
        raise ValueError(f"isocast requires a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    query = IsoCastQuery(
        num_q_heads=int(caps.num_q_heads),
        num_kv_heads=int(caps.num_kv_heads),
        head_dim=int(caps.head_dim),
        max_batch=int(caps.max_batch),
        max_pages_per_req=int(caps.max_pages_per_req),
        max_exact_tokens=int(caps.max_exact_tokens),
        mode=str(caps.mode),
        paged=bool(caps.paged),
        stride_m=int(caps.stride_m),
        return_lse=bool(caps.return_lse),
        include_pack=bool(caps.include_pack),
    )
    validate_query(query)
    if override is not None:
        validate_config(query, override)
    compile_query = replace(query, autotune_effort="default")

    def _decode_compile_cfg(config: IsoCastConfig) -> dict[str, object]:
        # m_far_mult, decouple_exact, bisect_cap_1cta_sm do not affect decode cubins.
        return IsoCastConfig(
            page_tiled=config.page_tiled,
            reduce_block_size=config.reduce_block_size,
        ).to_dict()

    def _pack_compile_cfg(config: IsoCastConfig) -> dict[str, object]:
        # Only bisect_cap_1cta_sm affects pack cubins.
        return IsoCastConfig(
            bisect_cap_1cta_sm=config.bisect_cap_1cta_sm,
        ).to_dict()

    def jobs(config: IsoCastConfig, detected):
        del detected
        out = [
            CompileJob.create(
                "b12x.attention.isocast._preparation:compile_isocast_decode",
                TUNING.encode_query(compile_query),
                _decode_compile_cfg(config),
                CompileJob.DEVICE_ORDINAL,
            )
        ]
        if query.include_pack:
            out.append(
                CompileJob.create(
                    "b12x.attention.isocast._preparation:compile_isocast_pack",
                    TUNING.encode_query(compile_query),
                    _pack_compile_cfg(config),
                    CompileJob.DEVICE_ORDINAL,
                )
            )
        return tuple(out)

    def mem_reqs(config: IsoCastConfig, detected):
        dev = torch.device("cuda", detected.ordinal)
        specs = scratch_specs(
            query,
            config,
            dev,
            num_sms=_device_sm_count(detected),
        )
        return MemoryRequirements(scratch=specs)

    def materialize(selection, detected):
        cfg = selection.config
        decode_progs = compile_isocast_decode(
            TUNING.encode_query(compile_query),
            _decode_compile_cfg(cfg),
            detected.ordinal,
        )
        load_programs(decode_progs)
        pack_progs = None
        if query.include_pack:
            pack_progs = compile_isocast_pack(
                TUNING.encode_query(compile_query),
                _pack_compile_cfg(cfg),
                detected.ordinal,
            )
            load_programs(pack_progs)
        dev = torch.device("cuda", detected.ordinal)
        dummy_buf = allocate_constant((16,), dtype=torch.int64, device=dev).zero_()
        zero_bh = None
        ax_plain = None
        ax_phase = None
        if query.include_pack:
            zero_bh = allocate_constant(
                (query.max_bh,), dtype=torch.float32, device=dev
            ).zero_()
            use_stride = query.stride_m > 1
            ax_plain = allocate_constant(
                (2 * query.head_dim,), dtype=torch.float32, device=dev
            )
            ax_plain.copy_(
                bisect_axis_raw_cpu(
                    query.head_dim,
                    lam_v=0.75,
                    phase_cluster=False,
                    use_stride=use_stride,
                )
            )
            ax_phase = allocate_constant(
                (2 * query.head_dim,), dtype=torch.float32, device=dev
            )
            ax_phase.copy_(
                bisect_axis_raw_cpu(
                    query.head_dim,
                    lam_v=0.75,
                    phase_cluster=True,
                    use_stride=use_stride,
                )
            )
        state = PreparedIsoCast(
            query=query,
            config=cfg,
            device=dev,
            num_sms=_device_sm_count(detected),
            decode_programs=decode_progs,
            pack_programs=pack_progs,
            dummy_buf=dummy_buf,
            zero_bh=zero_bh,
            bisect_ax_plain=ax_plain,
            bisect_ax_phase=ax_phase,
        )
        all_progs = list(decode_progs.values())
        if pack_progs is not None:
            all_progs.extend(pack_progs.values())
        return attach_programs(state, *all_progs)

    # Share one refcounted synthetic decode fixture across concurrent candidate trials
    # of this plan so multi-candidate races never multiply VRAM footprint.
    bench_lock = threading.Lock()
    bench_state: dict[str, object] = {"refs": 0, "fixture": None}
    plan_holder: list[Plan | None] = [None]

    def benchmark_call(state: PreparedIsoCast) -> PreparedCall:
        dev = state.device
        with bench_lock:
            fixture = bench_state["fixture"]
            if fixture is None:
                b = query.max_batch
                h_q = query.num_q_heads
                h_kv = query.num_kv_heads
                d = query.head_dim
                # Cap benchmark pool at 64 pages/req (32K ctx) to keep tuning VRAM bounded.
                pages_req = min(query.max_pages_per_req, 64)
                cells_req = pages_req * PAGE_CELLS
                t_ex = min(query.max_exact_tokens, 192)
                pool = PagedIsoCastPool.allocate(b * pages_req, h_kv, d, dev)
                # Populate deterministic finite patterns so Pass-1/Pass-2 exercise real tiers.
                gen = torch.Generator(device=dev).manual_seed(17)
                pool.plane_p1.copy_(
                    torch.randint(
                        0,
                        256,
                        pool.plane_p1.shape,
                        device=dev,
                        dtype=torch.uint8,
                        generator=gen,
                    )
                )
                pool.cell_stats.zero_()
                pool.cell_stats[..., 0].fill_(0.05)
                pool.cell_stats[..., 1].fill_(0.5)
                pool.plane_mo.normal_(0.0, 0.25, generator=gen)
                pool.plane_v.copy_(
                    torch.randint(
                        -2147483648,
                        2147483647,
                        pool.plane_v.shape,
                        device=dev,
                        dtype=torch.int32,
                        generator=gen,
                    )
                )
                pool.s_V.fill_(0.1)
                pool.plane_k_lsb.copy_(
                    torch.randint(
                        -2147483648,
                        2147483647,
                        pool.plane_k_lsb.shape,
                        device=dev,
                        dtype=torch.int32,
                        generator=gen,
                    )
                )
                q_seed = torch.randn(
                    (b, h_q, 1, d), device=dev, dtype=torch.bfloat16, generator=gen
                )
                q = q_seed.clone()
                k_ex = torch.randn(
                    (b, h_kv, t_ex, d),
                    device=dev,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                v_ex = torch.randn(
                    (b, h_kv, t_ex, d),
                    device=dev,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                page_table = torch.arange(
                    b * pages_req, device=dev, dtype=torch.int32
                ).reshape(b, pages_req)
                num_cells = torch.full((b,), cells_req, device=dev, dtype=torch.int32)
                t_ex_dev = torch.full((b,), t_ex, device=dev, dtype=torch.int32)
                signs = make_rademacher_signs(d, device=dev)
                out = torch.empty((b, 1, h_q, d), device=dev, dtype=torch.bfloat16)
                out_lse = (
                    torch.empty((b, h_q), device=dev, dtype=torch.float32)
                    if query.return_lse
                    else None
                )
                fixture = (
                    pool,
                    q_seed,
                    q,
                    k_ex,
                    v_ex,
                    page_table,
                    num_cells,
                    t_ex_dev,
                    cells_req,
                    signs,
                    out,
                    out_lse,
                )
                bench_state["fixture"] = fixture
            bench_state["refs"] = int(bench_state["refs"]) + 1

        (
            pool,
            q_seed,
            q,
            k_ex,
            v_ex,
            page_table,
            num_cells,
            t_ex_dev,
            cells_req,
            signs,
            out,
            out_lse,
        ) = fixture

        def _release_ref() -> None:
            with bench_lock:
                refs = int(bench_state["refs"]) - 1
                bench_state["refs"] = max(0, refs)
                if refs <= 0:
                    bench_state["fixture"] = None

        try:
            ws_bufs = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch_specs()
            )
            binding = state.bind(
                plan=plan_holder[0],
                scratch=ws_bufs,
                q=q,
                k_exact=k_ex,
                v_exact=v_ex,
                pool=pool,
                page_table=page_table,
                num_cells_per_req=num_cells,
                t_ex_per_req=t_ex_dev,
                max_cells=cells_req,
                signs=signs,
                output=out,
                output_lse=out_lse,
            )
        except BaseException:
            _release_ref()
            raise
        closed = False

        def close() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            _release_ref()

        return PreparedCall(
            run=lambda: state.run(binding),
            output=out,
            produce=lambda: q.copy_(q_seed),
            close=close,
            priming_owners=ws_bufs,
        )

    plan_obj = Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=mem_reqs,
        _materialize=materialize,
        _benchmark_call=benchmark_call,
    )
    plan_holder[0] = plan_obj
    return plan_obj
