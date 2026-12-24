# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 native NVFP4 direct-pool prefill MoE kernels.

Runs non-cooperative front-end preparation once per layer across all experts
and dispatches resident and cold-wave passes directly against arbitrary-stride
device slab-pool storage via :class:`Nvfp4MaterializedPhase1Kernel` and
:class:`Nvfp4MaterializedPhase2Kernel`.

Execution splits into two custom ops so callers can partition active experts
across resident and cold-bypass waves without re-quantizing activations or
copying resident weights into staging buffers:

1. ``b12x::nvfp4_prefill_direct_pool_prepare``: zeroes the BF16 output and
   histogram scratch, counts valid routes per expert, computes the compact
   ``expert_tile_base[E + 1]`` prefix sum, populates ``task_expert`` and
   ``task_valid_rows``, and quantizes BF16 token activations into unpadded
   expert-major NVFP4 E2M1 payload + F8_128x4-swizzled E4M3 scales. Partial
   FC1 tiles share a single zero atom. Token maps and FC2 stay tile-padded.
2. ``b12x::nvfp4_prefill_direct_pool_wave``: executes materialized Phase 1
   (FC1 + SiLU + NVFP4 intermediate requantization) and Phase 2 (FC2 +
   BF16x2 atomic scatter-add into ``output``) for all active experts whose
   ``slot_map[e] >= 0``, returning immediately when ``active_flag[0] == 0``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import atomic_add_global_i32, red_add_global_i32
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import (
    quantize_block_fp4,
    quantize_block_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import (
    current_cuda_stream,
    effective_cooperative_sms,
    validate_reserve_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    _shfl_xor_u32,
    _tensors_overlap_bytes,
    validate_nvfp4_csf_inline_pair,
)
from b12x.moe._shared.kernels.nvfp4_phase1 import Nvfp4MaterializedPhase1Kernel
from b12x.moe._shared.kernels.nvfp4_phase2 import Nvfp4MaterializedPhase2Kernel


def _align256(n: int) -> int:
    return (int(n) + 255) & ~255


def _dtype_to_cute(dtype: torch.dtype):
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    if dtype == torch.float32:
        return Float32
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float16:
        return Float16
    raise ValueError(f"unsupported dtype for nvfp4_prefill_direct_pool: {dtype}")


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


def nvfp4_prefill_direct_pool_supported(
    *,
    k: int,
    inter: int,
    m: int,
    top_k: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    io_dtype: str = "bfloat16",
    source_tile_m: int = 64,
    apply_router_weight_on_input: bool = False,
    collect_activation_amax: bool = False,
    csf_inline_scales: bool = False,
    split_fc1_scales: bool = False,
    output_layout: str = "token",
    deterministic_output: bool = False,
    swiglu_alpha: object = None,
    swiglu_beta: object = None,
) -> bool:
    alpha_ok = swiglu_alpha is None or float(swiglu_alpha) == 1.0
    beta_ok = swiglu_beta is None or float(swiglu_beta) == 0.0
    return bool(
        activation == "silu"
        and w13_layout in ("w13", "w31")
        and io_dtype == "bfloat16"
        and int(source_tile_m) in (64, 128)
        and int(m) >= 1
        and int(top_k) >= 1
        and int(k) >= 128
        and int(k) % 128 == 0
        and int(inter) >= 128
        and int(inter) % 128 == 0
        and not apply_router_weight_on_input
        and not collect_activation_amax
        and not split_fc1_scales
        and output_layout == "token"
        and not deterministic_output
        and alpha_ok
        and beta_ok
    )


def nvfp4_prefill_direct_pool_geometry(
    m: int, top_k: int, num_experts: int, source_tile_m: int = 64
) -> tuple[int, int]:
    """Return ``(max_tiles, rows_capacity)`` for the given prefill problem."""
    st_m = int(source_tile_m)
    if st_m not in (64, 128):
        raise ValueError(f"source_tile_m must be 64 or 128, got {st_m}")
    total_routes = int(m) * int(top_k)
    max_tiles = max(1, total_routes // st_m + min(int(num_experts), total_routes))
    rows_capacity = ((max_tiles * st_m + 127) // 128) * 128
    return max_tiles, rows_capacity


def _input_rows(m: int, top_k: int) -> int:
    # Atom zero supplies the masked rows of every M64 load. The remaining
    # atoms have one row per route, rounded just once for the SFA swizzle.
    return 128 + ((int(m) * int(top_k) + 127) // 128) * 128


def nvfp4_prefill_direct_pool_scratch_layout(
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    source_tile_m: int = 64,
) -> tuple[dict[str, tuple[int, int]], int, int, int]:
    """Return ``(layout, total_bytes, max_tiles, rows_capacity)`` for prefill scratch."""
    max_tiles, rows_capacity = nvfp4_prefill_direct_pool_geometry(
        m, top_k, num_experts, source_tile_m
    )
    inter_tiles = int(inter) // 128
    k64_tiles = int(k) // 64
    input_rows = _input_rows(m, top_k)
    cursor = 0
    layout: dict[str, tuple[int, int]] = {}
    for name, nbytes in (
        ("expert_counts", int(num_experts) * 4),
        ("expert_write_rows", int(num_experts) * 4),
        ("task_expert", max_tiles * inter_tiles * 4),
        ("task_valid_rows", max_tiles * inter_tiles * 4),
        ("token_map", rows_capacity * 4),
        ("token_weights", rows_capacity * 4),
        # FC1 takes this aligned header and the payload as one input packet.
        ("expert_padding", int(num_experts) * 4),
        ("packed_a_u32", input_rows * (int(k) // 2)),
        ("scale_storage", (input_rows // 128) * k64_tiles * 512),
        ("intermediate_u32", rows_capacity * inter_tiles * 18 * 4),
    ):
        off = _align256(cursor)
        layout[name] = (off, nbytes)
        cursor = off + nbytes
    return layout, _align256(cursor), max_tiles, rows_capacity


def nvfp4_prefill_direct_pool_scratch_nbytes(
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    source_tile_m: int = 64,
) -> int:
    return nvfp4_prefill_direct_pool_scratch_layout(
        m, k, inter, top_k, num_experts, source_tile_m
    )[1]


class Nvfp4PrefillZero:
    """Zero BF16 scatter output, expert route counts, and expert write cursors."""

    def __init__(self, m: int, k: int, num_experts: int):
        self.m = int(m)
        self.k = int(k)
        self.num_experts = int(num_experts)
        self.out_u32 = self.m * self.k // 2
        self.out_vecs = self.out_u32 // 4
        self.threads = 256
        out_ctas = max(1, min(1024, (self.out_vecs + self.threads - 1) // self.threads))
        exp_ctas = max(1, (self.num_experts + self.threads - 1) // self.threads)
        self.grid_ctas = max(out_ctas, exp_ctas)

    @cute.jit
    def __call__(
        self,
        out_u32: cute.Pointer,
        expert_counts: cute.Pointer,
        expert_write_rows: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(out_u32, expert_counts, expert_write_rows).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out_u32: cute.Pointer,
        expert_counts: cute.Pointer,
        expert_write_rows: cute.Pointer,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim, _, _ = cute.arch.grid_dim()
        flat_tid = Int32(bid) * Int32(self.threads) + Int32(tid)
        stride = Int32(gdim) * Int32(self.threads)

        cnt_t = _flat(expert_counts)
        wr_t = _flat(expert_write_rows)
        e = flat_tid
        while e < Int32(self.num_experts):
            cnt_t[Int64(e)] = Int32(0)
            wr_t[Int64(e)] = Int32(0)
            e += stride

        out_base = Int64(out_u32.toint())
        zero = Uint32(0)
        if (out_base & Int64(15)) == Int64(0):
            v = flat_tid
            while v < Int32(self.out_vecs):
                st_global_v4_u32(
                    out_base + Int64(v) * Int64(16), zero, zero, zero, zero
                )
                v += stride
        else:
            w = flat_tid
            while w < Int32(self.out_u32):
                st_global_u32(out_base + Int64(w) * Int64(4), zero)
                w += stride


class Nvfp4PrefillCount:
    """Count valid routed pairs per expert into ``expert_counts``."""

    def __init__(
        self,
        m: int,
        top_k: int,
        num_experts: int,
        *,
        has_valid_tokens: bool = False,
    ):
        self.m = int(m)
        self.top_k = int(top_k)
        self.total_routes = self.m * self.top_k
        self.num_experts = int(num_experts)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.threads = 256
        self.grid_ctas = max(
            1, min(1024, (self.total_routes + self.threads - 1) // self.threads)
        )

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        expert_counts: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(topk_ids, topk_weights, num_valid_tokens, expert_counts).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        expert_counts: cute.Pointer,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim, _, _ = cute.arch.grid_dim()
        idx = Int32(bid) * Int32(self.threads) + Int32(tid)
        stride = Int32(gdim) * Int32(self.threads)

        n_tok = Int32(self.m)
        if cutlass.const_expr(self.has_valid_tokens):
            n_tok = Int32(_flat(num_valid_tokens)[Int64(0)])
            if n_tok < Int32(0):
                n_tok = Int32(0)
            if n_tok > Int32(self.m):
                n_tok = Int32(self.m)
        valid_routes = n_tok * Int32(self.top_k)

        ids_t = _flat(topk_ids)
        wts_t = _flat(topk_weights)
        cnt_base = Int64(expert_counts.toint())
        while idx < valid_routes:
            eid = Int32(ids_t[Int64(idx)])
            wt = Float32(wts_t[Int64(idx)])
            if eid >= Int32(0) and eid < Int32(self.num_experts) and wt != Float32(0.0):
                red_add_global_i32(cnt_base + Int64(eid) * Int64(4), Int32(1))
            idx += stride


class Nvfp4PrefillPrefix:
    """Exclusive scans of source tiles and the rows lost to tile padding."""

    def __init__(self, num_experts: int, source_tile_m: int):
        self.num_experts = int(num_experts)
        self.source_tile_m = int(source_tile_m)

    @cute.jit
    def __call__(
        self,
        expert_counts: cute.Pointer,
        expert_tile_base: cute.Pointer,
        expert_padding: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(expert_counts, expert_tile_base, expert_padding).launch(
            grid=(1, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        expert_counts: cute.Pointer,
        expert_tile_base: cute.Pointer,
        expert_padding: cute.Pointer,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane = Int32(tid)
        cnt_t = _flat(expert_counts)
        base_t = _flat(expert_tile_base)
        pad_t = _flat(expert_padding)

        tile_acc = Int32(0)
        pad_acc = Int32(0)
        expert_chunk = Int32(0)
        while expert_chunk < Int32(self.num_experts):
            e = expert_chunk + lane
            cnt = Int32(0)
            if e < Int32(self.num_experts):
                cnt = Int32(cnt_t[Int64(e)])
            tiles = (cnt + Int32(self.source_tile_m - 1)) // Int32(self.source_tile_m)
            padding = tiles * Int32(self.source_tile_m) - cnt
            prefix = tiles
            pad_prefix = padding
            for shift in cutlass.range_constexpr(5):
                offset = Int32(1 << shift)
                preceding = cute.arch.shuffle_sync(prefix, lane - offset)
                preceding_pad = cute.arch.shuffle_sync(pad_prefix, lane - offset)
                if lane >= offset:
                    prefix += preceding
                    pad_prefix += preceding_pad
            if e < Int32(self.num_experts):
                base_t[Int64(e)] = tile_acc + prefix - tiles
                pad_t[Int64(e)] = pad_acc + pad_prefix - padding
            tile_acc += cute.arch.shuffle_sync(prefix, Int32(31))
            pad_acc += cute.arch.shuffle_sync(pad_prefix, Int32(31))
            expert_chunk += Int32(32)
        if lane == Int32(0):
            base_t[Int64(self.num_experts)] = tile_acc


class Nvfp4PrefillBuildTasksAndZeroTails:
    """Publish task metadata and initialize the one shared zero atom."""

    def __init__(self, k: int, inter: int, num_experts: int, source_tile_m: int):
        self.k = int(k)
        self.inter = int(inter)
        self.num_experts = int(num_experts)
        self.source_tile_m = int(source_tile_m)
        self.inter_tiles = self.inter // 128
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        expert_counts: cute.Pointer,
        expert_tile_base: cute.Pointer,
        task_expert: cute.Pointer,
        task_valid_rows: cute.Pointer,
        packed_a_u32: cute.Pointer,
        scale_storage: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            expert_counts,
            expert_tile_base,
            task_expert,
            task_valid_rows,
            packed_a_u32,
            scale_storage,
        ).launch(
            grid=(self.num_experts, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        expert_counts: cute.Pointer,
        expert_tile_base: cute.Pointer,
        task_expert: cute.Pointer,
        task_valid_rows: cute.Pointer,
        packed_a_u32: cute.Pointer,
        scale_storage: cute.Pointer,
    ):
        e_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        e = Int32(e_x)
        tid = Int32(tid_x)

        cnt = Int32(_flat(expert_counts)[Int64(e)])
        if cnt > Int32(0):
            base_t = _flat(expert_tile_base)
            tile_start = Int32(base_t[Int64(e)])
            tile_end = Int32(base_t[Int64(e + Int32(1))])
            num_tiles = tile_end - tile_start

            te_t = _flat(task_expert)
            tv_t = _flat(task_valid_rows)
            t = tid
            while t < num_tiles:
                rem_rows = cnt - t * Int32(self.source_tile_m)
                valid = (
                    rem_rows
                    if rem_rows < Int32(self.source_tile_m)
                    else Int32(self.source_tile_m)
                )
                meta_slot = (tile_start + t) * Int32(self.inter_tiles)
                te_t[Int64(meta_slot)] = e
                tv_t[Int64(meta_slot)] = valid
                t += Int32(self.threads)

        # All CTAs cooperate, even those with no routes. The first 64 rows
        # of atom zero supply payloads; their swizzled scales span the atom.
        zero = Uint32(0)
        stride = Int32(self.num_experts * self.threads)
        start = e * Int32(self.threads) + tid
        v = start
        while v < Int32(64 * (self.k // 2) // 16):
            st_global_v4_u32(
                Int64(packed_a_u32.toint()) + Int64(v) * Int64(16),
                zero,
                zero,
                zero,
                zero,
            )
            v += stride
        v = start
        while v < Int32(128 * (self.k // 16) // 16):
            st_global_v4_u32(
                Int64(scale_storage.toint()) + Int64(v) * Int64(16),
                zero,
                zero,
                zero,
                zero,
            )
            v += stride


def _sfa_row_byte(row, k64_tiles):
    """Byte of the first scale word for a row in the F8_128x4 plane."""
    return (row >> 7) * k64_tiles * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4


class Nvfp4PrefillQuantAndPack:
    """Quantize BF16 token activations and scatter into expert-major NVFP4 tiles."""

    def __init__(
        self,
        m: int,
        k: int,
        top_k: int,
        num_experts: int,
        source_tile_m: int,
        *,
        share_a1_gscale: bool = False,
        fast_math: bool = True,
        has_valid_tokens: bool = False,
    ):
        self.m = int(m)
        self.k = int(k)
        self.top_k = int(top_k)
        self.num_experts = int(num_experts)
        self.source_tile_m = int(source_tile_m)
        self.share_a1_gscale = bool(share_a1_gscale)
        self.fast_math = bool(fast_math)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.k_blocks = self.k // 16
        self.k_blocks_aligned = ((self.k_blocks + 31) // 32) * 32
        self.k_bytes = self.k // 2
        self.k64_tiles = self.k // 64
        self.threads = min(256, max(32, self.k_blocks_aligned))
        self.smem_slots = max(16, self.top_k)

    def _smem_cls(self):
        slots = self.smem_slots

        class S:
            pass

        S.__annotations__ = {
            "phys_rows": cute.struct.Align[cute.struct.MemRange[Int32, slots], 16],
            "eids": cute.struct.Align[cute.struct.MemRange[Int32, slots], 16],
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        a1_gscale: cute.Pointer,
        expert_tile_base: cute.Pointer,
        expert_padding: cute.Pointer,
        expert_write_rows: cute.Pointer,
        token_map: cute.Pointer,
        token_weights: cute.Pointer,
        packed_a_u32: cute.Pointer,
        scale_storage: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16,
            topk_ids,
            topk_weights,
            num_valid_tokens,
            a1_gscale,
            expert_tile_base,
            expert_padding,
            expert_write_rows,
            token_map,
            token_weights,
            packed_a_u32,
            scale_storage,
        ).launch(
            grid=(self.m, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        a1_gscale: cute.Pointer,
        expert_tile_base: cute.Pointer,
        expert_padding: cute.Pointer,
        expert_write_rows: cute.Pointer,
        token_map: cute.Pointer,
        token_weights: cute.Pointer,
        packed_a_u32: cute.Pointer,
        scale_storage: cute.Pointer,
    ):
        tok_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        tok = Int32(tok_x)
        tid = Int32(tid_x)

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        s_phys = storage.phys_rows.get_tensor(cute.make_layout((self.smem_slots,)))
        s_eids = storage.eids.get_tensor(cute.make_layout((self.smem_slots,)))

        n_tok = Int32(self.m)
        if cutlass.const_expr(self.has_valid_tokens):
            n_tok = Int32(_flat(num_valid_tokens)[Int64(0)])
            if n_tok < Int32(0):
                n_tok = Int32(0)
            if n_tok > Int32(self.m):
                n_tok = Int32(self.m)

        ids_t = _flat(topk_ids)
        wts_t = _flat(topk_weights)
        base_t = _flat(expert_tile_base)
        tm_t = _flat(token_map)
        tw_t = _flat(token_weights)
        wr_base = Int64(expert_write_rows.toint())

        r = tid
        while r < Int32(self.top_k):
            if tok < n_tok:
                route_idx = Int64(tok) * Int64(self.top_k) + Int64(r)
                eid = Int32(ids_t[route_idx])
                wt = Float32(wts_t[route_idx])
                if (
                    eid >= Int32(0)
                    and eid < Int32(self.num_experts)
                    and wt != Float32(0.0)
                ):
                    local_row = atomic_add_global_i32(
                        wr_base + Int64(eid) * Int64(4), Int32(1)
                    )
                    phys_row = (
                        Int32(base_t[Int64(eid)]) * Int32(self.source_tile_m)
                        + local_row
                    )
                    tm_t[Int64(phys_row)] = tok
                    tw_t[Int64(phys_row)] = wt
                    padding = Int32(_flat(expert_padding)[Int64(eid)])
                    s_phys[r] = Int32(128) + phys_row - padding
                    s_eids[r] = eid
                else:
                    s_phys[r] = Int32(-1)
                    s_eids[r] = Int32(0)
            else:
                s_phys[r] = Int32(-1)
                s_eids[r] = Int32(0)
            r += Int32(self.threads)
        cute.arch.sync_threads()

        # Skip activation loads if every route for this token was masked out.
        has_any = Int32(0)
        chk = Int32(0)
        while chk < Int32(self.top_k):
            if s_phys[chk] >= Int32(0):
                has_any = Int32(1)
            chk += Int32(1)

        if has_any != Int32(0):
            x_base = Int64(x_bf16.toint()) + Int64(tok) * Int64(self.k) * Int64(2)
            packed_base = Int64(packed_a_u32.toint())
            scale_base = Int64(scale_storage.toint())
            gs_t = _flat(a1_gscale)
            shared_gs = (
                Float32(gs_t[Int64(0)])
                if cutlass.const_expr(self.share_a1_gscale)
                else Float32(0.0)
            )

            # Iterate over warp-aligned 16-element blocks so 4-lane scale-word
            # shuffles remain warp-convergent for every K divisible by 128.
            sf_idx = tid
            while sf_idx < Int32(self.k_blocks_aligned):
                in_bounds = sf_idx < Int32(self.k_blocks)
                vals = cute.make_rmem_tensor((16,), Float32)
                amax = Float32(0.0)
                if in_bounds:
                    px = x_base + Int64(sf_idx) * Int64(32)
                    w0, w1, w2, w3 = ld_global_v4_u32(px)
                    w4, w5, w6, w7 = ld_global_v4_u32(px + Int64(16))
                    ws = (w0, w1, w2, w3, w4, w5, w6, w7)
                    for i in cutlass.range_constexpr(8):
                        v0, v1 = bfloat2_to_float2_scaled(ws[i], Float32(1.0))
                        vals[2 * i] = v0
                        vals[2 * i + 1] = v1
                        a0 = fabs_f32(v0)
                        a1 = fabs_f32(v1)
                        if a0 > amax:
                            amax = a0
                        if a1 > amax:
                            amax = a1

                k64 = sf_idx >> Int32(2)
                is_sf_leader = in_bounds and ((sf_idx & Int32(3)) == Int32(0))

                if cutlass.const_expr(self.share_a1_gscale):
                    packed64 = Uint64(0)
                    s_u32 = Uint32(0)
                    if in_bounds:
                        if cutlass.const_expr(self.fast_math):
                            packed64, scale_byte = quantize_block_fp4_fast(
                                vals, amax, shared_gs
                            )
                        else:
                            packed64, scale_byte = quantize_block_fp4(
                                vals, amax, shared_gs
                            )
                        s_u32 = Uint32(scale_byte) & Uint32(0xFF)
                    s1 = _shfl_xor_u32(s_u32, 1)
                    s01 = s_u32 | (s1 << Uint32(8))
                    s23 = _shfl_xor_u32(s01, 2)
                    sf_u32 = s01 | (s23 << Uint32(16))

                    slot = Int32(0)
                    while slot < Int32(self.top_k):
                        phys_row = s_phys[slot]
                        if phys_row >= Int32(0):
                            if in_bounds:
                                st_global_u64(
                                    packed_base
                                    + Int64(phys_row) * Int64(self.k_bytes)
                                    + Int64(sf_idx) * Int64(8),
                                    packed64,
                                )
                            if is_sf_leader:
                                sf_off = _sfa_row_byte(
                                    Int64(phys_row), self.k64_tiles
                                ) + Int64(k64) * Int64(512)
                                st_global_u32(scale_base + sf_off, sf_u32)
                        slot += Int32(1)
                else:
                    slot = Int32(0)
                    while slot < Int32(self.top_k):
                        phys_row = s_phys[slot]
                        packed64 = Uint64(0)
                        s_u32 = Uint32(0)
                        if phys_row >= Int32(0) and in_bounds:
                            gs = Float32(gs_t[Int64(s_eids[slot])])
                            if cutlass.const_expr(self.fast_math):
                                packed64, scale_byte = quantize_block_fp4_fast(
                                    vals, amax, gs
                                )
                            else:
                                packed64, scale_byte = quantize_block_fp4(
                                    vals, amax, gs
                                )
                            s_u32 = Uint32(scale_byte) & Uint32(0xFF)
                        s1 = _shfl_xor_u32(s_u32, 1)
                        s01 = s_u32 | (s1 << Uint32(8))
                        s23 = _shfl_xor_u32(s01, 2)
                        sf_u32 = s01 | (s23 << Uint32(16))

                        if phys_row >= Int32(0):
                            if in_bounds:
                                st_global_u64(
                                    packed_base
                                    + Int64(phys_row) * Int64(self.k_bytes)
                                    + Int64(sf_idx) * Int64(8),
                                    packed64,
                                )
                            if is_sf_leader:
                                sf_off = _sfa_row_byte(
                                    Int64(phys_row), self.k64_tiles
                                ) + Int64(k64) * Int64(512)
                                st_global_u32(scale_base + sf_off, sf_u32)
                        slot += Int32(1)

                sf_idx += Int32(self.threads)


class _CompactInputPhase1(Nvfp4MaterializedPhase1Kernel):
    """Rebase FC1's two A loads once per task, outside the K loop."""

    def __init__(self, *, k, inter, num_experts, **kwargs):
        super().__init__(k=k, inter=inter, num_experts=num_experts, **kwargs)
        self.header_words = _align256(num_experts * 4) // 4
        self.k128_tiles = k // 128
        self.inter_tiles = inter // 128

    @cute.jit
    def _run_task(
        self,
        packet,
        scales,
        w13,
        sfb,
        intermediate,
        alpha,
        global_scale,
        smem_base,
        tid,
        warp_idx,
        source_m_tile,
        m_half,
        expert_idx,
        output_tile,
        valid_rows,
        rows_capacity,
        input_k128_tiles,
        intermediate_tiles,
        w13_n128_tiles,
        slot_idx,
        w_base_off,
        sfb_base_off,
        slab_bytes,
        weight_l2_policy,
    ):
        # These dimensions are already in the compile key. Keep the stride
        # math constant rather than retaining launch parameters across K.
        input_k128_tiles = Int32(self.k128_tiles)
        intermediate_tiles = Int32(self.inter_tiles)
        first = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(self.tile_m)
        first = first - Int32(packet[expert_idx]) + Int32(128)
        # Each pair of threads copies one payload row. Threads 0..63 each
        # copy one scale word. Map non-live rows to the shared zero atom.
        a_start = first if (tid >> Int32(1)) < valid_rows else Int32(0)
        a_word = Int64(self.header_words) + Int64(a_start) * Int64(
            input_k128_tiles * Int32(16)
        )
        sf_row = first + tid if tid < valid_rows else tid
        # The inherited copy adds the within-atom displacement for row tid.
        # Compensate here: compact tiles can straddle a 128-row atom boundary.
        k64_tiles = Int64(input_k128_tiles) * Int64(2)
        sf_byte = _sfa_row_byte(Int64(sf_row), k64_tiles) - _sfa_row_byte(
            Int64(tid), k64_tiles
        )
        Nvfp4MaterializedPhase1Kernel._run_task(
            self,
            _flat(packet.iterator + a_word),
            _flat(scales.iterator + sf_byte),
            w13,
            sfb,
            intermediate,
            alpha,
            global_scale,
            smem_base,
            tid,
            warp_idx,
            source_m_tile,
            m_half,
            expert_idx,
            output_tile,
            valid_rows,
            rows_capacity,
            input_k128_tiles,
            intermediate_tiles,
            w13_n128_tiles,
            slot_idx,
            w_base_off,
            sfb_base_off,
            slab_bytes,
            weight_l2_policy,
        )

    @cute.jit
    def _stage_slice(
        self,
        packed_a,
        scales,
        w13,
        sfb,
        smem_base,
        tid,
        source_m_tile,
        m_half,
        expert_idx,
        output_tile,
        k64_slice,
        input_k128_tiles,
        intermediate_tiles,
        w13_n128_tiles,
        slot_idx,
        w_base_off,
        sfb_base_off,
        slab_bytes,
        weight_l2_policy,
    ):
        # Only A has already been rebased. Keep the original tile indices in
        # _run_task for the padded intermediate plane consumed by FC2.
        Nvfp4MaterializedPhase1Kernel._stage_slice(
            self,
            packed_a,
            scales,
            w13,
            sfb,
            smem_base,
            tid,
            Int32(0),
            Int32(0),
            expert_idx,
            output_tile,
            k64_slice,
            input_k128_tiles,
            intermediate_tiles,
            w13_n128_tiles,
            slot_idx,
            w_base_off,
            sfb_base_off,
            slab_bytes,
            weight_l2_policy,
        )


class _DirectPoolPhase1Launcher:
    """Pointer-argument adapter around :meth:`Nvfp4MaterializedPhase1Kernel.launch_direct_pool`."""

    def __init__(
        self,
        *,
        k: int,
        inter: int,
        num_experts: int,
        max_tiles: int,
        rows_capacity: int,
        source_tile_m: int,
        w13_layout: str,
        per_expert_a2: bool,
        swiglu_limit: float | None,
        swiglu_clamp_after_silu: bool,
        fast_math: bool,
        csf_inline_scales: bool = False,
    ):
        self.k = int(k)
        self.inter = int(inter)
        self.num_experts = int(num_experts)
        self.max_tiles = int(max_tiles)
        self.rows_capacity = int(rows_capacity)
        self.inter_tiles = self.inter // 128
        self.k128_tiles = self.k // 128
        self.w13_n128_tiles = (2 * self.inter) // 128
        self.phase1 = _CompactInputPhase1(
            fast_math=fast_math,
            source_tile_m=source_tile_m,
            activation="silu",
            w13_layout=w13_layout,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            use_slot_map=True,
            per_expert_a2=per_expert_a2,
            csf_inline_scales=csf_inline_scales,
            k=k,
            inter=inter,
            num_experts=num_experts,
        )

    @cute.jit
    def __call__(
        self,
        input_packet: cute.Pointer,
        scale_storage: cute.Pointer,
        device_pool_u32: cute.Pointer,
        device_pool_u8: cute.Pointer,
        intermediate_u32: cute.Pointer,
        token_map: cute.Pointer,
        task_expert: cute.Pointer,
        task_valid_rows: cute.Pointer,
        expert_tile_base: cute.Pointer,
        slot_map: cute.Pointer,
        active_flag: cute.Pointer,
        w1_alphas: cute.Pointer,
        a2_gscale: cute.Pointer,
        w_base_off: Int64,
        sfb_base_off: Int64,
        slab_bytes: Int64,
        max_active_clusters: Int32,
        stream: cuda.CUstream,
    ):
        self.phase1.launch_direct_pool(
            _flat(input_packet),
            _flat(scale_storage),
            _flat(device_pool_u32),
            _flat(device_pool_u8),
            cute.make_tensor(
                intermediate_u32,
                cute.make_layout((self.rows_capacity * self.inter_tiles * 18,)),
            ),
            cute.make_tensor(token_map, cute.make_layout((self.rows_capacity,))),
            cute.make_tensor(
                task_expert, cute.make_layout((self.max_tiles * self.inter_tiles,))
            ),
            cute.make_tensor(
                task_valid_rows, cute.make_layout((self.max_tiles * self.inter_tiles,))
            ),
            cute.make_tensor(
                expert_tile_base, cute.make_layout((self.num_experts + 1,))
            ),
            cute.make_tensor(slot_map, cute.make_layout((self.num_experts,))),
            cute.make_tensor(active_flag, cute.make_layout((1,))),
            cute.make_tensor(w1_alphas, cute.make_layout((self.num_experts,))),
            cute.make_tensor(a2_gscale, cute.make_layout((self.num_experts,))),
            Int32(self.k128_tiles),
            Int32(self.inter_tiles),
            Int32(self.w13_n128_tiles),
            w_base_off,
            sfb_base_off,
            slab_bytes,
            max_active_clusters,
            stream,
        )


class _DirectPoolPhase2Launcher:
    """Pointer-argument adapter around :meth:`Nvfp4MaterializedPhase2Kernel.launch_direct_pool`."""

    def __init__(
        self,
        *,
        m: int,
        k: int,
        inter: int,
        num_experts: int,
        max_tiles: int,
        rows_capacity: int,
        source_tile_m: int,
        csf_inline_scales: bool = False,
    ):
        self.m = int(m)
        self.k = int(k)
        self.inter = int(inter)
        self.num_experts = int(num_experts)
        self.max_tiles = int(max_tiles)
        self.rows_capacity = int(rows_capacity)
        self.inter_tiles = self.inter // 128
        self.output_n128_tiles = self.k // 128
        self.phase2 = Nvfp4MaterializedPhase2Kernel(
            source_tile_m=source_tile_m,
            deterministic_output=False,
            use_slot_map=True,
            csf_inline_scales=csf_inline_scales,
            k=k,
            inter=inter,
            num_experts=num_experts,
        )

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Pointer,
        device_pool_u32: cute.Pointer,
        device_pool_u8: cute.Pointer,
        scatter_output: cute.Pointer,
        token_map: cute.Pointer,
        token_weights: cute.Pointer,
        task_expert: cute.Pointer,
        task_valid_rows: cute.Pointer,
        expert_tile_base: cute.Pointer,
        slot_map: cute.Pointer,
        active_flag: cute.Pointer,
        w2_alphas: cute.Pointer,
        w_base_off: Int64,
        sfb_base_off: Int64,
        slab_bytes: Int64,
        max_active_clusters: Int32,
        stream: cuda.CUstream,
    ):
        self.phase2.launch_direct_pool(
            cute.make_tensor(
                intermediate_u32,
                cute.make_layout((self.rows_capacity * self.inter_tiles * 18,)),
            ),
            _flat(device_pool_u32),
            _flat(device_pool_u8),
            cute.make_tensor(
                scatter_output,
                cute.make_layout((self.m, self.k), stride=(self.k, 1)),
            ),
            cute.make_tensor(token_map, cute.make_layout((self.rows_capacity,))),
            cute.make_tensor(token_weights, cute.make_layout((self.rows_capacity,))),
            cute.make_tensor(
                task_expert, cute.make_layout((self.max_tiles * self.inter_tiles,))
            ),
            cute.make_tensor(
                task_valid_rows, cute.make_layout((self.max_tiles * self.inter_tiles,))
            ),
            cute.make_tensor(
                expert_tile_base, cute.make_layout((self.num_experts + 1,))
            ),
            cute.make_tensor(slot_map, cute.make_layout((self.num_experts,))),
            cute.make_tensor(active_flag, cute.make_layout((1,))),
            cute.make_tensor(w2_alphas, cute.make_layout((self.num_experts,))),
            Int32(self.inter_tiles),
            Int32(self.output_n128_tiles),
            w_base_off,
            sfb_base_off,
            slab_bytes,
            max_active_clusters,
            stream,
        )


def _restore_nvfp4_prefill_direct_pool_prepare_bundle(
    kernels,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    ids_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    source_tile_m: int,
    share_a1_gscale: bool,
    fast_math: bool,
    has_valid_tokens: bool,
    device_ordinal: int,
) -> "_Nvfp4PrefillDirectPoolPrepareBundle":
    return _Nvfp4PrefillDirectPoolPrepareBundle(
        kernels,
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=ids_dtype,
        weights_dtype=weights_dtype,
        source_tile_m=source_tile_m,
        share_a1_gscale=share_a1_gscale,
        fast_math=fast_math,
        has_valid_tokens=has_valid_tokens,
        device_ordinal=device_ordinal,
    )


class _Nvfp4PrefillDirectPoolPrepareBundle(tuple):
    """Compiled 5-kernel NVFP4 prefill direct-pool prepare bundle with metadata."""

    def __new__(
        cls,
        kernels,
        *,
        m: int,
        k: int,
        inter: int,
        top_k: int,
        num_experts: int,
        ids_dtype: torch.dtype,
        weights_dtype: torch.dtype,
        source_tile_m: int,
        share_a1_gscale: bool,
        fast_math: bool,
        has_valid_tokens: bool,
        device_ordinal: int,
    ):
        obj = super().__new__(cls, kernels)
        obj.m = int(m)
        obj.k = int(k)
        obj.inter = int(inter)
        obj.top_k = int(top_k)
        obj.num_experts = int(num_experts)
        obj.ids_dtype = ids_dtype
        obj.weights_dtype = weights_dtype
        obj.source_tile_m = int(source_tile_m)
        obj.share_a1_gscale = bool(share_a1_gscale)
        obj.fast_math = bool(fast_math)
        obj.has_valid_tokens = bool(has_valid_tokens)
        obj.device_ordinal = int(device_ordinal)
        return obj

    def __reduce__(self):
        return _restore_nvfp4_prefill_direct_pool_prepare_bundle, (
            tuple(self),
            self.m,
            self.k,
            self.inter,
            self.top_k,
            self.num_experts,
            self.ids_dtype,
            self.weights_dtype,
            self.source_tile_m,
            self.share_a1_gscale,
            self.fast_math,
            self.has_valid_tokens,
            self.device_ordinal,
        )


def _restore_nvfp4_prefill_direct_pool_wave_bundle(
    kernels,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    w13_layout: str,
    source_tile_m: int,
    per_expert_a2: bool,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    fast_math: bool,
    csf_inline_scales: bool,
    device_ordinal: int,
) -> "_Nvfp4PrefillDirectPoolWaveBundle":
    return _Nvfp4PrefillDirectPoolWaveBundle(
        kernels,
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout=w13_layout,
        source_tile_m=source_tile_m,
        per_expert_a2=per_expert_a2,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        fast_math=fast_math,
        csf_inline_scales=csf_inline_scales,
        device_ordinal=device_ordinal,
    )


class _Nvfp4PrefillDirectPoolWaveBundle(tuple):
    """Compiled 2-kernel NVFP4 prefill direct-pool wave bundle with metadata."""

    def __new__(
        cls,
        kernels,
        *,
        m: int,
        k: int,
        inter: int,
        top_k: int,
        num_experts: int,
        w13_layout: str,
        source_tile_m: int,
        per_expert_a2: bool,
        swiglu_limit: float | None,
        swiglu_clamp_after_silu: bool,
        fast_math: bool,
        csf_inline_scales: bool,
        device_ordinal: int,
    ):
        obj = super().__new__(cls, kernels)
        obj.m = int(m)
        obj.k = int(k)
        obj.inter = int(inter)
        obj.top_k = int(top_k)
        obj.num_experts = int(num_experts)
        obj.w13_layout = str(w13_layout)
        obj.source_tile_m = int(source_tile_m)
        obj.per_expert_a2 = bool(per_expert_a2)
        obj.swiglu_limit = (
            None
            if (swiglu_limit is None or float(swiglu_limit) >= 1.0e30)
            else float(swiglu_limit)
        )
        obj.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        obj.fast_math = bool(fast_math)
        obj.csf_inline_scales = bool(csf_inline_scales)
        obj.device_ordinal = int(device_ordinal)
        return obj

    def __reduce__(self):
        return _restore_nvfp4_prefill_direct_pool_wave_bundle, (
            tuple(self),
            self.m,
            self.k,
            self.inter,
            self.top_k,
            self.num_experts,
            self.w13_layout,
            self.source_tile_m,
            self.per_expert_a2,
            self.swiglu_limit,
            self.swiglu_clamp_after_silu,
            self.fast_math,
            self.csf_inline_scales,
            self.device_ordinal,
        )


_PREPARE_CACHE: dict[tuple, _Nvfp4PrefillDirectPoolPrepareBundle] = {}
_WAVE_CACHE: dict[tuple, _Nvfp4PrefillDirectPoolWaveBundle] = {}
register_program_cache(_PREPARE_CACHE)
register_program_cache(_WAVE_CACHE)


def compile_nvfp4_prefill_direct_pool_prepare(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    ids_dtype: torch.dtype = torch.int32,
    weights_dtype: torch.dtype = torch.float32,
    source_tile_m: int = 64,
    share_a1_gscale: bool = False,
    fast_math: bool = True,
    has_valid_tokens: bool = False,
    device_ordinal: int | None = None,
) -> _Nvfp4PrefillDirectPoolPrepareBundle:
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    spec_key = (
        int(m),
        int(k),
        int(inter),
        int(top_k),
        int(num_experts),
        str(ids_dtype),
        str(weights_dtype),
        int(source_tile_m),
        bool(share_a1_gscale),
        bool(fast_math),
        bool(has_valid_tokens),
    )
    key = (dev_idx, *spec_key)
    cached = _PREPARE_CACHE.get(key)
    if cached is not None:
        return cached
    gmem = cute.AddressSpace.gmem
    c_id = _dtype_to_cute(ids_dtype)
    c_wt = _dtype_to_cute(weights_dtype)
    id_align = 8 if ids_dtype == torch.int64 else 4
    wt_align = 4 if weights_dtype == torch.float32 else 2
    p_id = make_ptr(c_id, 16, gmem, assumed_align=id_align)
    p_wt = make_ptr(c_wt, 16, gmem, assumed_align=wt_align)
    p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)
    p_bf = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_zero = b12x_compile(
            Nvfp4PrefillZero(m, k, num_experts),
            p_u32,
            p_i32,
            p_i32,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.zero",
                1,
                (int(m), int(k), int(num_experts)),
            ),
        )
        k_cnt = b12x_compile(
            Nvfp4PrefillCount(m, top_k, num_experts, has_valid_tokens=has_valid_tokens),
            p_id,
            p_wt,
            p_i32,
            p_i32,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.count",
                2,
                (
                    int(m),
                    int(top_k),
                    int(num_experts),
                    str(ids_dtype),
                    str(weights_dtype),
                    bool(has_valid_tokens),
                ),
            ),
        )
        k_pfx = b12x_compile(
            Nvfp4PrefillPrefix(num_experts, source_tile_m),
            p_i32,
            p_i32,
            p_i32,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.prefix",
                2,
                (int(num_experts), int(source_tile_m)),
            ),
        )
        k_tasks = b12x_compile(
            Nvfp4PrefillBuildTasksAndZeroTails(k, inter, num_experts, source_tile_m),
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u32,
            p_u8,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.tasks_and_tails",
                2,
                (int(k), int(inter), int(num_experts), int(source_tile_m)),
            ),
        )
        k_pack = b12x_compile(
            Nvfp4PrefillQuantAndPack(
                m,
                k,
                top_k,
                num_experts,
                source_tile_m,
                share_a1_gscale=share_a1_gscale,
                fast_math=fast_math,
                has_valid_tokens=has_valid_tokens,
            ),
            p_bf,
            p_id,
            p_wt,
            p_i32,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_u32,
            p_u8,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.quant_pack",
                3,
                spec_key,
            ),
        )
    bundle = _Nvfp4PrefillDirectPoolPrepareBundle(
        (k_zero, k_cnt, k_pfx, k_tasks, k_pack),
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=ids_dtype,
        weights_dtype=weights_dtype,
        source_tile_m=source_tile_m,
        share_a1_gscale=share_a1_gscale,
        fast_math=fast_math,
        has_valid_tokens=has_valid_tokens,
        device_ordinal=dev_idx,
    )
    _PREPARE_CACHE[key] = bundle
    return bundle


def compile_nvfp4_prefill_direct_pool_wave(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    w13_layout: str = "w13",
    source_tile_m: int = 64,
    per_expert_a2: bool = True,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = True,
    csf_inline_scales: bool = False,
    device_ordinal: int | None = None,
) -> _Nvfp4PrefillDirectPoolWaveBundle:
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    max_tiles, rows_capacity = nvfp4_prefill_direct_pool_geometry(
        m, top_k, num_experts, source_tile_m
    )
    lim_key = (
        None
        if (swiglu_limit is None or float(swiglu_limit) >= 1.0e30)
        else float(swiglu_limit)
    )
    spec_key = (
        int(m),
        int(k),
        int(inter),
        int(top_k),
        int(num_experts),
        int(max_tiles),
        int(rows_capacity),
        str(w13_layout),
        int(source_tile_m),
        bool(per_expert_a2),
        lim_key,
        bool(swiglu_clamp_after_silu),
        bool(fast_math),
        *(("csf_inline_scales",) if csf_inline_scales else ()),
    )
    key = (dev_idx, *spec_key)
    cached = _WAVE_CACHE.get(key)
    if cached is not None:
        return cached
    gmem = cute.AddressSpace.gmem
    p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)
    p_bf = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_p1 = b12x_compile(
            _DirectPoolPhase1Launcher(
                k=k,
                inter=inter,
                num_experts=num_experts,
                max_tiles=max_tiles,
                rows_capacity=rows_capacity,
                source_tile_m=source_tile_m,
                w13_layout=w13_layout,
                per_expert_a2=per_expert_a2,
                swiglu_limit=lim_key,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                fast_math=fast_math,
                csf_inline_scales=csf_inline_scales,
            ),
            p_u32,
            p_u8,
            p_u32,
            p_u8,
            p_u32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_f32,
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.phase1",
                4,
                spec_key,
            ),
        )
        k_p2 = b12x_compile(
            _DirectPoolPhase2Launcher(
                m=m,
                k=k,
                inter=inter,
                num_experts=num_experts,
                max_tiles=max_tiles,
                rows_capacity=rows_capacity,
                source_tile_m=source_tile_m,
                csf_inline_scales=csf_inline_scales,
            ),
            p_u32,
            p_u32,
            p_u8,
            p_bf,
            p_i32,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_prefill_direct_pool.phase2",
                3,
                (
                    int(m),
                    int(k),
                    int(inter),
                    int(num_experts),
                    int(max_tiles),
                    int(rows_capacity),
                    int(source_tile_m),
                    *(("csf_inline_scales",) if csf_inline_scales else ()),
                ),
            ),
        )
    bundle = _Nvfp4PrefillDirectPoolWaveBundle(
        (k_p1, k_p2),
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout=w13_layout,
        source_tile_m=source_tile_m,
        per_expert_a2=per_expert_a2,
        swiglu_limit=lim_key,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        fast_math=fast_math,
        csf_inline_scales=csf_inline_scales,
        device_ordinal=dev_idx,
    )
    _WAVE_CACHE[key] = bundle
    return bundle


def launch_nvfp4_prefill_direct_pool_prepare(
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    a1_gscale: torch.Tensor,
    scratch: torch.Tensor,
    expert_tile_base: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    source_tile_m: int = 64,
    share_a1_gscale: bool = False,
    fast_math: bool = True,
    num_valid_tokens: torch.Tensor | None = None,
    compiled: _Nvfp4PrefillDirectPoolPrepareBundle | None = None,
) -> None:
    if a.ndim != 2 or a.dtype != torch.bfloat16 or not a.is_contiguous():
        raise ValueError(
            "NVFP4 prefill direct-pool requires contiguous 2D bfloat16 activations a"
        )
    if a.device.type != "cuda" or int(a.data_ptr()) % 16 != 0:
        raise ValueError("NVFP4 prefill direct-pool requires 16-byte aligned CUDA a")
    m, k = int(a.shape[0]), int(a.shape[1])
    if (
        topk_ids.ndim != 2
        or int(topk_ids.shape[0]) != m
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not topk_ids.is_contiguous()
        or topk_ids.device != a.device
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool topk_ids must be contiguous 2D int32/int64 on a.device"
        )
    top_k = int(topk_ids.shape[1])
    if (
        topk_weights.shape != (m, top_k)
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
        or not topk_weights.is_contiguous()
        or topk_weights.device != a.device
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool topk_weights must be contiguous float32/bfloat16 "
            f"of shape {(m, top_k)} on a.device"
        )
    if (
        output.shape != (m, k)
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or int(output.data_ptr()) % 4 != 0
        or output.device != a.device
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool output must be 4-byte aligned contiguous bfloat16 "
            f"of shape {(m, k)} on a.device"
        )
    layout, req_bytes, _, _ = nvfp4_prefill_direct_pool_scratch_layout(
        m, k, inter, top_k, num_experts, source_tile_m
    )
    if (
        not scratch.is_contiguous()
        or int(scratch.data_ptr()) % 16 != 0
        or scratch.device != a.device
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool scratch must be 16-byte aligned contiguous on a.device"
        )
    if scratch.nbytes < req_bytes:
        raise ValueError(
            f"NVFP4 prefill direct-pool scratch requires {req_bytes} bytes, got {scratch.nbytes}"
        )
    if (
        expert_tile_base.dtype != torch.int32
        or not expert_tile_base.is_contiguous()
        or expert_tile_base.device != a.device
        or expert_tile_base.numel() < int(num_experts) + 1
    ):
        raise ValueError(
            f"expert_tile_base must be contiguous int32 on a.device with >= {int(num_experts) + 1} "
            f"entries, got {expert_tile_base.dtype} numel={expert_tile_base.numel()}"
        )
    if (
        a1_gscale.dtype != torch.float32
        or not a1_gscale.is_contiguous()
        or a1_gscale.device != a.device
        or int(a1_gscale.numel()) < 1
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool a1_gscale must be non-empty contiguous float32 on a.device"
        )
    effective_share_a1 = bool(share_a1_gscale or int(a1_gscale.numel()) == 1)
    if not effective_share_a1 and int(a1_gscale.numel()) < int(num_experts):
        raise ValueError(
            f"NVFP4 prefill direct-pool per-expert a1_gscale requires >= {int(num_experts)} "
            f"entries, got {int(a1_gscale.numel())}"
        )
    if num_valid_tokens is not None and (
        num_valid_tokens.dtype != torch.int32
        or not num_valid_tokens.is_contiguous()
        or num_valid_tokens.device != a.device
        or int(num_valid_tokens.numel()) < 1
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool num_valid_tokens must be non-empty contiguous int32 on a.device"
        )
    has_valid_tokens = num_valid_tokens is not None
    if compiled is None:
        k_zero, k_cnt, k_pfx, k_tasks, k_pack = (
            compile_nvfp4_prefill_direct_pool_prepare(
                m=m,
                k=k,
                inter=inter,
                top_k=top_k,
                num_experts=num_experts,
                ids_dtype=topk_ids.dtype,
                weights_dtype=topk_weights.dtype,
                source_tile_m=source_tile_m,
                share_a1_gscale=effective_share_a1,
                fast_math=fast_math,
                has_valid_tokens=has_valid_tokens,
                device_ordinal=a.device.index,
            )
        )
    else:
        if not isinstance(compiled, _Nvfp4PrefillDirectPoolPrepareBundle):
            raise TypeError(
                "NVFP4 prefill direct-pool prepare compiled must be a bundle returned by "
                "compile_nvfp4_prefill_direct_pool_prepare()"
            )
        if len(compiled) != 5:
            raise ValueError(
                f"NVFP4 prefill direct-pool prepare bundle must contain 5 kernels, got {len(compiled)}"
            )
        if (
            int(compiled.m) != m
            or int(compiled.k) != k
            or int(compiled.inter) != int(inter)
            or int(compiled.top_k) != top_k
            or int(compiled.num_experts) != int(num_experts)
            or int(compiled.source_tile_m) != int(source_tile_m)
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool prepare bundle geometry "
                f"(m={compiled.m}, k={compiled.k}, inter={compiled.inter}, "
                f"top_k={compiled.top_k}, num_experts={compiled.num_experts}, "
                f"source_tile_m={compiled.source_tile_m}) does not match invocation "
                f"(m={m}, k={k}, inter={int(inter)}, top_k={top_k}, "
                f"num_experts={int(num_experts)}, source_tile_m={int(source_tile_m)})"
            )
        if compiled.ids_dtype != topk_ids.dtype:
            raise TypeError(
                f"NVFP4 prefill direct-pool prepare bundle ids_dtype={compiled.ids_dtype} "
                f"does not match invocation topk_ids.dtype={topk_ids.dtype}"
            )
        if compiled.weights_dtype != topk_weights.dtype:
            raise TypeError(
                f"NVFP4 prefill direct-pool prepare bundle weights_dtype={compiled.weights_dtype} "
                f"does not match invocation topk_weights.dtype={topk_weights.dtype}"
            )
        if bool(compiled.share_a1_gscale) != bool(share_a1_gscale) or (
            int(num_experts) > 1
            and bool(compiled.share_a1_gscale) != effective_share_a1
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool prepare bundle "
                f"share_a1_gscale={compiled.share_a1_gscale} does not match invocation "
                f"(share_a1_gscale={bool(share_a1_gscale)}, a1_gscale_numel={int(a1_gscale.numel())})"
            )
        if bool(compiled.fast_math) != bool(fast_math):
            raise ValueError(
                f"NVFP4 prefill direct-pool prepare bundle fast_math={compiled.fast_math} "
                f"does not match invocation fast_math={bool(fast_math)}"
            )
        if bool(compiled.has_valid_tokens) != has_valid_tokens:
            raise ValueError(
                "NVFP4 prefill direct-pool prepare bundle "
                f"has_valid_tokens={compiled.has_valid_tokens} does not match invocation "
                f"has_valid_tokens={has_valid_tokens}"
            )
        if int(compiled.device_ordinal) != int(a.device.index):
            raise ValueError(
                "NVFP4 prefill direct-pool prepare bundle "
                f"device_ordinal={compiled.device_ordinal} does not match invocation device {a.device}"
            )
        k_zero, k_cnt, k_pfx, k_tasks, k_pack = compiled
    sb = int(scratch.data_ptr())
    gmem = cute.AddressSpace.gmem
    c_id = _dtype_to_cute(topk_ids.dtype)
    c_wt = _dtype_to_cute(topk_weights.dtype)
    id_align = 8 if topk_ids.dtype == torch.int64 else 4
    wt_align = 4 if topk_weights.dtype == torch.float32 else 2

    p_cnt = make_ptr(Int32, sb + layout["expert_counts"][0], gmem, assumed_align=16)
    p_wr = make_ptr(Int32, sb + layout["expert_write_rows"][0], gmem, assumed_align=16)
    p_pad = make_ptr(Int32, sb + layout["expert_padding"][0], gmem, assumed_align=16)
    p_te = make_ptr(Int32, sb + layout["task_expert"][0], gmem, assumed_align=16)
    p_tv = make_ptr(Int32, sb + layout["task_valid_rows"][0], gmem, assumed_align=16)
    p_tm = make_ptr(Int32, sb + layout["token_map"][0], gmem, assumed_align=16)
    p_tw = make_ptr(Float32, sb + layout["token_weights"][0], gmem, assumed_align=16)
    p_pa = make_ptr(Uint32, sb + layout["packed_a_u32"][0], gmem, assumed_align=16)
    p_sc = make_ptr(Uint8, sb + layout["scale_storage"][0], gmem, assumed_align=16)
    p_base = make_ptr(Int32, expert_tile_base.data_ptr(), gmem, assumed_align=4)
    p_ids = make_ptr(c_id, topk_ids.data_ptr(), gmem, assumed_align=id_align)
    p_wts = make_ptr(c_wt, topk_weights.data_ptr(), gmem, assumed_align=wt_align)
    p_nv = (
        make_ptr(Int32, num_valid_tokens.data_ptr(), gmem, assumed_align=4)
        if num_valid_tokens is not None
        else p_cnt
    )

    st = current_cuda_stream()
    run_compiled(
        k_zero,
        (
            make_ptr(Uint32, output.data_ptr(), gmem, assumed_align=4),
            p_cnt,
            p_wr,
            st,
        ),
    )
    run_compiled(k_cnt, (p_ids, p_wts, p_nv, p_cnt, st))
    run_compiled(k_pfx, (p_cnt, p_base, p_pad, st))
    run_compiled(k_tasks, (p_cnt, p_base, p_te, p_tv, p_pa, p_sc, st))
    run_compiled(
        k_pack,
        (
            make_ptr(BFloat16, a.data_ptr(), gmem, assumed_align=16),
            p_ids,
            p_wts,
            p_nv,
            make_ptr(Float32, a1_gscale.data_ptr(), gmem, assumed_align=4),
            p_base,
            p_pad,
            p_wr,
            p_tm,
            p_tw,
            p_pa,
            p_sc,
            st,
        ),
    )


def launch_nvfp4_prefill_direct_pool_wave(
    *,
    device_pool: torch.Tensor,
    expert_tile_base: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    w13_layout: str = "w13",
    source_tile_m: int = 64,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = True,
    csf_w1s: torch.Tensor | None = None,
    csf_w2s: torch.Tensor | None = None,
    csf_scales_validated: bool = False,
    reserve_sms: int = 0,
    max_active_clusters: int | None = None,
    compiled: _Nvfp4PrefillDirectPoolWaveBundle | None = None,
) -> None:
    dev = output.device
    use_csf = validate_nvfp4_csf_inline_pair(
        csf_w1s,
        csf_w2s,
        k=int(k),
        inter=int(inter),
        num_experts=int(num_experts),
        device=dev,
        csf_scales_validated=bool(csf_scales_validated),
        caller_name="NVFP4 prefill direct-pool",
        w1s_name="csf_w1s",
        w2s_name="csf_w2s",
    )
    if use_csf:
        assert csf_w1s is not None and csf_w2s is not None
        if _tensors_overlap_bytes(csf_w1s, device_pool) or _tensors_overlap_bytes(
            csf_w2s, device_pool
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool inline CSF scales require dedicated "
                "CSF scale planes separate from weight slab storage"
            )
    if (
        output.shape != (int(m), int(k))
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or dev.type != "cuda"
        or int(output.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool output must be 16-byte aligned contiguous CUDA bfloat16 "
            f"of shape {(int(m), int(k))}"
        )
    if (
        not device_pool.is_contiguous()
        or int(device_pool.data_ptr()) % 16 != 0
        or device_pool.device != dev
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool device_pool must be 16-byte aligned contiguous on output.device"
        )
    if (
        not scratch.is_contiguous()
        or int(scratch.data_ptr()) % 16 != 0
        or scratch.device != dev
    ):
        raise ValueError(
            "NVFP4 prefill direct-pool scratch must be 16-byte aligned contiguous on output.device"
        )
    if (
        expert_tile_base.dtype != torch.int32
        or not expert_tile_base.is_contiguous()
        or expert_tile_base.device != dev
        or int(expert_tile_base.numel()) < int(num_experts) + 1
    ):
        raise ValueError(
            f"expert_tile_base must be contiguous int32 on output.device with >= {int(num_experts) + 1} entries"
        )
    if (
        slot_map.dtype != torch.int32
        or not slot_map.is_contiguous()
        or slot_map.device != dev
        or int(slot_map.numel()) < int(num_experts)
    ):
        raise ValueError(
            f"slot_map must be contiguous int32 on output.device with >= {int(num_experts)} entries"
        )
    if (
        active_flag.dtype != torch.int32
        or not active_flag.is_contiguous()
        or active_flag.device != dev
        or int(active_flag.numel()) < 1
    ):
        raise ValueError(
            "active_flag must be non-empty contiguous int32 on output.device"
        )
    for alpha_name, alpha_t in (("w1_alphas", w1_alphas), ("w2_alphas", w2_alphas)):
        if (
            alpha_t.dtype != torch.float32
            or not alpha_t.is_contiguous()
            or alpha_t.device != dev
            or int(alpha_t.numel()) < int(num_experts)
        ):
            raise ValueError(
                f"{alpha_name} must be contiguous float32 on output.device with >= {int(num_experts)} entries"
            )
    if (
        a2_gscale.dtype != torch.float32
        or not a2_gscale.is_contiguous()
        or a2_gscale.device != dev
        or int(a2_gscale.numel()) < 1
    ):
        raise ValueError(
            "a2_gscale must be non-empty contiguous float32 on output.device"
        )
    per_expert_a2 = int(a2_gscale.numel()) > 1
    if per_expert_a2 and int(a2_gscale.numel()) < int(num_experts):
        raise ValueError(
            f"per-expert a2_gscale requires >= {int(num_experts)} entries, got {int(a2_gscale.numel())}"
        )
    layout, req_bytes, _, _ = nvfp4_prefill_direct_pool_scratch_layout(
        m, k, inter, top_k, num_experts, source_tile_m
    )
    if scratch.nbytes < req_bytes:
        raise ValueError(
            f"NVFP4 prefill direct-pool scratch requires {req_bytes} bytes, got {scratch.nbytes}"
        )
    reserve_sms = validate_reserve_sms(reserve_sms)
    if max_active_clusters is not None:
        if (
            isinstance(max_active_clusters, bool)
            or not isinstance(max_active_clusters, int)
            or max_active_clusters <= 0
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool max_active_clusters must be a positive integer, "
                f"got {max_active_clusters!r}"
            )
        if reserve_sms != 0:
            raise ValueError(
                "NVFP4 prefill direct-pool cannot specify both reserve_sms and max_active_clusters"
            )
        eff_clusters = int(max_active_clusters)
    else:
        eff_clusters = int(effective_cooperative_sms(dev, reserve_sms))
    lim_key = (
        None
        if (swiglu_limit is None or float(swiglu_limit) >= 1.0e30)
        else float(swiglu_limit)
    )
    if compiled is None:
        k_p1, k_p2 = compile_nvfp4_prefill_direct_pool_wave(
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            w13_layout=w13_layout,
            source_tile_m=source_tile_m,
            per_expert_a2=per_expert_a2,
            swiglu_limit=lim_key,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            csf_inline_scales=use_csf,
            device_ordinal=output.device.index,
        )
    else:
        if not isinstance(compiled, _Nvfp4PrefillDirectPoolWaveBundle):
            raise TypeError(
                "NVFP4 prefill direct-pool wave compiled must be a bundle returned by "
                "compile_nvfp4_prefill_direct_pool_wave()"
            )
        if len(compiled) != 2:
            raise ValueError(
                f"NVFP4 prefill direct-pool wave bundle must contain 2 kernels, got {len(compiled)}"
            )
        if (
            int(compiled.m) != int(m)
            or int(compiled.k) != int(k)
            or int(compiled.inter) != int(inter)
            or int(compiled.top_k) != int(top_k)
            or int(compiled.num_experts) != int(num_experts)
            or int(compiled.source_tile_m) != int(source_tile_m)
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool wave bundle geometry "
                f"(m={compiled.m}, k={compiled.k}, inter={compiled.inter}, "
                f"top_k={compiled.top_k}, num_experts={compiled.num_experts}, "
                f"source_tile_m={compiled.source_tile_m}) does not match invocation "
                f"(m={int(m)}, k={int(k)}, inter={int(inter)}, top_k={int(top_k)}, "
                f"num_experts={int(num_experts)}, source_tile_m={int(source_tile_m)})"
            )
        if str(compiled.w13_layout) != str(w13_layout):
            raise ValueError(
                f"NVFP4 prefill direct-pool wave bundle w13_layout={compiled.w13_layout!r} "
                f"does not match invocation w13_layout={str(w13_layout)!r}"
            )
        if int(num_experts) > 1 and bool(compiled.per_expert_a2) != per_expert_a2:
            raise ValueError(
                f"NVFP4 prefill direct-pool wave bundle per_expert_a2={compiled.per_expert_a2} "
                f"does not match a2_gscale numel={int(a2_gscale.numel())}"
            )
        if compiled.swiglu_limit != lim_key:
            raise ValueError(
                f"NVFP4 prefill direct-pool wave bundle swiglu_limit={compiled.swiglu_limit} "
                f"does not match invocation swiglu_limit={lim_key}"
            )
        if bool(compiled.swiglu_clamp_after_silu) != bool(swiglu_clamp_after_silu):
            raise ValueError(
                "NVFP4 prefill direct-pool wave bundle "
                f"swiglu_clamp_after_silu={compiled.swiglu_clamp_after_silu} "
                f"does not match invocation swiglu_clamp_after_silu={bool(swiglu_clamp_after_silu)}"
            )
        if bool(compiled.fast_math) != bool(fast_math):
            raise ValueError(
                f"NVFP4 prefill direct-pool wave bundle fast_math={compiled.fast_math} "
                f"does not match invocation fast_math={bool(fast_math)}"
            )
        if bool(compiled.csf_inline_scales) != bool(use_csf):
            raise ValueError(
                "NVFP4 prefill direct-pool wave bundle "
                f"csf_inline_scales={compiled.csf_inline_scales} "
                f"does not match invocation csf_inline_scales={bool(use_csf)}"
            )
        if int(compiled.device_ordinal) != int(dev.index):
            raise ValueError(
                "NVFP4 prefill direct-pool wave bundle "
                f"device_ordinal={compiled.device_ordinal} does not match invocation device {dev}"
            )
        k_p1, k_p2 = compiled
    sb = int(scratch.data_ptr())
    gmem = cute.AddressSpace.gmem
    p_te = make_ptr(Int32, sb + layout["task_expert"][0], gmem, assumed_align=16)
    p_tv = make_ptr(Int32, sb + layout["task_valid_rows"][0], gmem, assumed_align=16)
    p_tm = make_ptr(Int32, sb + layout["token_map"][0], gmem, assumed_align=16)
    p_tw = make_ptr(Float32, sb + layout["token_weights"][0], gmem, assumed_align=16)
    p_packet = make_ptr(
        Uint32, sb + layout["expert_padding"][0], gmem, assumed_align=16
    )
    p_sc = make_ptr(Uint8, sb + layout["scale_storage"][0], gmem, assumed_align=16)
    p_inter = make_ptr(
        Uint32, sb + layout["intermediate_u32"][0], gmem, assumed_align=16
    )
    p_pool_u32 = make_ptr(Uint32, device_pool.data_ptr(), gmem, assumed_align=16)
    p_sfb1_u8 = make_ptr(
        Uint8,
        csf_w1s.data_ptr() if use_csf else device_pool.data_ptr(),
        gmem,
        assumed_align=16,
    )
    p_sfb2_u8 = make_ptr(
        Uint8,
        csf_w2s.data_ptr() if use_csf else device_pool.data_ptr(),
        gmem,
        assumed_align=16,
    )
    p_base = make_ptr(Int32, expert_tile_base.data_ptr(), gmem, assumed_align=4)
    p_smap = make_ptr(Int32, slot_map.data_ptr(), gmem, assumed_align=4)
    p_flag = make_ptr(Int32, active_flag.data_ptr(), gmem, assumed_align=4)

    st = current_cuda_stream()
    run_compiled(
        k_p1,
        (
            p_packet,
            p_sc,
            p_pool_u32,
            p_sfb1_u8,
            p_inter,
            p_tm,
            p_te,
            p_tv,
            p_base,
            p_smap,
            p_flag,
            make_ptr(Float32, w1_alphas.data_ptr(), gmem, assumed_align=4),
            make_ptr(Float32, a2_gscale.data_ptr(), gmem, assumed_align=4),
            Int64(off_w1),
            Int64(0 if use_csf else off_w1s),
            Int64(slab_bytes),
            Int32(eff_clusters),
            st,
        ),
    )
    run_compiled(
        k_p2,
        (
            p_inter,
            p_pool_u32,
            p_sfb2_u8,
            make_ptr(BFloat16, output.data_ptr(), gmem, assumed_align=16),
            p_tm,
            p_tw,
            p_te,
            p_tv,
            p_base,
            p_smap,
            p_flag,
            make_ptr(Float32, w2_alphas.data_ptr(), gmem, assumed_align=4),
            Int64(off_w2),
            Int64(0 if use_csf else off_w2s),
            Int64(slab_bytes),
            Int32(eff_clusters),
            st,
        ),
    )


@torch.library.custom_op(
    "b12x::nvfp4_prefill_direct_pool_prepare",
    mutates_args=("scratch", "expert_tile_base", "output"),
)
def nvfp4_prefill_direct_pool_prepare(
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    a1_gscale: torch.Tensor,
    scratch: torch.Tensor,
    expert_tile_base: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    source_tile_m: int = 64,
    share_a1_gscale: bool = False,
    fast_math: bool = True,
    num_valid_tokens: torch.Tensor | None = None,
) -> None:
    """Prepare expert-major NVFP4 prefill tiles and zero output once per layer."""
    launch_nvfp4_prefill_direct_pool_prepare(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        a1_gscale=a1_gscale,
        scratch=scratch,
        expert_tile_base=expert_tile_base,
        output=output,
        num_experts=int(num_experts),
        inter=int(inter),
        source_tile_m=int(source_tile_m),
        share_a1_gscale=bool(share_a1_gscale),
        fast_math=bool(fast_math),
        num_valid_tokens=num_valid_tokens,
    )


@nvfp4_prefill_direct_pool_prepare.register_fake
def _fake_nvfp4_prefill_direct_pool_prepare(
    a,
    topk_ids,
    topk_weights,
    a1_gscale,
    scratch,
    expert_tile_base,
    output,
    num_experts,
    inter,
    source_tile_m=64,
    share_a1_gscale=False,
    fast_math=True,
    num_valid_tokens=None,
):
    pass


@torch.library.custom_op(
    "b12x::nvfp4_prefill_direct_pool_wave",
    mutates_args=("scratch", "output"),
)
def nvfp4_prefill_direct_pool_wave(
    device_pool: torch.Tensor,
    expert_tile_base: torch.Tensor,
    slot_map: torch.Tensor,
    active_flag: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    w13_layout: str = "w13",
    source_tile_m: int = 64,
    swiglu_limit: float = 1.0e38,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = True,
    csf_w1s: torch.Tensor | None = None,
    csf_w2s: torch.Tensor | None = None,
    csf_scales_validated: bool = False,
) -> None:
    """Execute one direct-pool NVFP4 prefill wave for experts with ``slot_map[e] >= 0``.

    When resident destination=0 CSF scale planes ``csf_w1s`` and ``csf_w2s``
    are supplied, slab scale offsets ``off_w1s`` and ``off_w2s`` are ignored.
    ``csf_scales_validated`` defaults to False (fail-closed outside and during
    CUDA graph capture); callers that pre-validate immutable CSF buffers once
    before capture/hot prefill may pass ``csf_scales_validated=True``.
    """
    lim = None if float(swiglu_limit) >= 1.0e30 else float(swiglu_limit)
    launch_nvfp4_prefill_direct_pool_wave(
        device_pool=device_pool,
        expert_tile_base=expert_tile_base,
        slot_map=slot_map,
        active_flag=active_flag,
        w1_alphas=w1_alphas,
        a2_gscale=a2_gscale,
        w2_alphas=w2_alphas,
        scratch=scratch,
        output=output,
        m=int(m),
        k=int(k),
        inter=int(inter),
        top_k=int(top_k),
        num_experts=int(num_experts),
        slab_bytes=int(slab_bytes),
        off_w1=int(off_w1),
        off_w2=int(off_w2),
        off_w1s=int(off_w1s),
        off_w2s=int(off_w2s),
        w13_layout=str(w13_layout),
        source_tile_m=int(source_tile_m),
        swiglu_limit=lim,
        swiglu_clamp_after_silu=bool(swiglu_clamp_after_silu),
        fast_math=bool(fast_math),
        csf_w1s=csf_w1s,
        csf_w2s=csf_w2s,
        csf_scales_validated=bool(csf_scales_validated),
    )


@nvfp4_prefill_direct_pool_wave.register_fake
def _fake_nvfp4_prefill_direct_pool_wave(
    device_pool,
    expert_tile_base,
    slot_map,
    active_flag,
    w1_alphas,
    a2_gscale,
    w2_alphas,
    scratch,
    output,
    m,
    k,
    inter,
    top_k,
    num_experts,
    slab_bytes,
    off_w1,
    off_w2,
    off_w1s,
    off_w2s,
    w13_layout="w13",
    source_tile_m=64,
    swiglu_limit=1.0e38,
    swiglu_clamp_after_silu=False,
    fast_math=True,
    csf_w1s=None,
    csf_w2s=None,
    csf_scales_validated=False,
):
    pass


__all__ = [
    "Nvfp4PrefillBuildTasksAndZeroTails",
    "Nvfp4PrefillCount",
    "Nvfp4PrefillPrefix",
    "Nvfp4PrefillQuantAndPack",
    "Nvfp4PrefillZero",
    "compile_nvfp4_prefill_direct_pool_prepare",
    "compile_nvfp4_prefill_direct_pool_wave",
    "launch_nvfp4_prefill_direct_pool_prepare",
    "launch_nvfp4_prefill_direct_pool_wave",
    "nvfp4_prefill_direct_pool_geometry",
    "nvfp4_prefill_direct_pool_prepare",
    "nvfp4_prefill_direct_pool_scratch_layout",
    "nvfp4_prefill_direct_pool_scratch_nbytes",
    "nvfp4_prefill_direct_pool_supported",
    "nvfp4_prefill_direct_pool_wave",
]
