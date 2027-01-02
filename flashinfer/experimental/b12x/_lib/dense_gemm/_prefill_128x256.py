# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Prefill-isolated SM120 MXFP8 128x256x64 dense GEMM kernel.

Design summary (strictly isolated from decode kernels):
- Tile shape: (128, 256, 64), mma_k=32, sf_vec_size=32, unswapped K-major TMA.
- Strictly 288-thread architecture (8 MMA warps + 1 DMA warp, reg <= 168,
  STACK = 0 B; 384-thread kernel_v2 is disabled on SM120).
- v1.5 mainloop:
    * TMA-first back-to-back TMA-A + TMA-B across K=128 pairs with 2-arrival
      mbarrier + K=128 pair SF register reuse (-50% global SF loads).
    * Hoisted ``tma_store_pipeline.producer_tail()`` outside persistent loop.
    * ``L2::evict_first`` cache policy on C TMA stores when ``c_bytes >= 64 MiB``.
    * Non-pow2 zero-phantom L2 strip swizzling (25->5, 20->5, 7->7, 6->6) with
      ``swizzle=1`` preserved in the candidate race set.
    * 288-thread ``atom_shape=(2,4,1)`` (1-slot B + register-neutral half-A
      overlap, unified SK-guarded CFG for DP parity, reg <= 168, STACK = 0 B)
      raced alongside ``(4,2,1)``.
- Hybrid DP + Tail/2-Wave Stream-K:
    * Full waves run zero-overhead DP; partial tail wave (<= 187 tiles) or
      2-wave tail (``sm_count + rem`` for ``1 <= rem <= 64``) splits across all
      SMs at K=128 pair granularity (SF-block aligned) in reverse segment order.
    * Deterministic turn-ordered FP32 reduction + self-resetting zero locks,
      carved strictly from transient plan workspace (0 MiB persistent VRAM).
- Coalesced ``quantize_c`` & fused ``sh_up + SwiGLU + MXFP8Quant``:
    * 128B ``.cs`` FP8 value stores + vectorized ``v4`` ``scale_mma`` stores.
    * ``Prefill128x256SwiGLUQuantKernel`` with single-barrier double-buffered
      epilogue (4 barriers/tile), exact BF16 intermediate parity, and dual
      128-col TMA-B.
- Pipeline & SMEM budget (<= 99,328 B on SM120):
    * Total SharedStorage: 96,256 B (94.0 KiB), 1 CTA/SM, STACK = 0 B.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu.warp.mma import Field as WarpField
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib import pipeline
from b12x._lib.dense_gemm.config import _choose_nonpow2_swizzle_n
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    get_ptr_as_int64,
    ld_global_cg_v4_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_cs_v4_u32,
    st_global_relaxed_gpu_v4_u32,
    st_global_u8,
    st_global_u32,
    st_global_u64,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    bfloat2_to_float2_scaled,
)
from b12x._lib.intrinsics.sync import (
    spin_wait_global_ge_i32,
    st_global_release_i32,
)
from b12x._lib.utils.device import require_min_compute_sms
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.scale_layout import (
    sm120_make_smem_layout_sfa,
    sm120_make_smem_layout_sfb,
)

_EVICT_C_THRESHOLD_BYTES = 64 * 1024 * 1024  # 64 MiB

# 288-thread Hybrid DP + Tail-Wave / 2-Wave Stream-K constants (transient workspace only).
STREAMK_SLOT_FLOATS = 128 * 256  # 32,768 FP32 elements per Stream-K tile
STREAMK_SLOT_BYTES = STREAMK_SLOT_FLOATS * 4  # 131,072 B (128 KiB)
STREAMK_TAIL_MAX_TILES = 187  # <= 23.375 MiB transient scratch
STREAMK_2WAVE_MAX_REM = 64  # 2-wave SK max remainder (188+64=252 <= 256)
STREAMK_LOCKS_WORDS = (
    256  # 256 x int32 (1024 B = 1 KiB, covers 187 tail & 252 2-wave slots)
)
STREAMK_LOCKS_BYTES = STREAMK_LOCKS_WORDS * 4  # 1024 B
STREAMK_MIN_K_TILES = 8  # K >= 512 (>= 4 K=128 pairs)


def streamk_tail_max_tiles() -> int:
    """Active 1-wave Stream-K tail tile cap (187 tiles, <= 23.375 MiB transient scratch)."""
    return STREAMK_TAIL_MAX_TILES


def streamk_should_auto_enable(
    m: int,
    n: int,
    l: int,
    k: int,
    sm_count: int,
    *,
    tile_m: int = 128,
    tile_n: int = 256,
) -> bool:
    """Return True when auto-policy should select Stream-K (gating tiny-tail shapes)."""
    if streamk_rem_tiles(m, n, l, k, sm_count, tile_m=tile_m, tile_n=tile_n) <= 0:
        return False
    total_tiles = ((m + tile_m - 1) // tile_m) * ((n + tile_n - 1) // tile_n) * l
    full_waves = total_tiles // sm_count
    rem_tiles = total_tiles % sm_count
    return full_waves <= 8 or (rem_tiles / total_tiles) >= 0.04


def streamk_rem_tiles(
    m: int,
    n: int,
    l: int,
    k: int,
    sm_count: int,
    *,
    tile_m: int = 128,
    tile_n: int = 256,
) -> int:
    """Return active Stream-K tile slot count (2-wave ``sm_count + rem`` or 1-wave tail) or ``0``."""
    if m <= 0 or n <= 0 or l <= 0 or sm_count <= 0 or k <= 0 or (k % 128) != 0:
        return 0
    k_tiles = k // 64
    if k_tiles < STREAMK_MIN_K_TILES:
        return 0
    total_tiles = ((m + tile_m - 1) // tile_m) * ((n + tile_n - 1) // tile_n) * l
    full_waves = total_tiles // sm_count
    rem_tiles = total_tiles % sm_count
    if rem_tiles <= 0:
        return 0
    if (
        full_waves >= 1
        and rem_tiles <= STREAMK_2WAVE_MAX_REM
        and (sm_count + rem_tiles) <= STREAMK_LOCKS_WORDS
    ):
        return int(sm_count + rem_tiles)
    if rem_tiles > STREAMK_TAIL_MAX_TILES or rem_tiles > STREAMK_LOCKS_WORDS:
        return 0
    return int(rem_tiles)


def streamk_required_bytes(
    m: int,
    n: int,
    l: int,
    k: int,
    sm_count: int,
    *,
    tile_m: int = 128,
    tile_n: int = 256,
) -> int:
    """Return transient FP32 partial + lock scratch bytes for Hybrid / 2-Wave Stream-K.

    Returns ``0`` when the shape runs pure DP. Bounded strictly to
    ``<= 23.376 MiB`` (1-wave 187-tile cap) or ``<= 31.501 MiB`` (2-wave 252-tile cap)
    in transient ``ScratchArena`` (0 MiB persistent VRAM).
    """
    sk_tiles = streamk_rem_tiles(m, n, l, k, sm_count, tile_m=tile_m, tile_n=tile_n)
    if sk_tiles <= 0:
        return 0
    return sk_tiles * STREAMK_SLOT_BYTES + STREAMK_LOCKS_BYTES


PREFILL_128X256_PDL_ENV = "B12X_PREFILL_128X256_PDL"


def prefill_128x256_pdl_enabled(
    device: int | torch.device | str | None = None,
) -> bool:
    """Return whether SM120 consumer PDL is enabled for Prefill128x256 Stream-K kernels (opt-in)."""
    return sm120_consumer_pdl_enabled(
        device, env_var=PREFILL_128X256_PDL_ENV, default=False
    )


def split_streamk_workspace(
    workspace: Optional[torch.Tensor],
    rem_tiles: int,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Carve ``(sk_partials_f32, sk_locks_i32, max_sk_slots)`` from transient ``workspace``.

    Performs zero GPU allocations. Returns ``(None, None, 0)`` if ``workspace``
    is absent, misaligned, non-contiguous, or smaller than required for
    ``rem_tiles``, allowing the kernel to fall back seamlessly to pure DP.
    """
    if workspace is None or rem_tiles <= 0 or rem_tiles > STREAMK_LOCKS_WORDS:
        return None, None, 0
    ws_bytes = int(workspace.numel()) * int(workspace.element_size())
    partials_bytes = rem_tiles * STREAMK_SLOT_BYTES
    need_bytes = partials_bytes + STREAMK_LOCKS_BYTES
    if (
        ws_bytes < need_bytes
        or not workspace.is_contiguous()
        or (workspace.data_ptr() % 16) != 0
    ):
        return None, None, 0
    ws_u8 = workspace.reshape(-1).view(torch.uint8)
    sk_partials = ws_u8.narrow(0, 0, partials_bytes).view(torch.float32)
    sk_locks = ws_u8.narrow(0, partials_bytes, STREAMK_LOCKS_BYTES).view(torch.int32)
    max_sk_slots = int(rem_tiles)
    return sk_partials, sk_locks, max_sk_slots


def require_streamk_min_compute_sms(
    sm_count: int,
    *,
    device: torch.device | int | str | None = None,
    stream: object | None = None,
    owner: str = "Prefill128x256Mxfp8Kernel (Stream-K)",
) -> int:
    """Enforce active SM co-residency and record ``min_compute_sms`` for Stream-K launches.

    Prefill128x256 Stream-K launches ``sm_count`` 1-CTA/SM blocks non-cooperatively
    and uses turn-ordered ``spin_wait_global_ge_i32`` reductions across CTAs;
    all ``sm_count`` blocks must be simultaneously resident to prevent deadlock.
    """
    required_sms = int(sm_count)
    require_min_compute_sms(
        required_sms,
        device=device,
        stream=stream,
        owner=owner,
    )
    return required_sms


@dsl_user_op
def _f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    """Bitcast a float32 to uint32 (mov.b32; no numeric conversion)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tanh_approx_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    """Fast tanh via PTX tanh.approx.f32 (SM120 MUFU.TANH)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _decode_strip_tile(
    linear_idx: Int32,
    tiles_m: Int32,
    tiles_n: Int32,
    group_n: Int32,
) -> Tuple[Int32, Int32, Int32]:
    """Map ``linear_idx`` in ``[0, tiles_m * tiles_n * tiles_l)`` with 0 phantom CTAs."""
    tiles_mn = tiles_m * tiles_n
    tile_l = linear_idx // tiles_mn
    rem_mn = linear_idx - tile_l * tiles_mn
    tiles_per_strip = tiles_m * group_n
    strip_idx = rem_mn // tiles_per_strip
    in_strip = rem_mn - strip_idx * tiles_per_strip
    n_start = strip_idx * group_n
    rem_n = tiles_n - n_start
    strip_w = group_n
    if rem_n < group_n:
        strip_w = rem_n
    tile_m = in_strip // strip_w
    tile_n = n_start + (in_strip - tile_m * strip_w)
    return tile_m, tile_n, tile_l


@cute.kernel
def _zero_streamk_locks_kernel(
    sk_locks: cute.Tensor,
    nwords: Int32,
    use_pdl: cutlass.Constexpr = True,
):
    """Zero Stream-K turn locks on the compute engine.

    Avoids emitting ``cuGraphAddMemsetNode`` (Copy Engine) inside captured
    multi-stream CUDA graphs where CE memsets can deadlock against concurrent
    P2P ``cuGraphAddMemcpyNode`` + ``FlagLaunch`` traffic on SM120.
    """
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    idx = tidx
    while idx < nwords:
        st_global_u32(get_ptr_as_int64(sk_locks, Int64(idx)), Uint32(0))
        idx = idx + Int32(256)


class Prefill128x256Mxfp8Kernel:
    """Isolated SM120 MXFP8 128x256x64 prefill GEMM kernel (288t v1.5 + Stream-K + quantize_c)."""

    TILE_M = 128
    TILE_N = 256
    TILE_K = 64
    MMA_K = 32
    AB_STAGE = 3
    EPI_TILE = (64, 64)
    EPI_STAGE = 2
    SFA_STAGE_STRIDE = 512
    SFB_STAGE_STRIDE = 1024

    def __init__(
        self,
        sf_vec_size: int = 32,
        large_m_unroll: bool = False,
        preserve_raster: bool = False,
        alpha_is_one: bool = False,
        swizzle_cap: int = 16,
        oob_tile_skip: bool = True,
        atom_shape_241: bool = False,
        use_streamk: bool = False,
        use_pdl: Optional[bool] = None,
        quantize_c: bool = False,
        quantize_c_write_scale_rows: bool = True,
        b_pingpong: bool = True,
        clamped_relu2_scale: float = 0.0,
        use_row_scale: bool = False,
    ):
        if sf_vec_size != 32:
            raise ValueError(
                f"Prefill128x256Mxfp8Kernel requires sf_vec_size=32, got {sf_vec_size}"
            )
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.mma_k = self.MMA_K
        self.tile_shape_mnk = (self.TILE_M, self.TILE_N, self.TILE_K)
        self.cluster_shape_mnk = (1, 1, 1)
        self.epi_tile = self.EPI_TILE
        self.ab_stage = self.AB_STAGE
        self.epi_stage = self.EPI_STAGE
        self.large_m_unroll = bool(large_m_unroll)
        self.preserve_raster = bool(preserve_raster)
        self.alpha_is_one = bool(alpha_is_one)
        self.swizzle_cap = int(swizzle_cap)
        self.oob_tile_skip = bool(oob_tile_skip)
        self.atom_shape_241 = bool(atom_shape_241)
        self.use_streamk = bool(use_streamk)
        resolved_pdl = (
            prefill_128x256_pdl_enabled() if use_pdl is None else bool(use_pdl)
        )
        self.use_pdl = bool(self.use_streamk and resolved_pdl)
        self.quantize_c = bool(quantize_c)
        self.quantize_c_write_scale_rows = bool(quantize_c_write_scale_rows)
        self.clamped_relu2_scale = float(clamped_relu2_scale)
        self.use_row_scale = bool(use_row_scale)
        self.clamped_relu2_inv_scale = (
            1.0 / self.clamped_relu2_scale if self.clamped_relu2_scale > 0.0 else 0.0
        )
        # Certified SM120 defaults:
        # - runtime-opaque 241 k_len + unified SK-guarded CFG for v15_241_DP
        # - 187-tile tail cap + 2-wave Stream-K
        # - coalesced 128B .cs quantize_c & single-barrier SwiGLU epilogues
        # - register-neutral half-A overlap + TMA-first K=128 pair loads
        self.fix_241_klen = True
        self.sk_tail_max_tiles = STREAMK_TAIL_MAX_TILES
        self.use_2wave_sk = True
        self.qc_coalesce = True
        self.swiglu_single_bar = True
        self.v2_half_a = True
        self.tma_first = True
        self.fix_241_dp = True
        self.use_streamk_codegen = bool(
            self.use_streamk or (self.fix_241_dp and self.atom_shape_241)
        )
        # 288-thread atom_shape=(2,4,1) uses 1-slot B (b_pingpong=False) so
        # register usage stays strictly <= 168 regs/thread with 0 B stack.
        self.b_pingpong = False if self.atom_shape_241 else bool(b_pingpong)

        self.atom_shape = (2, 4, 1) if self.atom_shape_241 else (4, 2, 1)
        self.num_mma_warps = 8
        self.tma_load_warp_id = 8
        self.num_threads_per_warp = 32
        # Strictly 288 threads (8 MMA warps + 1 DMA warp, reg <= 168, STACK = 0 B).
        self.use_warpgroup_reg_reconfig = False
        self.num_dma_warps = 1
        self.threads_per_cta = (
            self.num_mma_warps + self.num_dma_warps
        ) * self.num_threads_per_warp
        self.num_m_tiles = self.TILE_M // (
            16 * self.atom_shape[0]
        )  # 4 (241) or 2 (421)
        self.num_n_tiles = self.TILE_N // (
            8 * self.atom_shape[1]
        )  # 8 (241) or 16 (421)
        self.num_k_blocks = self.TILE_K // self.MMA_K  # 2

        self.buffer_align_bytes = 1024
        self.sf_align_bytes = 512
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )

    def _setup_attributes(self):
        mma_op = cute.nvgpu.warp.MmaMXF8Op(
            self.a_dtype,
            self.acc_dtype,
            self.sf_dtype,
        )
        atom_layout = cute.make_layout(self.atom_shape)
        if self.atom_shape_241:
            # Square 64x64 warp tile (atom_shape=(2, 4, 1)): pair 2 N-tiles per
            # ldmatrix.x4 across 4 N-warps so every B ldmatrix.x4 feeds 8 MMAs.
            permutation_mnk = (
                128,
                cute.make_layout((8, 4, 2), stride=(1, 16, 8)),
                32,
            )
        else:
            permutation_mnk = sm120_utils.get_permutation_mnk(
                self.tile_shape_mnk,
                self.sf_vec_size,
                True,
            )

        self.tiled_mma = cute.make_tiled_mma(
            mma_op,
            atom_layout,
            permutation_mnk=permutation_mnk,
        )
        self.mma_atom = cute.make_mma_atom(mma_op)
        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

        # sA: (128, 64, 3) K-major K_SW64 -> 24,576 B
        a_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.a_layout,
                self.a_dtype,
                self.TILE_K,
            ),
            self.a_dtype,
        )
        self.a_smem_layout_staged = cute.tile_to_shape(
            a_smem_atom,
            (self.TILE_M, self.TILE_K, self.ab_stage),
            order=(0, 1, 2),
        )

        # sB: (256, 64, 3) K-major K_SW64 -> 49,152 B
        b_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.b_layout,
                self.b_dtype,
                self.TILE_K,
            ),
            self.b_dtype,
        )
        self.b_smem_layout_staged = cute.tile_to_shape(
            b_smem_atom,
            (self.TILE_N, self.TILE_K, self.ab_stage),
            order=(0, 1, 2),
        )

        # sSFA / sSFB with 16-byte-aligned (512 B / 1024 B) stage strides.
        sfa_per_stage = cute.slice_(
            sm120_make_smem_layout_sfa(
                self.tiled_mma,
                self.tile_shape_mnk,
                self.sf_vec_size,
                1,
            ),
            (None, None, 0),
        )
        sfb_per_stage = cute.slice_(
            sm120_make_smem_layout_sfb(
                self.tiled_mma,
                self.tile_shape_mnk,
                self.sf_vec_size,
                1,
            ),
            (None, None, 0),
        )
        self.sfa_smem_layout_staged = cute.append(
            sfa_per_stage,
            cute.make_layout(self.ab_stage, stride=self.SFA_STAGE_STRIDE),
        )
        self.sfb_smem_layout_staged = cute.append(
            sfb_per_stage,
            cute.make_layout(self.ab_stage, stride=self.SFB_STAGE_STRIDE),
        )

        # sC: epi_tile=(64, 64), epi_stage=2 -> 16,384 B (K_SW128 for BF16/FP16)
        c_major_mode_size = (
            self.epi_tile[1] if self.c_layout.is_n_major_c() else self.epi_tile[0]
        )
        c_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.c_layout,
                self.c_dtype,
                c_major_mode_size,
            ),
            self.c_dtype,
        )
        self.epi_smem_layout_staged = cute.tile_to_shape(
            c_smem_atom,
            (self.epi_tile[0], self.epi_tile[1], self.epi_stage),
            order=(1, 0, 2) if self.c_layout.is_m_major_c() else (0, 1, 2),
        )

    @staticmethod
    def _make_tma_atom_g2s(tensor, smem_layout_staged, smem_tile):
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=1,
        )

    @staticmethod
    def _make_tma_atom_s2g(tensor_c, epi_smem_layout_staged, epi_tile):
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            tensor_c,
            epi_smem_layout,
            epi_tile,
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        alpha: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        quant_c_values: Optional[cute.Tensor] = None,
        quant_c_scale_rows: Optional[cute.Tensor] = None,
        quant_c_scale_mma: Optional[cute.Tensor] = None,
        sk_partials: Optional[cute.Tensor] = None,
        sk_locks: Optional[cute.Tensor] = None,
        max_sk_slots: Int32 = Int32(0),
    ):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.sf_dtype = sfa.element_type

        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        self._setup_attributes()

        tma_atom_a, tma_tensor_a = self._make_tma_atom_g2s(
            a, self.a_smem_layout_staged, (self.TILE_M, self.TILE_K)
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atom_g2s(
            b, self.b_smem_layout_staged, (self.TILE_N, self.TILE_K)
        )
        tma_atom_c, tma_tensor_c = self._make_tma_atom_s2g(
            c, self.epi_smem_layout_staged, self.epi_tile
        )

        # Provide valid dummy tensors for unused optional args so @cute.kernel
        # always receives typed cute.Tensors.
        if cutlass.const_expr(quant_c_values is None):
            quant_c_values = c
        if cutlass.const_expr(quant_c_scale_rows is None):
            quant_c_scale_rows = sfa
        if cutlass.const_expr(quant_c_scale_mma is None):
            quant_c_scale_mma = sfa
        if cutlass.const_expr(sk_partials is None):
            sk_partials = alpha
        if cutlass.const_expr(sk_locks is None):
            sk_locks = alpha

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, self.ab_stage * self.SFA_STAGE_STRIDE
                ],
                self.sf_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, self.ab_stage * self.SFB_STAGE_STRIDE
                ],
                self.sf_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype, cute.cosize(self.epi_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        tiles_m = (Int32(c.shape[0]) + Int32(self.TILE_M - 1)) // Int32(self.TILE_M)
        tiles_n_const = (b.shape[0] + self.TILE_N - 1) // self.TILE_N
        tiles_l_const = c.shape[2]
        # Non-pow2 zero-phantom L2 swizzling when raster preservation is requested;
        # keep group_n=1 when large_m_unroll=True & preserve_raster=False so the
        # autotuner still races swizzle=1 (e.g. q_b prefers pr=False).
        group_n_const = (
            _choose_nonpow2_swizzle_n(tiles_n_const, self.swizzle_cap)
            if (not self.large_m_unroll or self.preserve_raster)
            else 1
        )
        total_tiles = tiles_m * Int32(tiles_n_const * tiles_l_const)
        sm_i32 = Int32(max_active_clusters)
        k_tiles_const = b.shape[1] // self.TILE_K
        full_waves = total_tiles // sm_i32
        rem_tiles = total_tiles % sm_i32
        sk_tiles = Int32(0)
        if cutlass.const_expr(
            self.use_streamk
            and k_tiles_const >= STREAMK_MIN_K_TILES
            and (b.shape[1] % 128 == 0)
        ):
            if cutlass.const_expr(self.use_2wave_sk):
                if (
                    full_waves >= Int32(1)
                    and rem_tiles > Int32(0)
                    and rem_tiles <= Int32(STREAMK_2WAVE_MAX_REM)
                    and (sm_i32 + rem_tiles) <= Int32(STREAMK_LOCKS_WORDS)
                    and (sm_i32 + rem_tiles) <= max_sk_slots
                ):
                    sk_tiles = sm_i32 + rem_tiles
            if sk_tiles == Int32(0):
                if (
                    rem_tiles > Int32(0)
                    and rem_tiles <= Int32(self.sk_tail_max_tiles)
                    and rem_tiles <= max_sk_slots
                ):
                    sk_tiles = rem_tiles
        grid_x = sm_i32
        if sk_tiles == Int32(0) and total_tiles < sm_i32:
            grid_x = total_tiles
        if grid_x < Int32(1):
            grid_x = Int32(1)
        if cutlass.const_expr(self.use_streamk):
            if sk_tiles > Int32(0):
                _zero_streamk_locks_kernel(sk_locks, sk_tiles, self.use_pdl).launch(
                    grid=[1, 1, 1],
                    block=[256, 1, 1],
                    stream=stream,
                )
        self.kernel_v15(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            b,
            sfa,
            sfb,
            tma_atom_c,
            tma_tensor_c,
            c,
            quant_c_values,
            quant_c_scale_rows,
            quant_c_scale_mma,
            sk_partials,
            sk_locks,
            sk_tiles,
            Int32(group_n_const),
            self.tiled_mma,
            self.mma_atom,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
            alpha,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    # -----------------------------------------------------------------------
    # Shared device helpers (consumer K-loop, producer K-loop, epilogues)
    # -----------------------------------------------------------------------

    @cute.jit
    def _consumer_k_segment_v2(
        self,
        k_len: Int32,
        mainloop_pipeline,
        mainloop_consumer_state,
        tCsA_cv,
        tCrA_1k_cv,
        tCrA_1k,
        tCsB_cv,
        tCrB_pp_cv,
        tCrB_pp,
        tCsSFA_cv,
        tCrSFA_1k_cv,
        tCrSFA_1k,
        tCsSFB_cv,
        tCrSFB_pp_cv,
        tCrSFB_pp,
        smem_tiled_copy_A,
        smem_tiled_copy_B,
        smem_tiled_copy_SFA,
        smem_tiled_copy_SFB,
        mma_atom,
        accumulators,
    ):
        """Square 64x64 warp-tile (atom=(2,4,1)) consumer K-loop for ``k_len >= 1`` K-tiles."""
        # Wave 32.1 2D: register-neutral half-A overlap (reuses dead
        # tCrA_1k[0..1] / tCrSFA_1k[0..1] during kb=0, bg=3, mt=2..3).
        for _k_tile in range(0, k_len, 1, unroll=1):
            peek_full = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
            mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_full)
            stage_c = mainloop_consumer_state.index
            tCsA_p = tCsA_cv[None, None, None, stage_c]
            tCsB_p = tCsB_cv[None, None, None, stage_c]
            tCsSFA_p = tCsSFA_cv[None, None, None, stage_c]
            tCsSFB_p = tCsSFB_cv[None, None, None, stage_c]

            # k_block = 0: load full A[0..3], SFA[0..3]
            cute.copy(
                smem_tiled_copy_A,
                tCsA_p[None, None, 0],
                tCrA_1k_cv[None, None, 0],
            )
            cute.copy(
                smem_tiled_copy_SFA,
                cute.filter_zeros(tCsSFA_p[None, None, 0]),
                cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
            )
            for _bg in cutlass.range_constexpr(3):
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, _bg, 0],
                    tCrB_pp_cv[None, 0, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    cute.filter_zeros(tCsSFB_p[None, (_bg % 2, _bg // 2), 0]),
                    cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
                )
                for _mt in cutlass.range_constexpr(4):
                    mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                    for _ig in cutlass.range_constexpr(2):
                        _nt = _bg * 2 + _ig
                        mma_atom.set(
                            WarpField.SFB,
                            tCrSFB_pp[None, (_ig, 0), 0].iterator,
                        )
                        cute.gemm(
                            mma_atom,
                            accumulators[None, _mt, _nt],
                            tCrA_1k[None, _mt, 0],
                            tCrB_pp[None, (_ig, 0), 0],
                            accumulators[None, _mt, _nt],
                        )

            # k_block = 0, bg = 3: overlap A[kb=1, 0..1] in dead regs
            cute.copy(
                smem_tiled_copy_B,
                tCsB_p[None, 3, 0],
                tCrB_pp_cv[None, 0, 0],
            )
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (1, 1), 0]),
                cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
            )
            for _mt in cutlass.range_constexpr(2):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = 6 + _ig
                    mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 0), 0].iterator)
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, 0), 0],
                        accumulators[None, _mt, _nt],
                    )
            for _mt in cutlass.range_constexpr(2):
                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[(None, _mt), 0, 1],
                    tCrA_1k_cv[(None, _mt), 0, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFA,
                    cute.filter_zeros(tCsSFA_p[(None, (None, _mt)), 0, 1]),
                    cute.filter_zeros(tCrSFA_1k_cv[(None, (None, _mt)), 0, 0]),
                )
            for _mt in cutlass.range_constexpr(2, 4):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = 6 + _ig
                    mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 0), 0].iterator)
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, 0), 0],
                        accumulators[None, _mt, _nt],
                    )

            # k_block = 1, bg = 0: load B[0,1] + A[2..3,1]; mt=0..1 uses ready A[0..1,1]
            cute.copy(
                smem_tiled_copy_B,
                tCsB_p[None, 0, 1],
                tCrB_pp_cv[None, 0, 0],
            )
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (0, 0), 1]),
                cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
            )
            for _mt in cutlass.range_constexpr(2, 4):
                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[(None, _mt), 0, 1],
                    tCrA_1k_cv[(None, _mt), 0, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFA,
                    cute.filter_zeros(tCsSFA_p[(None, (None, _mt)), 0, 1]),
                    cute.filter_zeros(tCrSFA_1k_cv[(None, (None, _mt)), 0, 0]),
                )
            for _mt in cutlass.range_constexpr(4):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = _ig
                    mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 0), 0].iterator)
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, 0), 0],
                        accumulators[None, _mt, _nt],
                    )

            # k_block = 1, bg = 1..3
            for _bg in cutlass.range_constexpr(1, 4):
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, _bg, 1],
                    tCrB_pp_cv[None, 0, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    cute.filter_zeros(tCsSFB_p[None, (_bg % 2, _bg // 2), 1]),
                    cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
                )
                if cutlass.const_expr(_bg == 3):
                    mainloop_pipeline.consumer_release(mainloop_consumer_state)
                    mainloop_consumer_state.advance()
                for _mt in cutlass.range_constexpr(4):
                    mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                    for _ig in cutlass.range_constexpr(2):
                        _nt = _bg * 2 + _ig
                        mma_atom.set(
                            WarpField.SFB,
                            tCrSFB_pp[None, (_ig, 0), 0].iterator,
                        )
                        cute.gemm(
                            mma_atom,
                            accumulators[None, _mt, _nt],
                            tCrA_1k[None, _mt, 0],
                            tCrB_pp[None, (_ig, 0), 0],
                            accumulators[None, _mt, _nt],
                        )
        return mainloop_consumer_state

    @cute.jit
    def _consumer_k_segment_v1(
        self,
        k_len: Int32,
        mainloop_pipeline,
        mainloop_consumer_state,
        tCsA_cv,
        tCrA_1k_cv,
        tCrA_1k,
        tCsB_cv,
        tCrB_pp_cv,
        tCrB_pp,
        tCsSFA_cv,
        tCrSFA_1k_cv,
        tCrSFA_1k,
        tCsSFB_cv,
        tCrSFB_pp_cv,
        tCrSFB_pp,
        smem_tiled_copy_A,
        smem_tiled_copy_B,
        smem_tiled_copy_SFA,
        smem_tiled_copy_SFB,
        mma_atom,
        accumulators,
    ):
        """Legacy v1 (atom=(4,2,1)) consumer K-loop for ``k_len >= 1`` K-tiles."""
        peek_full = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
        mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_full)

        stage_c = mainloop_consumer_state.index
        tCsA_p = tCsA_cv[None, None, None, stage_c]
        tCsB_p = tCsB_cv[None, None, None, stage_c]
        tCsSFA_p = tCsSFA_cv[None, None, None, stage_c]
        tCsSFB_p = tCsSFB_cv[None, None, None, stage_c]

        cute.copy(smem_tiled_copy_A, tCsA_p[None, None, 0], tCrA_1k_cv[None, None, 0])
        cute.copy(
            smem_tiled_copy_SFA,
            cute.filter_zeros(tCsSFA_p[None, None, 0]),
            cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
        )
        cute.copy(smem_tiled_copy_B, tCsB_p[None, 0, 0], tCrB_pp_cv[None, 0, 0])
        cute.copy(
            smem_tiled_copy_SFB,
            cute.filter_zeros(tCsSFB_p[None, (0, 0), 0]),
            cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
        )

        for _k_tile in range(0, k_len - Int32(1), 1, unroll=2):
            for _bg in cutlass.range_constexpr(7):
                _cur_slot = _bg % 2
                _nxt_bg = _bg + 1
                _nxt_slot = _nxt_bg % 2
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, _nxt_bg, 0],
                    tCrB_pp_cv[None, _nxt_slot, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    cute.filter_zeros(tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 0]),
                    cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
                )
                for _mt in cutlass.range_constexpr(2):
                    mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                    for _ig in cutlass.range_constexpr(2):
                        _nt = _bg * 2 + _ig
                        mma_atom.set(
                            WarpField.SFB,
                            tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator,
                        )
                        cute.gemm(
                            mma_atom,
                            accumulators[None, _mt, _nt],
                            tCrA_1k[None, _mt, 0],
                            tCrB_pp[None, (_ig, _cur_slot), 0],
                            accumulators[None, _mt, _nt],
                        )
            cute.copy(smem_tiled_copy_B, tCsB_p[None, 0, 1], tCrB_pp_cv[None, 0, 0])
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (0, 0), 1]),
                cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
            )
            for _mt in cutlass.range_constexpr(2):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = 14 + _ig
                    mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator)
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, 1), 0],
                        accumulators[None, _mt, _nt],
                    )
            cute.copy(
                smem_tiled_copy_A, tCsA_p[None, None, 1], tCrA_1k_cv[None, None, 0]
            )
            cute.copy(
                smem_tiled_copy_SFA,
                cute.filter_zeros(tCsSFA_p[None, None, 1]),
                cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
            )
            for _bg in cutlass.range_constexpr(6):
                _cur_slot = _bg % 2
                _nxt_bg = _bg + 1
                _nxt_slot = _nxt_bg % 2
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, _nxt_bg, 1],
                    tCrB_pp_cv[None, _nxt_slot, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    cute.filter_zeros(tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 1]),
                    cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
                )
                for _mt in cutlass.range_constexpr(2):
                    mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                    for _ig in cutlass.range_constexpr(2):
                        _nt = _bg * 2 + _ig
                        mma_atom.set(
                            WarpField.SFB,
                            tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator,
                        )
                        cute.gemm(
                            mma_atom,
                            accumulators[None, _mt, _nt],
                            tCrA_1k[None, _mt, 0],
                            tCrB_pp[None, (_ig, _cur_slot), 0],
                            accumulators[None, _mt, _nt],
                        )
            cute.copy(smem_tiled_copy_B, tCsB_p[None, 7, 1], tCrB_pp_cv[None, 1, 0])
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (3, 1), 1]),
                cute.filter_zeros(tCrSFB_pp_cv[None, 1, 0]),
            )
            mainloop_pipeline.consumer_release(mainloop_consumer_state)
            mainloop_consumer_state.advance()
            peek_full = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
            stage_c = mainloop_consumer_state.index
            tCsA_p = tCsA_cv[None, None, None, stage_c]
            tCsB_p = tCsB_cv[None, None, None, stage_c]
            tCsSFA_p = tCsSFA_cv[None, None, None, stage_c]
            tCsSFB_p = tCsSFB_cv[None, None, None, stage_c]
            for _mt in cutlass.range_constexpr(2):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = 12 + _ig
                    mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 0), 0].iterator)
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, 0), 0],
                        accumulators[None, _mt, _nt],
                    )
            mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_full)
            cute.copy(smem_tiled_copy_B, tCsB_p[None, 0, 0], tCrB_pp_cv[None, 0, 0])
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (0, 0), 0]),
                cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
            )
            for _mt in cutlass.range_constexpr(2):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = 14 + _ig
                    mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator)
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, 1), 0],
                        accumulators[None, _mt, _nt],
                    )
            cute.copy(
                smem_tiled_copy_A, tCsA_p[None, None, 0], tCrA_1k_cv[None, None, 0]
            )
            cute.copy(
                smem_tiled_copy_SFA,
                cute.filter_zeros(tCsSFA_p[None, None, 0]),
                cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
            )

        # Last k_tile
        for _bg in cutlass.range_constexpr(7):
            _cur_slot = _bg % 2
            _nxt_bg = _bg + 1
            _nxt_slot = _nxt_bg % 2
            cute.copy(
                smem_tiled_copy_B,
                tCsB_p[None, _nxt_bg, 0],
                tCrB_pp_cv[None, _nxt_slot, 0],
            )
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 0]),
                cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
            )
            for _mt in cutlass.range_constexpr(2):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = _bg * 2 + _ig
                    mma_atom.set(
                        WarpField.SFB, tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator
                    )
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, _cur_slot), 0],
                        accumulators[None, _mt, _nt],
                    )
        cute.copy(smem_tiled_copy_B, tCsB_p[None, 0, 1], tCrB_pp_cv[None, 0, 0])
        cute.copy(
            smem_tiled_copy_SFB,
            cute.filter_zeros(tCsSFB_p[None, (0, 0), 1]),
            cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
        )
        for _mt in cutlass.range_constexpr(2):
            mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
            for _ig in cutlass.range_constexpr(2):
                _nt = 14 + _ig
                mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator)
                cute.gemm(
                    mma_atom,
                    accumulators[None, _mt, _nt],
                    tCrA_1k[None, _mt, 0],
                    tCrB_pp[None, (_ig, 1), 0],
                    accumulators[None, _mt, _nt],
                )
        cute.copy(smem_tiled_copy_A, tCsA_p[None, None, 1], tCrA_1k_cv[None, None, 0])
        cute.copy(
            smem_tiled_copy_SFA,
            cute.filter_zeros(tCsSFA_p[None, None, 1]),
            cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
        )
        for _bg in cutlass.range_constexpr(7):
            _cur_slot = _bg % 2
            _nxt_bg = _bg + 1
            _nxt_slot = _nxt_bg % 2
            cute.copy(
                smem_tiled_copy_B,
                tCsB_p[None, _nxt_bg, 1],
                tCrB_pp_cv[None, _nxt_slot, 0],
            )
            cute.copy(
                smem_tiled_copy_SFB,
                cute.filter_zeros(tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 1]),
                cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
            )
            if cutlass.const_expr(_bg == 6):
                mainloop_pipeline.consumer_release(mainloop_consumer_state)
                mainloop_consumer_state.advance()
            for _mt in cutlass.range_constexpr(2):
                mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                for _ig in cutlass.range_constexpr(2):
                    _nt = _bg * 2 + _ig
                    mma_atom.set(
                        WarpField.SFB, tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator
                    )
                    cute.gemm(
                        mma_atom,
                        accumulators[None, _mt, _nt],
                        tCrA_1k[None, _mt, 0],
                        tCrB_pp[None, (_ig, _cur_slot), 0],
                        accumulators[None, _mt, _nt],
                    )
        for _mt in cutlass.range_constexpr(2):
            mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
            for _ig in cutlass.range_constexpr(2):
                _nt = 14 + _ig
                mma_atom.set(WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator)
                cute.gemm(
                    mma_atom,
                    accumulators[None, _mt, _nt],
                    tCrA_1k[None, _mt, 0],
                    tCrB_pp[None, (_ig, 1), 0],
                    accumulators[None, _mt, _nt],
                )
        return mainloop_consumer_state

    @cute.jit
    def _producer_issue_one_k_tile(
        self,
        k_tile_global: Int32,
        shift: Uint32,
        load_sf: cutlass.Constexpr,
        a0: Uint32,
        a1: Uint32,
        a2: Uint32,
        a3: Uint32,
        b0: Uint32,
        b1: Uint32,
        b2: Uint32,
        b3: Uint32,
        b4: Uint32,
        b5: Uint32,
        b6: Uint32,
        b7: Uint32,
        mainloop_pipeline,
        mainloop_producer_state,
        tma_atom_a,
        tAgA_mkl,
        tAsA,
        tma_atom_b,
        tBgB_nkl,
        tBsB,
        directSFA_mkl,
        directSFB_nkl,
        sfa_base_tile: Int32,
        sfb_base_tile0: Int32,
        sfb_base_tile1: Int32,
        sfb_atom1: Int32,
        sfb_atoms_n: Int32,
        odd_sfb_atoms: cutlass.Constexpr,
        ssfa_base_addr: Int32,
        ssfb_base_addr: Int32,
        lane: Int32,
    ):
        """Issue one K-tile: back-to-back TMA-A + TMA-B before SF loads, 2nd arrive after SF stores."""
        mainloop_pipeline.producer_acquire(mainloop_producer_state)
        cute.arch.fence_view_async_shared()

        stage_idx = mainloop_producer_state.index
        mbar_ptr = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)

        # Issue TMA-A and TMA-B back-to-back immediately so 16 KB TMA-B hides
        # behind SF global loads and SMEM stores!
        cute.copy(
            tma_atom_a,
            tAgA_mkl[(None, k_tile_global)],
            tAsA[(None, stage_idx)],
            tma_bar_ptr=mbar_ptr,
        )
        cute.copy(
            tma_atom_b,
            tBgB_nkl[(None, k_tile_global)],
            tBsB[(None, stage_idx)],
            tma_bar_ptr=mbar_ptr,
        )

        if cutlass.const_expr(load_sf):
            sf_k_tile = k_tile_global >> Int32(1)
            k_atom_off = sf_k_tile * Int32(512)
            a0, a1, a2, a3 = ld_global_v4_u32(
                get_ptr_as_int64(directSFA_mkl, sfa_base_tile + k_atom_off)
            )
            b0, b1, b2, b3 = ld_global_v4_u32(
                get_ptr_as_int64(directSFB_nkl, sfb_base_tile0 + k_atom_off)
            )
            if cutlass.const_expr(odd_sfb_atoms):
                b4 = Uint32(0x7F7F7F7F)
                b5 = Uint32(0x7F7F7F7F)
                b6 = Uint32(0x7F7F7F7F)
                b7 = Uint32(0x7F7F7F7F)
                if sfb_atom1 < sfb_atoms_n:
                    b4, b5, b6, b7 = ld_global_v4_u32(
                        get_ptr_as_int64(directSFB_nkl, sfb_base_tile1 + k_atom_off)
                    )
            else:
                b4, b5, b6, b7 = ld_global_v4_u32(
                    get_ptr_as_int64(directSFB_nkl, sfb_base_tile1 + k_atom_off)
                )

        st_shared_v4_u32(
            ssfa_base_addr
            + stage_idx * Int32(self.SFA_STAGE_STRIDE)
            + lane * Int32(16),
            a0 >> shift,
            a1 >> shift,
            a2 >> shift,
            a3 >> shift,
        )
        sfb_stage_addr = (
            ssfb_base_addr + stage_idx * Int32(self.SFB_STAGE_STRIDE) + lane * Int32(16)
        )
        st_shared_v4_u32(
            sfb_stage_addr,
            b0 >> shift,
            b1 >> shift,
            b2 >> shift,
            b3 >> shift,
        )
        st_shared_v4_u32(
            sfb_stage_addr + Int32(512),
            b4 >> shift,
            b5 >> shift,
            b6 >> shift,
            b7 >> shift,
        )

        # Fence all 32 lanes' SF SMEM writes, sync warp, then emit 2nd mbarrier
        # arrival so consumer never observes TMA completion before SF stores!
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(mbar_ptr)
        mainloop_producer_state.advance()
        return mainloop_producer_state, a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7

    @cute.jit
    def _producer_k_segment_v2(
        self,
        k_start: Int32,
        k_end: Int32,
        mainloop_pipeline,
        mainloop_producer_state,
        tma_atom_a,
        tAgA_mkl,
        tAsA,
        tma_atom_b,
        tBgB_nkl,
        tBsB,
        directSFA_mkl,
        directSFB_nkl,
        sfa_base_tile: Int32,
        sfb_base_tile0: Int32,
        sfb_base_tile1: Int32,
        sfb_atom1: Int32,
        sfb_atoms_n: Int32,
        odd_sfb_atoms: cutlass.Constexpr,
        ssfa_base_addr: Int32,
        ssfb_base_addr: Int32,
        lane: Int32,
    ):
        """Produce ``[k_start, k_end)`` with 50% SF global load reuse across K=128 pairs."""
        z = Uint32(0)
        k_cur = k_start

        # Leading odd k_tile peel (only possible on Stream-K segments with odd k_start)
        if (k_cur & Int32(1)) != Int32(0) and k_cur < k_end:
            mainloop_producer_state, _, _, _, _, _, _, _, _, _, _, _, _ = (
                self._producer_issue_one_k_tile(
                    k_cur,
                    Uint32(16),
                    True,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b,
                    tBgB_nkl,
                    tBsB,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_tile0,
                    sfb_base_tile1,
                    sfb_atom1,
                    sfb_atoms_n,
                    odd_sfb_atoms,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
            )
            k_cur = k_cur + Int32(1)

        # Aligned even/odd K=128 pair loop: loads SF globals ONCE per 2 K-tiles!
        pair_end = k_cur + (((k_end - k_cur) >> Int32(1)) << Int32(1))
        for k_even in range(k_cur, pair_end, 2, unroll=1):
            if cutlass.const_expr(self.tma_first):
                # Wave 32.1 2D: issue TMA-A + TMA-B for BOTH stages of the K=128 pair
                # BEFORE synchronous global SFA/SFB loads (deadlock-free with ab_stage=3)
                # and share a single fence_proxy + sync_warp across the pair!
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                cute.arch.fence_view_async_shared()
                stage0 = mainloop_producer_state.index
                mbar0 = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)
                cute.copy(
                    tma_atom_a,
                    tAgA_mkl[(None, k_even)],
                    tAsA[(None, stage0)],
                    tma_bar_ptr=mbar0,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB_nkl[(None, k_even)],
                    tBsB[(None, stage0)],
                    tma_bar_ptr=mbar0,
                )
                mainloop_producer_state.advance()

                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                cute.arch.fence_view_async_shared()
                stage1 = mainloop_producer_state.index
                mbar1 = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)
                cute.copy(
                    tma_atom_a,
                    tAgA_mkl[(None, k_even + Int32(1))],
                    tAsA[(None, stage1)],
                    tma_bar_ptr=mbar1,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB_nkl[(None, k_even + Int32(1))],
                    tBsB[(None, stage1)],
                    tma_bar_ptr=mbar1,
                )
                mainloop_producer_state.advance()

                sf_k_tile = k_even >> Int32(1)
                k_atom_off = sf_k_tile * Int32(512)
                a0, a1, a2, a3 = ld_global_v4_u32(
                    get_ptr_as_int64(directSFA_mkl, sfa_base_tile + k_atom_off)
                )
                b0, b1, b2, b3 = ld_global_v4_u32(
                    get_ptr_as_int64(directSFB_nkl, sfb_base_tile0 + k_atom_off)
                )
                if cutlass.const_expr(odd_sfb_atoms):
                    b4 = Uint32(0x7F7F7F7F)
                    b5 = Uint32(0x7F7F7F7F)
                    b6 = Uint32(0x7F7F7F7F)
                    b7 = Uint32(0x7F7F7F7F)
                    if sfb_atom1 < sfb_atoms_n:
                        b4, b5, b6, b7 = ld_global_v4_u32(
                            get_ptr_as_int64(directSFB_nkl, sfb_base_tile1 + k_atom_off)
                        )
                else:
                    b4, b5, b6, b7 = ld_global_v4_u32(
                        get_ptr_as_int64(directSFB_nkl, sfb_base_tile1 + k_atom_off)
                    )

                lane16 = lane * Int32(16)
                st_shared_v4_u32(
                    ssfa_base_addr + stage0 * Int32(self.SFA_STAGE_STRIDE) + lane16,
                    a0,
                    a1,
                    a2,
                    a3,
                )
                sfb_stage0 = (
                    ssfb_base_addr + stage0 * Int32(self.SFB_STAGE_STRIDE) + lane16
                )
                st_shared_v4_u32(sfb_stage0, b0, b1, b2, b3)
                st_shared_v4_u32(sfb_stage0 + Int32(512), b4, b5, b6, b7)

                sh16 = Uint32(16)
                st_shared_v4_u32(
                    ssfa_base_addr + stage1 * Int32(self.SFA_STAGE_STRIDE) + lane16,
                    a0 >> sh16,
                    a1 >> sh16,
                    a2 >> sh16,
                    a3 >> sh16,
                )
                sfb_stage1 = (
                    ssfb_base_addr + stage1 * Int32(self.SFB_STAGE_STRIDE) + lane16
                )
                st_shared_v4_u32(
                    sfb_stage1, b0 >> sh16, b1 >> sh16, b2 >> sh16, b3 >> sh16
                )
                st_shared_v4_u32(
                    sfb_stage1 + Int32(512),
                    b4 >> sh16,
                    b5 >> sh16,
                    b6 >> sh16,
                    b7 >> sh16,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mbar0)
                    cute.arch.mbarrier_arrive(mbar1)
            else:
                (
                    mainloop_producer_state,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                ) = self._producer_issue_one_k_tile(
                    k_even,
                    Uint32(0),
                    True,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b,
                    tBgB_nkl,
                    tBsB,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_tile0,
                    sfb_base_tile1,
                    sfb_atom1,
                    sfb_atoms_n,
                    odd_sfb_atoms,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
                # Reuse loaded SF registers shifted >> 16 (zero global SF loads!).
                mainloop_producer_state, _, _, _, _, _, _, _, _, _, _, _, _ = (
                    self._producer_issue_one_k_tile(
                        k_even + Int32(1),
                        Uint32(16),
                        False,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        b2,
                        b3,
                        b4,
                        b5,
                        b6,
                        b7,
                        mainloop_pipeline,
                        mainloop_producer_state,
                        tma_atom_a,
                        tAgA_mkl,
                        tAsA,
                        tma_atom_b,
                        tBgB_nkl,
                        tBsB,
                        directSFA_mkl,
                        directSFB_nkl,
                        sfa_base_tile,
                        sfb_base_tile0,
                        sfb_base_tile1,
                        sfb_atom1,
                        sfb_atoms_n,
                        odd_sfb_atoms,
                        ssfa_base_addr,
                        ssfb_base_addr,
                        lane,
                    )
                )

        # Trailing odd k_tile peel (only possible on Stream-K segments with odd k_end)
        if pair_end < k_end:
            mainloop_producer_state, _, _, _, _, _, _, _, _, _, _, _, _ = (
                self._producer_issue_one_k_tile(
                    pair_end,
                    Uint32(0),
                    True,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b,
                    tBgB_nkl,
                    tBsB,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_tile0,
                    sfb_base_tile1,
                    sfb_atom1,
                    sfb_atoms_n,
                    odd_sfb_atoms,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
            )
        return mainloop_producer_state

    @cute.jit
    def _streamk_reduce_acc(
        self,
        sk_slot: Int32,
        turn_idx: Int32,
        is_last: cutlass.Boolean,
        tidx: Int32,
        accumulators,
        sk_partials,
        sk_locks,
    ):
        """Deterministic turn-ordered FP32 reduction in transient Stream-K scratch.

        Each MMA thread (0..255) owns 128 FP32 accumulators (32 x v4). Storing
        at coalesced stride-256 ``sk_slot * 32768 + v * 1024 + tidx * 4`` gives
        100% coalesced 128-byte transactions with identical register-to-memory
        mapping across all CTAs and self-resetting zero locks on ``is_last``.
        """
        lock_addr = get_ptr_as_int64(sk_locks, Int64(sk_slot))
        slot_base = Int64(sk_slot) * Int64(STREAMK_SLOT_FLOATS) + Int64(tidx) * Int64(4)

        if turn_idx == Int32(0):
            # First turn (guaranteed not is_last when called): store partials & release lock=1.
            for _mt in cutlass.range_constexpr(self.num_m_tiles):
                for _nt in cutlass.range_constexpr(self.num_n_tiles):
                    _v = _mt * self.num_n_tiles + _nt
                    acc4 = accumulators[None, _mt, _nt]
                    st_global_relaxed_gpu_v4_u32(
                        get_ptr_as_int64(sk_partials, slot_base + Int64(_v * 1024)),
                        _f32_as_u32(acc4[0]),
                        _f32_as_u32(acc4[1]),
                        _f32_as_u32(acc4[2]),
                        _f32_as_u32(acc4[3]),
                    )
            self.epilog_sync_barrier.arrive_and_wait()
            if tidx == Int32(0):
                st_global_release_i32(lock_addr, Int32(1))
        else:
            # Wait for preceding turn (0..turn_idx-1) to complete.
            if tidx == Int32(0):
                spin_wait_global_ge_i32(lock_addr, turn_idx)
            self.epilog_sync_barrier.arrive_and_wait()

            # Read L2-coherent partials (bypassing stale L1) and accumulate in FP32.
            for _mt in cutlass.range_constexpr(self.num_m_tiles):
                for _nt in cutlass.range_constexpr(self.num_n_tiles):
                    _v = _mt * self.num_n_tiles + _nt
                    acc4 = accumulators[None, _mt, _nt]
                    p0, p1, p2, p3 = ld_global_cg_v4_u32(
                        get_ptr_as_int64(sk_partials, slot_base + Int64(_v * 1024))
                    )
                    acc4[0] = acc4[0] + u32_as_f32(p0)
                    acc4[1] = acc4[1] + u32_as_f32(p1)
                    acc4[2] = acc4[2] + u32_as_f32(p2)
                    acc4[3] = acc4[3] + u32_as_f32(p3)
                    if not is_last:
                        st_global_relaxed_gpu_v4_u32(
                            get_ptr_as_int64(sk_partials, slot_base + Int64(_v * 1024)),
                            _f32_as_u32(acc4[0]),
                            _f32_as_u32(acc4[1]),
                            _f32_as_u32(acc4[2]),
                            _f32_as_u32(acc4[3]),
                        )
            self.epilog_sync_barrier.arrive_and_wait()
            if tidx == Int32(0):
                if is_last:
                    # Self-reset lock to 0 so repeated launches / CUDA graph replays
                    # leave locks clean on exit.
                    st_global_release_i32(lock_addr, Int32(0))
                else:
                    st_global_release_i32(lock_addr, turn_idx + Int32(1))

    @cute.jit
    def _run_epilogue_tile(
        self,
        tile_m: Int32,
        tile_n: Int32,
        tile_l: Int32,
        tidx: Int32,
        warp_idx: Int32,
        alpha_value: Float32,
        gC_mnl,
        directC_mnl,
        sC,
        sc_base_addr: Int32,
        epi_smem_layout_staged,
        tma_atom_c,
        sepi_for_tma,
        tma_store_pipeline,
        tiled_copy_r2s,
        tRS_rAcc,
        tRS_rD_layout,
        tRS_sD,
        tRS_cEpi,
        quantC_values,
        quantC_scale_rows,
        quantC_scale_mma,
    ):
        """Run BF16 TMA store OR fused quantize_c epilogue for one completed tile."""
        mma_tile_m = self.TILE_M // cute.size(tRS_rAcc, mode=[1])
        mma_tile_n = self.TILE_N // cute.size(tRS_rAcc, mode=[2])
        MmaMPerEpiM = self.epi_tile[0] // mma_tile_m
        MmaNPerEpiN = self.epi_tile[1] // mma_tile_n
        epi_rest_m = self.TILE_M // self.epi_tile[0]  # 2
        epi_rest_n = self.TILE_N // self.epi_tile[1]  # 4

        if cutlass.const_expr(self.quantize_c):
            quant_chunks_per_epi = self.epi_tile[1] // 32  # 2
            quant_epi_rows = self.epi_tile[0]  # 64
            quant_total_tasks = quant_epi_rows * quant_chunks_per_epi  # 128
            quant_subgroups = self.num_mma_warps * 8  # 64
            quant_iters = (
                quant_total_tasks + quant_subgroups - 1
            ) // quant_subgroups  # 2
            quant_lane = Int32(tidx % 4)
            quant_subgroup = Int32(tidx // 4)
            lane_in_warp = Int32(tidx % 32)
            pair_partner_lane = (lane_in_warp & Int32(~7)) + Int32(4)
            local_quant_chunks = Int32(directC_mnl.shape[1] // 32)
            total_quant_chunks = Int32(quantC_values.shape[1] // 32)
            quant_k_tiles = (total_quant_chunks + Int32(3)) // Int32(4)
            saved_sf_lo = cute.make_rmem_tensor((quant_iters,), Uint32)
            # With epi_stage=2 double buffering and an even number of epi sub-tiles,
            # the post-R2S barrier of sub-tile i-1 already orders all warps' reads of
            # buffer (i-2)%2 == i%2 before sub-tile i writes buffer i%2 (and across
            # persistent tiles, tile t iter 7's barrier orders tile t iter 6's reads
            # of buffer 0 before tile t+1 iter 0 writes buffer 0).
            skip_pre_r2s_barrier = (
                self.epi_stage >= 2 and (epi_rest_m * epi_rest_n) % self.epi_stage == 0
            )
            n_aligned_256 = (
                isinstance(directC_mnl.shape[1], int)
                and isinstance(quantC_values.shape[1], int)
                and directC_mnl.shape[1] % self.TILE_N == 0
                and quantC_values.shape[1] % 128 == 0
                and self.oob_tile_skip
            )
            use_qc_coalesce = self.qc_coalesce and n_aligned_256
            lane_in_8 = Int32(tidx % 8)
            is_odd_lane = (lane_in_8 & Int32(1)) != Int32(0)
            saved_fp8_lo = cute.make_rmem_tensor((quant_iters,), Uint32)
            saved_fp8_hi = cute.make_rmem_tensor((quant_iters,), Uint32)
            saved_mma_sf = cute.make_rmem_tensor((2, 3), Uint32)

            for epi_m in cutlass.range_constexpr(epi_rest_m):
                for epi_n in cutlass.range_constexpr(epi_rest_n):
                    tRS_rD_out = cute.make_rmem_tensor(
                        tRS_rD_layout.shape, self.c_dtype
                    )
                    if cutlass.const_expr(self.clamped_relu2_scale > 0.0):
                        cr2_s = Float32(self.clamped_relu2_scale)
                        cr2_inv = Float32(self.clamped_relu2_inv_scale)
                        for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                            for mma_m_in_epi in cutlass.range_constexpr(MmaMPerEpiM):
                                mma_n = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                                mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                                tRS_rD_out_slice = tRS_rD_out[
                                    (None, mma_m_in_epi, mma_n_in_epi)
                                ]
                                tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                                for elem_idx in cutlass.range_constexpr(
                                    cute.size(tRS_rD_out_slice)
                                ):
                                    vx = tRS_rAcc_slice[elem_idx]
                                    if cutlass.const_expr(not self.alpha_is_one):
                                        vx = alpha_value * vx
                                    cl = cr2_s * _tanh_approx_f32(vx * cr2_inv)
                                    rl = fmax_f32(Float32(0.0), cl)
                                    tRS_rD_out_slice[elem_idx] = BFloat16(rl * rl)
                    else:
                        tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
                        for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                            for mma_m_in_epi in cutlass.range_constexpr(MmaMPerEpiM):
                                mma_n = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                                mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                                tRS_rD_slice = tRS_rD[(None, mma_m_in_epi, mma_n_in_epi)]
                                tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                                for elem_idx in cutlass.range_constexpr(
                                    cute.size(tRS_rD_slice)
                                ):
                                    tRS_rD_slice[elem_idx] = tRS_rAcc_slice[elem_idx]

                        acc_vec = tRS_rD.load()
                        if cutlass.const_expr(self.alpha_is_one):
                            acc_vec = acc_vec.to(self.c_dtype)
                        else:
                            acc_vec = (alpha_value * acc_vec).to(self.c_dtype)
                        tRS_rD_out.store(acc_vec)

                    epi_buffer = (epi_m * epi_rest_n + epi_n) % self.epi_stage
                    if cutlass.const_expr(not skip_pre_r2s_barrier):
                        self.epilog_sync_barrier.arrive_and_wait()
                    cute.copy(
                        tiled_copy_r2s,
                        tRS_rD_out,
                        tRS_sD[(None, None, None, epi_buffer)],
                    )
                    self.epilog_sync_barrier.arrive_and_wait()

                    for quant_iter in cutlass.range_constexpr(quant_iters):
                        quant_task = quant_subgroup + Int32(
                            quant_iter * quant_subgroups
                        )
                        quant_row_local = quant_task // Int32(quant_chunks_per_epi)
                        quant_chunk = quant_task - quant_row_local * Int32(
                            quant_chunks_per_epi
                        )
                        quant_global_row = (
                            tile_m * Int32(self.TILE_M)
                            + Int32(epi_m * self.epi_tile[0])
                            + quant_row_local
                        )
                        if cutlass.const_expr(n_aligned_256):
                            quant_valid = quant_global_row < Int32(
                                quantC_values.shape[0]
                            )
                        else:
                            quant_local_n = (
                                tile_n * Int32(self.TILE_N)
                                + Int32(epi_n * self.epi_tile[1])
                                + quant_chunk * Int32(32)
                            )
                            quant_valid = (
                                quant_global_row < Int32(quantC_values.shape[0])
                            ) and (quant_local_n < Int32(directC_mnl.shape[1]))
                        quant_elem0 = quant_chunk * Int32(32) + quant_lane * Int32(8)

                        if cutlass.const_expr(
                            self.c_dtype == cutlass.BFloat16
                            and self.c_layout.is_n_major_c()
                            and epi_smem_layout_staged.inner.num_base >= 4
                            and epi_smem_layout_staged.inner.num_shift >= 0
                        ):
                            quant_byte_off = Int32(
                                cute.crd2idx(
                                    (quant_row_local, quant_elem0, epi_buffer),
                                    epi_smem_layout_staged.outer,
                                )
                            ) << Int32(1)
                            if cutlass.const_expr(
                                epi_smem_layout_staged.inner.num_bits > 0
                            ):
                                quant_sw_mask = Int32(
                                    ((1 << epi_smem_layout_staged.inner.num_bits) - 1)
                                    << epi_smem_layout_staged.inner.num_base
                                )
                                quant_byte_off = quant_byte_off ^ (
                                    (
                                        quant_byte_off
                                        >> Int32(epi_smem_layout_staged.inner.num_shift)
                                    )
                                    & quant_sw_mask
                                )
                            qw0, qw1, qw2, qw3 = ld_shared_v4_u32(
                                sc_base_addr + quant_byte_off
                            )
                            quant_max = bfloat2_hmax_to_f32(
                                bfloat2_hmax2(
                                    bfloat2_hmax2(
                                        bfloat2_habs2(qw0), bfloat2_habs2(qw1)
                                    ),
                                    bfloat2_hmax2(
                                        bfloat2_habs2(qw2), bfloat2_habs2(qw3)
                                    ),
                                )
                            )
                            for quant_shift in cutlass.range_constexpr(2):
                                quant_max = fmax_f32(
                                    quant_max,
                                    cute.arch.shuffle_sync_bfly(
                                        quant_max, offset=1 << quant_shift
                                    ),
                                )
                            _, quant_scale_byte = pow2_ceil_ue8m0(
                                quant_max * Float32(1.0 / FLOAT8_E4M3_MAX)
                            )
                            if quant_max == Float32(0.0):
                                quant_scale_byte = Uint32(127)
                            quant_inv_scale = ue8m0_to_output_scale(quant_scale_byte)
                            q_s0, q_s1 = bfloat2_to_float2_scaled(qw0, quant_inv_scale)
                            q_s2, q_s3 = bfloat2_to_float2_scaled(qw1, quant_inv_scale)
                            q_s4, q_s5 = bfloat2_to_float2_scaled(qw2, quant_inv_scale)
                            q_s6, q_s7 = bfloat2_to_float2_scaled(qw3, quant_inv_scale)
                            quant_payload_lo = cvt_f32x4_to_e4m3x4(
                                q_s0, q_s1, q_s2, q_s3
                            )
                            quant_payload_hi = cvt_f32x4_to_e4m3x4(
                                q_s4, q_s5, q_s6, q_s7
                            )
                        else:
                            qv = cute.make_rmem_tensor((8,), Float32)
                            for qi in cutlass.range_constexpr(8):
                                qv[qi] = Float32(
                                    sC[
                                        (
                                            quant_row_local,
                                            quant_elem0 + Int32(qi),
                                            epi_buffer,
                                        )
                                    ]
                                )
                            quant_max = fabs_f32(qv[0])
                            for qi in cutlass.range_constexpr(1, 8):
                                quant_max = fmax_f32(quant_max, fabs_f32(qv[qi]))
                            for quant_shift in cutlass.range_constexpr(2):
                                quant_max = fmax_f32(
                                    quant_max,
                                    cute.arch.shuffle_sync_bfly(
                                        quant_max, offset=1 << quant_shift
                                    ),
                                )
                            _, quant_scale_byte = pow2_ceil_ue8m0(
                                quant_max * Float32(1.0 / FLOAT8_E4M3_MAX)
                            )
                            if quant_max == Float32(0.0):
                                quant_scale_byte = Uint32(127)
                            quant_inv_scale = ue8m0_to_output_scale(quant_scale_byte)
                            quant_payload_lo = cvt_f32x4_to_e4m3x4(
                                qv[0] * quant_inv_scale,
                                qv[1] * quant_inv_scale,
                                qv[2] * quant_inv_scale,
                                qv[3] * quant_inv_scale,
                            )
                            quant_payload_hi = cvt_f32x4_to_e4m3x4(
                                qv[4] * quant_inv_scale,
                                qv[5] * quant_inv_scale,
                                qv[6] * quant_inv_scale,
                                qv[7] * quant_inv_scale,
                            )

                        quant_local_chunk = (
                            tile_n * Int32(self.TILE_N // 32)
                            + Int32(epi_n * quant_chunks_per_epi)
                            + quant_chunk
                        )
                        quant_global_chunk = (
                            tile_l * local_quant_chunks + quant_local_chunk
                        )
                        if cutlass.const_expr(use_qc_coalesce):
                            if cutlass.const_expr(epi_n % 2 == 0):
                                saved_fp8_lo[quant_iter] = quant_payload_lo
                                saved_fp8_hi[quant_iter] = quant_payload_hi
                            else:
                                e_lo = saved_fp8_lo[quant_iter]
                                e_hi = saved_fp8_hi[quant_iter]
                                send_lo = e_lo if is_odd_lane else quant_payload_lo
                                send_hi = e_hi if is_odd_lane else quant_payload_hi
                                peer_lo = cute.arch.shuffle_sync_bfly(send_lo, offset=1)
                                peer_hi = cute.arch.shuffle_sync_bfly(send_hi, offset=1)
                                w0 = peer_lo if is_odd_lane else e_lo
                                w1 = peer_hi if is_odd_lane else e_hi
                                w2 = quant_payload_lo if is_odd_lane else peer_lo
                                w3 = quant_payload_hi if is_odd_lane else peer_hi
                                col_base128 = (
                                    tile_l * Int32(directC_mnl.shape[1])
                                    + tile_n * Int32(self.TILE_N)
                                    + Int32((epi_n // 2) * 128)
                                )
                                coalesced_col = (
                                    col_base128
                                    + ((lane_in_8 & Int32(1)) << Int32(6))
                                    + ((lane_in_8 >> Int32(1)) << Int32(4))
                                )
                                if quant_valid:
                                    st_global_cs_v4_u32(
                                        get_ptr_as_int64(
                                            quantC_values,
                                            Int64(quant_global_row)
                                            * Int64(quantC_values.shape[1])
                                            + Int64(coalesced_col),
                                        ),
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                    )
                        else:
                            quant_payload = (
                                Uint64(quant_payload_hi) << Uint64(32)
                            ) | Uint64(quant_payload_lo)
                            quant_global_col = quant_global_chunk * Int32(
                                32
                            ) + quant_lane * Int32(8)
                            if quant_valid:
                                st_global_u64(
                                    get_ptr_as_int64(
                                        quantC_values,
                                        Int64(quant_global_row)
                                        * Int64(quantC_values.shape[1])
                                        + Int64(quant_global_col),
                                    ),
                                    quant_payload,
                                )

                        # Warp-uniform pair gather of 2 chunk scales (chunk 0 & chunk 1 of epi_n).
                        sb_even = quant_scale_byte & Uint32(0xFF)
                        sb_odd = cute.arch.shuffle_sync(sb_even, pair_partner_lane)
                        sf_pair16 = sb_even | (sb_odd << Uint32(8))
                        if cutlass.const_expr(epi_n % 2 == 0):
                            saved_sf_lo[quant_iter] = sf_pair16
                        else:
                            packed_sf32 = saved_sf_lo[quant_iter] | (
                                sf_pair16 << Uint32(16)
                            )
                            local_chunk_base4 = quant_local_chunk - Int32(2)
                            chunk_base4 = quant_global_chunk - Int32(2)
                            if (quant_lane == Int32(0)) and (
                                (quant_subgroup & Int32(1)) == Int32(0)
                            ):
                                row_in_bounds = quant_global_row < Int32(
                                    quantC_values.shape[0]
                                )
                                mma_sf32 = (
                                    packed_sf32 if row_in_bounds else Uint32(0x7F7F7F7F)
                                )
                                if cutlass.const_expr(n_aligned_256):
                                    if cutlass.const_expr(
                                        self.quantize_c_write_scale_rows
                                    ):
                                        if row_in_bounds:
                                            st_global_u32(
                                                get_ptr_as_int64(
                                                    quantC_scale_rows,
                                                    Int64(quant_global_row)
                                                    * Int64(total_quant_chunks)
                                                    + Int64(chunk_base4),
                                                ),
                                                packed_sf32,
                                            )
                                    if cutlass.const_expr(use_qc_coalesce):
                                        _k_half = epi_n // 2
                                        _quad_idx = epi_m * 2 + quant_iter
                                        if cutlass.const_expr(_quad_idx < 3):
                                            saved_mma_sf[_k_half, _quad_idx] = mma_sf32
                                        else:
                                            r32 = quant_subgroup >> Int32(1)
                                            mma_off_v4 = (
                                                Int64(tile_m)
                                                * Int64(quant_k_tiles * Int32(512))
                                                + Int64(chunk_base4 // Int32(4))
                                                * Int64(512)
                                                + Int64(r32) * Int64(16)
                                            )
                                            st_global_cs_v4_u32(
                                                get_ptr_as_int64(
                                                    quantC_scale_mma, mma_off_v4
                                                ),
                                                saved_mma_sf[_k_half, 0],
                                                saved_mma_sf[_k_half, 1],
                                                saved_mma_sf[_k_half, 2],
                                                mma_sf32,
                                            )
                                    else:
                                        mma_off = (
                                            Int64(quant_global_row // Int32(128))
                                            * Int64(quant_k_tiles * Int32(512))
                                            + Int64(chunk_base4 // Int32(4))
                                            * Int64(512)
                                            + Int64(quant_global_row % Int32(32))
                                            * Int64(16)
                                            + Int64(
                                                (quant_global_row // Int32(32))
                                                % Int32(4)
                                            )
                                            * Int64(4)
                                        )
                                        st_global_u32(
                                            get_ptr_as_int64(quantC_scale_mma, mma_off),
                                            mma_sf32,
                                        )
                                else:
                                    if (
                                        (
                                            local_chunk_base4 + Int32(3)
                                            < local_quant_chunks
                                        )
                                        and (chunk_base4 & Int32(3)) == Int32(0)
                                        and (
                                            chunk_base4 + Int32(3) < total_quant_chunks
                                        )
                                    ):
                                        if cutlass.const_expr(
                                            self.quantize_c_write_scale_rows
                                        ):
                                            if row_in_bounds:
                                                if (
                                                    total_quant_chunks & Int32(3)
                                                ) == Int32(0):
                                                    st_global_u32(
                                                        get_ptr_as_int64(
                                                            quantC_scale_rows,
                                                            Int64(quant_global_row)
                                                            * Int64(total_quant_chunks)
                                                            + Int64(chunk_base4),
                                                        ),
                                                        packed_sf32,
                                                    )
                                                else:
                                                    for bi in cutlass.range_constexpr(
                                                        4
                                                    ):
                                                        st_global_u8(
                                                            get_ptr_as_int64(
                                                                quantC_scale_rows,
                                                                Int64(quant_global_row)
                                                                * Int64(
                                                                    total_quant_chunks
                                                                )
                                                                + Int64(
                                                                    chunk_base4
                                                                    + Int32(bi)
                                                                ),
                                                            ),
                                                            Uint8(
                                                                (
                                                                    packed_sf32
                                                                    >> Uint32(bi * 8)
                                                                )
                                                                & Uint32(0xFF)
                                                            ),
                                                        )
                                        mma_off = (
                                            Int64(quant_global_row // Int32(128))
                                            * Int64(quant_k_tiles * Int32(512))
                                            + Int64(chunk_base4 // Int32(4))
                                            * Int64(512)
                                            + Int64(quant_global_row % Int32(32))
                                            * Int64(16)
                                            + Int64(
                                                (quant_global_row // Int32(32))
                                                % Int32(4)
                                            )
                                            * Int64(4)
                                        )
                                        st_global_u32(
                                            get_ptr_as_int64(quantC_scale_mma, mma_off),
                                            mma_sf32,
                                        )
                                    else:
                                        # Partial tail (< 4 chunks remaining) or unaligned batch
                                        # boundary fallback byte stores, strictly bounded to the
                                        # current batch's local N-chunks so L > 1, N % 256 != 0
                                        # never overwrites batch tile_l + 1.
                                        for bi in cutlass.range_constexpr(4):
                                            local_c_idx = local_chunk_base4 + Int32(bi)
                                            c_idx = chunk_base4 + Int32(bi)
                                            if (
                                                local_c_idx < local_quant_chunks
                                                and c_idx < total_quant_chunks
                                            ):
                                                sb_i = Uint8(
                                                    (mma_sf32 >> Uint32(bi * 8))
                                                    & Uint32(0xFF)
                                                )
                                                if cutlass.const_expr(
                                                    self.quantize_c_write_scale_rows
                                                ):
                                                    if row_in_bounds:
                                                        st_global_u8(
                                                            get_ptr_as_int64(
                                                                quantC_scale_rows,
                                                                Int64(quant_global_row)
                                                                * Int64(
                                                                    total_quant_chunks
                                                                )
                                                                + Int64(c_idx),
                                                            ),
                                                            sb_i,
                                                        )
                                                mma_off_b = (
                                                    Int64(
                                                        quant_global_row // Int32(128)
                                                    )
                                                    * Int64(quant_k_tiles * Int32(512))
                                                    + Int64(c_idx // Int32(4))
                                                    * Int64(512)
                                                    + Int64(
                                                        quant_global_row % Int32(32)
                                                    )
                                                    * Int64(16)
                                                    + Int64(
                                                        (quant_global_row // Int32(32))
                                                        % Int32(4)
                                                    )
                                                    * Int64(4)
                                                    + Int64(c_idx % Int32(4))
                                                )
                                                st_global_u8(
                                                    get_ptr_as_int64(
                                                        quantC_scale_mma, mma_off_b
                                                    ),
                                                    sb_i,
                                                )
            return

        # Standard BF16/FP16 double-buffered sub-tiled TMA store epilogue
        c_bytes = (
            Int64(directC_mnl.shape[0])
            * Int64(directC_mnl.shape[1])
            * Int64(directC_mnl.shape[2])
            * Int64(2)
        )
        c_store_policy = Int64(create_l2_evict_normal_policy())
        if c_bytes >= Int64(_EVICT_C_THRESHOLD_BYTES):
            c_store_policy = Int64(create_l2_evict_first_policy())

        gC_mnl_slice = gC_mnl[(None, None, tile_m, tile_n, tile_l)]
        tcgc_for_tma = cute.zipped_divide(gC_mnl_slice, self.epi_tile)
        bSG_sD, bSG_gD = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            sepi_for_tma,
            tcgc_for_tma,
        )
        for epi_m in cutlass.range_constexpr(epi_rest_m):
            for epi_n in cutlass.range_constexpr(epi_rest_n):
                tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
                if cutlass.const_expr(self.use_row_scale):
                    rs_m_limit = Int32(directC_mnl.shape[0])
                    rs_row_base = tile_m * Int32(self.TILE_M) + Int32(epi_m * self.epi_tile[0])
                for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                    for mma_m_in_epi in cutlass.range_constexpr(MmaMPerEpiM):
                        mma_n = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                        mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                        tRS_rD_slice = tRS_rD[(None, mma_m_in_epi, mma_n_in_epi)]
                        tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                        for elem_idx in cutlass.range_constexpr(
                            cute.size(tRS_rD_slice)
                        ):
                            if cutlass.const_expr(self.use_row_scale):
                                rs_gr = rs_row_base + Int32(
                                    tRS_cEpi[(elem_idx, mma_m_in_epi, mma_n_in_epi)][0]
                                )
                                rs_v = Float32(1.0)
                                if rs_gr < rs_m_limit:
                                    rs_v = Float32(quantC_values[rs_gr])
                                tRS_rD_slice[elem_idx] = tRS_rAcc_slice[elem_idx] * rs_v
                            else:
                                tRS_rD_slice[elem_idx] = tRS_rAcc_slice[elem_idx]

                tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
                acc_vec = tRS_rD.load()
                if cutlass.const_expr(self.alpha_is_one):
                    acc_vec = acc_vec.to(self.c_dtype)
                else:
                    acc_vec = (alpha_value * acc_vec).to(self.c_dtype)
                tRS_rD_out.store(acc_vec)

                epi_buffer = (epi_m * epi_rest_n + epi_n) % self.epi_stage
                # Acquire sC[epi_buffer] before r2s (after FP32->BF16 conversion)
                # rather than after commit so final TMA stores overlap the next
                # persistent tile's K-loop and FP32->BF16 conversion overlaps the
                # previous sub-tile's TMA store. The barrier ensures all 8 warps
                # observe warp 0's cp.async.bulk.wait_group before r2s.
                if warp_idx == Int32(0):
                    tma_store_pipeline.producer_acquire()
                self.epilog_sync_barrier.arrive_and_wait()
                cute.copy(
                    tiled_copy_r2s,
                    tRS_rD_out,
                    tRS_sD[(None, None, None, epi_buffer)],
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                self.epilog_sync_barrier.arrive_and_wait()
                if warp_idx == Int32(0):
                    cute.copy(
                        tma_atom_c,
                        bSG_sD[(None, epi_buffer)],
                        bSG_gD[(None, (epi_m, epi_n))],
                        cache_policy=c_store_policy,
                    )
                    tma_store_pipeline.producer_commit()

    # -----------------------------------------------------------------------
    # Wave 32 288-thread v1.5 + Tail-Wave Stream-K + quantize_c Kernel
    # -----------------------------------------------------------------------

    @cute.kernel
    def kernel_v15(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        directB_nkl: cute.Tensor,
        directSFA_mkl: cute.Tensor,
        directSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        directC_mnl: cute.Tensor,
        quantC_values: cute.Tensor,
        quantC_scale_rows: cute.Tensor,
        quantC_scale_mma: cute.Tensor,
        sk_partials: cute.Tensor,
        sk_locks: cute.Tensor,
        sk_active: Int32,
        group_n: Int32,
        tiled_mma: cute.TiledMma,
        mma_atom: cute.MmaAtom,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_smem_layout_staged: cute.ComposedLayout,
        alpha: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(not self.quantize_c):
                cpasync.prefetch_descriptor(tma_atom_c)

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.b_dtype, b_smem_layout)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        # Arrive count = 2: 1st arrival via arrive_and_expect_tx before back-to-back
        # TMA-A + TMA-B, 2nd arrival after SF loads/stores + fence_proxy + sync_warp.
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 2
        )
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_mma_warps,
        )
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=mainloop_pipeline_producer_group,
            consumer_group=mainloop_pipeline_consumer_group,
            tx_count=tma_copy_bytes,
            barrier_storage=mainloop_pipeline_array_ptr,
            cta_layout_vmnk=cta_layout_vmnk,
        )

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(
            epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
        )
        ssfa_base_addr = shared_ptr_to_u32(storage.sSFA.data_ptr())
        ssfb_base_addr = shared_ptr_to_u32(storage.sSFB.data_ptr())

        gA_mkl = cute.local_tile(mA_mkl, (self.TILE_M, self.TILE_K), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, (self.TILE_N, self.TILE_K), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, (self.TILE_M, self.TILE_N), (None, None, None))

        thr_mma = tiled_mma.get_slice(tidx)

        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            Int32(0),
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            Int32(0),
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA_full_template = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrA_1k = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrA_full_template.shape[0], tCrA_full_template.shape[1], 1),
                stride=(tCrA_full_template.stride[0], tCrA_full_template.stride[1], 0),
            ),
            self.a_dtype,
        )
        tCrB_full_template = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        b_slots = 2 if self.b_pingpong else 1
        tCrB_pp = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrB_full_template.shape[0], (2, b_slots), 1),
                stride=(
                    tCrB_full_template.stride[0],
                    (
                        cute.size(tCrB_full_template.shape[0]),
                        cute.size(tCrB_full_template.shape[0]) * 2
                        if b_slots > 1
                        else 0,
                    ),
                    0,
                ),
            ),
            self.b_dtype,
        )

        tCrSFA_full = sm120_utils.partition_fragment_SFA(
            sSFA[None, None, 0], thr_mma, tidx
        )
        tCrSFA_1k = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrSFA_full.shape[0], tCrSFA_full.shape[1], 1),
                stride=(tCrSFA_full.stride[0], tCrSFA_full.stride[1], 0),
            ),
            self.sf_dtype,
        )
        tCrSFB_full = sm120_utils.partition_fragment_SFB(
            sSFB[None, None, 0], thr_mma, tidx
        )
        b_slots = 2 if self.b_pingpong else 1
        tCrSFB_pp = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrSFB_full.shape[0], (2, b_slots), 1),
                stride=(tCrSFB_full.stride[0], (1, 2 if b_slots > 1 else 0), 0),
            ),
            self.sf_dtype,
        )

        acc_shape = thr_mma.partition_shape_C((self.TILE_M, self.TILE_N))
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        cute.arch.sync_threads()

        # Hybrid DP + Tail-Wave Stream-K schedule parameters (K=128 pair granularity)
        k_tile_cnt = Int32(cute.size(gA_mkl, mode=[3]))
        k_pair_cnt = k_tile_cnt >> Int32(1)
        bid, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        tiles_m = (Int32(directC_mnl.shape[0]) + Int32(self.TILE_M - 1)) // Int32(
            self.TILE_M
        )
        tiles_n = Int32((directB_nkl.shape[0] + self.TILE_N - 1) // self.TILE_N)
        tiles_l = Int32(directC_mnl.shape[2])
        total_tiles = tiles_m * tiles_n * tiles_l
        rem_tiles = Int32(0)
        dp_tiles = total_tiles
        if cutlass.const_expr(self.use_streamk_codegen):
            if sk_active > Int32(0):
                rem_tiles = sk_active
                dp_tiles = total_tiles - rem_tiles

        u_start = Int32(0)
        u_end = Int32(0)
        sk_base = Int32(0)
        sk_extra = Int32(0)
        sk_big_units = Int32(0)
        if cutlass.const_expr(self.use_streamk_codegen):
            if sk_active > Int32(0):
                total_sk_units = rem_tiles * k_pair_cnt
                sk_base = total_sk_units // grid_x
                sk_extra = total_sk_units - sk_base * grid_x
                sk_big_units = sk_extra * (sk_base + Int32(1))
                if bid < sk_extra:
                    u_start = bid * (sk_base + Int32(1))
                    u_end = u_start + (sk_base + Int32(1))
                else:
                    u_start = sk_big_units + (bid - sk_extra) * sk_base
                    u_end = u_start + sk_base

        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        alpha_value = alpha[0].to(cutlass.Float32)

        if warp_idx < Int32(self.num_mma_warps):
            cute.arch.setmaxregister_increase(self.mma_register_requirement)

            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4),
                self.a_dtype,
            )
            atom_copy_ldmatrix_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                self.b_dtype,
            )
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)

            atom_copy_SF = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.sf_dtype
            )
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            thr_copy_A = smem_tiled_copy_A.get_slice(tidx)
            thr_copy_B = smem_tiled_copy_B.get_slice(tidx)
            thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx)

            tCsA_cv = thr_copy_A.partition_S(sA)
            tCrA_1k_cv = thr_copy_A.retile(tCrA_1k)
            tCsB_cv = thr_copy_B.partition_S(sB)
            tCrB_pp_cv = thr_copy_B.retile(tCrB_pp)
            tCsSFA_cv = thr_copy_SFA.partition_S(sSFA)
            tCrSFA_1k_cv = thr_copy_SFA.retile(tCrSFA_1k)
            tCsSFB_cv = thr_copy_SFB.partition_S(sSFB)
            tCrSFB_pp_cv = thr_copy_SFB.retile(tCrSFB_pp)

            # Epilogue copy setup (hoisted outside persistent tile loop)
            copy_atom_r2s = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.c_dtype
            )
            copy_atom_C = cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 2),
                self.c_dtype,
            )
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])
            cEpi_id = cute.make_identity_tensor((self.epi_tile[0], self.epi_tile[1]))
            tRS_cEpi = thr_copy_r2s.partition_S(cEpi_id)
            sepi_for_tma = cute.group_modes(sC, 0, 2)

            tma_store_pipeline = None
            if cutlass.const_expr(not self.quantize_c):
                tma_store_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.num_mma_warps * self.num_threads_per_warp,
                )
                tma_store_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.epi_stage,
                    producer_group=tma_store_producer_group,
                )

            # Unified DP + Tail-Wave Stream-K consumer loop (single K-loop + single
            # epilogue body keeps 288t register usage strictly <= 168 with 0 B stack).
            safe_sk_base = sk_base
            if safe_sk_base <= Int32(0):
                safe_sk_base = Int32(1)
            work_dp_idx = bid
            work_sk_end = u_end
            while (work_dp_idx < dp_tiles) or (work_sk_end > u_start):
                is_sk_seg = work_dp_idx >= dp_tiles
                linear_idx = Int32(0)
                if cutlass.const_expr(
                    self.fix_241_klen and self.atom_shape_241 and not self.use_streamk
                ):
                    # Wave 32.1 2A: sk_active is a runtime .param Int32 guaranteed == 0
                    # when use_streamk=False; adding it prevents LLVM/ptxas from
                    # constant-folding k_len in _consumer_k_segment_v2 (fixes 0.60x cliff).
                    k_len = k_tile_cnt + sk_active
                else:
                    k_len = k_tile_cnt
                sk_slot_r = Int32(0)
                is_first = cutlass.Boolean(True)
                is_last = cutlass.Boolean(True)
                if not is_sk_seg:
                    linear_idx = work_dp_idx
                    work_dp_idx = work_dp_idx + grid_x
                else:
                    # Reverse segment order: execute head/turn-0 segments FIRST in parallel
                    # across all 188 SMs so no CTA blocks on a downstream CTA's tail segment!
                    sk_slot_r = (work_sk_end - Int32(1)) // k_pair_cnt
                    tile_u_start = sk_slot_r * k_pair_cnt
                    tile_u_end = tile_u_start + k_pair_cnt
                    seg_u_start = u_start
                    if tile_u_start > seg_u_start:
                        seg_u_start = tile_u_start
                    k_len = (work_sk_end - seg_u_start) << Int32(1)
                    linear_idx = dp_tiles + sk_slot_r
                    is_first = seg_u_start == tile_u_start
                    is_last = work_sk_end == tile_u_end
                    work_sk_end = seg_u_start

                accumulators.fill(0.0)
                if cutlass.const_expr(self.atom_shape_241):
                    mainloop_consumer_state = self._consumer_k_segment_v2(
                        k_len,
                        mainloop_pipeline,
                        mainloop_consumer_state,
                        tCsA_cv,
                        tCrA_1k_cv,
                        tCrA_1k,
                        tCsB_cv,
                        tCrB_pp_cv,
                        tCrB_pp,
                        tCsSFA_cv,
                        tCrSFA_1k_cv,
                        tCrSFA_1k,
                        tCsSFB_cv,
                        tCrSFB_pp_cv,
                        tCrSFB_pp,
                        smem_tiled_copy_A,
                        smem_tiled_copy_B,
                        smem_tiled_copy_SFA,
                        smem_tiled_copy_SFB,
                        mma_atom,
                        accumulators,
                    )
                else:
                    mainloop_consumer_state = self._consumer_k_segment_v1(
                        k_len,
                        mainloop_pipeline,
                        mainloop_consumer_state,
                        tCsA_cv,
                        tCrA_1k_cv,
                        tCrA_1k,
                        tCsB_cv,
                        tCrB_pp_cv,
                        tCrB_pp,
                        tCsSFA_cv,
                        tCrSFA_1k_cv,
                        tCrSFA_1k,
                        tCsSFB_cv,
                        tCrSFB_pp_cv,
                        tCrSFB_pp,
                        smem_tiled_copy_A,
                        smem_tiled_copy_B,
                        smem_tiled_copy_SFA,
                        smem_tiled_copy_SFB,
                        mma_atom,
                        accumulators,
                    )

                run_epilogue = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_streamk_codegen):
                    if is_sk_seg:
                        if not (is_first and is_last):
                            tile_u_start_r = sk_slot_r * k_pair_cnt
                            first_bid = Int32(0)
                            if tile_u_start_r < sk_big_units:
                                first_bid = tile_u_start_r // (sk_base + Int32(1))
                            else:
                                first_bid = (
                                    sk_extra
                                    + (tile_u_start_r - sk_big_units) // safe_sk_base
                                )
                            turn_idx = bid - first_bid
                            self._streamk_reduce_acc(
                                sk_slot_r,
                                turn_idx,
                                is_last,
                                tidx,
                                accumulators,
                                sk_partials,
                                sk_locks,
                            )
                            run_epilogue = is_last

                if run_epilogue:
                    tile_m, tile_n, tile_l = _decode_strip_tile(
                        linear_idx, tiles_m, tiles_n, group_n
                    )
                    self._run_epilogue_tile(
                        tile_m,
                        tile_n,
                        tile_l,
                        tidx,
                        warp_idx,
                        alpha_value,
                        gC_mnl,
                        directC_mnl,
                        sC,
                        shared_ptr_to_u32(sC.iterator),
                        epi_smem_layout_staged,
                        tma_atom_c,
                        sepi_for_tma,
                        tma_store_pipeline,
                        tiled_copy_r2s,
                        tRS_rAcc,
                        tRS_rD_layout,
                        tRS_sD,
                        tRS_cEpi,
                        quantC_values,
                        quantC_scale_rows,
                        quantC_scale_mma,
                    )

            # Hoisted outside tile loop so next tile TMA loads overlap prior tile TMA store!
            if cutlass.const_expr(not self.quantize_c):
                tma_store_pipeline.producer_tail()

        elif warp_idx == Int32(self.tma_load_warp_id):
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            lane = Int32(tidx % self.num_threads_per_warp)
            sf_k_tiles = (k_tile_cnt + Int32(1)) // Int32(2)
            sfa_l_stride = tiles_m * sf_k_tiles * Int32(512)
            sfb_atoms_n = Int32((directB_nkl.shape[0] + 127) // 128)
            sfb_l_stride = sfb_atoms_n * sf_k_tiles * Int32(512)
            odd_sfb_atoms = ((directB_nkl.shape[0] + 127) // 128) % 2 != 0

            # Phase 1: Full-wave DP tiles (0 sync overhead)
            linear_idx = bid
            while linear_idx < dp_tiles:
                tile_m, tile_n, tile_l = _decode_strip_tile(
                    linear_idx, tiles_m, tiles_n, group_n
                )
                tAgA_mkl = tAgA[(None, tile_m, None, tile_l)]
                tBgB_nkl = tBgB[(None, tile_n, None, tile_l)]
                sfa_base_tile = (
                    tile_l * sfa_l_stride
                    + tile_m * sf_k_tiles * Int32(512)
                    + lane * Int32(16)
                )
                sfb_atom0 = tile_n * Int32(2)
                sfb_atom1 = sfb_atom0 + Int32(1)
                sfb_base_tile0 = (
                    tile_l * sfb_l_stride
                    + sfb_atom0 * sf_k_tiles * Int32(512)
                    + lane * Int32(16)
                )
                sfb_base_tile1 = sfb_base_tile0 + sf_k_tiles * Int32(512)
                mainloop_producer_state = self._producer_k_segment_v2(
                    Int32(0),
                    k_tile_cnt,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b,
                    tBgB_nkl,
                    tBsB,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_tile0,
                    sfb_base_tile1,
                    sfb_atom1,
                    sfb_atoms_n,
                    odd_sfb_atoms,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
                linear_idx = linear_idx + grid_x

            # Phase 2: Partial tail-wave Stream-K segments (reverse order matching consumer!)
            if cutlass.const_expr(self.use_streamk_codegen):
                cur_u_end = u_end
                while cur_u_end > u_start:
                    sk_slot = (cur_u_end - Int32(1)) // k_pair_cnt
                    tile_u_start = sk_slot * k_pair_cnt
                    seg_u_start = u_start
                    if tile_u_start > seg_u_start:
                        seg_u_start = tile_u_start
                    k_start = (seg_u_start - tile_u_start) << Int32(1)
                    k_end = (cur_u_end - tile_u_start) << Int32(1)

                    tile_m, tile_n, tile_l = _decode_strip_tile(
                        dp_tiles + sk_slot, tiles_m, tiles_n, group_n
                    )
                    tAgA_mkl = tAgA[(None, tile_m, None, tile_l)]
                    tBgB_nkl = tBgB[(None, tile_n, None, tile_l)]
                    sfa_base_tile = (
                        tile_l * sfa_l_stride
                        + tile_m * sf_k_tiles * Int32(512)
                        + lane * Int32(16)
                    )
                    sfb_atom0 = tile_n * Int32(2)
                    sfb_atom1 = sfb_atom0 + Int32(1)
                    sfb_base_tile0 = (
                        tile_l * sfb_l_stride
                        + sfb_atom0 * sf_k_tiles * Int32(512)
                        + lane * Int32(16)
                    )
                    sfb_base_tile1 = sfb_base_tile0 + sf_k_tiles * Int32(512)
                    mainloop_producer_state = self._producer_k_segment_v2(
                        k_start,
                        k_end,
                        mainloop_pipeline,
                        mainloop_producer_state,
                        tma_atom_a,
                        tAgA_mkl,
                        tAsA,
                        tma_atom_b,
                        tBgB_nkl,
                        tBsB,
                        directSFA_mkl,
                        directSFB_nkl,
                        sfa_base_tile,
                        sfb_base_tile0,
                        sfb_base_tile1,
                        sfb_atom1,
                        sfb_atoms_n,
                        odd_sfb_atoms,
                        ssfa_base_addr,
                        ssfb_base_addr,
                        lane,
                    )
                    cur_u_end = seg_u_start

            mainloop_pipeline.producer_tail(mainloop_producer_state)
        return


class Prefill128x256SwiGLUQuantKernel(Prefill128x256Mxfp8Kernel):
    """288-thread v1.5 + Stream-K fused ``sh_up + SwiGLU + MXFP8Quant`` (zero weight repacking).

    Loads gate ``B[n_pair*128 : (n_pair+1)*128]`` into ``sB[0:128]`` and up
    ``B[N_half + n_pair*128 : N_half + (n_pair+1)*128]`` into ``sB[128:256]``
    using dual 128-col TMA-B transfers. Both ``atom_shape=(4, 2, 1)`` (default)
    and ``atom_shape=(2, 4, 1)`` (1-slot B) place gate (``epi_n 0..1``) and up
    (``epi_n 2..3``) on the EXACT SAME thread and register index, so SwiGLU
    executes directly in registers with exact BF16 intermediate parity matching
    standalone ``sh_up -> SwiGLUMXFP8RowsQuant``, then stages the 128-col BF16
    result into ``sC`` and writes FP8 E4M3 values (``st.global.u64``) + packed
    4-chunk ``scale_mma`` (``st.global.u32``).
    """

    def __init__(
        self,
        sf_vec_size: int = 32,
        alpha_is_one: bool = True,
        swizzle_cap: int = 16,
        atom_shape_241: bool = False,
        use_streamk: bool = True,
        use_pdl: Optional[bool] = None,
        quantize_c_write_scale_rows: bool = False,
        swiglu_limit: Optional[float] = None,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
        clamp_after_silu: bool = False,
        round_silu: bool = False,
    ):
        super().__init__(
            sf_vec_size=sf_vec_size,
            alpha_is_one=alpha_is_one,
            swizzle_cap=swizzle_cap,
            atom_shape_241=atom_shape_241,
            use_streamk=use_streamk,
            use_pdl=use_pdl,
            quantize_c=True,
            quantize_c_write_scale_rows=quantize_c_write_scale_rows,
        )
        self._has_limit = swiglu_limit is not None
        self._limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self._swiglu_alpha = float(swiglu_alpha)
        self._swiglu_beta = float(swiglu_beta)
        self._clamp_after_silu = bool(clamp_after_silu)
        self._round_silu = bool(round_silu)

    @cute.jit
    def _swiglu_exact_prod_f32(self, gate: Float32, up: Float32) -> Float32:
        """Compute exact SwiGLU pre-output FP32 product with const_expr alpha/beta guards."""
        gate_bf = Float32(BFloat16(gate))
        up_bf = Float32(BFloat16(up))
        if cutlass.const_expr(self._has_limit):
            if cutlass.const_expr(not self._clamp_after_silu):
                if gate_bf > Float32(self._limit):
                    gate_bf = Float32(self._limit)
            if up_bf > Float32(self._limit):
                up_bf = Float32(self._limit)
            if up_bf < Float32(-self._limit):
                up_bf = Float32(-self._limit)
        if cutlass.const_expr(self._swiglu_alpha == 1.0):
            neg_scaled_gate = -gate_bf
        else:
            neg_scaled_gate = -(Float32(self._swiglu_alpha) * gate_bf)
        sig = Float32(1.0) / (
            Float32(1.0) + cute.math.exp(neg_scaled_gate, fastmath=True)
        )
        activated = gate_bf * sig
        if cutlass.const_expr(self._has_limit and self._clamp_after_silu):
            if activated > Float32(self._limit):
                activated = Float32(self._limit)
        if cutlass.const_expr(self._round_silu):
            activated = Float32(BFloat16(activated))
        if cutlass.const_expr(self._swiglu_beta == 0.0):
            return activated * up_bf
        return activated * (up_bf + Float32(self._swiglu_beta))

    @cute.jit
    def _swiglu_exact_bf16(self, gate: Float32, up: Float32) -> Float32:
        """Exact parity with ``sh_up`` (BF16 output) -> ``_SwiGLUMXFP8RowsQuantLaunch._swiglu_bf16``."""
        return Float32(BFloat16(self._swiglu_exact_prod_f32(gate, up)))

    @cute.jit
    def _producer_issue_one_k_tile_dual_b(
        self,
        k_tile_global: Int32,
        shift: Uint32,
        load_sf: cutlass.Constexpr,
        a0: Uint32,
        a1: Uint32,
        a2: Uint32,
        a3: Uint32,
        b0: Uint32,
        b1: Uint32,
        b2: Uint32,
        b3: Uint32,
        b4: Uint32,
        b5: Uint32,
        b6: Uint32,
        b7: Uint32,
        mainloop_pipeline,
        mainloop_producer_state,
        tma_atom_a,
        tAgA_mkl,
        tAsA,
        tma_atom_b128,
        tBgB_gate,
        tBgB_up,
        tBsB_gate,
        tBsB_up,
        directSFA_mkl,
        directSFB_nkl,
        sfa_base_tile: Int32,
        sfb_base_gate: Int32,
        sfb_base_up: Int32,
        ssfa_base_addr: Int32,
        ssfb_base_addr: Int32,
        lane: Int32,
    ):
        mainloop_pipeline.producer_acquire(mainloop_producer_state)
        cute.arch.fence_view_async_shared()

        stage_idx = mainloop_producer_state.index
        mbar_ptr = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)

        # Issue TMA-A (8 KB) + TMA-B_gate (8 KB) + TMA-B_up (8 KB) back-to-back!
        cute.copy(
            tma_atom_a,
            tAgA_mkl[(None, k_tile_global)],
            tAsA[(None, stage_idx)],
            tma_bar_ptr=mbar_ptr,
        )
        cute.copy(
            tma_atom_b128,
            tBgB_gate[(None, k_tile_global)],
            tBsB_gate[(None, stage_idx)],
            tma_bar_ptr=mbar_ptr,
        )
        cute.copy(
            tma_atom_b128,
            tBgB_up[(None, k_tile_global)],
            tBsB_up[(None, stage_idx)],
            tma_bar_ptr=mbar_ptr,
        )

        if cutlass.const_expr(load_sf):
            sf_k_tile = k_tile_global >> Int32(1)
            k_atom_off = sf_k_tile * Int32(512)
            a0, a1, a2, a3 = ld_global_v4_u32(
                get_ptr_as_int64(directSFA_mkl, sfa_base_tile + k_atom_off)
            )
            b0, b1, b2, b3 = ld_global_v4_u32(
                get_ptr_as_int64(directSFB_nkl, sfb_base_gate + k_atom_off)
            )
            b4, b5, b6, b7 = ld_global_v4_u32(
                get_ptr_as_int64(directSFB_nkl, sfb_base_up + k_atom_off)
            )

        st_shared_v4_u32(
            ssfa_base_addr
            + stage_idx * Int32(self.SFA_STAGE_STRIDE)
            + lane * Int32(16),
            a0 >> shift,
            a1 >> shift,
            a2 >> shift,
            a3 >> shift,
        )
        sfb_stage_addr = (
            ssfb_base_addr + stage_idx * Int32(self.SFB_STAGE_STRIDE) + lane * Int32(16)
        )
        st_shared_v4_u32(
            sfb_stage_addr,
            b0 >> shift,
            b1 >> shift,
            b2 >> shift,
            b3 >> shift,
        )
        st_shared_v4_u32(
            sfb_stage_addr + Int32(512),
            b4 >> shift,
            b5 >> shift,
            b6 >> shift,
            b7 >> shift,
        )

        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(mbar_ptr)
        mainloop_producer_state.advance()
        return mainloop_producer_state, a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7

    @cute.jit
    def _producer_k_segment_dual_b(
        self,
        k_start: Int32,
        k_end: Int32,
        mainloop_pipeline,
        mainloop_producer_state,
        tma_atom_a,
        tAgA_mkl,
        tAsA,
        tma_atom_b128,
        tBgB_gate,
        tBgB_up,
        tBsB_gate,
        tBsB_up,
        directSFA_mkl,
        directSFB_nkl,
        sfa_base_tile: Int32,
        sfb_base_gate: Int32,
        sfb_base_up: Int32,
        ssfa_base_addr: Int32,
        ssfb_base_addr: Int32,
        lane: Int32,
    ):
        z = Uint32(0)
        k_cur = k_start
        if (k_cur & Int32(1)) != Int32(0) and k_cur < k_end:
            mainloop_producer_state, _, _, _, _, _, _, _, _, _, _, _, _ = (
                self._producer_issue_one_k_tile_dual_b(
                    k_cur,
                    Uint32(16),
                    True,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b128,
                    tBgB_gate,
                    tBgB_up,
                    tBsB_gate,
                    tBsB_up,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_gate,
                    sfb_base_up,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
            )
            k_cur = k_cur + Int32(1)

        pair_end = k_cur + (((k_end - k_cur) >> Int32(1)) << Int32(1))
        for k_even in range(k_cur, pair_end, 2, unroll=1):
            if cutlass.const_expr(self.tma_first):
                # Wave 32.1 2D: issue TMA-A + TMA-B_gate + TMA-B_up for BOTH stages
                # of the K=128 pair before synchronous global SFA/SFB loads.
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                cute.arch.fence_view_async_shared()
                stage0 = mainloop_producer_state.index
                mbar0 = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)
                cute.copy(
                    tma_atom_a,
                    tAgA_mkl[(None, k_even)],
                    tAsA[(None, stage0)],
                    tma_bar_ptr=mbar0,
                )
                cute.copy(
                    tma_atom_b128,
                    tBgB_gate[(None, k_even)],
                    tBsB_gate[(None, stage0)],
                    tma_bar_ptr=mbar0,
                )
                cute.copy(
                    tma_atom_b128,
                    tBgB_up[(None, k_even)],
                    tBsB_up[(None, stage0)],
                    tma_bar_ptr=mbar0,
                )
                mainloop_producer_state.advance()

                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                cute.arch.fence_view_async_shared()
                stage1 = mainloop_producer_state.index
                mbar1 = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)
                cute.copy(
                    tma_atom_a,
                    tAgA_mkl[(None, k_even + Int32(1))],
                    tAsA[(None, stage1)],
                    tma_bar_ptr=mbar1,
                )
                cute.copy(
                    tma_atom_b128,
                    tBgB_gate[(None, k_even + Int32(1))],
                    tBsB_gate[(None, stage1)],
                    tma_bar_ptr=mbar1,
                )
                cute.copy(
                    tma_atom_b128,
                    tBgB_up[(None, k_even + Int32(1))],
                    tBsB_up[(None, stage1)],
                    tma_bar_ptr=mbar1,
                )
                mainloop_producer_state.advance()

                sf_k_tile = k_even >> Int32(1)
                k_atom_off = sf_k_tile * Int32(512)
                a0, a1, a2, a3 = ld_global_v4_u32(
                    get_ptr_as_int64(directSFA_mkl, sfa_base_tile + k_atom_off)
                )
                b0, b1, b2, b3 = ld_global_v4_u32(
                    get_ptr_as_int64(directSFB_nkl, sfb_base_gate + k_atom_off)
                )
                b4, b5, b6, b7 = ld_global_v4_u32(
                    get_ptr_as_int64(directSFB_nkl, sfb_base_up + k_atom_off)
                )

                lane16 = lane * Int32(16)
                st_shared_v4_u32(
                    ssfa_base_addr + stage0 * Int32(self.SFA_STAGE_STRIDE) + lane16,
                    a0,
                    a1,
                    a2,
                    a3,
                )
                sfb_stage0 = (
                    ssfb_base_addr + stage0 * Int32(self.SFB_STAGE_STRIDE) + lane16
                )
                st_shared_v4_u32(sfb_stage0, b0, b1, b2, b3)
                st_shared_v4_u32(sfb_stage0 + Int32(512), b4, b5, b6, b7)

                sh16 = Uint32(16)
                st_shared_v4_u32(
                    ssfa_base_addr + stage1 * Int32(self.SFA_STAGE_STRIDE) + lane16,
                    a0 >> sh16,
                    a1 >> sh16,
                    a2 >> sh16,
                    a3 >> sh16,
                )
                sfb_stage1 = (
                    ssfb_base_addr + stage1 * Int32(self.SFB_STAGE_STRIDE) + lane16
                )
                st_shared_v4_u32(
                    sfb_stage1, b0 >> sh16, b1 >> sh16, b2 >> sh16, b3 >> sh16
                )
                st_shared_v4_u32(
                    sfb_stage1 + Int32(512),
                    b4 >> sh16,
                    b5 >> sh16,
                    b6 >> sh16,
                    b7 >> sh16,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mbar0)
                    cute.arch.mbarrier_arrive(mbar1)
            else:
                (
                    mainloop_producer_state,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                ) = self._producer_issue_one_k_tile_dual_b(
                    k_even,
                    Uint32(0),
                    True,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b128,
                    tBgB_gate,
                    tBgB_up,
                    tBsB_gate,
                    tBsB_up,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_gate,
                    sfb_base_up,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
                mainloop_producer_state, _, _, _, _, _, _, _, _, _, _, _, _ = (
                    self._producer_issue_one_k_tile_dual_b(
                        k_even + Int32(1),
                        Uint32(16),
                        False,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        b2,
                        b3,
                        b4,
                        b5,
                        b6,
                        b7,
                        mainloop_pipeline,
                        mainloop_producer_state,
                        tma_atom_a,
                        tAgA_mkl,
                        tAsA,
                        tma_atom_b128,
                        tBgB_gate,
                        tBgB_up,
                        tBsB_gate,
                        tBsB_up,
                        directSFA_mkl,
                        directSFB_nkl,
                        sfa_base_tile,
                        sfb_base_gate,
                        sfb_base_up,
                        ssfa_base_addr,
                        ssfb_base_addr,
                        lane,
                    )
                )

        if pair_end < k_end:
            mainloop_producer_state, _, _, _, _, _, _, _, _, _, _, _, _ = (
                self._producer_issue_one_k_tile_dual_b(
                    pair_end,
                    Uint32(0),
                    True,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b128,
                    tBgB_gate,
                    tBgB_up,
                    tBsB_gate,
                    tBsB_up,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_gate,
                    sfb_base_up,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
            )
        return mainloop_producer_state

    @cute.jit
    def _run_swiglu_quant_epilogue_tile(
        self,
        tile_m: Int32,
        n_pair: Int32,
        tidx: Int32,
        alpha_value: Float32,
        sc_base_addr: Int32,
        epi_smem_layout_staged,
        tiled_copy_r2s,
        tRS_rAcc,
        tRS_rD_layout,
        tRS_sD,
        quantC_values,
        quantC_scale_rows,
        quantC_scale_mma,
    ):
        """Register SwiGLU(gate, up) -> sC staging -> MXFP8 E4M3 + packed u32 scale_mma."""
        mma_tile_m = self.TILE_M // cute.size(tRS_rAcc, mode=[1])
        mma_tile_n = self.TILE_N // cute.size(tRS_rAcc, mode=[2])
        MmaMPerEpiM = self.epi_tile[0] // mma_tile_m
        MmaNPerEpiN = self.epi_tile[1] // mma_tile_n
        epi_rest_m = self.TILE_M // self.epi_tile[0]  # 2
        epi_rest_n_half = 2  # 128 output columns = 2 x 64-col subtiles

        quant_chunks_per_epi = self.epi_tile[1] // 32  # 2
        quant_subgroups = self.num_mma_warps * 8  # 64
        quant_iters = (self.epi_tile[0] * quant_chunks_per_epi) // quant_subgroups  # 2
        quant_lane = Int32(tidx % 4)
        quant_subgroup = Int32(tidx // 4)
        lane_in_warp = Int32(tidx % 32)
        pair_partner_lane = (lane_in_warp & Int32(~7)) + Int32(4)
        total_quant_chunks = Int32(quantC_values.shape[1] // 32)
        quant_k_tiles = total_quant_chunks // Int32(4)
        saved_sf_lo = cute.make_rmem_tensor((quant_iters,), Uint32)
        # Wave 32.1 2D: with epi_stage=2 and 4 sub-tiles (2x2), skipping the
        # pre-R2S barrier halves barriers/tile (8 -> 4) identically to _run_epilogue_tile.
        skip_pre_r2s_barrier = (
            self.swiglu_single_bar
            and self.epi_stage >= 2
            and (epi_rest_m * epi_rest_n_half) % self.epi_stage == 0
        )
        use_swiglu_coalesce = self.swiglu_single_bar or self.qc_coalesce
        lane_in_8 = Int32(tidx % 8)
        is_odd_lane = (lane_in_8 & Int32(1)) != Int32(0)
        saved_fp8_lo = cute.make_rmem_tensor((quant_iters,), Uint32)
        saved_fp8_hi = cute.make_rmem_tensor((quant_iters,), Uint32)
        saved_mma_sf = cute.make_rmem_tensor((3,), Uint32)

        for epi_m in cutlass.range_constexpr(epi_rest_m):
            for epi_n in cutlass.range_constexpr(epi_rest_n_half):
                tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
                # Store BFloat16 directly into tRS_rD_out, avoiding intermediate
                # FP32 staging and redundant BF16->FP32->BF16 rounding while
                # pairing gate (epi_n in 0..1) with up (epi_n+2 in 2..3) in registers.
                for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                    for mma_m_in_epi in cutlass.range_constexpr(MmaMPerEpiM):
                        mma_n_gate = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                        mma_n_up = ((epi_n + 2) * MmaNPerEpiN) + mma_n_in_epi
                        mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                        tRS_rD_out_slice = tRS_rD_out[
                            (None, mma_m_in_epi, mma_n_in_epi)
                        ]
                        gate_slice = tRS_rAcc[(None, mma_m, mma_n_gate)]
                        up_slice = tRS_rAcc[(None, mma_m, mma_n_up)]
                        for elem_idx in cutlass.range_constexpr(
                            cute.size(tRS_rD_out_slice)
                        ):
                            g_val = gate_slice[elem_idx]
                            u_val = up_slice[elem_idx]
                            if cutlass.const_expr(not self.alpha_is_one):
                                g_val = g_val * alpha_value
                                u_val = u_val * alpha_value
                            tRS_rD_out_slice[elem_idx] = BFloat16(
                                self._swiglu_exact_prod_f32(g_val, u_val)
                            )

                epi_buffer = (epi_m * epi_rest_n_half + epi_n) % self.epi_stage
                if cutlass.const_expr(not skip_pre_r2s_barrier):
                    self.epilog_sync_barrier.arrive_and_wait()
                cute.copy(
                    tiled_copy_r2s,
                    tRS_rD_out,
                    tRS_sD[(None, None, None, epi_buffer)],
                )
                self.epilog_sync_barrier.arrive_and_wait()

                for quant_iter in cutlass.range_constexpr(quant_iters):
                    quant_task = quant_subgroup + Int32(quant_iter * quant_subgroups)
                    quant_row_local = quant_task // Int32(quant_chunks_per_epi)
                    quant_chunk = quant_task - quant_row_local * Int32(
                        quant_chunks_per_epi
                    )
                    quant_global_row = (
                        tile_m * Int32(self.TILE_M)
                        + Int32(epi_m * self.epi_tile[0])
                        + quant_row_local
                    )
                    quant_valid = quant_global_row < Int32(quantC_values.shape[0])
                    quant_elem0 = quant_chunk * Int32(32) + quant_lane * Int32(8)

                    quant_byte_off = Int32(
                        cute.crd2idx(
                            (quant_row_local, quant_elem0, epi_buffer),
                            epi_smem_layout_staged.outer,
                        )
                    ) << Int32(1)
                    if cutlass.const_expr(epi_smem_layout_staged.inner.num_bits > 0):
                        quant_sw_mask = Int32(
                            ((1 << epi_smem_layout_staged.inner.num_bits) - 1)
                            << epi_smem_layout_staged.inner.num_base
                        )
                        quant_byte_off = quant_byte_off ^ (
                            (
                                quant_byte_off
                                >> Int32(epi_smem_layout_staged.inner.num_shift)
                            )
                            & quant_sw_mask
                        )
                    qw0, qw1, qw2, qw3 = ld_shared_v4_u32(sc_base_addr + quant_byte_off)
                    quant_max = bfloat2_hmax_to_f32(
                        bfloat2_hmax2(
                            bfloat2_hmax2(bfloat2_habs2(qw0), bfloat2_habs2(qw1)),
                            bfloat2_hmax2(bfloat2_habs2(qw2), bfloat2_habs2(qw3)),
                        )
                    )
                    for quant_shift in cutlass.range_constexpr(2):
                        quant_max = fmax_f32(
                            quant_max,
                            cute.arch.shuffle_sync_bfly(
                                quant_max, offset=1 << quant_shift
                            ),
                        )
                    _, quant_scale_byte = pow2_ceil_ue8m0(
                        quant_max * Float32(1.0 / FLOAT8_E4M3_MAX)
                    )
                    if quant_max == Float32(0.0):
                        quant_scale_byte = Uint32(127)
                    quant_inv_scale = ue8m0_to_output_scale(quant_scale_byte)
                    q_s0, q_s1 = bfloat2_to_float2_scaled(qw0, quant_inv_scale)
                    q_s2, q_s3 = bfloat2_to_float2_scaled(qw1, quant_inv_scale)
                    q_s4, q_s5 = bfloat2_to_float2_scaled(qw2, quant_inv_scale)
                    q_s6, q_s7 = bfloat2_to_float2_scaled(qw3, quant_inv_scale)
                    quant_payload_lo = cvt_f32x4_to_e4m3x4(q_s0, q_s1, q_s2, q_s3)
                    quant_payload_hi = cvt_f32x4_to_e4m3x4(q_s4, q_s5, q_s6, q_s7)

                    if cutlass.const_expr(use_swiglu_coalesce):
                        if cutlass.const_expr(epi_n == 0):
                            saved_fp8_lo[quant_iter] = quant_payload_lo
                            saved_fp8_hi[quant_iter] = quant_payload_hi
                        else:
                            e_lo = saved_fp8_lo[quant_iter]
                            e_hi = saved_fp8_hi[quant_iter]
                            send_lo = e_lo if is_odd_lane else quant_payload_lo
                            send_hi = e_hi if is_odd_lane else quant_payload_hi
                            peer_lo = cute.arch.shuffle_sync_bfly(send_lo, offset=1)
                            peer_hi = cute.arch.shuffle_sync_bfly(send_hi, offset=1)
                            w0 = peer_lo if is_odd_lane else e_lo
                            w1 = peer_hi if is_odd_lane else e_hi
                            w2 = quant_payload_lo if is_odd_lane else peer_lo
                            w3 = quant_payload_hi if is_odd_lane else peer_hi
                            coalesced_col = (
                                n_pair * Int32(128)
                                + ((lane_in_8 & Int32(1)) << Int32(6))
                                + ((lane_in_8 >> Int32(1)) << Int32(4))
                            )
                            if quant_valid:
                                st_global_cs_v4_u32(
                                    get_ptr_as_int64(
                                        quantC_values,
                                        Int64(quant_global_row)
                                        * Int64(quantC_values.shape[1])
                                        + Int64(coalesced_col),
                                    ),
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                )
                    else:
                        quant_payload = (
                            Uint64(quant_payload_hi) << Uint64(32)
                        ) | Uint64(quant_payload_lo)
                        quant_global_chunk = (
                            n_pair * Int32(4)
                            + Int32(epi_n * quant_chunks_per_epi)
                            + quant_chunk
                        )
                        quant_global_col = quant_global_chunk * Int32(
                            32
                        ) + quant_lane * Int32(8)
                        if quant_valid:
                            st_global_u64(
                                get_ptr_as_int64(
                                    quantC_values,
                                    Int64(quant_global_row)
                                    * Int64(quantC_values.shape[1])
                                    + Int64(quant_global_col),
                                ),
                                quant_payload,
                            )

                    # Pack 4 consecutive scale bytes across epi_n=0 (chunks 0,1)
                    # and epi_n=1 (chunks 2,3) -> single coalesced store!
                    sb_even = quant_scale_byte & Uint32(0xFF)
                    sb_odd = cute.arch.shuffle_sync(sb_even, pair_partner_lane)
                    sf_pair16 = sb_even | (sb_odd << Uint32(8))
                    if cutlass.const_expr(epi_n == 0):
                        saved_sf_lo[quant_iter] = sf_pair16
                    else:
                        packed_sf32 = saved_sf_lo[quant_iter] | (
                            sf_pair16 << Uint32(16)
                        )
                        if (quant_lane == Int32(0)) and (
                            (quant_subgroup & Int32(1)) == Int32(0)
                        ):
                            chunk_base4 = n_pair * Int32(4)
                            if cutlass.const_expr(self.quantize_c_write_scale_rows):
                                if quant_valid:
                                    st_global_u32(
                                        get_ptr_as_int64(
                                            quantC_scale_rows,
                                            Int64(quant_global_row)
                                            * Int64(total_quant_chunks)
                                            + Int64(chunk_base4),
                                        ),
                                        packed_sf32,
                                    )
                            mma_sf32 = (
                                packed_sf32 if quant_valid else Uint32(0x7F7F7F7F)
                            )
                            if cutlass.const_expr(use_swiglu_coalesce):
                                _quad_idx = epi_m * 2 + quant_iter
                                if cutlass.const_expr(_quad_idx < 3):
                                    saved_mma_sf[_quad_idx] = mma_sf32
                                else:
                                    r32 = quant_subgroup >> Int32(1)
                                    mma_off_v4 = (
                                        Int64(tile_m)
                                        * Int64(quant_k_tiles * Int32(512))
                                        + Int64(n_pair) * Int64(512)
                                        + Int64(r32) * Int64(16)
                                    )
                                    st_global_cs_v4_u32(
                                        get_ptr_as_int64(quantC_scale_mma, mma_off_v4),
                                        saved_mma_sf[0],
                                        saved_mma_sf[1],
                                        saved_mma_sf[2],
                                        mma_sf32,
                                    )
                            else:
                                mma_off = (
                                    Int64(quant_global_row // Int32(128))
                                    * Int64(quant_k_tiles * Int32(512))
                                    + Int64(n_pair) * Int64(512)
                                    + Int64(quant_global_row % Int32(32)) * Int64(16)
                                    + Int64((quant_global_row // Int32(32)) % Int32(4))
                                    * Int64(4)
                                )
                                st_global_u32(
                                    get_ptr_as_int64(quantC_scale_mma, mma_off),
                                    mma_sf32,
                                )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        quant_c_values: cute.Tensor,
        quant_c_scale_rows: cute.Tensor,
        quant_c_scale_mma: cute.Tensor,
        alpha: cute.Tensor,
        sk_partials: cute.Tensor,
        sk_locks: cute.Tensor,
        max_sk_slots: Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = cutlass.BFloat16
        self.sf_dtype = sfa.element_type

        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.ROW_MAJOR

        self._setup_attributes()

        # Dual 128-col TMA-B layout (half of sB's 256 rows -> exact same K_SW64 layout!).
        b_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.b_layout,
                self.b_dtype,
                self.TILE_K,
            ),
            self.b_dtype,
        )
        b_half_smem_layout_staged = cute.tile_to_shape(
            b_smem_atom,
            (128, self.TILE_K, self.ab_stage),
            order=(0, 1, 2),
        )
        tma_atom_a, tma_tensor_a = self._make_tma_atom_g2s(
            a, self.a_smem_layout_staged, (self.TILE_M, self.TILE_K)
        )
        tma_atom_b128, tma_tensor_b128 = self._make_tma_atom_g2s(
            b, b_half_smem_layout_staged, (128, self.TILE_K)
        )

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, self.ab_stage * self.SFA_STAGE_STRIDE
                ],
                self.sf_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, self.ab_stage * self.SFB_STAGE_STRIDE
                ],
                self.sf_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype, cute.cosize(self.epi_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        n_half_const = b.shape[0] // 2
        tiles_n_const = n_half_const // 128
        tiles_m = (Int32(quant_c_values.shape[0]) + Int32(self.TILE_M - 1)) // Int32(
            self.TILE_M
        )
        group_n_const = _choose_nonpow2_swizzle_n(tiles_n_const, self.swizzle_cap)
        total_tiles = tiles_m * Int32(tiles_n_const)
        k_tiles_const = b.shape[1] // self.TILE_K
        sm_i32 = Int32(max_active_clusters)
        full_waves = total_tiles // sm_i32
        rem_tiles = total_tiles % sm_i32
        sk_tiles = Int32(0)
        if cutlass.const_expr(
            self.use_streamk
            and k_tiles_const >= STREAMK_MIN_K_TILES
            and (b.shape[1] % 128 == 0)
        ):
            if cutlass.const_expr(self.use_2wave_sk):
                if (
                    full_waves >= Int32(1)
                    and rem_tiles > Int32(0)
                    and rem_tiles <= Int32(STREAMK_2WAVE_MAX_REM)
                    and (sm_i32 + rem_tiles) <= Int32(STREAMK_LOCKS_WORDS)
                    and (sm_i32 + rem_tiles) <= max_sk_slots
                ):
                    sk_tiles = sm_i32 + rem_tiles
            if sk_tiles == Int32(0):
                if (
                    rem_tiles > Int32(0)
                    and rem_tiles <= Int32(self.sk_tail_max_tiles)
                    and rem_tiles <= max_sk_slots
                ):
                    sk_tiles = rem_tiles
        grid_x = sm_i32
        if sk_tiles == Int32(0) and total_tiles < sm_i32:
            grid_x = total_tiles
        if grid_x < Int32(1):
            grid_x = Int32(1)

        if cutlass.const_expr(self.use_streamk):
            if sk_tiles > Int32(0):
                _zero_streamk_locks_kernel(sk_locks, sk_tiles, self.use_pdl).launch(
                    grid=[1, 1, 1],
                    block=[256, 1, 1],
                    stream=stream,
                )
        self.kernel_swiglu(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b128,
            tma_tensor_b128,
            b,
            sfa,
            sfb,
            quant_c_values,
            quant_c_scale_rows,
            quant_c_scale_mma,
            sk_partials,
            sk_locks,
            sk_tiles,
            Int32(group_n_const),
            self.tiled_mma,
            self.mma_atom,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            b_half_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
            alpha,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_swiglu(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b128: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        directB_nkl: cute.Tensor,
        directSFA_mkl: cute.Tensor,
        directSFB_nkl: cute.Tensor,
        quantC_values: cute.Tensor,
        quantC_scale_rows: cute.Tensor,
        quantC_scale_mma: cute.Tensor,
        sk_partials: cute.Tensor,
        sk_locks: cute.Tensor,
        sk_active: Int32,
        group_n: Int32,
        tiled_mma: cute.TiledMma,
        mma_atom: cute.MmaAtom,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        b_half_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_smem_layout_staged: cute.ComposedLayout,
        alpha: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b128)

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        # 8 KB A + 8 KB B_gate + 8 KB B_up = 24 KB total TMA tx_count
        tma_copy_bytes = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.b_dtype, b_smem_layout)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 2
        )
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_mma_warps
        )
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=mainloop_pipeline_producer_group,
            consumer_group=mainloop_pipeline_consumer_group,
            tx_count=tma_copy_bytes,
            barrier_storage=mainloop_pipeline_array_ptr,
            cta_layout_vmnk=cta_layout_vmnk,
        )

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        # Split each 256x64 sB stage into gate (rows 0..127) and up (rows 128..255).
        sB_gate = cute.local_tile(sB, (128, self.TILE_K), (0, 0, None))
        sB_up = cute.local_tile(sB, (128, self.TILE_K), (1, 0, None))
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(
            epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
        )
        ssfa_base_addr = shared_ptr_to_u32(storage.sSFA.data_ptr())
        ssfb_base_addr = shared_ptr_to_u32(storage.sSFB.data_ptr())

        gA_mkl = cute.local_tile(mA_mkl, (self.TILE_M, self.TILE_K), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, (128, self.TILE_K), (None, None, None))

        thr_mma = tiled_mma.get_slice(tidx)

        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            Int32(0),
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tBsB_gate, tBgB128 = cpasync.tma_partition(
            tma_atom_b128,
            Int32(0),
            b_cta_layout,
            cute.group_modes(sB_gate, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )
        tBsB_up, _ = cpasync.tma_partition(
            tma_atom_b128,
            Int32(0),
            b_cta_layout,
            cute.group_modes(sB_up, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA_full_template = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrA_1k = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrA_full_template.shape[0], tCrA_full_template.shape[1], 1),
                stride=(tCrA_full_template.stride[0], tCrA_full_template.stride[1], 0),
            ),
            self.a_dtype,
        )
        tCrB_full_template = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        b_slots = 2 if self.b_pingpong else 1
        tCrB_pp = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrB_full_template.shape[0], (2, b_slots), 1),
                stride=(
                    tCrB_full_template.stride[0],
                    (
                        cute.size(tCrB_full_template.shape[0]),
                        cute.size(tCrB_full_template.shape[0]) * 2
                        if b_slots > 1
                        else 0,
                    ),
                    0,
                ),
            ),
            self.b_dtype,
        )

        tCrSFA_full = sm120_utils.partition_fragment_SFA(
            sSFA[None, None, 0], thr_mma, tidx
        )
        tCrSFA_1k = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrSFA_full.shape[0], tCrSFA_full.shape[1], 1),
                stride=(tCrSFA_full.stride[0], tCrSFA_full.stride[1], 0),
            ),
            self.sf_dtype,
        )
        tCrSFB_full = sm120_utils.partition_fragment_SFB(
            sSFB[None, None, 0], thr_mma, tidx
        )
        b_slots = 2 if self.b_pingpong else 1
        tCrSFB_pp = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrSFB_full.shape[0], (2, b_slots), 1),
                stride=(tCrSFB_full.stride[0], (1, 2 if b_slots > 1 else 0), 0),
            ),
            self.sf_dtype,
        )

        # Accumulators cover (128, 256): cols 0..127 = gate, cols 128..255 = up.
        acc_shape = thr_mma.partition_shape_C((self.TILE_M, self.TILE_N))
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        cute.arch.sync_threads()

        k_tile_cnt = Int32(cute.size(gA_mkl, mode=[3]))
        k_pair_cnt = k_tile_cnt >> Int32(1)
        bid, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        tiles_m = (Int32(quantC_values.shape[0]) + Int32(self.TILE_M - 1)) // Int32(
            self.TILE_M
        )
        tiles_n = Int32((directB_nkl.shape[0] // 2) // 128)
        total_tiles = tiles_m * tiles_n

        rem_tiles = Int32(0)
        dp_tiles = total_tiles
        if cutlass.const_expr(self.use_streamk_codegen):
            if sk_active > Int32(0):
                rem_tiles = sk_active
                dp_tiles = total_tiles - rem_tiles

        u_start = Int32(0)
        u_end = Int32(0)
        sk_base = Int32(0)
        sk_extra = Int32(0)
        sk_big_units = Int32(0)
        if cutlass.const_expr(self.use_streamk_codegen):
            if sk_active > Int32(0):
                total_sk_units = rem_tiles * k_pair_cnt
                sk_base = total_sk_units // grid_x
                sk_extra = total_sk_units - sk_base * grid_x
                sk_big_units = sk_extra * (sk_base + Int32(1))
                if bid < sk_extra:
                    u_start = bid * (sk_base + Int32(1))
                    u_end = u_start + (sk_base + Int32(1))
                else:
                    u_start = sk_big_units + (bid - sk_extra) * sk_base
                    u_end = u_start + sk_base

        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        alpha_value = alpha[0].to(cutlass.Float32)

        if warp_idx < Int32(self.num_mma_warps):
            cute.arch.setmaxregister_increase(self.mma_register_requirement)

            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4),
                self.a_dtype,
            )
            atom_copy_ldmatrix_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                self.b_dtype,
            )
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)
            atom_copy_SF = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.sf_dtype
            )
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            thr_copy_A = smem_tiled_copy_A.get_slice(tidx)
            thr_copy_B = smem_tiled_copy_B.get_slice(tidx)
            thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx)

            tCsA_cv = thr_copy_A.partition_S(sA)
            tCrA_1k_cv = thr_copy_A.retile(tCrA_1k)
            tCsB_cv = thr_copy_B.partition_S(sB)
            tCrB_pp_cv = thr_copy_B.retile(tCrB_pp)
            tCsSFA_cv = thr_copy_SFA.partition_S(sSFA)
            tCrSFA_1k_cv = thr_copy_SFA.retile(tCrSFA_1k)
            tCsSFB_cv = thr_copy_SFB.partition_S(sSFB)
            tCrSFB_pp_cv = thr_copy_SFB.retile(tCrSFB_pp)

            copy_atom_r2s = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.c_dtype
            )
            copy_atom_C = cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 2),
                self.c_dtype,
            )
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])

            safe_sk_base = sk_base
            if safe_sk_base <= Int32(0):
                safe_sk_base = Int32(1)
            work_dp_idx = bid
            work_sk_end = u_end
            while (work_dp_idx < dp_tiles) or (work_sk_end > u_start):
                is_sk_seg = work_dp_idx >= dp_tiles
                linear_idx = Int32(0)
                if cutlass.const_expr(
                    self.fix_241_klen and self.atom_shape_241 and not self.use_streamk
                ):
                    # Wave 32.1 2A: sk_active is a runtime .param Int32 guaranteed == 0
                    # when use_streamk=False; adding it prevents LLVM/ptxas from
                    # constant-folding k_len in _consumer_k_segment_v2 (fixes 0.60x cliff).
                    k_len = k_tile_cnt + sk_active
                else:
                    k_len = k_tile_cnt
                sk_slot_r = Int32(0)
                is_first = cutlass.Boolean(True)
                is_last = cutlass.Boolean(True)
                if not is_sk_seg:
                    linear_idx = work_dp_idx
                    work_dp_idx = work_dp_idx + grid_x
                else:
                    # Reverse segment order: execute head/turn-0 segments FIRST in parallel
                    # across all 188 SMs so no CTA blocks on a downstream CTA's tail segment!
                    sk_slot_r = (work_sk_end - Int32(1)) // k_pair_cnt
                    tile_u_start = sk_slot_r * k_pair_cnt
                    tile_u_end = tile_u_start + k_pair_cnt
                    seg_u_start = u_start
                    if tile_u_start > seg_u_start:
                        seg_u_start = tile_u_start
                    k_len = (work_sk_end - seg_u_start) << Int32(1)
                    linear_idx = dp_tiles + sk_slot_r
                    is_first = seg_u_start == tile_u_start
                    is_last = work_sk_end == tile_u_end
                    work_sk_end = seg_u_start

                accumulators.fill(0.0)
                if cutlass.const_expr(self.atom_shape_241):
                    mainloop_consumer_state = self._consumer_k_segment_v2(
                        k_len,
                        mainloop_pipeline,
                        mainloop_consumer_state,
                        tCsA_cv,
                        tCrA_1k_cv,
                        tCrA_1k,
                        tCsB_cv,
                        tCrB_pp_cv,
                        tCrB_pp,
                        tCsSFA_cv,
                        tCrSFA_1k_cv,
                        tCrSFA_1k,
                        tCsSFB_cv,
                        tCrSFB_pp_cv,
                        tCrSFB_pp,
                        smem_tiled_copy_A,
                        smem_tiled_copy_B,
                        smem_tiled_copy_SFA,
                        smem_tiled_copy_SFB,
                        mma_atom,
                        accumulators,
                    )
                else:
                    mainloop_consumer_state = self._consumer_k_segment_v1(
                        k_len,
                        mainloop_pipeline,
                        mainloop_consumer_state,
                        tCsA_cv,
                        tCrA_1k_cv,
                        tCrA_1k,
                        tCsB_cv,
                        tCrB_pp_cv,
                        tCrB_pp,
                        tCsSFA_cv,
                        tCrSFA_1k_cv,
                        tCrSFA_1k,
                        tCsSFB_cv,
                        tCrSFB_pp_cv,
                        tCrSFB_pp,
                        smem_tiled_copy_A,
                        smem_tiled_copy_B,
                        smem_tiled_copy_SFA,
                        smem_tiled_copy_SFB,
                        mma_atom,
                        accumulators,
                    )

                run_epilogue = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_streamk_codegen):
                    if is_sk_seg:
                        if not (is_first and is_last):
                            tile_u_start_r = sk_slot_r * k_pair_cnt
                            first_bid = Int32(0)
                            if tile_u_start_r < sk_big_units:
                                first_bid = tile_u_start_r // (sk_base + Int32(1))
                            else:
                                first_bid = (
                                    sk_extra
                                    + (tile_u_start_r - sk_big_units) // safe_sk_base
                                )
                            turn_idx = bid - first_bid
                            self._streamk_reduce_acc(
                                sk_slot_r,
                                turn_idx,
                                is_last,
                                tidx,
                                accumulators,
                                sk_partials,
                                sk_locks,
                            )
                            run_epilogue = is_last

                if run_epilogue:
                    tile_m, n_pair, _ = _decode_strip_tile(
                        linear_idx, tiles_m, tiles_n, group_n
                    )
                    self._run_swiglu_quant_epilogue_tile(
                        tile_m,
                        n_pair,
                        tidx,
                        alpha_value,
                        shared_ptr_to_u32(sC.iterator),
                        epi_smem_layout_staged,
                        tiled_copy_r2s,
                        tRS_rAcc,
                        tRS_rD_layout,
                        tRS_sD,
                        quantC_values,
                        quantC_scale_rows,
                        quantC_scale_mma,
                    )

        elif warp_idx == Int32(self.tma_load_warp_id):
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            lane = Int32(tidx % self.num_threads_per_warp)
            sf_k_tiles = (k_tile_cnt + Int32(1)) // Int32(2)
            sf_atom_stride = sf_k_tiles * Int32(512)

            # Phase 1: Full-wave DP tiles
            linear_idx = bid
            while linear_idx < dp_tiles:
                tile_m, n_pair, _ = _decode_strip_tile(
                    linear_idx, tiles_m, tiles_n, group_n
                )
                tAgA_mkl = tAgA[(None, tile_m, None, Int32(0))]
                tBgB_gate = tBgB128[(None, n_pair, None, Int32(0))]
                tBgB_up = tBgB128[(None, n_pair + tiles_n, None, Int32(0))]
                sfa_base_tile = tile_m * sf_atom_stride + lane * Int32(16)
                sfb_base_gate = n_pair * sf_atom_stride + lane * Int32(16)
                sfb_base_up = (n_pair + tiles_n) * sf_atom_stride + lane * Int32(16)
                mainloop_producer_state = self._producer_k_segment_dual_b(
                    Int32(0),
                    k_tile_cnt,
                    mainloop_pipeline,
                    mainloop_producer_state,
                    tma_atom_a,
                    tAgA_mkl,
                    tAsA,
                    tma_atom_b128,
                    tBgB_gate,
                    tBgB_up,
                    tBsB_gate,
                    tBsB_up,
                    directSFA_mkl,
                    directSFB_nkl,
                    sfa_base_tile,
                    sfb_base_gate,
                    sfb_base_up,
                    ssfa_base_addr,
                    ssfb_base_addr,
                    lane,
                )
                linear_idx = linear_idx + grid_x

            # Phase 2: Partial tail-wave Stream-K segments (reverse order matching consumer!)
            if cutlass.const_expr(self.use_streamk_codegen):
                cur_u_end = u_end
                while cur_u_end > u_start:
                    sk_slot = (cur_u_end - Int32(1)) // k_pair_cnt
                    tile_u_start = sk_slot * k_pair_cnt
                    seg_u_start = u_start
                    if tile_u_start > seg_u_start:
                        seg_u_start = tile_u_start
                    k_start = (seg_u_start - tile_u_start) << Int32(1)
                    k_end = (cur_u_end - tile_u_start) << Int32(1)

                    tile_m, n_pair, _ = _decode_strip_tile(
                        dp_tiles + sk_slot, tiles_m, tiles_n, group_n
                    )
                    tAgA_mkl = tAgA[(None, tile_m, None, Int32(0))]
                    tBgB_gate = tBgB128[(None, n_pair, None, Int32(0))]
                    tBgB_up = tBgB128[(None, n_pair + tiles_n, None, Int32(0))]
                    sfa_base_tile = tile_m * sf_atom_stride + lane * Int32(16)
                    sfb_base_gate = n_pair * sf_atom_stride + lane * Int32(16)
                    sfb_base_up = (n_pair + tiles_n) * sf_atom_stride + lane * Int32(16)
                    mainloop_producer_state = self._producer_k_segment_dual_b(
                        k_start,
                        k_end,
                        mainloop_pipeline,
                        mainloop_producer_state,
                        tma_atom_a,
                        tAgA_mkl,
                        tAsA,
                        tma_atom_b128,
                        tBgB_gate,
                        tBgB_up,
                        tBsB_gate,
                        tBsB_up,
                        directSFA_mkl,
                        directSFB_nkl,
                        sfa_base_tile,
                        sfb_base_gate,
                        sfb_base_up,
                        ssfa_base_addr,
                        ssfb_base_addr,
                        lane,
                    )
                    cur_u_end = seg_u_start

            mainloop_pipeline.producer_tail(mainloop_producer_state)
        return
