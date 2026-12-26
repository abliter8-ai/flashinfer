"""Exact full-coupled P8 M32/N128 FC1 for materialized prefill.

This specializes the CPU/static-validated N128 owner used by decode.  It
changes only M ownership and grouped-task traversal: four M16 MMA fragments
cover an M32 tile, while every H128 transform remains inside one CTA.  The
procedural-NPK stream, E4M3/UE8M0/32 operands and native mxf8f6f4 MMA are
unchanged. The stored rate comes from ``trellis_bits`` and controls B-operand
staging. The decode reference is ``p8_h128_fc1.py:P8H128FC1Kernel``; its numerical
boundary is specified by ``trellismx/p8_coupled_scales.py``. Decode-only tests do
not qualify this grouped prefill path.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.kernels.route_hoist_k5 import (
    P8H128FC1Kernel as P8M16BaseFC1Kernel,
)
from b12x.moe._shared.p8.kernels.row_alias376_fc1 import P8H128FC1Kernel
from b12x.moe._shared.kernels.trellis_ring import TrellisRateDescriptor


class P8CoupledPrefillFC1Kernel(P8H128FC1Kernel):
    """One M32/N128 CTA with exact draw0/capped-SiLU coupled boundaries."""

    p8_row_interleaved = True
    p8_warp_quant = True
    p8_pipeline_stages = 3
    tile_m = 32
    source_tile_m = 32
    mma_m_blocks = 2
    owned_row_groups = 8

    def __init__(
        self,
        *,
        trellis_bits: int | TrellisRateDescriptor = 4,
        per_expert_rates: bool = False,
    ) -> None:
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = TrellisRateDescriptor.scalar(trellis_bits)
        if (
            rate.symbol_bits not in (2, 3, 4, 5)
            and rate != TrellisRateDescriptor.pair25()
        ):
            raise ValueError("coupled P8 FC1 supports K2, K3, K4, K5 or p25 streams")
        if (
            bool(per_expert_rates)
            and rate.operands_per_symbol == 1
            and rate.symbol_bits == 5
        ):
            raise ValueError(
                "P8 per-expert rates support only K2, p25, K3, and K4 "
                "(rate codes 0..3); K5 requires a uniform-rate stream"
            )
        super().__init__(full_coupled=True, trellis_bits=rate)
        self.per_expert_rates = bool(per_expert_rates)
        # GateFP16+upFP16 and transformedFP32 each occupy 512 bytes/row.
        # 3 stages at K4 occupy 40,320 B (<= 48 KiB at 2 CTAs/SM),
        # enabling 3-stage single-barrier cp.async across all four expert rates.
        self.shared_bytes = max(
            self.p8_pipeline_stages * self.stage_bytes,
            self.tile_m * 128 * 4,
        )
        self.shared_words = (self.shared_bytes + 3) // 4
        self.trellis_lut_offset = self.shared_bytes
        if (self.tile_m, self.owned_n, self.source_tile_m) != (32, 128, 32):
            raise ValueError("coupled P8 prefill FC1 requires exact M32/N128")

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        # Routed weights are applied by the scatter; the P8 arms read them
        # from the fused route output, so the shared front end's operand is
        # unused here.
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """Launch persistent M32/N128 FC1 at 2 CTAs per active cluster."""

        sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        self.kernel(
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            alpha,
            input_global_scale,
            trellis_lut,
            expert_rate,
            expert_base,
            scale_component,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
        ).launch(
            grid=(1, 1, sm_budget * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        # Routed weights are applied by the scatter; the P8 arms read them
        # from the fused route output, so the shared front end's operand is
        # unused here.
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        rows_capacity = Int32(token_map.shape[0])
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        task_tail = source_m_tiles * intermediate_tiles
        tiles_eq_8 = intermediate_tiles == Int32(8)
        tiles_eq_4 = intermediate_tiles == Int32(4)
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = Int32(0)
            source_m_tile = Int32(0)
            if tiles_eq_8:
                output_tile = task_slot & Int32(7)
                source_m_tile = task_slot >> Int32(3)
            elif tiles_eq_4:
                output_tile = task_slot & Int32(3)
                source_m_tile = task_slot >> Int32(2)
            else:
                output_tile = task_slot % intermediate_tiles
                source_m_tile = task_slot // intermediate_tiles
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            valid_rows = task_valid_rows[phase1_meta].to(Int32)
            if valid_rows > Int32(self.tile_m):
                valid_rows = Int32(self.tile_m)
            if valid_rows > Int32(0):
                self._run_task(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    intermediate_u32,
                    token_map,
                    alpha,
                    input_global_scale,
                    trellis_lut,
                    scale_component,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    Int32(0),
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    Int32(0),
                    expert_rate,
                    expert_base,
                )
            task_slot += Int32(gdimz)


class P8GroupedM16CoupledFC1Kernel(P8M16BaseFC1Kernel):
    """M16/N128 1-plane grouped FC1 running 4 CTAs/SM (752 CTAs) with LPT work-stealing."""

    p8_grouped_1plane = True
    p8_use_pdl = True


__all__ = ["P8CoupledPrefillFC1Kernel", "P8GroupedM16CoupledFC1Kernel"]


class P8CoupledPrefillFC1KernelDX2(P8CoupledPrefillFC1Kernel):
    """D-x2 down-hop remainder."""

    p8_down_remainder = True
    p8_warp_quant = False
    p8_pipeline_stages = 2
