"""Standalone materialized-NVFP4 FC2 kernel for dense prefill regimes.

The dynamic front-end and phase 1 publish an expert-major M64 or M128 source
domain in NVFP4 form (packed E2M1 payload + per-16 E4M3 block scales).  This
kernel consumes the caller-owned materialization workspace as M64xN128 tasks,
contracts the intermediate through the SM120 native NVFP4 block-scaled QMMA
(``kind::mxf4nvf4`` ``scale_vec::4X`` m16n8k64), and accumulates per-token
topk-weighted output into ``scatter_output`` through the atomic-add path
(the monolithic kernel's default scatter contract).

The published weight contract is the original (non-repacked) tensors:
``down_b`` is the packed E2M1 payload ``[K, I_tp, E]`` (I-major rows, so each
hidden output row's contraction bytes are contiguous) and ``sfb_down`` the
F8_128x4-swizzled E4M3 scale plane indexed by the hidden dim.  The launch is
fixed-capacity and stream ordered, so it remains safe for CUDA graph capture
and replay without host reads or allocations.

Intermediate workspace layout (produced by :class:
`Nvfp4MaterializedPhase1Kernel`):

- Payload plane: row-major ``[physical_row][intermediate_tiles * 16]`` u32.
- Scale plane: ``[intermediate_tiles][rows_capacity][2]`` u32 after
  ``rows_capacity * words_per_row`` words.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    get_ptr_as_int64,
    ld_global_nc_u64,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_u8,
)
from b12x._lib.intrinsics.atomics import (
    ld_shared_u32,
    scatter_add_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.quant.csf_blocks import BlockStorageLayout, csf_group_bounds_nc


from b12x.moe._shared.kernels._nrv2_helpers import (
    W2S_TABLE_BYTES,
    _nrv2_pipeline,
    nrv2_b_fragments,
    nrv2_slot_bytes,
    nrv2_window_count,
    nrv_w2s_build_table,
    nrv_w2s_sfb,
    ld_global_nc_l2_hint_u8,
    ld_global_nc_l2_hint_u16,
    select_weight_l2_policy,
    stage_nrv2_seed_block,
)


class Nvfp4MaterializedPhase2Kernel:
    """Consume materialization through compact M64xN128 FC2 CTAs."""

    tile_m = 64
    source_tile_m = 128
    tile_n = 128
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2

    # Per-stage shared geometry (one K64 FP4 slice of the intermediate):
    # A payload M64 x 32B + A scale M64 x 4B + B payload N128 x 32B +
    # B scale N128 x 4B.
    a_payload_bytes = tile_m * 32
    a_scale_bytes = tile_m * 4
    b_payload_bytes = tile_n * 32
    sfb_bytes = tile_n * 4

    a_offset = 0
    sfa_offset = a_offset + a_payload_bytes
    b_offset = sfa_offset + a_scale_bytes
    sfb_offset = b_offset + b_payload_bytes
    stage_bytes = sfb_offset + sfb_bytes
    pipeline_bytes = stages * stage_bytes
    shared_bytes = pipeline_bytes
    shared_words = (shared_bytes + 3) // 4

    def __init__(
        self,
        *,
        source_tile_m: int = 128,
        deterministic_output: bool = False,
        use_slot_map: bool = False,
        csf_inline_scales: bool = False,
        k: int = 0,
        inter: int = 0,
        num_experts: int = 0,
        nrv2: bool = False,
        nrv2_rescale_scales: bool = False,
        _compute_tile_m: int = 64,
    ):
        if _compute_tile_m not in (64, 128):
            raise ValueError("Private compute M must be 64 or 128")
        if _compute_tile_m == 128:
            if source_tile_m != 128 or not deterministic_output:
                raise ValueError(
                    "Private M128 requires source M128 and ordered ReLU2 execution"
                )
            self.tile_m = 128
            self.a_payload_bytes = self.tile_m * 32
            self.a_scale_bytes = self.tile_m * 4
            self.b_payload_bytes = self.tile_n * 32
            self.sfb_bytes = self.tile_n * 4
            self.a_offset = 0
            self.sfa_offset = self.a_offset + self.a_payload_bytes
            self.b_offset = self.sfa_offset + self.a_scale_bytes
            self.sfb_offset = self.b_offset + self.b_payload_bytes
            self.stage_bytes = self.sfb_offset + self.sfb_bytes
            self.pipeline_bytes = self.stages * self.stage_bytes
            self.shared_bytes = self.pipeline_bytes
            self.shared_words = (self.shared_bytes + 3) // 4
        if source_tile_m not in (64, 128):
            raise ValueError(
                f"materialized phase 2 source_tile_m must be 64 or 128, got {source_tile_m}"
            )
        self.nrv2 = bool(nrv2)
        self.nrv2_rescale_scales = bool(nrv2_rescale_scales)
        if self.nrv2_rescale_scales and not self.nrv2:
            raise ValueError("NRV2 scale rescaling requires NRV2 weights")
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.deterministic_output = bool(deterministic_output)
        self.use_slot_map = bool(use_slot_map)
        self.csf_inline_scales = bool(csf_inline_scales)
        if self.csf_inline_scales:
            if self.nrv2:
                raise ValueError(
                    "materialized NVFP4 phase 2 inline CSF scales do not support NRV2 weights"
                )
            if self.threads_per_cta != self.tile_n or self.tile_n != 128:
                raise ValueError(
                    "materialized NVFP4 phase 2 inline CSF scales require "
                    f"threads_per_cta == tile_n == 128, got {self.threads_per_cta} and {self.tile_n}"
                )
            csf2 = BlockStorageLayout(
                int(k),
                int(inter) // 16,
                int(num_experts),
                "nvfp4",
                group_records=True,
            )
            self.csf2_rows = csf2.rows
            self.csf2_col_groups = csf2.column_groups
            self.csf2_code_bytes = csf2.code_bytes
            self.csf2_bases = csf2.bases
            self.csf2_codes = csf2.codes
            self.csf2_page_bases = csf2.page_bases
            self.csf2_offsets = csf2.offsets
            self.csf2_source_records = csf2.source_records
            self.csf2_pages = csf2.pages
            self.csf2_prefixes = csf2.prefixes
        else:
            self.csf2_rows = 0
            self.csf2_col_groups = 0
            self.csf2_code_bytes = 0
            self.csf2_bases = 0
            self.csf2_codes = 0
            self.csf2_page_bases = 0
            self.csf2_offsets = 0
            self.csf2_source_records = 0
            self.csf2_pages = 0
            self.csf2_prefixes = 0
        self.nrv2_chunks = 0
        self.nrv2_slots = 0
        self.nrv2_slot_bytes = 0
        self.w2s_table_offset = 0
        if self.nrv2:
            self.nrv2_chunks, self.nrv2_slots, self.stages = _nrv2_pipeline(
                False, self.tile_m
            )
            self.a_offset = 0
            self.sfa_offset = self.a_payload_bytes
            self.stage_bytes = self.sfa_offset + self.a_scale_bytes
            self.nrv2_slot_bytes = nrv2_slot_bytes(self.nrv2_chunks)
            self.b_offset = self.stages * self.stage_bytes
            self.pipeline_bytes = self.b_offset + self.nrv2_slots * self.nrv2_slot_bytes
            self.shared_bytes = self.pipeline_bytes
            if self.nrv2_rescale_scales:
                self.w2s_table_offset = (self.shared_bytes + 15) // 16 * 16
                self.shared_bytes = self.w2s_table_offset + W2S_TABLE_BYTES
            self.shared_words = (self.shared_bytes + 3) // 4

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        down_b: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        *,
        w2_prefill_global: cute.Tensor | None = None,
    ):
        prefill_global = (
            down_alpha
            if cutlass.const_expr(w2_prefill_global is None)
            else w2_prefill_global
        )
        self.kernel(
            cute.recast_tensor(intermediate_u32, cutlass.Uint32),
            cute.recast_tensor(down_b, cutlass.Uint32),
            sfb_down,
            scatter_output,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            down_alpha,
            prefill_global,
            intermediate_tiles,
            output_n128_tiles,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.jit
    def _stage_slice(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
        slot_idx: Int32,
        w_base_off: Int64,
        sfb_base_off: Int64,
        slab_bytes: Int64,
        weight_l2_policy: Uint64,
        a_rows: Int32 = Int32(0),
        ring: cutlass.Constexpr[int] = 0,
        ring_rows: cutlass.Constexpr[int] = 0,
    ):
        if cutlass.const_expr(self.nrv2):
            stage = k64_slice % Int32(ring)
            stage_base = smem_base + stage * Int32(ring_rows * 36)
            a_base = stage_base
            sfa_base = stage_base + Int32(ring_rows * 32)
            b_base = stage_base
            sfb_base = stage_base
        else:
            stage = k64_slice & Int32(1)
            stage_base = smem_base + stage * Int32(self.stage_bytes)
            a_base = stage_base + Int32(self.a_offset)
            sfa_base = stage_base + Int32(self.sfa_offset)
            b_base = stage_base + Int32(self.b_offset)
            sfb_base = stage_base + Int32(self.sfb_offset)

        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(16)
        a_row_limit = a_rows if cutlass.const_expr(self.nrv2) else Int32(self.tile_m)
        max_a_rows = ring_rows if cutlass.const_expr(self.nrv2) else self.tile_m

        # A payload: rows x two 16-byte vectors per K64 slice.
        for i in cutlass.range_constexpr(
            (max_a_rows * 2 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < a_row_limit * Int32(2):
                row = idx >> Int32(1)
                vec = idx & Int32(1)
                src_word = (
                    Int64(physical_row_base + row) * Int64(words_per_row)
                    + Int64((k64_slice >> Int32(1)) * Int32(16))
                    + Int64((k64_slice & Int32(1)) * Int32(8))
                    + Int64(vec * Int32(4))
                )
                cp_async4_shared_global(
                    a_base + row * Int32(32) + (vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                )

        # One packed K64 scale word per row, gathered from the materialized
        # scale plane [slice][row][2].
        if tid < a_row_limit:
            sf_plane = Int64(rows_capacity) * Int64(words_per_row)
            sf_word = (
                sf_plane
                + Int64(k64_slice >> Int32(1)) * Int64(rows_capacity) * Int64(2)
                + Int64(physical_row_base + tid) * Int64(2)
                + Int64(k64_slice & Int32(1))
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_word),
            )

        if cutlass.const_expr(self.nrv2):
            pass  # Compact seeds arrive in aligned row windows (_stage_nrv2_block).
        else:
            # B payload: the published down payload is [E][K][I/2 bytes] with the
            # contraction (intermediate) dim contiguous, so each hidden output
            # row's K64 slice is 32 contiguous bytes.  Pool-scaled weight-row
            # offsets stay Int64.
            down_row_words = intermediate_tiles * Int32(16)
            if cutlass.const_expr(self.use_slot_map):
                w_slot_word_base = (w_base_off + Int64(slot_idx) * slab_bytes) >> Int64(
                    2
                )
                row_word_base = w_slot_word_base + Int64(output_tile) * Int64(
                    self.tile_n
                ) * Int64(down_row_words)
            else:
                expert_row_base = (
                    Int64(expert_idx) * Int64(output_n128_tiles) * Int64(self.tile_n)
                )
                row_word_base = (
                    expert_row_base + Int64(output_tile) * Int64(self.tile_n)
                ) * Int64(down_row_words)
            for i in cutlass.range_constexpr(
                (self.tile_n * 2 + self.threads_per_cta - 1) // self.threads_per_cta
            ):
                idx = tid + Int32(i * self.threads_per_cta)
                if idx < Int32(self.tile_n * 2):
                    row = idx >> Int32(1)
                    vec = idx & Int32(1)
                    src_word = (
                        row_word_base
                        + Int64(row) * Int64(down_row_words)
                        + Int64(k64_slice * Int32(8))
                        + Int64(vec * Int32(4))
                    )
                    cp_async4_shared_global_l2hint(
                        b_base + row * Int32(32) + (vec << Int32(4)),
                        get_ptr_as_int64(down_b_u32, src_word),
                        weight_l2_policy,
                    )

            # One packed K64 scale word per hidden row, either decoded inline from
            # resident destination=0 NVFP4 CSF storage (indexed by logical expert)
            # or gathered from the published F8_128x4-swizzled sfb_down plane.
            if cutlass.const_expr(self.csf_inline_scales):
                csf_base = get_ptr_as_int64(sfb_down, Int64(0))
                val_off = ld_global_nc_u64(csf_base).to(Int64)
                lane32 = tid & Int32(31)
                quarter = tid >> Int32(5)
                group = output_tile * Int32(self.csf2_col_groups) + k64_slice
                base_u32 = ld_global_nc_l2_hint_u8(
                    csf_base
                    + Int64(self.csf2_bases)
                    + Int64(expert_idx) * Int64(self.csf2_rows)
                    + Int64(output_tile * Int32(128) + lane32 * Int32(4) + quarter),
                    weight_l2_policy,
                ).to(Uint32) * Uint32(0x01010101)
                code16 = ld_global_nc_l2_hint_u16(
                    csf_base
                    + Int64(self.csf2_codes)
                    + Int64(expert_idx) * Int64(self.csf2_code_bytes)
                    + Int64(group) * Int64(256)
                    + Int64(lane32 * Int32(8) + quarter * Int32(2)),
                    weight_l2_policy,
                ).to(Uint32)
                sfa = base_u32 + (
                    byte_perm(code16, code16 >> Uint32(4), Int32(0x5140))
                    & Uint32(0x0F0F0F0F)
                )
                st_shared_u32(sfb_base + (tid << Int32(2)), sfa)
                first, end = csf_group_bounds_nc(
                    csf_base,
                    expert_idx,
                    group,
                    page_bases_off=self.csf2_page_bases,
                    offsets_off=self.csf2_offsets,
                    pages=self.csf2_pages,
                    prefixes=self.csf2_prefixes,
                    cache_policy=weight_l2_policy,
                )
                if first < end:
                    cute.arch.sync_threads()
                    pos_base = csf_base + Int64(self.csf2_source_records)
                    val_base = csf_base + val_off
                    entry = first.to(Int64) + Int64(tid)
                    end_i64 = end.to(Int64)
                    while entry < end_i64:
                        p_u32 = ld_global_nc_l2_hint_u16(
                            pos_base + entry * Int64(2), weight_l2_policy
                        ).to(Uint32)
                        if p_u32 < Uint32(self.sfb_bytes):
                            v_u8 = ld_global_nc_l2_hint_u8(
                                val_base + entry, weight_l2_policy
                            )
                            st_shared_u8(sfb_base + p_u32.to(Int32), v_u8)
                        entry = entry + Int64(self.threads_per_cta)
            elif tid < Int32(self.tile_n):
                sfb_atom_bytes = Int64(intermediate_tiles * Int32(2)) * Int64(512)
                if cutlass.const_expr(self.use_slot_map):
                    sfb_slot_base = sfb_base_off + Int64(slot_idx) * slab_bytes
                else:
                    # Publisher planes are compact: each expert holds
                    # output_n128_tiles padded 128-row atoms of sfb_atom_bytes.
                    sfb_slot_base = (
                        Int64(expert_idx) * Int64(output_n128_tiles) * sfb_atom_bytes
                    )
                n_local = output_tile * Int32(self.tile_n) + tid
                sf_src = (
                    sfb_slot_base
                    + Int64(n_local >> Int32(7)) * sfb_atom_bytes
                    + Int64(k64_slice * Int32(512))
                    + Int64(((n_local & Int32(127)) % Int32(32)) * Int32(16))
                    + Int64(((n_local & Int32(127)) >> Int32(5)) * Int32(4))
                )
                cp_async_u32_shared_global_l2hint(
                    sfb_base + (tid << Int32(2)),
                    get_ptr_as_int64(sfb_down, sf_src),
                    weight_l2_policy,
                )

    @cute.jit
    def _stage_nrv2_block(
        self,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        block: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
        weight_l2_policy: Uint64,
    ):
        row_base = (
            Int64(expert_idx) * Int64(output_n128_tiles) + Int64(output_tile)
        ) * Int64(128)
        stage_nrv2_seed_block(
            down_b_u32,
            sfb_down,
            smem_base
            + Int32(self.b_offset)
            + (block % Int32(self.nrv2_slots)) * Int32(self.nrv2_slot_bytes),
            row_base,
            intermediate_tiles,
            block,
            self.nrv2_chunks,
            tid,
            weight_l2_policy,
        )

    @cute.jit
    def _nrv2_k_loop(
        self,
        ring: cutlass.Constexpr[int],
        ring_rows: cutlass.Constexpr[int],
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        lane: Int32,
        c: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        a_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
        facc,
        prefill_global: cutlass.Float32,
        weight_l2_policy: Uint64,
    ):
        """NRV2 K sweep with 3-slot 64 B seed windows and deeper short-tile A ring."""
        if cutlass.const_expr(self.nrv2_rescale_scales):
            nrv_w2s_build_table(
                smem_base + Int32(self.w2s_table_offset),
                tid,
                self.threads_per_cta,
                prefill_global,
            )
        intermediate_k64_tiles = intermediate_tiles * Int32(2)
        num_windows = nrv2_window_count(intermediate_tiles, self.nrv2_chunks)
        for b in cutlass.range_constexpr(self.nrv2_slots - 1):
            if Int32(b) < num_windows:
                self._stage_nrv2_block(
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    Int32(b),
                    intermediate_tiles,
                    output_n128_tiles,
                    weight_l2_policy,
                )
        for s in cutlass.range_constexpr(ring - 1):
            if Int32(s) < intermediate_k64_tiles:
                self._stage_slice(
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    Int32(s),
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    expert_idx,
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    weight_l2_policy,
                    a_rows,
                    ring,
                    ring_rows,
                )
            cute.arch.cp_async_commit_group()
        k64_slice = Int32(0)
        while k64_slice < intermediate_k64_tiles:
            stage_base = smem_base + (k64_slice % Int32(ring)) * Int32(ring_rows * 36)
            a_base = stage_base
            sfa_base = stage_base + Int32(ring_rows * 32)
            if k64_slice % Int32(self.nrv2_chunks) == Int32(0):
                next_block = k64_slice // Int32(self.nrv2_chunks) + Int32(
                    self.nrv2_slots - 1
                )
                if next_block < num_windows:
                    self._stage_nrv2_block(
                        down_b_u32,
                        sfb_down,
                        smem_base,
                        tid,
                        expert_idx,
                        output_tile,
                        next_block,
                        intermediate_tiles,
                        output_n128_tiles,
                        weight_l2_policy,
                    )
            next_slice = k64_slice + Int32(ring - 1)
            if next_slice < intermediate_k64_tiles:
                self._stage_slice(
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    next_slice,
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    expert_idx,
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    weight_l2_policy,
                    a_rows,
                    ring,
                    ring_rows,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(ring - 1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            b_lo = cute.make_rmem_tensor((4,), Uint32)
            b_hi = cute.make_rmem_tensor((4,), Uint32)
            sfb_w = cute.make_rmem_tensor((4,), Uint32)
            nrv2_b_fragments(
                smem_base + Int32(self.b_offset),
                self.nrv2_slots,
                self.nrv2_slot_bytes,
                intermediate_tiles,
                k64_slice,
                self.nrv2_chunks,
                warp_idx,
                lane,
                b_lo,
                b_hi,
                sfb_w,
            )
            if cutlass.const_expr(self.nrv2_rescale_scales):
                nrv_w2s_sfb(sfb_w, smem_base + Int32(self.w2s_table_offset), True)
            for blk in cutlass.range_constexpr(ring_rows // 16):
                if Int32(blk * 16) < valid_rows:
                    a_frag = cute.make_rmem_tensor((4,), Uint32)
                    for r in cutlass.range_constexpr(4):
                        a_row = (
                            Int32(16) * Int32(blk)
                            + (lane >> Int32(2))
                            + Int32(8) * (r & Int32(1))
                        )
                        a_frag[r] = ld_shared_u32(
                            a_base
                            + a_row * Int32(32)
                            + Int32(4) * c
                            + Int32(16) * (r >> Int32(1))
                        )
                    sf_row = (
                        Int32(16) * Int32(blk)
                        + (lane >> Int32(2))
                        + Int32(8) * (lane & Int32(1))
                    )
                    sfa_w = ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                    for g in cutlass.range_constexpr(4):
                        fragment = facc[blk][g]
                        d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            fragment[0],
                            fragment[1],
                            fragment[2],
                            fragment[3],
                            a_frag[0],
                            a_frag[1],
                            a_frag[2],
                            a_frag[3],
                            b_lo[g],
                            b_hi[g],
                            sfa_w,
                            sfb_w[g],
                        )
                        fragment[0] = d0
                        fragment[1] = d1
                        fragment[2] = d2
                        fragment[3] = d3

            cute.arch.sync_threads()
            k64_slice += Int32(1)

    @cute.jit
    def _run_task(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_alpha: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
        slot_idx: Int32,
        w_base_off: Int64,
        sfb_base_off: Int64,
        slab_bytes: Int64,
        weight_l2_policy: Uint64,
        prefill_global: cutlass.Float32 = cutlass.Float32(1.0),
    ):
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)

        if cutlass.const_expr(not self.nrv2):
            self._stage_slice(
                intermediate_u32,
                down_b_u32,
                sfb_down,
                smem_base,
                tid,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                Int32(0),
                rows_capacity,
                intermediate_tiles,
                output_n128_tiles,
                slot_idx,
                w_base_off,
                sfb_base_off,
                slab_bytes,
                weight_l2_policy,
            )
            cute.arch.cp_async_commit_group()

        # Each warp owns M64 (four M16 blocks) or M128 x N32 (four n8 groups).
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.tile_m // 16)
        )
        for blk in cutlass.range_constexpr(self.tile_m // 16):
            for nt in cutlass.range_constexpr(4):
                facc[blk][nt].fill(0.0)

        if cutlass.const_expr(self.nrv2):
            a_rows = (valid_rows + Int32(15)) & Int32(-16)
            short_ring = min(7, self.stages * self.stage_bytes // (32 * 36))
            if a_rows <= Int32(32):
                self._nrv2_k_loop(
                    short_ring,
                    32,
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    c,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    a_rows,
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    facc,
                    prefill_global,
                    weight_l2_policy,
                )
            else:
                self._nrv2_k_loop(
                    self.stages,
                    self.tile_m,
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    c,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    a_rows,
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    facc,
                    prefill_global,
                    weight_l2_policy,
                )
        else:
            intermediate_k64_tiles = intermediate_tiles * Int32(2)
            k64_slice = Int32(0)
            while k64_slice < intermediate_k64_tiles:
                stage = k64_slice & Int32(1)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                b_base = stage_base + Int32(self.b_offset)
                sfb_base = stage_base + Int32(self.sfb_offset)

                next_slice = k64_slice + Int32(1)
                if next_slice < intermediate_k64_tiles:
                    self._stage_slice(
                        intermediate_u32,
                        down_b_u32,
                        sfb_down,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        next_slice,
                        rows_capacity,
                        intermediate_tiles,
                        output_n128_tiles,
                        slot_idx,
                        w_base_off,
                        sfb_base_off,
                        slab_bytes,
                        weight_l2_policy,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

                b_lo = cute.make_rmem_tensor((4,), Uint32)
                b_hi = cute.make_rmem_tensor((4,), Uint32)
                sfb_w = cute.make_rmem_tensor((4,), Uint32)
                for g in cutlass.range_constexpr(4):
                    b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    b_lo[g] = ld_shared_u32(b_base + b_row * Int32(32) + Int32(4) * c)
                    b_hi[g] = ld_shared_u32(
                        b_base + b_row * Int32(32) + Int32(4) * c + Int32(16)
                    )
                    sfb_col = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    sfb_w[g] = ld_shared_u32(sfb_base + (sfb_col << Int32(2)))

                for blk in cutlass.range_constexpr(self.tile_m // 16):
                    a_frag = cute.make_rmem_tensor((4,), Uint32)
                    for r in cutlass.range_constexpr(4):
                        a_row = (
                            Int32(16) * Int32(blk)
                            + (lane >> Int32(2))
                            + Int32(8) * (r & Int32(1))
                        )
                        a_frag[r] = ld_shared_u32(
                            a_base
                            + a_row * Int32(32)
                            + Int32(4) * c
                            + Int32(16) * (r >> Int32(1))
                        )
                    sf_row = (
                        Int32(16) * Int32(blk)
                        + (lane >> Int32(2))
                        + Int32(8) * (lane & Int32(1))
                    )
                    sfa_w = ld_shared_u32(sfa_base + (sf_row << Int32(2)))

                    for g in cutlass.range_constexpr(4):
                        fragment = facc[blk][g]
                        d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            fragment[0],
                            fragment[1],
                            fragment[2],
                            fragment[3],
                            a_frag[0],
                            a_frag[1],
                            a_frag[2],
                            a_frag[3],
                            b_lo[g],
                            b_hi[g],
                            sfa_w,
                            sfb_w[g],
                        )
                        fragment[0] = d0
                        fragment[1] = d1
                        fragment[2] = d2
                        fragment[3] = d3

                cute.arch.sync_threads()
                k64_slice += Int32(1)

        # Drain the final (possibly empty) committed group before the task
        # loop reuses the shared pipeline region.
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        scatter_n = Int32(scatter_output.shape[1])
        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        # down_scale = down_alpha[e]: the monolithic NVFP4 kernel applies only
        # the weight dequant alpha at FC2 (the a2 global scale is already
        # folded into the materialized SFA2 plane).
        down_scale = down_alpha[expert_idx].to(cutlass.Float32)
        col_base = (
            output_tile * Int32(self.tile_n) + warp_idx * Int32(32) + (c << Int32(1))
        )
        for nt in cutlass.range_constexpr(4):
            col = col_base + Int32(nt * 8)
            for blk in cutlass.range_constexpr(self.tile_m // 16):
                fragment = facc[blk][nt]
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                if row_lo < valid_rows:
                    phys_row = physical_row_base + row_lo
                    tok = token_map[phys_row].to(Int32)
                    scale = down_scale * token_weights[phys_row].to(cutlass.Float32)
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(
                                scale * fragment[0], scale * fragment[1]
                            ),
                        )
                    else:
                        scatter_add_bf16x2(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            scale * fragment[0],
                            scale * fragment[1],
                        )
                if row_hi < valid_rows:
                    phys_row = physical_row_base + row_hi
                    tok = token_map[phys_row].to(Int32)
                    scale = down_scale * token_weights[phys_row].to(cutlass.Float32)
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(
                                scale * fragment[2], scale * fragment[3]
                            ),
                        )
                    else:
                        scatter_add_bf16x2(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            scale * fragment[2],
                            scale * fragment[3],
                        )

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        w2_prefill_global: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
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
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        rows_capacity = Int32(token_map.shape[0])
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        task_tail = source_m_tiles * Int32(self.source_halves) * output_n128_tiles
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = task_slot % output_n128_tiles
            source_half = task_slot // output_n128_tiles
            if cutlass.const_expr(self.source_halves == 2):
                m_half = source_half & Int32(1)
                source_m_tile = source_half >> Int32(1)
            else:
                m_half = Int32(0)
                source_m_tile = source_half
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            tile_valid_rows = task_valid_rows[phase1_meta].to(Int32)
            valid_rows = tile_valid_rows - m_half * Int32(self.tile_m)
            valid_rows = cutlass.min(valid_rows, Int32(self.tile_m))
            valid_rows = cutlass.max(valid_rows, Int32(0))
            if valid_rows > Int32(0):
                exp_tiles = expert_tile_base[expert_idx + Int32(1)].to(
                    Int32
                ) - expert_tile_base[expert_idx].to(Int32)
                weight_l2_policy = select_weight_l2_policy(
                    (
                        (exp_tiles == Int32(1))
                        & (tile_valid_rows <= Int32(self.tile_m))
                    ).to(Int32)
                )
                expert_prefill_global = (
                    w2_prefill_global[expert_idx].to(cutlass.Float32)
                    if cutlass.const_expr(self.nrv2_rescale_scales)
                    else cutlass.Float32(1.0)
                )
                self._run_task(
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    scatter_output,
                    token_map,
                    token_weights,
                    down_alpha,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    expert_idx,
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    weight_l2_policy,
                    expert_prefill_global,
                )
            task_slot += Int32(gdimz)

    @cute.jit
    def launch_direct_pool(
        self,
        intermediate_u32: cute.Tensor,
        device_pool_u32: cute.Tensor,
        device_pool_u8: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        slot_map: cute.Tensor,
        active_flag: cute.Tensor,
        down_alpha: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
        w_base_off: cutlass.Int64,
        sfb_base_off: cutlass.Int64,
        slab_bytes: cutlass.Int64,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel_direct_pool(
            intermediate_u32,
            device_pool_u32,
            device_pool_u8,
            scatter_output,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            slot_map,
            active_flag,
            down_alpha,
            intermediate_tiles,
            output_n128_tiles,
            w_base_off,
            sfb_base_off,
            slab_bytes,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.kernel
    def kernel_direct_pool(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        slot_map: cute.Tensor,
        active_flag: cute.Tensor,
        down_alpha: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
        w_base_off: cutlass.Int64,
        sfb_base_off: cutlass.Int64,
        slab_bytes: cutlass.Int64,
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
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if active_flag[Int32(0)].to(Int32) != Int32(0):
            rows_capacity = Int32(token_map.shape[0])
            num_experts = Int32(expert_tile_base.shape[0] - 1)
            source_m_tiles = expert_tile_base[num_experts].to(Int32)
            task_tail = source_m_tiles * Int32(self.source_halves) * output_n128_tiles
            task_slot = Int32(bidz)
            while task_slot < task_tail:
                output_tile = task_slot % output_n128_tiles
                source_half = task_slot // output_n128_tiles
                if cutlass.const_expr(self.source_halves == 2):
                    m_half = source_half & Int32(1)
                    source_m_tile = source_half >> Int32(1)
                else:
                    m_half = Int32(0)
                    source_m_tile = source_half
                phase1_meta = source_m_tile * intermediate_tiles
                expert_idx = task_expert[phase1_meta].to(Int32)
                slot_idx = slot_map[expert_idx].to(Int32)
                tile_valid_rows = task_valid_rows[phase1_meta].to(Int32)
                valid_rows = tile_valid_rows - m_half * Int32(self.tile_m)
                valid_rows = cutlass.min(valid_rows, Int32(self.tile_m))
                valid_rows = cutlass.max(valid_rows, Int32(0))
                if valid_rows > Int32(0) and slot_idx >= Int32(0):
                    exp_tiles = expert_tile_base[expert_idx + Int32(1)].to(
                        Int32
                    ) - expert_tile_base[expert_idx].to(Int32)
                    weight_l2_policy = select_weight_l2_policy(
                        (
                            (exp_tiles == Int32(1))
                            & (tile_valid_rows <= Int32(self.tile_m))
                        ).to(Int32)
                    )
                    self._run_task(
                        intermediate_u32,
                        down_b_u32,
                        sfb_down,
                        scatter_output,
                        token_map,
                        token_weights,
                        down_alpha,
                        smem_base,
                        tid,
                        warp_idx,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        valid_rows,
                        rows_capacity,
                        intermediate_tiles,
                        output_n128_tiles,
                        slot_idx,
                        w_base_off,
                        sfb_base_off,
                        slab_bytes,
                        weight_l2_policy,
                    )
                task_slot += Int32(gdimz)


__all__ = ["Nvfp4MaterializedPhase2Kernel"]
