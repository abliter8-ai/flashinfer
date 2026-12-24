"""Standalone materialized-NVFP4 FC1 kernel for dense prefill regimes.

The dynamic front-end still owns routing, input quantization, and publication
of the compact expert-major packed-A (E2M1x2) + SFA (E4M3 K/16, F8_128x4
swizzle) domain.  This kernel consumes that domain as M64xN128 tasks,
computes gate and up together in one K sweep with the SM120 native NVFP4
block-scaled QMMA (``kind::mxf4nvf4`` ``scale_vec::4X`` m16n8k64), applies
SiLU(gate)*up with the monolithic kernel's alpha semantics, and requantizes
the intermediate to NVFP4 (per-16 E4M3 block scale) into the caller-owned
intermediate workspace. ``fast_math`` selects reciprocal-based FP4 conversion;
otherwise quantization uses FP4 rounding thresholds, matching the dynamic kernel.

The published weight contract is the original (non-repacked) swizzled
block-scale FP4 tensors: ``w13_b`` is the packed E2M1 payload
``[w1_n, K, E]`` (K-major rows) and ``sfb_w13`` the F8_128x4-swizzled E4M3
scale plane.  Keeping the compute body separate from routing and FC2 removes
the monolithic kernel's register/shared-memory union.  The launch has a
fixed two-CTA-per-SM capacity and uses only caller-owned storage, so it is
safe to capture and replay without host reads or allocations.

Intermediate workspace layout (caller-owned ``intermediate_u32``):

- Payload plane: row-major ``[physical_row][intermediate_tiles * 16]`` u32;
  K128 slice ``t`` of a row occupies words ``[16*t, 16*t + 16)`` as packed
  E2M1 bytes (64 bytes per slice).
- Scale plane: ``[intermediate_tiles][rows_capacity][2]`` u32 appended after
  ``rows_capacity * words_per_row`` words; word pair ``2*row + {0, 1}`` of
  slice ``t`` holds the eight E4M3 block scales of that row's slice, low
  word first (k16 blocks 0..3 / 4..7).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async4_shared_global_pred,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    get_ptr_as_int64,
    ld_global_nc_u64,
    ld_shared_u8,
    ld_shared_u16_zx,
    shared_ptr_to_u32,
    st_global_u64,
    st_global_u32,
    st_shared_u8,
)
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.atomics import (
    ld_shared_bf16_to_f32,
    ld_shared_u32,
    st_shared_u32,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.quantization import (
    nrv2_fp4_word,
    nrv2_rescale_e4m3_mag,
    quantize_block_fp4,
    quantize_block_fp4_fast,
)
from b12x._lib.quant.csf_blocks import BlockStorageLayout, csf_group_bounds_nc
from b12x.moe._shared.kernels._nrv2_helpers import (
    NRV2_SCALE_SLOT_BYTES,
    W2S_TABLE_BYTES,
    _nrv2_pipeline,
    nrv2_b_fragments,
    nrv2_row_shift,
    nrv2_slot_bytes,
    nrv2_slot_offset,
    nrv2_window_count,
    nrv_w2s_build_table,
    nrv_w2s_map_word,
    nrv_w2s_sfb,
    ld_global_nc_l2_hint_u8,
    ld_global_nc_l2_hint_u16,
    select_weight_l2_policy,
    stage_nrv2_seed_block,
)


@cute.jit
def stage_nrv2_b_k64(
    packed: cute.Tensor,
    signed_scales: cute.Tensor,
    b_base: Int32,
    sfb_base: Int32,
    row_base: Int64,
    k128_tiles: Int32,
    k64_slice: Int32,
    tid: Int32,
    prefill_global: cutlass.Float32 = cutlass.Float32(1.0),
    rescale_scales: cutlass.Constexpr[bool] = False,
):
    """Decode one N128/K64 compact tile into the phase kernel's linear B rows."""
    seeds = cute.make_tensor(
        cute.recast_ptr(packed.iterator, dtype=cutlass.Uint16),
        cute.make_layout((cute.size(packed),)),
    )
    scales = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint8),
        cute.make_layout((cute.size(packed) // 16,)),
    )
    for step in cutlass.range_constexpr(8):
        index = tid + Int32(step * 128)
        row = index >> Int32(3)
        word = index & Int32(7)
        global_row = row_base + Int64(row)
        scale = scales[global_row * Int64(k128_tiles) + Int64(k64_slice // 2)].to(
            Uint32
        )
        seed = seeds[
            global_row * Int64(k128_tiles * Int32(16))
            + Int64(k64_slice * Int32(8) + word)
        ].to(Uint32)
        st_shared_u32(
            b_base + row * Int32(32) + word * Int32(4), nrv2_fp4_word(seed, scale)
        )
    scale = scales[
        (row_base + Int64(tid)) * Int64(k128_tiles) + Int64(k64_slice // 2)
    ].to(Uint32)
    mag = scale & Uint32(127)
    if cutlass.const_expr(rescale_scales):
        mag = nrv2_rescale_e4m3_mag(mag, prefill_global)
    st_shared_u32(sfb_base + tid * Int32(4), mag * Uint32(0x01010101))


class Nvfp4MaterializedPhase1Kernel:
    """Compute one M64 chunk of each published FC1 source tile per task."""

    tile_m = 64
    source_tile_m = 128
    tile_n = 128
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2

    # Per-stage shared geometry.  Each stage holds one K64 FP4 slice:
    # - A payload: M64 rows x 32 packed bytes, row-major (stage = k64 slice).
    # - A scale: M64 packed K64 scale words (4 E4M3 bytes per row), gathered
    #   from the published F8_128x4-swizzled SFA plane.
    # - Gate and up B payloads: N128 weight rows x 32 packed bytes each.
    # - Gate and up SFB: N128 packed K64 scale words each.
    a_payload_bytes = tile_m * 32
    a_scale_bytes = tile_m * 4
    b_payload_bytes = tile_n * 32
    sfb_bytes = tile_n * 4

    a_offset = 0
    sfa_offset = a_offset + a_payload_bytes
    gate_b_offset = sfa_offset + a_scale_bytes
    up_b_offset = gate_b_offset + b_payload_bytes
    gate_sfb_offset = up_b_offset + b_payload_bytes
    up_sfb_offset = gate_sfb_offset + sfb_bytes
    stage_bytes = up_sfb_offset + sfb_bytes
    pipeline_bytes = stages * stage_bytes

    # The post-MMA activation tile reuses the pipeline union after all
    # asynchronous copies have drained (identical to the w4a8 phase 1).
    epilogue_bytes = tile_m * tile_n * 2
    shared_bytes = max(pipeline_bytes, epilogue_bytes)
    shared_words = (shared_bytes + 3) // 4

    def __init__(
        self,
        *,
        fast_math: bool = False,
        source_tile_m: int = 128,
        activation: str = "silu",
        w13_layout: str = "w13",
        nrv2: bool = False,
        nrv2_rescale_scales: bool = False,
        _compute_tile_m: int = 64,
        swiglu_limit: float | None = None,
        swiglu_clamp_after_silu: bool = False,
        use_slot_map: bool = False,
        per_expert_a2: bool = True,
        csf_inline_scales: bool = False,
        k: int = 0,
        inter: int = 0,
        num_experts: int = 0,
    ):
        if _compute_tile_m not in (64, 128):
            raise ValueError("Private compute M must be 64 or 128")
        if _compute_tile_m == 128:
            if source_tile_m != 128 or activation != "relu2":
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
            self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
            self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
            self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
            self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
            self.stage_bytes = self.up_sfb_offset + self.sfb_bytes
            self.pipeline_bytes = self.stages * self.stage_bytes
            self.epilogue_bytes = self.tile_m * self.tile_n * 2
            self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
            self.shared_words = (self.shared_bytes + 3) // 4
        if source_tile_m not in (64, 128):
            raise ValueError(
                f"materialized phase 1 source_tile_m must be 64 or 128, got {source_tile_m}"
            )
        if activation not in {"silu", "relu2"}:
            raise ValueError(
                f"materialized NVFP4 phase 1 requires silu or relu2, got {activation!r}"
            )
        if w13_layout not in ("w13", "w31"):
            raise ValueError(
                f"materialized NVFP4 phase 1 requires w13_layout in ('w13', 'w31'), got {w13_layout!r}"
            )
        self.activation = activation
        self.is_gated = activation == "silu"
        self.nrv2 = bool(nrv2)
        self.nrv2_rescale_scales = bool(nrv2_rescale_scales)
        if self.nrv2_rescale_scales and not self.nrv2:
            raise ValueError("NRV2 scale rescaling requires NRV2 weights")
        if self.nrv2 and self.is_gated:
            raise ValueError("Compact staged NRV2 requires ReLU2")
        self.fast_math = bool(fast_math)
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.w13_layout = str(w13_layout)
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.use_slot_map = bool(use_slot_map)
        self.per_expert_a2 = bool(per_expert_a2)
        self.csf_inline_scales = bool(csf_inline_scales)
        if self.csf_inline_scales:
            if self.nrv2:
                raise ValueError(
                    "materialized NVFP4 phase 1 inline CSF scales do not support NRV2 weights"
                )
            if self.threads_per_cta != self.tile_n or self.tile_n != 128:
                raise ValueError(
                    "materialized NVFP4 phase 1 inline CSF scales require "
                    f"threads_per_cta == tile_n == 128, got {self.threads_per_cta} and {self.tile_n}"
                )
            csf13 = BlockStorageLayout(
                (2 if self.is_gated else 1) * int(inter),
                int(k) // 16,
                int(num_experts),
                "nvfp4",
                group_records=True,
            )
            self.csf13_rows = csf13.rows
            self.csf13_col_groups = csf13.column_groups
            self.csf13_code_bytes = csf13.code_bytes
            self.csf13_bases = csf13.bases
            self.csf13_codes = csf13.codes
            self.csf13_page_bases = csf13.page_bases
            self.csf13_offsets = csf13.offsets
            self.csf13_source_records = csf13.source_records
            self.csf13_pages = csf13.pages
            self.csf13_prefixes = csf13.prefixes
        else:
            self.csf13_rows = 0
            self.csf13_col_groups = 0
            self.csf13_code_bytes = 0
            self.csf13_bases = 0
            self.csf13_codes = 0
            self.csf13_page_bases = 0
            self.csf13_offsets = 0
            self.csf13_source_records = 0
            self.csf13_pages = 0
            self.csf13_prefixes = 0
        self.nrv2_chunks = 0
        self.nrv2_slots = 0
        self.nrv2_slot_bytes = 0
        self.w2s_table_offset = 0
        if self.nrv2:
            self.nrv2_chunks, self.nrv2_slots, self.stages = _nrv2_pipeline(
                self.is_gated, self.tile_m
            )
            self.a_offset = 0
            self.sfa_offset = self.a_payload_bytes
            self.stage_bytes = self.sfa_offset + self.a_scale_bytes
            self.nrv2_slot_bytes = nrv2_slot_bytes(self.nrv2_chunks)
            self.up_b_offset = self.stages * self.stage_bytes
            self.gate_b_offset = (
                self.up_b_offset + self.nrv2_slots * self.nrv2_slot_bytes
            )
            halves = 2 if self.is_gated else 1
            self.pipeline_bytes = (
                self.up_b_offset + halves * self.nrv2_slots * self.nrv2_slot_bytes
            )
            self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
            if self.nrv2_rescale_scales:
                self.w2s_table_offset = (self.shared_bytes + 15) // 16 * 16
                self.shared_bytes = self.w2s_table_offset + W2S_TABLE_BYTES
            self.shared_words = (self.shared_bytes + 3) // 4

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        w13_n128_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        *,
        w13_prefill_global: cute.Tensor | None = None,
    ):
        prefill_global = (
            alpha
            if cutlass.const_expr(w13_prefill_global is None)
            else w13_prefill_global
        )
        self.kernel(
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            scale_storage,
            cute.recast_tensor(w13_b, cutlass.Uint32),
            sfb_w13,
            intermediate_u32,
            token_map,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            alpha,
            global_scale,
            prefill_global,
            input_k128_tiles,
            intermediate_tiles,
            w13_n128_tiles,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.jit
    def _stage_slice(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        w13_n128_tiles: Int32,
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
            gate_b_base = stage_base
            up_b_base = stage_base
            gate_sfb_base = stage_base
            up_sfb_base = stage_base
        else:
            stage = k64_slice & Int32(1)
            stage_base = smem_base + stage * Int32(self.stage_bytes)
            a_base = stage_base + Int32(self.a_offset)
            sfa_base = stage_base + Int32(self.sfa_offset)
            gate_b_base = stage_base + Int32(self.gate_b_offset)
            up_b_base = stage_base + Int32(self.up_b_offset)
            gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
            up_sfb_base = stage_base + Int32(self.up_sfb_offset)

        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_token = input_k128_tiles * Int32(16)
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
                    Int64(physical_row_base + row) * Int64(words_per_token)
                    + Int64(k64_slice * Int32(8))
                    + Int64(vec * Int32(4))
                )
                cp_async4_shared_global(
                    a_base + row * Int32(32) + (vec << Int32(4)),
                    get_ptr_as_int64(packed_a_u32, src_word),
                )

        # One packed K64 scale word per activation row, gathered from the
        # published expert-major F8_128x4-swizzled SFA plane.
        if tid < a_row_limit:
            phys_row = physical_row_base + tid
            sf_atom = phys_row >> Int32(7)
            sf_row = phys_row & Int32(127)
            sf_src = (
                Int64(sf_atom) * Int64(input_k128_tiles * Int32(2)) * Int64(512)
                + Int64(k64_slice * Int32(512))
                + Int64((sf_row % Int32(32)) * Int32(16))
                + Int64((sf_row >> Int32(5)) * Int32(4))
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(scale_storage, sf_src),
            )

        if cutlass.const_expr(self.nrv2):
            pass  # Compact seeds arrive in aligned row windows (_stage_nrv2_block).
        else:
            # B payload: the published w13 payload is plain row-major
            # [E][w1_n][K/2 bytes]; w13_layout=="w13" packs [up, gate] across N,
            # while "w31" packs [gate, up].  ReLU2 has a single FC1 half at
            # output_tile.  Pool-scaled weight-row offsets stay Int64.
            w13_row_words = input_k128_tiles * Int32(16)
            up_tile = (
                output_tile
                if cutlass.const_expr(not self.is_gated or self.w13_layout == "w13")
                else output_tile + intermediate_tiles
            )
            gate_tile = (
                output_tile + intermediate_tiles
                if cutlass.const_expr(self.w13_layout == "w13")
                else output_tile
            )
            if cutlass.const_expr(self.use_slot_map):
                w_slot_word_base = (w_base_off + Int64(slot_idx) * slab_bytes) >> Int64(
                    2
                )
                up_word_base = w_slot_word_base + Int64(up_tile) * Int64(
                    self.tile_n
                ) * Int64(w13_row_words)
                gate_word_base = w_slot_word_base + Int64(gate_tile) * Int64(
                    self.tile_n
                ) * Int64(w13_row_words)
            else:
                expert_row_base = Int64(expert_idx) * Int64(w13_n128_tiles) * Int64(128)
                up_word_base = (
                    expert_row_base + Int64(up_tile) * Int64(self.tile_n)
                ) * Int64(w13_row_words)
                gate_word_base = (
                    expert_row_base + Int64(gate_tile) * Int64(self.tile_n)
                ) * Int64(w13_row_words)
            for half in cutlass.range_constexpr(2 if self.is_gated else 1):
                if cutlass.const_expr(half == 0):
                    b_base = up_b_base
                    word_base = up_word_base
                else:
                    b_base = gate_b_base
                    word_base = gate_word_base
                for i in cutlass.range_constexpr(
                    (self.tile_n * 2 + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(self.tile_n * 2):
                        row = idx >> Int32(1)
                        vec = idx & Int32(1)
                        src_word = (
                            word_base
                            + Int64(row) * Int64(w13_row_words)
                            + Int64(k64_slice * Int32(8))
                            + Int64(vec * Int32(4))
                        )
                        cp_async4_shared_global_l2hint(
                            b_base + row * Int32(32) + (vec << Int32(4)),
                            get_ptr_as_int64(w13_b_u32, src_word),
                            weight_l2_policy,
                        )

            # One packed K64 scale word per weight row, either decoded inline from
            # resident destination=0 NVFP4 CSF storage (indexed by logical expert)
            # or gathered from the published F8_128x4-swizzled sfb_w13 plane.
            if cutlass.const_expr(self.csf_inline_scales):
                csf_base = get_ptr_as_int64(sfb_w13, Int64(0))
                val_off = ld_global_nc_u64(csf_base).to(Int64)
                lane32 = tid & Int32(31)
                quarter = tid >> Int32(5)
                eid_bases = (
                    csf_base
                    + Int64(self.csf13_bases)
                    + Int64(expert_idx) * Int64(self.csf13_rows)
                )
                eid_codes = (
                    csf_base
                    + Int64(self.csf13_codes)
                    + Int64(expert_idx) * Int64(self.csf13_code_bytes)
                )
                up_group = up_tile * Int32(self.csf13_col_groups) + k64_slice
                up_base_u32 = ld_global_nc_l2_hint_u8(
                    eid_bases
                    + Int64(up_tile * Int32(128) + lane32 * Int32(4) + quarter),
                    weight_l2_policy,
                ).to(Uint32) * Uint32(0x01010101)
                up_code16 = ld_global_nc_l2_hint_u16(
                    eid_codes
                    + Int64(up_group) * Int64(256)
                    + Int64(lane32 * Int32(8) + quarter * Int32(2)),
                    weight_l2_policy,
                ).to(Uint32)
                up_sfa = up_base_u32 + (
                    byte_perm(up_code16, up_code16 >> Uint32(4), Int32(0x5140))
                    & Uint32(0x0F0F0F0F)
                )
                st_shared_u32(up_sfb_base + (tid << Int32(2)), up_sfa)
                up_first, up_end = csf_group_bounds_nc(
                    csf_base,
                    expert_idx,
                    up_group,
                    page_bases_off=self.csf13_page_bases,
                    offsets_off=self.csf13_offsets,
                    pages=self.csf13_pages,
                    prefixes=self.csf13_prefixes,
                    cache_policy=weight_l2_policy,
                )
                if cutlass.const_expr(self.is_gated):
                    gt_group = gate_tile * Int32(self.csf13_col_groups) + k64_slice
                    gt_base_u32 = ld_global_nc_l2_hint_u8(
                        eid_bases
                        + Int64(gate_tile * Int32(128) + lane32 * Int32(4) + quarter),
                        weight_l2_policy,
                    ).to(Uint32) * Uint32(0x01010101)
                    gt_code16 = ld_global_nc_l2_hint_u16(
                        eid_codes
                        + Int64(gt_group) * Int64(256)
                        + Int64(lane32 * Int32(8) + quarter * Int32(2)),
                        weight_l2_policy,
                    ).to(Uint32)
                    gt_sfa = gt_base_u32 + (
                        byte_perm(gt_code16, gt_code16 >> Uint32(4), Int32(0x5140))
                        & Uint32(0x0F0F0F0F)
                    )
                    st_shared_u32(gate_sfb_base + (tid << Int32(2)), gt_sfa)
                    gt_first, gt_end = csf_group_bounds_nc(
                        csf_base,
                        expert_idx,
                        gt_group,
                        page_bases_off=self.csf13_page_bases,
                        offsets_off=self.csf13_offsets,
                        pages=self.csf13_pages,
                        prefixes=self.csf13_prefixes,
                        cache_policy=weight_l2_policy,
                    )
                else:
                    gt_first = Uint32(0)
                    gt_end = Uint32(0)
                if up_first < up_end or gt_first < gt_end:
                    cute.arch.sync_threads()
                    pos_base = csf_base + Int64(self.csf13_source_records)
                    val_base = csf_base + val_off
                    entry = up_first.to(Int64) + Int64(tid)
                    end_i64 = up_end.to(Int64)
                    while entry < end_i64:
                        p_u32 = ld_global_nc_l2_hint_u16(
                            pos_base + entry * Int64(2), weight_l2_policy
                        ).to(Uint32)
                        if p_u32 < Uint32(self.sfb_bytes):
                            v_u8 = ld_global_nc_l2_hint_u8(
                                val_base + entry, weight_l2_policy
                            )
                            st_shared_u8(up_sfb_base + p_u32.to(Int32), v_u8)
                        entry = entry + Int64(self.threads_per_cta)
                    if cutlass.const_expr(self.is_gated):
                        entry = gt_first.to(Int64) + Int64(tid)
                        end_i64 = gt_end.to(Int64)
                        while entry < end_i64:
                            p_u32 = ld_global_nc_l2_hint_u16(
                                pos_base + entry * Int64(2), weight_l2_policy
                            ).to(Uint32)
                            if p_u32 < Uint32(self.sfb_bytes):
                                v_u8 = ld_global_nc_l2_hint_u8(
                                    val_base + entry, weight_l2_policy
                                )
                                st_shared_u8(gate_sfb_base + p_u32.to(Int32), v_u8)
                            entry = entry + Int64(self.threads_per_cta)
            else:
                sfb_atom_bytes = Int64(input_k128_tiles * Int32(2)) * Int64(512)
                if cutlass.const_expr(self.use_slot_map):
                    sfb_slot_base = sfb_base_off + Int64(slot_idx) * slab_bytes
                else:
                    # Publisher planes are compact: one padded 128-row atom contributes
                    # k4*512 bytes, and each expert holds w13_n128_tiles atoms.
                    sfb_slot_base = (
                        Int64(expert_idx) * Int64(w13_n128_tiles) * sfb_atom_bytes
                    )
                for half in cutlass.range_constexpr(2 if self.is_gated else 1):
                    if cutlass.const_expr(half == 0):
                        sfb_base = up_sfb_base
                        n_local = up_tile * Int32(self.tile_n) + tid
                    else:
                        sfb_base = gate_sfb_base
                        n_local = gate_tile * Int32(self.tile_n) + tid
                    if tid < Int32(self.tile_n):
                        sf_src = (
                            sfb_slot_base
                            + Int64(n_local >> Int32(7)) * sfb_atom_bytes
                            + Int64(k64_slice * Int32(512))
                            + Int64(((n_local & Int32(127)) % Int32(32)) * Int32(16))
                            + Int64(((n_local & Int32(127)) >> Int32(5)) * Int32(4))
                        )
                        cp_async_u32_shared_global_l2hint(
                            sfb_base + (tid << Int32(2)),
                            get_ptr_as_int64(sfb_w13, sf_src),
                            weight_l2_policy,
                        )

    @cute.jit
    def _stage_nrv2_block(
        self,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        block: Int32,
        input_k128_tiles: Int32,
        w13_n128_tiles: Int32,
        weight_l2_policy: Uint64,
    ):
        row_base = (
            Int64(expert_idx) * Int64(w13_n128_tiles) + Int64(output_tile)
        ) * Int64(128)
        slot = (block % Int32(self.nrv2_slots)) * Int32(self.nrv2_slot_bytes)
        stage_nrv2_seed_block(
            w13_b_u32,
            sfb_w13,
            smem_base + Int32(self.up_b_offset) + slot,
            row_base,
            input_k128_tiles,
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
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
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
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        w13_n128_tiles: Int32,
        up_acc,
        prefill_global: cutlass.Float32,
        weight_l2_policy: Uint64,
    ):
        """NRV2 K sweep with 3-slot 64 B seed windows and optional W2-s SMEM LUT."""
        if cutlass.const_expr(self.nrv2_rescale_scales):
            nrv_w2s_build_table(
                smem_base + Int32(self.w2s_table_offset),
                tid,
                self.threads_per_cta,
                prefill_global,
            )
        input_k64_tiles = input_k128_tiles * Int32(2)
        num_windows = nrv2_window_count(input_k128_tiles, self.nrv2_chunks)
        for b in cutlass.range_constexpr(self.nrv2_slots - 1):
            if Int32(b) < num_windows:
                self._stage_nrv2_block(
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    Int32(b),
                    input_k128_tiles,
                    w13_n128_tiles,
                    weight_l2_policy,
                )
        for s in cutlass.range_constexpr(ring - 1):
            if Int32(s) < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    Int32(s),
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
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
        while k64_slice < input_k64_tiles:
            stage_base = smem_base + (k64_slice % Int32(ring)) * Int32(ring_rows * 36)
            a_base = stage_base
            sfa_base = stage_base + Int32(ring_rows * 32)
            if k64_slice % Int32(self.nrv2_chunks) == Int32(0):
                next_block = k64_slice // Int32(self.nrv2_chunks) + Int32(
                    self.nrv2_slots - 1
                )
                if next_block < num_windows:
                    self._stage_nrv2_block(
                        w13_b_u32,
                        sfb_w13,
                        smem_base,
                        tid,
                        expert_idx,
                        output_tile,
                        next_block,
                        input_k128_tiles,
                        w13_n128_tiles,
                        weight_l2_policy,
                    )
            next_slice = k64_slice + Int32(ring - 1)
            if next_slice < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    next_slice,
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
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

            up_b_lo = cute.make_rmem_tensor((4,), Uint32)
            up_b_hi = cute.make_rmem_tensor((4,), Uint32)
            up_sfb_w = cute.make_rmem_tensor((4,), Uint32)
            nrv2_b_fragments(
                smem_base + Int32(self.up_b_offset),
                self.nrv2_slots,
                self.nrv2_slot_bytes,
                input_k128_tiles,
                k64_slice,
                self.nrv2_chunks,
                warp_idx,
                lane,
                up_b_lo,
                up_b_hi,
                up_sfb_w,
            )
            if cutlass.const_expr(self.nrv2_rescale_scales):
                nrv_w2s_sfb(up_sfb_w, smem_base + Int32(self.w2s_table_offset), True)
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
                        up_fragment = up_acc[blk][g]
                        u0, u1, u2, u3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            up_fragment[0],
                            up_fragment[1],
                            up_fragment[2],
                            up_fragment[3],
                            a_frag[0],
                            a_frag[1],
                            a_frag[2],
                            a_frag[3],
                            up_b_lo[g],
                            up_b_hi[g],
                            sfa_w,
                            up_sfb_w[g],
                        )
                        up_fragment[0] = u0
                        up_fragment[1] = u1
                        up_fragment[2] = u2
                        up_fragment[3] = u3

            cute.arch.sync_threads()
            k64_slice += Int32(1)

    @cute.jit
    def _activated_value(
        self,
        gate: cutlass.Float32,
        up: cutlass.Float32,
        alpha_value: cutlass.Float32,
    ) -> cutlass.Float32:
        if cutlass.const_expr(self.activation == "relu2"):
            value = alpha_value * up
            value = cutlass.max(value, cutlass.Float32(0.0))
            return value * value
        else:
            gate = alpha_value * gate
            up = alpha_value * up
            if cutlass.const_expr(self.has_swiglu_limit):
                limit = cutlass.Float32(self.swiglu_limit)
                neg_limit = cutlass.Float32(-self.swiglu_limit)
                if cutlass.const_expr(not self.swiglu_clamp_after_silu):
                    if gate > limit:
                        gate = limit
                if up > limit:
                    up = limit
                if up < neg_limit:
                    up = neg_limit
            sigmoid = cute.arch.rcp_approx(
                cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=self.fast_math)
            )
            activated = gate * sigmoid
            if cutlass.const_expr(
                self.has_swiglu_limit and self.swiglu_clamp_after_silu
            ):
                if activated > cutlass.Float32(self.swiglu_limit):
                    activated = cutlass.Float32(self.swiglu_limit)
            return activated * up

    @cute.jit
    def _run_task(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        w13_n128_tiles: Int32,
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
                packed_a_u32,
                scale_storage,
                w13_b_u32,
                sfb_w13,
                smem_base,
                tid,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                Int32(0),
                input_k128_tiles,
                intermediate_tiles,
                w13_n128_tiles,
                slot_idx,
                w_base_off,
                sfb_base_off,
                slab_bytes,
                weight_l2_policy,
            )
            cute.arch.cp_async_commit_group()

        # Keep each MMA's four accumulator registers as an independent
        # fragment (avoids the 4.6 lowering's pack/unpack around loop-carried
        # values; identical to the w4a8 phase 1 structure).  Each warp owns
        # M64 (four M16 blocks) or M128 x N32 (four n8 groups).
        gate_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.tile_m // 16)
        )
        up_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.tile_m // 16)
        )
        for blk in cutlass.range_constexpr(self.tile_m // 16):
            for nt in cutlass.range_constexpr(4):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)

        if cutlass.const_expr(self.nrv2):
            a_rows = (valid_rows + Int32(15)) & Int32(-16)
            self._nrv2_k_loop(
                self.stages,
                self.tile_m,
                packed_a_u32,
                scale_storage,
                w13_b_u32,
                sfb_w13,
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
                input_k128_tiles,
                intermediate_tiles,
                w13_n128_tiles,
                up_acc,
                prefill_global,
                weight_l2_policy,
            )
        else:
            input_k64_tiles = input_k128_tiles * Int32(2)
            k64_slice = Int32(0)
            while k64_slice < input_k64_tiles:
                stage = k64_slice & Int32(1)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                gate_b_base = stage_base + Int32(self.gate_b_offset)
                up_b_base = stage_base + Int32(self.up_b_offset)
                gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
                up_sfb_base = stage_base + Int32(self.up_sfb_offset)

                next_slice = k64_slice + Int32(1)
                if next_slice < input_k64_tiles:
                    self._stage_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_b_u32,
                        sfb_w13,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        next_slice,
                        input_k128_tiles,
                        intermediate_tiles,
                        w13_n128_tiles,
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

                gate_b_lo = cute.make_rmem_tensor((4,), Uint32)
                gate_b_hi = cute.make_rmem_tensor((4,), Uint32)
                up_b_lo = cute.make_rmem_tensor((4,), Uint32)
                up_b_hi = cute.make_rmem_tensor((4,), Uint32)
                gate_sfb_w = cute.make_rmem_tensor((4,), Uint32)
                up_sfb_w = cute.make_rmem_tensor((4,), Uint32)
                for g in cutlass.range_constexpr(4):
                    b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    if cutlass.const_expr(self.is_gated):
                        gate_b_lo[g] = ld_shared_u32(
                            gate_b_base + b_row * Int32(32) + Int32(4) * c
                        )
                        gate_b_hi[g] = ld_shared_u32(
                            gate_b_base + b_row * Int32(32) + Int32(4) * c + Int32(16)
                        )
                    up_b_lo[g] = ld_shared_u32(
                        up_b_base + b_row * Int32(32) + Int32(4) * c
                    )
                    up_b_hi[g] = ld_shared_u32(
                        up_b_base + b_row * Int32(32) + Int32(4) * c + Int32(16)
                    )
                    sfb_col = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    if cutlass.const_expr(self.is_gated):
                        gate_sfb_w[g] = ld_shared_u32(
                            gate_sfb_base + (sfb_col << Int32(2))
                        )
                    up_sfb_w[g] = ld_shared_u32(up_sfb_base + (sfb_col << Int32(2)))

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
                        if cutlass.const_expr(self.is_gated):
                            gate_fragment = gate_acc[blk][g]
                            g0, g1, g2, g3 = nvfp4_mma_m16n8k64_f32_e2m1(
                                gate_fragment[0],
                                gate_fragment[1],
                                gate_fragment[2],
                                gate_fragment[3],
                                a_frag[0],
                                a_frag[1],
                                a_frag[2],
                                a_frag[3],
                                gate_b_lo[g],
                                gate_b_hi[g],
                                sfa_w,
                                gate_sfb_w[g],
                            )
                            gate_fragment[0] = g0
                            gate_fragment[1] = g1
                            gate_fragment[2] = g2
                            gate_fragment[3] = g3
                        up_fragment = up_acc[blk][g]
                        u0, u1, u2, u3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            up_fragment[0],
                            up_fragment[1],
                            up_fragment[2],
                            up_fragment[3],
                            a_frag[0],
                            a_frag[1],
                            a_frag[2],
                            a_frag[3],
                            up_b_lo[g],
                            up_b_hi[g],
                            sfa_w,
                            up_sfb_w[g],
                        )
                        up_fragment[0] = u0
                        up_fragment[1] = u1
                        up_fragment[2] = u2
                        up_fragment[3] = u3

                cute.arch.sync_threads()
                k64_slice += Int32(1)

        # The pipeline region aliases the activation staging tile below.  The
        # final (possibly empty) committed group must be fully retired before
        # those shared addresses are repurposed by ordinary stores.
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        # alpha_value = alpha[e]: the monolithic NVFP4 kernel applies only
        # the weight dequant alpha at FC1 (the a1 global scale is already
        # folded into the published SFA plane).
        alpha_value = alpha[expert_idx].to(cutlass.Float32)
        quant_gs = (
            global_scale[expert_idx].to(cutlass.Float32)
            if cutlass.const_expr(self.per_expert_a2)
            else global_scale[Int32(0)].to(cutlass.Float32)
        )
        epilogue_base = smem_base
        col_base = warp_idx * Int32(32) + (c << Int32(1))
        for nt in cutlass.range_constexpr(4):
            col = col_base + Int32(nt * 8)
            for blk in cutlass.range_constexpr(self.tile_m // 16):
                gate_fragment = gate_acc[blk][nt]
                up_fragment = up_acc[blk][nt]
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                act0 = self._activated_value(
                    gate_fragment[0], up_fragment[0], alpha_value
                )
                act1 = self._activated_value(
                    gate_fragment[1], up_fragment[1], alpha_value
                )
                act2 = self._activated_value(
                    gate_fragment[2], up_fragment[2], alpha_value
                )
                act3 = self._activated_value(
                    gate_fragment[3], up_fragment[3], alpha_value
                )
                st_shared_u32(
                    epilogue_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                    pack_f32x2_to_bfloat2(act0, act1),
                )
                st_shared_u32(
                    epilogue_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                    pack_f32x2_to_bfloat2(act2, act3),
                )

        cute.arch.sync_threads()

        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(16)
        if tid < valid_rows:
            phys_row = physical_row_base + tid
            scale_word_lo = Uint32(0)
            scale_word_hi = Uint32(0)
            for block in cutlass.range_constexpr(8):
                values = cute.make_rmem_tensor((16,), cutlass.Float32)
                block_max = cutlass.Float32(0.0)
                for elem in cutlass.range_constexpr(16):
                    value = ld_shared_bf16_to_f32(
                        epilogue_base
                        + (tid * Int32(self.tile_n) + Int32(block * 16 + elem))
                        * Int32(2)
                    )
                    values[elem] = value
                    abs_value = fabs_f32(value)
                    if abs_value > block_max:
                        block_max = abs_value
                if cutlass.const_expr(self.fast_math):
                    payload, scale_byte = quantize_block_fp4_fast(
                        values, block_max, quant_gs
                    )
                else:
                    payload, scale_byte = quantize_block_fp4(
                        values, block_max, quant_gs
                    )
                dst_word = Int64(phys_row) * Int64(words_per_row) + Int64(
                    output_tile * Int32(16) + Int32(block * 2)
                )
                st_global_u64(get_ptr_as_int64(intermediate_u32, dst_word), payload)
                if cutlass.const_expr(block < 4):
                    scale_word_lo = scale_word_lo | (
                        (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                    )
                else:
                    scale_word_hi = scale_word_hi | (
                        (scale_byte & Uint32(0xFF)) << Uint32((block - 4) * 8)
                    )

            sf_plane = Int64(rows_capacity) * Int64(words_per_row)
            sf_word = (
                sf_plane
                + Int64(output_tile) * Int64(rows_capacity) * Int64(2)
                + Int64(phys_row) * Int64(2)
            )
            st_global_u32(get_ptr_as_int64(intermediate_u32, sf_word), scale_word_lo)
            st_global_u32(
                get_ptr_as_int64(intermediate_u32, sf_word + Int64(1)),
                scale_word_hi,
            )

        # Only the first 64 threads perform the row-wise quantize/store.  The
        # other warps must not advance the persistent task loop and overwrite
        # the aliased shared activation tile while those threads still read it.
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        w13_prefill_global: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        w13_n128_tiles: cutlass.Int32,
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
        task_tail = source_m_tiles * Int32(self.source_halves) * intermediate_tiles
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = task_slot % intermediate_tiles
            source_half = task_slot // intermediate_tiles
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
            if valid_rows > Int32(self.tile_m):
                valid_rows = Int32(self.tile_m)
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
                    w13_prefill_global[expert_idx].to(cutlass.Float32)
                    if cutlass.const_expr(self.nrv2_rescale_scales)
                    else cutlass.Float32(1.0)
                )
                self._run_task(
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    intermediate_u32,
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
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        device_pool_u32: cute.Tensor,
        device_pool_u8: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        slot_map: cute.Tensor,
        active_flag: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        w13_n128_tiles: cutlass.Int32,
        w_base_off: cutlass.Int64,
        sfb_base_off: cutlass.Int64,
        slab_bytes: cutlass.Int64,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel_direct_pool(
            packed_a_storage,
            scale_storage,
            device_pool_u32,
            device_pool_u8,
            intermediate_u32,
            token_map,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            slot_map,
            active_flag,
            alpha,
            global_scale,
            input_k128_tiles,
            intermediate_tiles,
            w13_n128_tiles,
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
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        slot_map: cute.Tensor,
        active_flag: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        w13_n128_tiles: cutlass.Int32,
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
            task_tail = source_m_tiles * Int32(self.source_halves) * intermediate_tiles
            task_slot = Int32(bidz)
            while task_slot < task_tail:
                output_tile = task_slot % intermediate_tiles
                source_half = task_slot // intermediate_tiles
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
                if valid_rows > Int32(self.tile_m):
                    valid_rows = Int32(self.tile_m)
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
                        packed_a_u32,
                        scale_storage,
                        w13_b_u32,
                        sfb_w13,
                        intermediate_u32,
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
                task_slot += Int32(gdimz)


__all__ = ["Nvfp4MaterializedPhase1Kernel"]
