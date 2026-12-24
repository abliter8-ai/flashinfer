"""Zero-copy direct-pool W4A8-MX tiny-decode MoE kernel for SM120+ (SM120/SM121).

Reads single-slab W4A8-MX ``rp`` weights and E8M0 scales directly from a
caller-owned runtime-sized ``device_pool`` using ``gather_src_slots[loc]``
with 64-bit byte addressing, eliminating VRAM-to-VRAM staging copies
(``wait_and_gather``) while remaining numerically equivalent to
``MoETinyDecodeKernelBackend``.

Supports single-pass execution (``filter_mode=0``) and two-pass hit/miss
execution using ``wait_comp_slots[loc]`` (``filter_mode=1`` runs resident hits
where ``wait_comp_slots[loc] < 0``; ``filter_mode=2`` runs staged misses where
``wait_comp_slots[loc] >= 0``).  ``zero_output`` defaults to ``True`` for all
``filter_mode`` values: two-pass callers must pass ``zero_output=False`` on
pass 2 (``filter_mode=2``) to accumulate into the pass-1 output buffer, while
standalone miss-only callers may keep ``zero_output=True``.  Runtime
``slot_limit`` clamps ``active_count[0]`` against the caller slot-table
capacity, and runtime ``runtime_rt`` guards dynamic token counts
``0 <= m <= max_tokens``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op

from b12x._lib.compile_plan import program_keys
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
    run_compiled,
)
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.conversion import cvt_e8m0_to_f32
from b12x._lib.intrinsics.dot import fp4_dot4_sum_f32acc
from b12x._lib.intrinsics.mma import e2m1x8_unsplit_nibbles
from b12x._lib.intrinsics.atomics import (
    cvt_bf16x2_to_f16x2,
    red_add_global_f32,
    scatter_add_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_noalloc_evict_first_v4_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    prefetch_global_l2,
    shared_ptr_to_u32,
    st_global_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    is_gated_moe_activation,
    normalize_relu2_clamp_scale_for_activation,
)
from b12x.moe._shared.kernels.routing_ids import local_expert_id
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackend,
    _BLOCK_THREADS,
    tiny_decode_max_tokens,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    normalize_w4a8_weight_pack,
    require_compiled_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

# Direct-pool sparse clamped_relu2 admits up to 16 decode/verify tokens (C=4 w=4).
_DIRECT_POOL_SPARSE_CLAMPED_RELU2_MAX_TOKENS = 16
# FC2 packs activated intermediates in FP16 ([0, scale^2]); bounding scale <= 200
# keeps scale^2 <= 40000 well within finite FP16 range (matches dense tiny_decode).
_MAX_RELU2_CLAMP_SCALE = 200.0


def w4a8_tiny_decode_direct_pool_max_tokens(
    activation: str, num_experts: int | None = None
) -> int:
    return tiny_decode_max_tokens(
        activation,
        num_experts,
        sparse_max_tokens=_DIRECT_POOL_SPARSE_CLAMPED_RELU2_MAX_TOKENS,
    )


def w4a8_tiny_decode_direct_pool_supported(
    *,
    k: int,
    inter: int,
    m: int,
    top_k: int,
    num_experts: int,
    activation: str = "silu",
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    swiglu_limit: float | None = None,
    relu2_clamp_scale: float | None = None,
) -> bool:
    if activation not in ("silu", CLAMPED_RELU2):
        return False
    if any(
        isinstance(v, bool) or not isinstance(v, int)
        for v in (k, inter, m, top_k, num_experts)
    ):
        return False
    if k <= 0 or inter <= 0 or top_k <= 0 or num_experts <= 0:
        return False
    if k % 256 != 0 or inter % 32 != 0:
        return False
    max_m = w4a8_tiny_decode_direct_pool_max_tokens(activation, num_experts)
    if m < 1 or m > max_m:
        return False
    try:
        normalize_w4a8_weight_pack(weight_pack)
    except (TypeError, ValueError):
        return False
    if activation == CLAMPED_RELU2:
        if swiglu_limit is not None:
            return False
        try:
            scale = normalize_relu2_clamp_scale_for_activation(
                activation, relu2_clamp_scale
            )
        except (TypeError, ValueError):
            return False
        if scale is None or not (0.0 < float(scale) <= _MAX_RELU2_CLAMP_SCALE):
            return False
    else:
        if relu2_clamp_scale is not None:
            return False
        if swiglu_limit is not None:
            if isinstance(swiglu_limit, bool) or not isinstance(
                swiglu_limit, (int, float)
            ):
                return False
            if not math.isfinite(float(swiglu_limit)) or float(swiglu_limit) <= 0.0:
                return False
    return True


def w4a8_tiny_decode_direct_pool_scratch_nbytes(
    m: int, inter: int, top_k: int, activation: str
) -> int:
    inter_stride = (
        (2 * int(inter)) if is_gated_moe_activation(activation) else int(inter)
    )
    return int(m) * int(top_k) * inter_stride * 4


def w4a8_tiny_decode_direct_pool_payload_nbytes(
    k: int, inter: int, activation: str
) -> tuple[int, int, int, int]:
    """Return per-expert ``(w13_bytes, w2_bytes, sfb13_bytes, sfb2_bytes)`` payload sizes."""
    kt13 = int(k) // 128
    kt2 = -(-int(inter) // 128)
    inter_stride = (
        (2 * int(inter)) if is_gated_moe_activation(activation) else int(inter)
    )
    nt13 = -(-inter_stride // 256)
    nt2 = int(k) // 256
    w13_bytes = nt13 * kt13 * 4096 * 4
    w2_bytes = nt2 * kt2 * 4096 * 4
    sfb13_bytes = nt13 * kt13 * 1024
    sfb2_bytes = nt2 * kt2 * 1024
    return w13_bytes, w2_bytes, sfb13_bytes, sfb2_bytes


@dsl_user_op
def _ld_global_nc_l2_hint_u32(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    """Load 32 bits via non-coherent cache with an explicit L2 cache-hint policy.

    Preserves L1 caching so the four ``cgrp`` lanes sharing each E8M0 scale row
    broadcast out of L1 while marking the backing L2 line evict-first.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(base_ptr).ir_value(loc=loc, ip=ip),
                Uint64(cache_policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L2::cache_hint.u32 $0, [$1], $2;",
            "=r,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class MoETinyDecodeDirectPoolBackend(MoETinyDecodeKernelBackend):
    """Direct-pool W4A8-MX tiny-decode kernel indexing ``device_pool`` by ``gather_src_slots``."""

    def _max_tokens(self, weight_E: int) -> int:
        return w4a8_tiny_decode_direct_pool_max_tokens(self.activation, weight_E)

    @property
    def __cache_key__(self):
        return super().__cache_key__ + (("direct_pool", True),)

    @cute.jit
    def _row_block_dot_k32_streaming(
        self,
        word_addr: Int64,
        cache_policy: Uint64,
        sv0: Uint32,
        sv1: Uint32,
        sv2: Uint32,
        sv3: Uint32,
        k32: cutlass.Constexpr[int],
        x0: Uint32,
        x1: Uint32,
        x2: Uint32,
        x3: Uint32,
        d0: Float32,
        d1: Float32,
        d2: Float32,
        d3: Float32,
    ):
        """Stream one 128-bit weight quad with L1::no_allocate + L2::evict_first."""
        words = ld_global_nc_noalloc_evict_first_v4_u32(word_addr, cache_policy)
        svs = (sv0, sv1, sv2, sv3)
        ds = [d0, d1, d2, d3]
        for v in cutlass.range_constexpr(4):
            w_word = (
                e2m1x8_unsplit_nibbles(words[v])
                if cutlass.const_expr(self.canonical_presplit)
                else words[v]
            )
            sv_k = (
                svs[v] if cutlass.const_expr(k32 == 0) else (svs[v] >> Uint32(k32 * 8))
            )
            sk = cvt_e8m0_to_f32(sv_k)
            ds[v] = ds[v] + sk * fp4_dot4_sum_f32acc(w_word, x0, x1, x2, x3)
        return ds[0], ds[1], ds[2], ds[3]

    @cute.kernel
    def kernel_phase1_dp(
        self,
        a_input: cute.Tensor,  # bf16 [m*k]
        device_pool: cute.Tensor,  # u8 [1] base pointer (relocated by Helios)
        active_count: cute.Tensor,  # i32 [1]
        gather_src_slots: cute.Tensor,  # i32 [slot_limit]
        wait_comp_slots: cute.Tensor,  # i32 [slot_limit]
        inter: cute.Tensor,  # f32 [rt * inter_stride]
        topk_ids: cute.Tensor,  # i32 or i64 [rt]
        topk_weights: cute.Tensor,  # f32 [rt]
        slab_bytes: Int64,
        off_w: Int64,
        off_s: Int64,
        filter_mode: Int32,
        slot_limit: Int32,
        runtime_rt: Int32,
    ):
        c = self._c
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n8c = tidx // Int32(32)
        r8 = (tidx // Int32(4)) % Int32(8)
        cgrp = tidx % Int32(4)

        x_base = get_ptr_as_int64(a_input, Int32(0))
        pool_base = get_ptr_as_int64(device_pool, Int32(0))
        inter_base = get_ptr_as_int64(inter, Int32(0))

        fc1_per_rt = Int32(c["nt13"] * c["fc1_ktg"])
        rt_idx = bidx // fc1_per_rt
        rem = bidx % fc1_per_rt
        nt = rem // Int32(c["fc1_ktg"])
        ktg = rem % Int32(c["fc1_ktg"])

        loc = Int32(-1)
        slot = Int32(-1)
        wcs = Int32(-1)
        rw = Float32(0.0)
        if rt_idx < runtime_rt:
            u_lim = Int32(active_count[Int32(0)])
            u_lim = cutlass.min(u_lim, cutlass.min(slot_limit, Int32(c["weight_E"])))
            loc = local_expert_id(topk_ids[rt_idx], u_lim)
            if loc >= Int32(0):
                slot = Int32(gather_src_slots[loc])
                wcs = Int32(wait_comp_slots[loc])
            rw = Float32(topk_weights[rt_idx])
        pass_ok = (
            filter_mode == Int32(0)
            or (filter_mode == Int32(1) and wcs < Int32(0))
            or (filter_mode == Int32(2) and wcs >= Int32(0))
        )
        route_active = (
            rt_idx < runtime_rt
            and loc >= Int32(0)
            and slot >= Int32(0)
            and rw != Float32(0.0)
            and pass_ok
        )

        if route_active:
            tok = rt_idx // Int32(c["num_topk"])
            slot_base = pool_base + Int64(slot) * slab_bytes
            we_base = slot_base + off_w
            se_base = slot_base + off_s
            xt_base = x_base + Int64(tok) * Int64(c["k"] * 2)
            srow_base = se_base + Int64(r8 * Int32(4) + n8c * Int32(128))
            word_off = Int64(
                n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)
            ) * Int64(4)

            w_policy = create_l2_evict_first_policy()
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            for kt_i in cutlass.range_constexpr(c["fc1_kt_per_task"]):
                kt = ktg * Int32(c["fc1_kt_per_task"]) + Int32(kt_i)
                col_tile = nt * Int32(c["kt13"]) + kt
                tile_word = we_base + Int64(col_tile) * Int64(4096 * 4)
                srow = srow_base + Int64(col_tile) * Int64(1024)
                sv0 = _ld_global_nc_l2_hint_u32(srow, w_policy)
                sv1 = _ld_global_nc_l2_hint_u32(srow + Int64(32), w_policy)
                sv2 = _ld_global_nc_l2_hint_u32(srow + Int64(64), w_policy)
                sv3 = _ld_global_nc_l2_hint_u32(srow + Int64(96), w_policy)
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for k32 in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.canonical_presplit):
                        ax_lo = xt_base + (
                            Int64(kt * Int32(128) + cgrp * Int32(4)) + Int64(k32 * 32)
                        ) * Int64(2)
                        b0, b1 = ld_global_nc_v2_u32(ax_lo)
                        b2, b3 = ld_global_nc_v2_u32(ax_lo + Int64(32))
                        x0 = cvt_bf16x2_to_f16x2(b0)
                        x1 = cvt_bf16x2_to_f16x2(b1)
                        x2 = cvt_bf16x2_to_f16x2(b2)
                        x3 = cvt_bf16x2_to_f16x2(b3)
                    else:
                        ax = xt_base + (
                            Int64(kt * Int32(128) + cgrp * Int32(8)) + Int64(k32 * 32)
                        ) * Int64(2)
                        bq = ld_global_nc_v4_u32(ax)
                        x0 = cvt_bf16x2_to_f16x2(bq[0])
                        x1 = cvt_bf16x2_to_f16x2(bq[1])
                        x2 = cvt_bf16x2_to_f16x2(bq[2])
                        x3 = cvt_bf16x2_to_f16x2(bq[3])
                    d0, d1, d2, d3 = self._row_block_dot_k32_streaming(
                        tile_word + Int64(k32 * 4096) + word_off,
                        w_policy,
                        sv0,
                        sv1,
                        sv2,
                        sv3,
                        k32,
                        x0,
                        x1,
                        x2,
                        x3,
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3
            acc0 = warp_reduce(acc0, lambda a, b: a + b, width=4)
            acc1 = warp_reduce(acc1, lambda a, b: a + b, width=4)
            acc2 = warp_reduce(acc2, lambda a, b: a + b, width=4)
            acc3 = warp_reduce(acc3, lambda a, b: a + b, width=4)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
            if cgrp == Int32(0):
                ibase_rt = inter_base + Int64(rt_idx) * Int64(c["inter_stride"] * 4)
                accs = (acc0, acc1, acc2, acc3)
                for v in cutlass.range_constexpr(4):
                    p = nt * Int32(256) + n8c * Int32(32) + Int32(v * 8) + r8
                    if cutlass.const_expr(not self.is_gated):
                        if p < Int32(c["n"]):
                            addr = ibase_rt + Int64(p) * Int64(4)
                            if cutlass.const_expr(c["fc1_ktg"] == 1):
                                st_global_f32(addr, accs[v])
                            else:
                                red_add_global_f32(addr, accs[v])
                    elif cutlass.const_expr(c["k2_tail_g32"] > 0):
                        is_gate = p >= Int32(c["n_pad128"])
                        half_dst = p
                        r_log = p + Int32(c["n"])
                        if is_gate:
                            half_dst = p - Int32(c["n_pad128"])
                            r_log = half_dst
                        if half_dst < Int32(c["n"]):
                            addr = ibase_rt + Int64(r_log) * Int64(4)
                            if cutlass.const_expr(c["fc1_ktg"] == 1):
                                st_global_f32(addr, accs[v])
                            else:
                                red_add_global_f32(addr, accs[v])
                    else:
                        r_log = p + Int32(c["n"])
                        if r_log >= Int32(c["two_n"]):
                            r_log -= Int32(c["two_n"])
                        addr = ibase_rt + Int64(r_log) * Int64(4)
                        if cutlass.const_expr(c["fc1_ktg"] == 1):
                            st_global_f32(addr, accs[v])
                        else:
                            red_add_global_f32(addr, accs[v])
        if cutlass.const_expr(self.use_pdl):
            if not route_active:
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_phase2_dp(
        self,
        inter: cute.Tensor,  # f32 [rt * inter_stride]
        device_pool: cute.Tensor,  # u8 [1]
        active_count: cute.Tensor,  # i32 [1]
        gather_src_slots: cute.Tensor,  # i32 [slot_limit]
        wait_comp_slots: cute.Tensor,  # i32 [slot_limit]
        topk_ids: cute.Tensor,  # i32 or i64 [rt]
        topk_weights: cute.Tensor,  # f32 [rt]
        out: cute.Tensor,  # bf16 [m*k]
        slab_bytes: Int64,
        off_w: Int64,
        off_s: Int64,
        filter_mode: Int32,
        slot_limit: Int32,
        runtime_rt: Int32,
    ):
        c = self._c
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n8c = tidx // Int32(32)
        r8 = (tidx // Int32(4)) % Int32(8)
        cgrp = tidx % Int32(4)

        inter_base = get_ptr_as_int64(inter, Int32(0))
        pool_base = get_ptr_as_int64(device_pool, Int32(0))
        out_base = get_ptr_as_int64(out, Int32(0))

        fc2_per_rt = Int32(c["nt2"] * c["fc2_ktg"])
        rt_idx = bidx // fc2_per_rt
        rem = bidx % fc2_per_rt
        nt = rem // Int32(c["fc2_ktg"])
        ktg = rem % Int32(c["fc2_ktg"])

        loc = Int32(-1)
        slot = Int32(-1)
        wcs = Int32(-1)
        rw = Float32(0.0)
        if rt_idx < runtime_rt:
            u_lim = Int32(active_count[Int32(0)])
            u_lim = cutlass.min(u_lim, cutlass.min(slot_limit, Int32(c["weight_E"])))
            loc = local_expert_id(topk_ids[rt_idx], u_lim)
            if loc >= Int32(0):
                slot = Int32(gather_src_slots[loc])
                wcs = Int32(wait_comp_slots[loc])
            rw = Float32(topk_weights[rt_idx])
        pass_ok = (
            filter_mode == Int32(0)
            or (filter_mode == Int32(1) and wcs < Int32(0))
            or (filter_mode == Int32(2) and wcs >= Int32(0))
        )
        route_active = (
            rt_idx < runtime_rt
            and loc >= Int32(0)
            and slot >= Int32(0)
            and rw != Float32(0.0)
            and pass_ok
        )

        tok = rt_idx // Int32(c["num_topk"])
        safe_slot = Int64(0)
        if route_active:
            safe_slot = Int64(slot)
        slot_base = pool_base + safe_slot * slab_bytes
        we_base = slot_base + off_w
        se_base = slot_base + off_s
        srow_base = se_base + Int64(r8 * Int32(4) + n8c * Int32(128))
        word_off = Int64(n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)) * Int64(4)
        ibase = rt_idx * Int32(c["inter_stride"])

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            act_words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self._fc2_act_smem_words], 16
            ]

        storage = smem.allocate(Storage)
        act_smem_base = shared_ptr_to_u32(storage.act_words.data_ptr())

        if cutlass.const_expr(self.use_pdl):
            if route_active:
                kt0 = ktg * Int32(c["fc2_kt_per_task"])
                col_tile0 = nt * Int32(c["kt2"]) + kt0
                tile_word0 = we_base + Int64(col_tile0) * Int64(4096 * 4)
                srow0 = srow_base + Int64(col_tile0) * Int64(1024)
                if (tidx % Int32(8)) == Int32(0):
                    for k32 in cutlass.range_constexpr(4):
                        prefetch_global_l2(tile_word0 + Int64(k32 * 4096) + word_off)
                if (tidx % Int32(32)) == Int32(0):
                    prefetch_global_l2(srow0)
            cute.arch.griddepcontrol_wait()

        if route_active:
            if tidx < Int32(32 * c["fc2_kt_per_task"]):
                kt_i_stage = tidx // Int32(32)
                lane_stage = tidx % Int32(32)
                kt_stage = ktg * Int32(c["fc2_kt_per_task"]) + kt_i_stage
                elem_off = lane_stage * Int32(4)
                g_addr = inter_base + (
                    Int64(ibase) + Int64(kt_stage * Int32(128) + elem_off)
                ) * Int64(4)
                p01 = Uint32(0)
                p23 = Uint32(0)
                if cutlass.const_expr(c["k2_tail_g32"] > 0):
                    in_bounds = (kt_stage < Int32(c["kt2_full"])) or (
                        (lane_stage // Int32(8)) < Int32(c["k2_tail_g32"])
                    )
                    if in_bounds:
                        p01, p23 = self._stage_fc2_quad(g_addr, rw)
                else:
                    p01, p23 = self._stage_fc2_quad(g_addr, rw)
                smem_off = tidx * Int32(8)
                st_shared_u32(act_smem_base + smem_off, p01)
                st_shared_u32(act_smem_base + smem_off + Int32(4), p23)
            cute.arch.sync_threads()

            w_policy = create_l2_evict_first_policy()
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            for kt_i in cutlass.range_constexpr(c["fc2_kt_per_task"]):
                kt = ktg * Int32(c["fc2_kt_per_task"]) + Int32(kt_i)
                col_tile = nt * Int32(c["kt2"]) + kt
                tile_word = we_base + Int64(col_tile) * Int64(4096 * 4)
                srow = srow_base + Int64(col_tile) * Int64(1024)
                tile_smem_base = act_smem_base + Int32(kt_i * 256)
                sv0 = _ld_global_nc_l2_hint_u32(srow, w_policy)
                sv1 = _ld_global_nc_l2_hint_u32(srow + Int64(32), w_policy)
                sv2 = _ld_global_nc_l2_hint_u32(srow + Int64(64), w_policy)
                sv3 = _ld_global_nc_l2_hint_u32(srow + Int64(96), w_policy)
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for k32 in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.canonical_presplit):
                        smem_lo = tile_smem_base + Int32(k32 * 64) + cgrp * Int32(8)
                        x0, x1 = ld_shared_v2_u32(smem_lo)
                        x2, x3 = ld_shared_v2_u32(smem_lo + Int32(32))
                    else:
                        x0, x1, x2, x3 = ld_shared_v4_u32(
                            tile_smem_base + Int32(k32 * 64) + cgrp * Int32(16)
                        )
                    d0, d1, d2, d3 = self._row_block_dot_k32_streaming(
                        tile_word + Int64(k32 * 4096) + word_off,
                        w_policy,
                        sv0,
                        sv1,
                        sv2,
                        sv3,
                        k32,
                        x0,
                        x1,
                        x2,
                        x3,
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3
            acc0 = warp_reduce(acc0, lambda a, b: a + b, width=4)
            acc1 = warp_reduce(acc1, lambda a, b: a + b, width=4)
            acc2 = warp_reduce(acc2, lambda a, b: a + b, width=4)
            acc3 = warp_reduce(acc3, lambda a, b: a + b, width=4)
            if cutlass.const_expr(not self.is_gated):
                acc0 = acc0 * rw
                acc1 = acc1 * rw
                acc2 = acc2 * rw
                acc3 = acc3 * rw
            o0 = cute.arch.shuffle_sync_bfly(acc0, offset=4)
            o1 = cute.arch.shuffle_sync_bfly(acc1, offset=4)
            o2 = cute.arch.shuffle_sync_bfly(acc2, offset=4)
            o3 = cute.arch.shuffle_sync_bfly(acc3, offset=4)
            if cgrp == Int32(0):
                if (r8 % Int32(2)) == Int32(0):
                    ob = out_base + Int64(tok) * Int64(c["k"] * 2)
                    accs = (acc0, acc1, acc2, acc3)
                    others = (o0, o1, o2, o3)
                    for v in cutlass.range_constexpr(4):
                        p2 = nt * Int32(256) + n8c * Int32(32) + Int32(v * 8) + r8
                        scatter_add_bf16x2(
                            ob + Int64(p2) * Int64(2), accs[v], others[v]
                        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        pool_ptr: cute.Pointer,
        ac_ptr: cute.Pointer,
        slots_ptr: cute.Pointer,
        wcs_ptr: cute.Pointer,
        inter_ptr: cute.Pointer,
        tid_ptr: cute.Pointer,
        tw_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        slab_bytes: Int64,
        off_w: Int64,
        off_s: Int64,
        filter_mode: Int32,
        slot_limit: Int32,
        runtime_rt: Int32,
        stream,
    ):
        c = self._c
        device_pool = cute.make_tensor(pool_ptr, cute.make_layout(Int64(1)))
        active_count = cute.make_tensor(ac_ptr, cute.make_layout(Int32(1)))
        gather_src_slots = cute.make_tensor(
            slots_ptr, cute.make_layout(Int32(c["weight_E"]))
        )
        wait_comp_slots = cute.make_tensor(
            wcs_ptr, cute.make_layout(Int32(c["weight_E"]))
        )
        inter = cute.make_tensor(
            inter_ptr, cute.make_layout(Int32(c["rt"] * c["inter_stride"]))
        )
        topk_ids = cute.make_tensor(tid_ptr, cute.make_layout(Int32(c["rt"])))
        topk_weights = cute.make_tensor(tw_ptr, cute.make_layout(Int32(c["rt"])))

        if cutlass.const_expr(self.compile_time_phase == 1):
            a_input = cute.make_tensor(x_ptr, cute.make_layout(Int32(c["m"] * c["k"])))
            self.kernel_phase1_dp(
                a_input,
                device_pool,
                active_count,
                gather_src_slots,
                wait_comp_slots,
                inter,
                topk_ids,
                topk_weights,
                slab_bytes,
                off_w,
                off_s,
                filter_mode,
                slot_limit,
                runtime_rt,
            ).launch(
                grid=(Int32(self.grid_x), Int32(1), Int32(1)),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
            )
        else:
            out = cute.make_tensor(out_ptr, cute.make_layout(Int32(c["m"] * c["k"])))
            self.kernel_phase2_dp(
                inter,
                device_pool,
                active_count,
                gather_src_slots,
                wait_comp_slots,
                topk_ids,
                topk_weights,
                out,
                slab_bytes,
                off_w,
                off_s,
                filter_mode,
                slot_limit,
                runtime_rt,
            ).launch(
                grid=(Int32(self.grid_x), Int32(1), Int32(1)),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )


class MoETinyDecodeDirectPoolPhase1(MoETinyDecodeDirectPoolBackend):
    def __init__(
        self,
        *,
        activation: str = "silu",
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        use_pdl: bool = False,
    ):
        super().__init__(
            activation=activation,
            compile_time_phase=1,
            weight_pack=weight_pack,
            use_pdl=use_pdl,
        )


class MoETinyDecodeDirectPoolPhase2(MoETinyDecodeDirectPoolBackend):
    def __init__(
        self,
        *,
        activation: str = "silu",
        swiglu_limit: float | None = None,
        relu2_clamp_scale: float | None = None,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        use_pdl: bool = False,
    ):
        super().__init__(
            activation=activation,
            compile_time_phase=2,
            swiglu_limit=swiglu_limit,
            relu2_clamp_scale=relu2_clamp_scale,
            weight_pack=weight_pack,
            use_pdl=use_pdl,
        )


def _require_int_param(name: str, value: int, *, min_value: int, align: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"W4A8 tiny decode direct-pool {name} must be an int, got {type(value).__name__}"
        )
    if value < min_value:
        raise ValueError(
            f"W4A8 tiny decode direct-pool {name} must be >= {min_value}, got {value}"
        )
    if align > 1 and value % align != 0:
        raise ValueError(
            f"W4A8 tiny decode direct-pool {name} must be {align}-byte aligned, got {value}"
        )
    return int(value)


@dataclass(frozen=True)
class W4a8TinyDecodeDirectPoolBundle:
    """Compiled 2-phase W4A8 tiny-decode direct-pool bundle with validated geometry metadata."""

    fc1: object
    fc2: object
    max_tokens: int
    k: int
    inter: int
    top_k: int
    num_experts: int
    ids_dtype: torch.dtype
    activation: str
    weight_pack: str
    inter_nbytes: int
    w13_bytes: int
    w2_bytes: int
    sfb13_bytes: int
    sfb2_bytes: int

    @property
    def __b12x_dependencies__(self) -> tuple[object, object]:
        return (self.fc1, self.fc2)

    @property
    def __b12x_programs__(self):
        return program_keys((self.fc1, self.fc2))

    def __len__(self) -> int:
        return 2

    def __iter__(self):
        yield self.fc1
        yield self.fc2

    def __getitem__(self, index: int):
        return (self.fc1, self.fc2)[index]


def compile_w4a8_tiny_decode_direct_pool(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    ids_dtype: torch.dtype = torch.int32,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    relu2_clamp_scale: float | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    use_pdl: bool | None = None,
    device_ordinal: int = 0,
) -> W4a8TinyDecodeDirectPoolBundle:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    if ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("W4A8 tiny decode direct-pool ids_dtype must be int32 or int64")
    ordinal = int(device_ordinal)
    sm_version = get_sm_version(ordinal)
    if sm_version < 120:
        raise ValueError(
            f"W4A8 tiny decode direct-pool requires SM120+ hardware, got sm{sm_version}"
        )
    if not w4a8_tiny_decode_direct_pool_supported(
        k=k,
        inter=inter,
        m=m,
        top_k=top_k,
        num_experts=num_experts,
        activation=activation,
        weight_pack=resolved_pack,
        swiglu_limit=swiglu_limit,
        relu2_clamp_scale=relu2_clamp_scale,
    ):
        raise ValueError(
            "unsupported W4A8 tiny decode direct-pool configuration "
            f"(m={m}, k={k}, inter={inter}, top_k={top_k}, num_experts={num_experts}, "
            f"activation={activation!r}, relu2_clamp_scale={relu2_clamp_scale!r}, "
            f"swiglu_limit={swiglu_limit!r})"
        )
    ids_type = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64
    ids_align = 4 if ids_dtype == torch.int32 else 8
    device = torch.device("cuda", ordinal)

    def dummy(dt, align=16):
        return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=align)

    with torch.cuda.device(ordinal):
        resolved_pdl = (
            sm120_consumer_pdl_enabled(device, default=True)
            if use_pdl is None
            else bool(use_pdl)
        )
        compiled_phases = []
        phase1_cfg = None
        for kernel in (
            MoETinyDecodeDirectPoolPhase1(
                activation=activation,
                weight_pack=resolved_pack,
                use_pdl=resolved_pdl,
            ),
            MoETinyDecodeDirectPoolPhase2(
                activation=activation,
                swiglu_limit=swiglu_limit,
                relu2_clamp_scale=relu2_clamp_scale,
                weight_pack=resolved_pack,
                use_pdl=resolved_pdl,
            ),
        ):
            kernel.configure(m, k, inter, top_k, num_experts, device=device)
            if phase1_cfg is None:
                phase1_cfg = kernel._c
            cache_key = ("w4a8_tiny_decode_dp", str(ids_dtype)) + kernel.__cache_key__
            compiled = b12x_compile(
                kernel,
                dummy(cutlass.BFloat16),
                dummy(cutlass.Uint8),
                dummy(cutlass.Int32, 4),
                dummy(cutlass.Int32, 4),
                dummy(cutlass.Int32, 4),
                dummy(cutlass.Float32),
                dummy(ids_type, ids_align),
                dummy(cutlass.Float32, 4),
                dummy(cutlass.BFloat16, 4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "integration.tp_moe.w4a8_tiny_decode_dp",
                    2,
                    cache_key,
                ),
            )
            tag_compiled_w4a8_weight_pack(compiled, resolved_pack)
            compiled_phases.append(compiled)
    assert phase1_cfg is not None
    inter_nbytes = w4a8_tiny_decode_direct_pool_scratch_nbytes(
        m, inter, top_k, activation
    )
    return W4a8TinyDecodeDirectPoolBundle(
        fc1=compiled_phases[0],
        fc2=compiled_phases[1],
        max_tokens=int(m),
        k=int(k),
        inter=int(inter),
        top_k=int(top_k),
        num_experts=int(num_experts),
        ids_dtype=ids_dtype,
        activation=str(activation),
        weight_pack=resolved_pack,
        inter_nbytes=int(inter_nbytes),
        w13_bytes=int(phase1_cfg["w13_words"]) * 4,
        w2_bytes=int(phase1_cfg["w2_words"]) * 4,
        sfb13_bytes=int(phase1_cfg["sfb13_bytes"]),
        sfb2_bytes=int(phase1_cfg["sfb2_bytes"]),
    )


def launch_w4a8_tiny_decode_direct_pool(
    compiled: W4a8TinyDecodeDirectPoolBundle,
    *,
    x: torch.Tensor,
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    gather_src_slots: torch.Tensor,
    wait_comp_slots: torch.Tensor,
    scratch: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    filter_mode: int = 0,
    zero_output: bool = True,
) -> torch.Tensor:
    """Validate and launch a compiled W4A8 tiny-decode direct-pool bundle.

    ``filter_mode`` selects which routes execute: ``0`` runs all active routes,
    ``1`` runs resident hits (``wait_comp_slots[loc] < 0``), and ``2`` runs
    staged misses (``wait_comp_slots[loc] >= 0``).  ``zero_output`` defaults to
    ``True`` for all ``filter_mode`` values; two-pass callers must pass
    ``zero_output=False`` on pass 2 (``filter_mode=2``) to accumulate into the
    pass-1 output buffer, whereas standalone miss-only callers may keep
    ``zero_output=True``.
    """
    if not isinstance(compiled, W4a8TinyDecodeDirectPoolBundle):
        raise TypeError(
            "launch_w4a8_tiny_decode_direct_pool requires a "
            f"W4a8TinyDecodeDirectPoolBundle, got {type(compiled).__name__}"
        )
    if (
        isinstance(filter_mode, bool)
        or not isinstance(filter_mode, int)
        or filter_mode not in (0, 1, 2)
    ):
        raise ValueError(
            f"W4A8 tiny decode direct-pool filter_mode must be 0, 1, or 2, got {filter_mode!r}"
        )
    slab_bytes_i = _require_int_param("slab_bytes", slab_bytes, min_value=1, align=16)
    off_w1_i = _require_int_param("off_w1", off_w1, min_value=0, align=16)
    off_w2_i = _require_int_param("off_w2", off_w2, min_value=0, align=16)
    off_w1s_i = _require_int_param("off_w1s", off_w1s, min_value=0, align=4)
    off_w2s_i = _require_int_param("off_w2s", off_w2s, min_value=0, align=4)
    inter_nbytes_i = _require_int_param(
        "inter_nbytes", compiled.inter_nbytes, min_value=0, align=4
    )

    for sec_name, off_i, payload_bytes in (
        ("off_w1", off_w1_i, int(compiled.w13_bytes)),
        ("off_w2", off_w2_i, int(compiled.w2_bytes)),
        ("off_w1s", off_w1s_i, int(compiled.sfb13_bytes)),
        ("off_w2s", off_w2s_i, int(compiled.sfb2_bytes)),
    ):
        sec_end = off_i + payload_bytes
        if sec_end > slab_bytes_i:
            raise ValueError(
                f"W4A8 tiny decode direct-pool {sec_name} section [{off_i}, {sec_end}) "
                f"exceeds slab_bytes {slab_bytes_i}"
            )
        if int(device_pool.nbytes) < sec_end:
            raise ValueError(
                f"W4A8 tiny decode direct-pool device_pool requires at least {sec_end} bytes "
                f"for {sec_name}, got {int(device_pool.nbytes)}"
            )

    if x.ndim != 2:
        raise ValueError(
            f"W4A8 tiny decode direct-pool requires 2D x, got shape {tuple(x.shape)}"
        )
    m, k = int(x.shape[0]), int(x.shape[1])
    if k != int(compiled.k):
        raise ValueError(
            f"W4A8 tiny decode direct-pool hidden_size {k} differs from compiled {int(compiled.k)}"
        )
    if m < 0 or m > int(compiled.max_tokens):
        raise ValueError(
            f"W4A8 tiny decode direct-pool token count {m} exceeds compiled max_tokens "
            f"{int(compiled.max_tokens)}"
        )
    if out.ndim != 2 or tuple(out.shape) != (m, k):
        raise ValueError(
            f"W4A8 tiny decode direct-pool output shape {tuple(out.shape)} must match x shape {(m, k)}"
        )

    if x.dtype != torch.bfloat16:
        raise TypeError(
            f"W4A8 tiny decode direct-pool requires bfloat16 x, got {x.dtype}"
        )
    if out.dtype != torch.bfloat16:
        raise TypeError(
            f"W4A8 tiny decode direct-pool requires bfloat16 output, got {out.dtype}"
        )
    if topk_ids.dtype != compiled.ids_dtype:
        raise TypeError(
            f"W4A8 tiny decode direct-pool topk_ids dtype {topk_ids.dtype} "
            f"differs from compiled {compiled.ids_dtype}"
        )
    if topk_weights.dtype != torch.float32:
        raise TypeError(
            f"W4A8 tiny decode direct-pool requires float32 topk_weights, got {topk_weights.dtype}"
        )
    for tbl_name, tbl in (
        ("active_count", active_count),
        ("gather_src_slots", gather_src_slots),
        ("wait_comp_slots", wait_comp_slots),
    ):
        if tbl.dtype != torch.int32:
            raise TypeError(
                f"W4A8 tiny decode direct-pool requires int32 {tbl_name}, got {tbl.dtype}"
            )
    if int(active_count.numel()) < 1:
        raise ValueError("W4A8 tiny decode direct-pool active_count must be nonempty")

    expected_rt = m * int(compiled.top_k)
    if int(topk_ids.numel()) != expected_rt:
        raise ValueError(
            f"W4A8 tiny decode direct-pool topk_ids numel {int(topk_ids.numel())} "
            f"differs from expected m * top_k = {expected_rt}"
        )
    if int(topk_weights.numel()) != expected_rt:
        raise ValueError(
            f"W4A8 tiny decode direct-pool topk_weights numel {int(topk_weights.numel())} "
            f"differs from expected m * top_k = {expected_rt}"
        )

    ids_align = 4 if topk_ids.dtype == torch.int32 else 8
    for t_name, t_obj, align in (
        ("x", x, 16),
        ("out", out, 4),
        ("topk_ids", topk_ids, ids_align),
        ("topk_weights", topk_weights, 4),
        ("active_count", active_count, 4),
        ("gather_src_slots", gather_src_slots, 4),
        ("wait_comp_slots", wait_comp_slots, 4),
        ("device_pool", device_pool, 16),
        ("scratch", scratch, 16),
    ):
        if not t_obj.is_contiguous():
            raise ValueError(
                f"W4A8 tiny decode direct-pool requires contiguous {t_name}"
            )
        if int(t_obj.data_ptr()) % align != 0:
            raise ValueError(
                f"W4A8 tiny decode direct-pool requires {align}-byte aligned {t_name}"
            )
    if int(scratch.nbytes) < inter_nbytes_i:
        raise ValueError(
            f"W4A8 tiny decode direct-pool scratch requires {inter_nbytes_i} bytes, "
            f"got {int(scratch.nbytes)}"
        )

    require_compiled_w4a8_weight_pack(
        compiled.fc1,
        compiled.weight_pack,
        context="launch_w4a8_tiny_decode_direct_pool(fc1)",
    )
    require_compiled_w4a8_weight_pack(
        compiled.fc2,
        compiled.weight_pack,
        context="launch_w4a8_tiny_decode_direct_pool(fc2)",
    )

    for dev_name, dev_t in (
        ("out", out),
        ("topk_ids", topk_ids),
        ("topk_weights", topk_weights),
        ("device_pool", device_pool),
        ("active_count", active_count),
        ("gather_src_slots", gather_src_slots),
        ("wait_comp_slots", wait_comp_slots),
        ("scratch", scratch),
    ):
        if dev_t.device != x.device:
            raise ValueError(
                f"W4A8 tiny decode direct-pool requires {dev_name} on {x.device}, got {dev_t.device}"
            )

    if m == 0:
        return out

    if x.device.type != "cuda":
        raise ValueError(
            f"W4A8 tiny decode direct-pool requires CUDA tensors, got x.device={x.device}"
        )

    def ptr(dt, t, align=16):
        return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    slot_limit = min(
        int(gather_src_slots.numel()),
        int(wait_comp_slots.numel()),
        int(compiled.num_experts),
    )
    runtime_rt = expected_rt

    with torch.cuda.device(x.device):
        inter_bytes = scratch.reshape(-1).view(torch.uint8)[:inter_nbytes_i]
        inter_fp32 = inter_bytes.view(torch.float32)
        inter_fp32.zero_()
        if zero_output:
            out.zero_()
        stream = current_cuda_stream()
        ids_dt = cutlass.Int32 if topk_ids.dtype == torch.int32 else cutlass.Int64
        x_p = ptr(cutlass.BFloat16, x)
        pool_p = ptr(cutlass.Uint8, device_pool)
        ac_p = ptr(cutlass.Int32, active_count, 4)
        slots_p = ptr(cutlass.Int32, gather_src_slots, 4)
        wcs_p = ptr(cutlass.Int32, wait_comp_slots, 4)
        inter_p = ptr(cutlass.Float32, inter_fp32)
        tid_p = ptr(ids_dt, topk_ids, ids_align)
        tw_p = ptr(cutlass.Float32, topk_weights, 4)
        out_p = ptr(cutlass.BFloat16, out, 4)
        fm = Int32(filter_mode)
        sl = Int32(slot_limit)
        rt = Int32(runtime_rt)

        run_compiled(
            compiled.fc1,
            (
                x_p,
                pool_p,
                ac_p,
                slots_p,
                wcs_p,
                inter_p,
                tid_p,
                tw_p,
                out_p,
                Int64(slab_bytes_i),
                Int64(off_w1_i),
                Int64(off_w1s_i),
                fm,
                sl,
                rt,
                stream,
            ),
        )
        run_compiled(
            compiled.fc2,
            (
                x_p,
                pool_p,
                ac_p,
                slots_p,
                wcs_p,
                inter_p,
                tid_p,
                tw_p,
                out_p,
                Int64(slab_bytes_i),
                Int64(off_w2_i),
                Int64(off_w2s_i),
                fm,
                sl,
                rt,
                stream,
            ),
        )
    return out
