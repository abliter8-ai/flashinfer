# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CuTe-DSL MXFP8 decode MoE kernels with fused interleaved SiTU.

Targets Inkling 2 Mini MXFP8 expert layers (L20-23, block-32 UE8M0 E4M3) for
decode batch sizes (M <= 16):
  - Coalesced 256B/128B ``ld.global.nc.L2::cache_hint.v4.u32`` weight streaming
    with register reuse across up to ``token_chunk`` routed tokens per active expert
    (``L2::evict_first`` when ``count <= token_chunk``; ``L2::evict_normal`` when
    multiple chunk passes re-read the expert weights).
  - Vectorized 16B ``ld_shared_v4_u32`` activation staging/reads combining 4x
    ``e4m3x4_dot_f32`` per ``_scale_dot_ue8m0`` and warp-hoisted 32-bit/16-bit
    global UE8M0 weight-scale loads (4x-8x fewer global scale loads).
  - Fused interleaved ``(gate, up)`` SiTU activation + route-weight multiply
    inside FC1 (eliminates ``[R, 2*I]`` HBM traffic and separate activate launch).
  - SM120 Programmatic Dependent Launch (PDL) pipelining across the decode stages.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr

from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_u8,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)

from ._math import (
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    e4m3x4_dot_f32,
    ld_global_nc_l2evict_u16_zext_u32,
    ld_global_nc_l2evict_u32,
    ld_global_nc_l2evict_v4_u32,
    shfl_idx_f32,
    shfl_idx_u32,
    shfl_xor_f32,
    situ_activate_f32,
    ue8m0_byte_to_f32,
)
from ._tuning import SMEM_LIMIT_BYTES, decode_mxfp8_smem_layout


@cute.jit
def _scale_dot_ue8m0(dot: Float32, sa_byte: Uint32, sw_byte: Uint32) -> Float32:
    """Scale ``dot`` by ``2^(sa_byte - 127) * 2^(sw_byte - 127)`` without ``0 * Inf`` overflow."""
    total_exp = Int32(sa_byte) + Int32(sw_byte) - Int32(254)
    out = Float32(0.0)
    if total_exp >= Int32(-126) and total_exp <= Int32(127):
        out = dot * ue8m0_byte_to_f32((total_exp + Int32(127)).to(Uint32))
    else:
        e1 = total_exp // Int32(2)
        e2 = total_exp - e1
        s1 = ue8m0_byte_to_f32((e1 + Int32(127)).to(Uint32))
        s2 = ue8m0_byte_to_f32((e2 + Int32(127)).to(Uint32))
        out = (dot * s1) * s2
    return out


@cute.jit
def _stage_mxfp8_act_to_smem(
    mAQ: cute.Tensor,  # [M_act, K] u8 (E4M3FN bits)
    mAS: cute.Tensor,  # [M_act, K//32] u8 (UE8M0)
    act_row: Int32,
    smem_a_addr: Int32,  # [K] u8 (aligned 16B)
    smem_as_addr: Int32,  # [K//32] u32 (stores UE8M0 byte)
    tid: Int32,
    threads: cutlass.Constexpr,
    k_dim: cutlass.Constexpr,
):
    """Cooperatively stage one MXFP8 activation row (16B vectorized) and UE8M0 scales into SMEM."""
    k_v4: cutlass.Constexpr = k_dim // 16
    k_blocks: cutlass.Constexpr = k_dim // 32
    row_q_ptr = get_ptr_as_int64(mAQ, Int64(act_row) * Int64(k_dim))
    iters_q: cutlass.Constexpr = (k_v4 + threads - 1) // threads
    for it in cutlass.range_constexpr(iters_q):
        idx = tid + Int32(it * threads)
        if idx < Int32(k_v4):
            v0, v1, v2, v3 = ld_global_v4_u32(row_q_ptr + Int64(idx) * Int64(16))
            st_shared_v4_u32(smem_a_addr + idx * Int32(16), v0, v1, v2, v3)
    row_s_ptr = get_ptr_as_int64(mAS, Int64(act_row) * Int64(k_blocks))
    iters_s: cutlass.Constexpr = (k_blocks + threads - 1) // threads
    for it in cutlass.range_constexpr(iters_s):
        blk = tid + Int32(it * threads)
        if blk < Int32(k_blocks):
            st_shared_u32(
                smem_as_addr + blk * Int32(4),
                Uint32(ld_global_u8(row_s_ptr + Int64(blk))),
            )


@cute.jit
def _accum_mxfp8_v4_chunk(
    active,
    is_even_lane,
    c: Int32,
    sw_b: Uint32,
    w_row_ptr: Int64,
    act_base: Int32,
    act_stride_bytes: cutlass.Constexpr,
    act_q_bytes: cutlass.Constexpr,
    token_chunk: cutlass.Constexpr,
    chunk_n: Int32,
    acc: cute.Tensor,
    l2_policy: Uint64,
):
    byte_off = c * Int32(16)
    blk = c >> Int32(1)
    w0 = Uint32(0)
    w1 = Uint32(0)
    w2 = Uint32(0)
    w3 = Uint32(0)
    if active:
        w0, w1, w2, w3 = ld_global_nc_l2evict_v4_u32(
            w_row_ptr + Int64(byte_off), l2_policy
        )
    for ci in cutlass.range_constexpr(token_chunk):
        if Int32(ci) < chunk_n:
            dot16 = Float32(0.0)
            sa_b = Uint32(0)
            if active:
                c_base = act_base + Int32(ci * act_stride_bytes)
                a0, a1, a2, a3 = ld_shared_v4_u32(c_base + byte_off)
                sa_b = ld_shared_u32(c_base + Int32(act_q_bytes) + blk * Int32(4))
                dot16 = (e4m3x4_dot_f32(w0, a0) + e4m3x4_dot_f32(w1, a1)) + (
                    e4m3x4_dot_f32(w2, a2) + e4m3x4_dot_f32(w3, a3)
                )
            # Combine both 16-element halves of each 32-element UE8M0 block before
            # applying the shared power-of-two scale so intra-block cancellation
            # never forms (+Inf + -Inf = NaN) on extreme scales (e.g. s_w = 251).
            peer_dot16 = shfl_xor_f32(dot16, 1)
            if active and is_even_lane:
                # Scale by exact power-of-two 0.25 (= 8/32) during accumulation and multiply by 4.0
                # after warp reduction so per-block magnitudes match BASE 8-element partials
                # and both intra-block and cross-block cancellations avoid +Inf/-Inf NaNs.
                acc[ci] = acc[ci] + _scale_dot_ue8m0(
                    (dot16 + peer_dot16) * Float32(0.25), sa_b, sw_b
                )


class SituDecodeFC1MXFP8Kernel:
    """Warp-specialized MXFP8 FC1 + fused interleaved SiTU for decode (M <= 16).

    Grid ``(2*I // 8, max_slots, 1)``, block ``(128, 1, 1)`` (4 warps = 8
    half-warps = 4 interleaved ``(gate, up)`` pairs per CTA; 16 lanes/row).
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        num_experts: int,
        top_k: int,
        max_tokens: int,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        if hidden % 128 != 0 or intermediate % 4 != 0:
            raise ValueError(
                "MXFP8 FC1 decode requires hidden % 128 == 0 and intermediate % 4 == 0"
            )
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.n_rows = 2 * self.intermediate
        self.num_tiles = self.n_rows // 8
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.k_blocks = self.hidden // 32  # multiple of 4
        self.k_v4 = self.hidden // 16  # 16B chunks per row (multiple of 8)
        self.k_v4_full = self.k_v4 // 16  # 16 lanes x 16B = 256B = 8 blocks/iter
        self.has_v4_tail = (
            self.k_v4 % 16
        ) != 0  # 8-lane 128B tail when hidden % 256 == 128
        self.threads = 128
        self.act_q_bytes = self.hidden
        self.act_s_bytes = self.k_blocks * 4
        (
            self.act_stride_bytes,
            self.token_chunk,
            self.smem_bytes,
        ) = decode_mxfp8_smem_layout(self.hidden, self.max_tokens)
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"MXFP8 FC1 decode requires {self.smem_bytes} B shared memory for "
                f"hidden={self.hidden}, exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
            )

    def _get_shared_storage_cls(self):
        nbytes = self.smem_bytes

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "payload": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, nbytes], 16
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mAQ: cute.Tensor,  # [M, H] u8 (E4M3FN)
        mAS: cute.Tensor,  # [M, H//32] u8 (UE8M0)
        mW13: cute.Tensor,  # flat u8 view of [E, 2*I, H]
        mS13: cute.Tensor,  # [E, 2*I, H//32] u8 (UE8M0)
        mWeights: cute.Tensor,  # [R] f32
        mActiveExperts: cute.Tensor,  # [max_slots] i32
        mActiveCounts: cute.Tensor,  # [max_slots] i32
        mActiveRoutes: cute.Tensor,  # [max_slots, R] i32
        mInter: cute.Tensor,  # [R, I] bf16
        stream: cuda.CUstream,
    ):
        max_slots = mActiveExperts.shape[0]
        self.kernel(
            mAQ,
            mAS,
            mW13,
            mS13,
            mWeights,
            mActiveExperts,
            mActiveCounts,
            mActiveRoutes,
            mInter,
        ).launch(
            grid=(self.num_tiles, max_slots, 1),
            block=[self.threads, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mW13: cute.Tensor,
        mS13: cute.Tensor,
        mWeights: cute.Tensor,
        mActiveExperts: cute.Tensor,
        mActiveCounts: cute.Tensor,
        mActiveRoutes: cute.Tensor,
        mInter: cute.Tensor,
    ):
        tile = Int32(cute.arch.block_idx()[0])
        slot = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        l2_evict_first = create_l2_evict_first_policy()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        expert = mActiveExperts[slot]
        count = mActiveCounts[slot]

        if expert >= Int32(0) and count > Int32(0):
            l2_policy = l2_evict_first
            if const_expr(self.max_tokens > self.token_chunk):
                l2_evict_normal = create_l2_evict_normal_policy()
                l2_policy = (
                    l2_evict_first
                    if count <= Int32(self.token_chunk)
                    else l2_evict_normal
                )
            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(self._get_shared_storage_cls())
            act_base = shared_ptr_to_u32(storage.payload.data_ptr())

            hw = tid // Int32(16)
            lane16 = tid % Int32(16)
            warp = tid // Int32(32)
            lane = tid % Int32(32)
            row_in_expert = tile * Int32(8) + hw
            row_flat = Int64(expert) * Int64(self.n_rows) + Int64(row_in_expert)
            w_row_ptr = get_ptr_as_int64(mW13, row_flat * Int64(self.hidden))
            s_row_ptr = get_ptr_as_int64(mS13, row_flat * Int64(self.k_blocks))
            src_lane8 = lane & Int32(24)
            byte_shift = (((lane16 & Int32(7)) >> Int32(1)) * Int32(8)).to(Uint32)

            t_base = Int32(0)
            while t_base < count:
                chunk_n = cutlass.min(count - t_base, Int32(self.token_chunk))

                for ci in cutlass.range_constexpr(self.token_chunk):
                    if Int32(ci) < chunk_n:
                        route_c = mActiveRoutes[slot, t_base + Int32(ci)]
                        tok_c = route_c // Int32(self.top_k)
                        a_dst = act_base + Int32(ci * self.act_stride_bytes)
                        _stage_mxfp8_act_to_smem(
                            mAQ,
                            mAS,
                            tok_c,
                            a_dst,
                            a_dst + Int32(self.act_q_bytes),
                            tid,
                            self.threads,
                            self.hidden,
                        )
                cute.arch.barrier()

                acc = cute.make_rmem_tensor(
                    cute.make_layout((self.token_chunk,)), Float32
                )
                for ci in cutlass.range_constexpr(self.token_chunk):
                    acc[ci] = Float32(0.0)

                for ki in cutlass.range_constexpr(self.k_v4_full):
                    # 1 u32 load per 8 lanes (4 blocks = 128B) instead of 8x 1-byte loads.
                    s_word = Uint32(0)
                    if (lane16 & Int32(7)) == Int32(0):
                        s_word = ld_global_nc_l2evict_u32(
                            s_row_ptr + Int64(ki * 8) + Int64(lane16 >> Int32(1)),
                            l2_policy,
                        )
                    s_word = shfl_idx_u32(s_word, src_lane8)
                    _accum_mxfp8_v4_chunk(
                        True,
                        (lane16 & Int32(1)) == Int32(0),
                        Int32(ki * 16) + lane16,
                        (s_word >> byte_shift) & Uint32(0xFF),
                        w_row_ptr,
                        act_base,
                        self.act_stride_bytes,
                        self.act_q_bytes,
                        self.token_chunk,
                        chunk_n,
                        acc,
                        l2_policy,
                    )

                if const_expr(self.has_v4_tail):
                    s_word_tail = Uint32(0)
                    if lane16 == Int32(0):
                        s_word_tail = ld_global_nc_l2evict_u32(
                            s_row_ptr + Int64(self.k_v4_full * 8), l2_policy
                        )
                    s_word_tail = shfl_idx_u32(s_word_tail, src_lane8)
                    _accum_mxfp8_v4_chunk(
                        lane16 < Int32(8),
                        (lane16 & Int32(1)) == Int32(0),
                        Int32(self.k_v4_full * 16) + lane16,
                        (s_word_tail >> byte_shift) & Uint32(0xFF),
                        w_row_ptr,
                        act_base,
                        self.act_stride_bytes,
                        self.act_q_bytes,
                        self.token_chunk,
                        chunk_n,
                        acc,
                        l2_policy,
                    )

                if const_expr(self.release_dependents):
                    if t_base + Int32(self.token_chunk) >= count:
                        cute.arch.griddepcontrol_launch_dependents()

                out_col = tile * Int32(4) + warp
                for ci in cutlass.range_constexpr(self.token_chunk):
                    if Int32(ci) < chunk_n:
                        val = acc[ci]
                        val = val + shfl_xor_f32(val, 8)
                        val = val + shfl_xor_f32(val, 4)
                        val = val + shfl_xor_f32(val, 2)
                        val = (val + shfl_xor_f32(val, 1)) * Float32(4.0)
                        up_val = shfl_idx_f32(val, 16)
                        if lane == Int32(0):
                            route_c = mActiveRoutes[slot, t_base + Int32(ci)]
                            rw = mWeights[route_c]
                            act_val = situ_activate_f32(val, up_val, rw)
                            mInter[route_c, out_col] = act_val.to(cutlass.BFloat16)

                cute.arch.barrier()
                t_base = t_base + Int32(self.token_chunk)
        elif const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()


class SituDecodeFC2MXFP8Kernel:
    """Warp-specialized MXFP8 FC2 for decode (M <= 16).

    Grid ``(H // 16, max_slots, 1)``, block ``(128, 1, 1)`` (16 groups of 8 lanes;
    8 lanes x 16B = 128B coalesced v4 waves = 4 UE8M0 blocks per iter).
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        num_experts: int,
        max_tokens: int,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        if hidden % 16 != 0 or intermediate % 64 != 0:
            raise ValueError(
                "MXFP8 FC2 decode requires hidden % 16 == 0 and intermediate % 64 == 0"
            )
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.num_tiles = self.hidden // 16
        self.num_experts = int(num_experts)
        self.max_tokens = int(max_tokens)
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.k_blocks = self.intermediate // 32  # multiple of 2
        self.k_v4 = self.intermediate // 16  # 16B chunks per row (multiple of 4)
        self.k_v4_full = self.k_v4 // 8  # 8 lanes x 16B = 128B = 4 blocks/iter
        self.has_v4_tail = (
            self.k_v4 % 8
        ) != 0  # 4-lane 64B tail when intermediate % 128 == 64
        self.threads = 128
        self.act_q_bytes = self.intermediate
        self.act_s_bytes = self.k_blocks * 4
        (
            self.act_stride_bytes,
            self.token_chunk,
            self.smem_bytes,
        ) = decode_mxfp8_smem_layout(self.intermediate, self.max_tokens)
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"MXFP8 FC2 decode requires {self.smem_bytes} B shared memory for "
                f"intermediate={self.intermediate}, exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
            )

    def _get_shared_storage_cls(self):
        nbytes = self.smem_bytes

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "payload": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, nbytes], 16
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mAQ: cute.Tensor,  # [R, I] u8 (E4M3FN)
        mAS: cute.Tensor,  # [R, I//32] u8 (UE8M0)
        mW2: cute.Tensor,  # flat u8 view of [E, H, I]
        mS2: cute.Tensor,  # [E, H, I//32] u8 (UE8M0)
        mActiveExperts: cute.Tensor,  # [max_slots] i32
        mActiveCounts: cute.Tensor,  # [max_slots] i32
        mActiveRoutes: cute.Tensor,  # [max_slots, R] i32
        mRouteOut: cute.Tensor,  # [R, H] bf16
        stream: cuda.CUstream,
    ):
        max_slots = mActiveExperts.shape[0]
        self.kernel(
            mAQ,
            mAS,
            mW2,
            mS2,
            mActiveExperts,
            mActiveCounts,
            mActiveRoutes,
            mRouteOut,
        ).launch(
            grid=(self.num_tiles, max_slots, 1),
            block=[self.threads, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mW2: cute.Tensor,
        mS2: cute.Tensor,
        mActiveExperts: cute.Tensor,
        mActiveCounts: cute.Tensor,
        mActiveRoutes: cute.Tensor,
        mRouteOut: cute.Tensor,
    ):
        tile = Int32(cute.arch.block_idx()[0])
        slot = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        l2_evict_first = create_l2_evict_first_policy()

        # Route metadata and weight/scale addresses were ready before quant_fc2.
        expert = mActiveExperts[slot]
        count = mActiveCounts[slot]

        if expert >= Int32(0) and count > Int32(0):
            l2_policy = l2_evict_first
            if const_expr(self.max_tokens > self.token_chunk):
                l2_evict_normal = create_l2_evict_normal_policy()
                l2_policy = (
                    l2_evict_first
                    if count <= Int32(self.token_chunk)
                    else l2_evict_normal
                )
            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(self._get_shared_storage_cls())
            act_base = shared_ptr_to_u32(storage.payload.data_ptr())

            qw = tid // Int32(8)
            lane8 = tid % Int32(8)
            lane = tid % Int32(32)
            out_row = tile * Int32(16) + qw
            row_flat = Int64(expert) * Int64(self.hidden) + Int64(out_row)
            w_row_ptr = get_ptr_as_int64(mW2, row_flat * Int64(self.intermediate))
            s_row_ptr = get_ptr_as_int64(mS2, row_flat * Int64(self.k_blocks))
            src_lane8 = lane & Int32(24)
            src_lane4 = lane & Int32(28)
            byte_shift8 = ((lane8 >> Int32(1)) * Int32(8)).to(Uint32)
            byte_shift4 = (((lane8 >> Int32(1)) & Int32(1)) * Int32(8)).to(Uint32)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            t_base = Int32(0)
            while t_base < count:
                chunk_n = cutlass.min(count - t_base, Int32(self.token_chunk))

                for ci in cutlass.range_constexpr(self.token_chunk):
                    if Int32(ci) < chunk_n:
                        route_c = mActiveRoutes[slot, t_base + Int32(ci)]
                        a_dst = act_base + Int32(ci * self.act_stride_bytes)
                        _stage_mxfp8_act_to_smem(
                            mAQ,
                            mAS,
                            route_c,
                            a_dst,
                            a_dst + Int32(self.act_q_bytes),
                            tid,
                            self.threads,
                            self.intermediate,
                        )
                cute.arch.barrier()

                acc = cute.make_rmem_tensor(
                    cute.make_layout((self.token_chunk,)), Float32
                )
                for ci in cutlass.range_constexpr(self.token_chunk):
                    acc[ci] = Float32(0.0)

                for ki in cutlass.range_constexpr(self.k_v4_full):
                    s_word = Uint32(0)
                    sw_b = Uint32(0)
                    if const_expr(self.k_blocks % 4 == 0):
                        if lane8 == Int32(0):
                            s_word = ld_global_nc_l2evict_u32(
                                s_row_ptr + Int64(ki * 4), l2_policy
                            )
                        s_word = shfl_idx_u32(s_word, src_lane8)
                        sw_b = (s_word >> byte_shift8) & Uint32(0xFF)
                    else:
                        if (lane8 & Int32(3)) == Int32(0):
                            s_word = ld_global_nc_l2evict_u16_zext_u32(
                                s_row_ptr + Int64(ki * 4) + Int64(lane8 >> Int32(1)),
                                l2_policy,
                            )
                        s_word = shfl_idx_u32(s_word, src_lane4)
                        sw_b = (s_word >> byte_shift4) & Uint32(0xFF)
                    _accum_mxfp8_v4_chunk(
                        True,
                        (lane8 & Int32(1)) == Int32(0),
                        Int32(ki * 8) + lane8,
                        sw_b,
                        w_row_ptr,
                        act_base,
                        self.act_stride_bytes,
                        self.act_q_bytes,
                        self.token_chunk,
                        chunk_n,
                        acc,
                        l2_policy,
                    )

                if const_expr(self.has_v4_tail):
                    s_word_tail = Uint32(0)
                    if lane8 == Int32(0):
                        s_word_tail = ld_global_nc_l2evict_u16_zext_u32(
                            s_row_ptr + Int64(self.k_v4_full * 4), l2_policy
                        )
                    s_word_tail = shfl_idx_u32(s_word_tail, src_lane4)
                    _accum_mxfp8_v4_chunk(
                        lane8 < Int32(4),
                        (lane8 & Int32(1)) == Int32(0),
                        Int32(self.k_v4_full * 8) + lane8,
                        (s_word_tail >> byte_shift4) & Uint32(0xFF),
                        w_row_ptr,
                        act_base,
                        self.act_stride_bytes,
                        self.act_q_bytes,
                        self.token_chunk,
                        chunk_n,
                        acc,
                        l2_policy,
                    )

                if const_expr(self.release_dependents):
                    if t_base + Int32(self.token_chunk) >= count:
                        cute.arch.griddepcontrol_launch_dependents()

                for ci in cutlass.range_constexpr(self.token_chunk):
                    if Int32(ci) < chunk_n:
                        val = acc[ci]
                        val = val + shfl_xor_f32(val, 4)
                        val = val + shfl_xor_f32(val, 2)
                        val = (val + shfl_xor_f32(val, 1)) * Float32(4.0)
                        if lane8 == Int32(0):
                            route_c = mActiveRoutes[slot, t_base + Int32(ci)]
                            mRouteOut[route_c, out_row] = val.to(cutlass.BFloat16)

                cute.arch.barrier()
                t_base = t_base + Int32(self.token_chunk)
        elif const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()
