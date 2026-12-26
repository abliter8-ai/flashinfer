# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CuTe-DSL block-scaled MMA prefill kernels for route-weighted SiTU MoE.

Uses native SM120 tensor-core instructions directly:
  - NVFP4 (L0-19): ``nvfp4_mma_m16n8k64_f32_e2m1`` with inline CSF slab decode
    into shared memory (zero HBM scale scratch) and zero-shuffle fused
    interleaved ``(gate, up)`` SiTU + route-weight epilogue on FC1.
  - MXFP8 (L20-23): ``mxfp8_mma_m16n8k32_f32_e4m3`` (native ``kind::mxf8f6f4``
    tensor core, 2x BF16 MMA throughput) with fused SiTU epilogue on FC1.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr

from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_u32,
    scatter_add_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_u16_zext_u32,
    ld_global_nc_u32,
    ld_global_u16,
    ld_global_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_shared_u8,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    mxfp8_mma_m16n8k32_f32_e4m3,
    nvfp4_mma_m16n8k64_f32_e2m1,
)
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2

from ._math import (
    create_l2_evict_first_policy as _create_pure_l2_evict_first_policy,
    ld_global_nc_l2evict_u8,
    ld_global_nc_l2evict_u32,
    ld_global_nc_l2evict_v4_u32,
    ld_global_nc_noalloc_l2evict_v4_u32,
    nvfp4_gain_ratio,
    shfl_up_i32,
    shfl_xor_f32,
    shfl_xor_u32,
    situ_activate_f32,
)
from ._tuning import (
    SMEM_LIMIT_BYTES,
    prefill_build_tasks_smem_bytes,
    prefill_mxfp8_smem_layout,
    prefill_nvfp4_smem_layout,
    small_prefill_build_tasks_smem_bytes,
)


class SituPrefillRouteClearKernel:
    """Zero ``counts[E]`` and initialize ``task_expert[max_tasks] = -1``."""

    def __init__(
        self,
        num_experts: int,
        max_tasks: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        self.num_experts = int(num_experts)
        self.max_tasks = int(max_tasks)
        self.n_total = max(self.num_experts, self.max_tasks)
        self.threads = 256
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)

    @cute.jit
    def __call__(
        self,
        mCounts: cute.Tensor,
        mTaskExpert: cute.Tensor,
        stream: cuda.CUstream,
    ):
        blocks = (self.n_total + self.threads - 1) // self.threads
        self.kernel(mCounts, mTaskExpert).launch(
            grid=(blocks, 1, 1),
            block=[self.threads, 1, 1],
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mCounts: cute.Tensor, mTaskExpert: cute.Tensor):
        idx = Int32(cute.arch.block_idx()[0]) * Int32(self.threads) + Int32(
            cute.arch.thread_idx()[0]
        )
        if idx < Int32(self.num_experts):
            mCounts[idx] = Int32(0)
        if idx < Int32(self.max_tasks):
            mTaskExpert[idx] = Int32(-1)
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()


class SituPrefillRoutePackKernel:
    """Group valid routes ``0..R-1`` into ``rows[expert, pos]`` using per-expert counters."""

    def __init__(
        self,
        num_experts: int,
        capacity: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        self.num_experts = int(num_experts)
        self.capacity = int(capacity)
        self.threads = 256
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)

    @cute.jit
    def __call__(
        self,
        mIds: cute.Tensor,  # [R] i32
        mCounts: cute.Tensor,  # [E] i32
        mRows: cute.Tensor,  # [E, capacity] i32
        num_routes: Int32,
        stream: cuda.CUstream,
    ):
        blocks = (self.capacity + self.threads - 1) // self.threads
        self.kernel(mIds, mCounts, mRows, num_routes).launch(
            grid=(blocks, 1, 1),
            block=[self.threads, 1, 1],
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIds: cute.Tensor,
        mCounts: cute.Tensor,
        mRows: cute.Tensor,
        num_routes: Int32,
    ):
        r = Int32(cute.arch.block_idx()[0]) * Int32(self.threads) + Int32(
            cute.arch.thread_idx()[0]
        )
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if r < num_routes:
            e = mIds[r]
            if e >= Int32(0) and e < Int32(self.num_experts):
                cnt_ptr = get_ptr_as_int64(mCounts, Int64(e))
                pos = atomic_add_global_i32(cnt_ptr, Int32(1))
                mRows[e, pos] = r
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()


class SituPrefillBuildTasksKernel:
    """Single-CTA parallel task-table builder mapping ``counts[E]`` -> ``(task_expert, task_begin)``."""

    def __init__(
        self,
        num_experts: int,
        tile_m: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        self.num_experts = int(num_experts)
        self.tile_m = int(tile_m)
        self.threads = 128
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.smem_bytes = prefill_build_tasks_smem_bytes(self.num_experts)
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"prefill task builder requires {self.smem_bytes} B shared memory, "
                f"exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
            )

    def _get_shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "warp_totals": cute.struct.MemRange[cutlass.Int32, 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mCounts: cute.Tensor,
        mTaskExpert: cute.Tensor,
        mTaskBegin: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(mCounts, mTaskExpert, mTaskBegin).launch(
            grid=(1, 1, 1),
            block=[self.threads, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mCounts: cute.Tensor,
        mTaskExpert: cute.Tensor,
        mTaskBegin: cute.Tensor,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        s_warp_totals = storage.warp_totals.get_tensor(cute.make_layout((4,)))

        chunk_e: cutlass.Constexpr = (
            self.num_experts + self.threads - 1
        ) // self.threads
        e_start = tid * Int32(chunk_e)
        e_end = cutlass.min(e_start + Int32(chunk_e), Int32(self.num_experts))

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        my_sum = Int32(0)
        e = e_start
        while e < e_end:
            c = mCounts[e]
            if c > Int32(0):
                my_sum = my_sum + (c + Int32(self.tile_m - 1)) // Int32(self.tile_m)
            e = e + Int32(1)

        # Full-warp inclusive scan (all 32 lanes execute shfl_up unconditionally).
        v = my_sum
        for delta in (1, 2, 4, 8, 16):
            other = shfl_up_i32(v, delta)
            if lane >= Int32(delta):
                v = v + other
        if lane == Int32(31):
            s_warp_totals[warp] = v
        cute.arch.barrier()

        warp_prefix = Int32(0)
        if warp > Int32(0):
            warp_prefix = warp_prefix + s_warp_totals[0]
        if warp > Int32(1):
            warp_prefix = warp_prefix + s_warp_totals[1]
        if warp > Int32(2):
            warp_prefix = warp_prefix + s_warp_totals[2]

        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        base = warp_prefix + v - my_sum
        e = e_start
        while e < e_end:
            c = mCounts[e]
            if c > Int32(0):
                nt = (c + Int32(self.tile_m - 1)) // Int32(self.tile_m)
                t = Int32(0)
                while t < nt:
                    mTaskExpert[base + t] = e
                    mTaskBegin[base + t] = t * Int32(self.tile_m)
                    t = t + Int32(1)
                base = base + nt
            e = e + Int32(1)


class SituSmallPrefillBuildTasksKernel:
    """Single-CTA parallel clear + stable pack + task-table builder for small batches (R <= 512).

    Replaces 3 kernel launches (route_clear + route_pack + build_tasks) and all
    global atomics with 1 CTA where all 128 threads partition experts contiguously,
    perform a single broadcast scan of ``s_ids`` to pack routes in strict ascending
    order, and compute task offsets with a parallel warp-shuffle prefix sum.
    """

    def __init__(
        self,
        num_experts: int,
        max_routes: int,
        tile_m: int,
        max_tasks: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        self.num_experts = int(num_experts)
        self.max_routes = int(max_routes)
        self.tile_m = int(tile_m)
        self.max_tasks = int(max_tasks)
        self.threads = 128
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.smem_bytes = small_prefill_build_tasks_smem_bytes(
            self.num_experts, self.max_routes
        )
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"small prefill route packer requires {self.smem_bytes} B shared memory for "
                f"num_experts={self.num_experts}, max_routes={self.max_routes}, "
                f"exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
            )

    def _get_shared_storage_cls(self):
        E = self.num_experts
        R = self.max_routes

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "ids": cute.struct.MemRange[cutlass.Int32, R],
            "counts": cute.struct.MemRange[cutlass.Int32, E],
            "warp_totals": cute.struct.MemRange[cutlass.Int32, 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mIds: cute.Tensor,  # [R] i32
        mCounts: cute.Tensor,  # [E] i32
        mRows: cute.Tensor,  # [E, capacity] i32
        mTaskExpert: cute.Tensor,  # [max_tasks] i32
        mTaskBegin: cute.Tensor,  # [max_tasks] i32
        num_routes: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(mIds, mCounts, mRows, mTaskExpert, mTaskBegin, num_routes).launch(
            grid=(1, 1, 1),
            block=[self.threads, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIds: cute.Tensor,
        mCounts: cute.Tensor,
        mRows: cute.Tensor,
        mTaskExpert: cute.Tensor,
        mTaskBegin: cute.Tensor,
        num_routes: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        s_ids = storage.ids.get_tensor(cute.make_layout((self.max_routes,)))
        s_cnt = storage.counts.get_tensor(cute.make_layout((self.num_experts,)))
        s_warp_totals = storage.warp_totals.get_tensor(cute.make_layout((4,)))

        n_routes = cutlass.min(num_routes, Int32(self.max_routes))
        chunk_e: cutlass.Constexpr = (
            self.num_experts + self.threads - 1
        ) // self.threads
        e_start = tid * Int32(chunk_e)
        e_end = cutlass.min(e_start + Int32(chunk_e), Int32(self.num_experts))

        e = e_start
        while e < e_end:
            s_cnt[e] = Int32(0)
            e = e + Int32(1)

        t_iters: cutlass.Constexpr = (self.max_tasks + self.threads - 1) // self.threads
        for it in cutlass.range_constexpr(t_iters):
            t = tid + Int32(it * self.threads)
            if t < Int32(self.max_tasks):
                mTaskExpert[t] = Int32(-1)

        r_iters: cutlass.Constexpr = (
            self.max_routes + self.threads - 1
        ) // self.threads
        for it in cutlass.range_constexpr(r_iters):
            r = tid + Int32(it * self.threads)
            if r < n_routes:
                s_ids[r] = mIds[r]
        cute.arch.barrier()

        # Parallel stable route packing: each thread owns contiguous experts [e_start, e_end)
        # and scans broadcast s_ids[0..n_routes-1] once in ascending order (zero atomics).
        s_ids_addr = shared_ptr_to_u32(storage.ids.data_ptr())
        my_sum = Int32(0)
        if const_expr(chunk_e == 1):
            if e_start < Int32(self.num_experts):
                row_ptr = get_ptr_as_int64(
                    mRows, Int64(e_start) * Int64(self.max_routes)
                )
                pos = Int32(0)
                r = Int32(0)
                while r < n_routes:
                    eid = ld_shared_u32(s_ids_addr + r * Int32(4)).to(Int32)
                    if eid == e_start:
                        st_global_u32(row_ptr + Int64(pos) * Int64(4), r.to(Uint32))
                        pos = pos + Int32(1)
                    r = r + Int32(1)
                s_cnt[e_start] = pos
                mCounts[e_start] = pos
                if pos > Int32(0):
                    my_sum = (pos + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        else:
            if e_start < e_end:
                r = Int32(0)
                while r < n_routes:
                    eid = ld_shared_u32(s_ids_addr + r * Int32(4)).to(Int32)
                    if eid >= e_start and eid < e_end:
                        pos = s_cnt[eid]
                        mRows[eid, pos] = r
                        s_cnt[eid] = pos + Int32(1)
                    r = r + Int32(1)
                e = e_start
                while e < e_end:
                    c = s_cnt[e]
                    mCounts[e] = c
                    if c > Int32(0):
                        my_sum = my_sum + (c + Int32(self.tile_m - 1)) // Int32(
                            self.tile_m
                        )
                    e = e + Int32(1)

        # Full-warp inclusive scan (all 32 lanes active, zero divergence).
        v = my_sum
        for delta in (1, 2, 4, 8, 16):
            other = shfl_up_i32(v, delta)
            if lane >= Int32(delta):
                v = v + other
        if lane == Int32(31):
            s_warp_totals[warp] = v
        cute.arch.barrier()

        warp_prefix = Int32(0)
        if warp > Int32(0):
            warp_prefix = warp_prefix + s_warp_totals[0]
        if warp > Int32(1):
            warp_prefix = warp_prefix + s_warp_totals[1]
        if warp > Int32(2):
            warp_prefix = warp_prefix + s_warp_totals[2]

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        base = warp_prefix + v - my_sum
        e = e_start
        while e < e_end:
            c = s_cnt[e]
            if c > Int32(0):
                nt = (c + Int32(self.tile_m - 1)) // Int32(self.tile_m)
                t = Int32(0)
                while t < nt:
                    mTaskExpert[base + t] = e
                    mTaskBegin[base + t] = t * Int32(self.tile_m)
                    t = t + Int32(1)
                base = base + nt
            e = e + Int32(1)


class SituPrefillNVFP4Kernel:
    """SM120 native NVFP4 block-scaled MMA prefill GEMM with inline CSF & fused SiTU.

    Supports two tile geometries:
      - ``tile_n=64, tile_k=256`` (default for ``BM in {16, 32}`` when ``K % 256 == 0``):
        full 128B coalesced cache-line weight loads (8 lanes x 16B), half CSF SMEM
        (+50% SM120 CTA occupancy on FC1), double N-tile parallelism, half barriers.
      - ``tile_n=128, tile_k=128`` (for ``BM in {64, 128}`` or ``K % 256 != 0``):
        maximum arithmetic intensity for large-batch prefill.
    """

    def __init__(
        self,
        *,
        n_dim: int,
        k_dim: int,
        num_experts: int,
        top_k: int,
        is_fc1: bool,
        has_csf: bool,
        tile_m: int = 64,
        fused_route_sum: bool = False,
        tile_n: int | None = None,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        if n_dim % 128 != 0 or k_dim % 128 != 0:
            raise ValueError(
                f"NVFP4 prefill requires n_dim % 128 == 0 and k_dim % 128 == 0, got {n_dim}, {k_dim}"
            )
        if tile_m not in (16, 32, 64, 128):
            raise ValueError(f"tile_m must be 16, 32, 64, or 128, got {tile_m}")
        if tile_n is None:
            tile_n = 64 if (tile_m in (16, 32) and k_dim % 256 == 0) else 128
        if tile_n not in (64, 128):
            raise ValueError(f"tile_n must be 64 or 128, got {tile_n}")
        if tile_n == 64 and (k_dim % 256 != 0 or tile_m not in (16, 32)):
            raise ValueError(
                "tile_n=64 requires tile_m in (16, 32) and k_dim % 256 == 0"
            )
        self.n_dim = int(n_dim)
        self.k_dim = int(k_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.is_fc1 = bool(is_fc1)
        self.has_csf = bool(has_csf)
        self.tile_m = int(tile_m)
        self.fused_route_sum = bool(fused_route_sum) and not self.is_fc1
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.tile_n = int(tile_n)
        self.tile_k = 256 if self.tile_n == 64 else 128
        self.k_bytes = self.tile_k // 2  # 128B (BN=64) or 64B (BN=128)
        self.k_sf_bytes = self.tile_k // 16  # 16B (BN=64) or 8B (BN=128)
        self.k_substeps = self.tile_k // 64  # 4 (BN=64) or 2 (BN=128)
        self.slabs_per_tile = self.tile_n // 16  # 4 (BN=64) or 8 (BN=128)
        self.threads = 256
        self.k_blocks = self.k_dim // 16
        self.k_steps = self.k_dim // self.tile_k
        self.n_tiles = self.n_dim // self.tile_n
        self.num_slabs = self.n_dim // 16
        self.m_warps = 1 if self.tile_m == 16 else (4 if self.tile_m == 128 else 2)
        self.n_warps = 8 // self.m_warps
        self.m_frags = (self.tile_m // self.m_warps) // 16
        self.n_frags = (self.tile_n // self.n_warps) // 8

        # Double-buffered SMEM layout (all 16B aligned), shared with tuning admission:
        #   s_routes[BM] i32
        #   stage 0 & 1: s_a[BM, k_bytes] + s_b[BN, k_bytes] + s_sfa[BM, k_sf_bytes] (+ s_sfb[BN, k_sf_bytes] if dense)
        #   s_csf_sfb[BN, k_blocks] u8 (if has_csf, decoded once per CTA)
        smem_layout = prefill_nvfp4_smem_layout(
            self.k_dim, self.tile_m, self.has_csf, self.tile_n
        )
        self.off_routes = smem_layout["off_routes"]
        self.off_stage0 = smem_layout["off_stage0"]
        self.st_off_a = smem_layout["st_off_a"]
        self.st_off_b = smem_layout["st_off_b"]
        self.st_off_sfa = smem_layout["st_off_sfa"]
        self.st_off_sfb = smem_layout["st_off_sfb"]
        self.stage_stride = smem_layout["stage_stride"]
        self.off_csf_sfb = smem_layout["off_csf_sfb"]
        self.smem_bytes = smem_layout["smem_bytes"]
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"NVFP4 prefill (BM={self.tile_m}, BN={self.tile_n}, K={self.k_dim}, "
                f"has_csf={self.has_csf}) requires {self.smem_bytes} B shared memory, "
                f"exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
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
        mAQ: cute.Tensor,  # [M_act, K//2] u8
        mAS: cute.Tensor,  # [M_act, K//16] u8
        mAOuter: cute.Tensor,  # [M_act] f32
        mW: cute.Tensor,  # flat u8 view of [E, N, K//2]
        mS: cute.Tensor,  # flat u8 view of dense [E, N, K//16] OR CSF fixed
        mExc: cute.Tensor,  # [num_exc] u32
        mSlabOffs: cute.Tensor,  # [E * num_slabs + 1] i32
        mG: cute.Tensor,  # [2 * E] f32
        mWeights: cute.Tensor,  # [R] f32 (used only when is_fc1=True)
        mRows: cute.Tensor,  # [E, capacity] i32
        mCounts: cute.Tensor,  # [E] i32
        mTaskExpert: cute.Tensor,  # [max_tasks] i32
        mTaskBegin: cute.Tensor,  # [max_tasks] i32
        mOut: cute.Tensor,  # [R, N//2 if is_fc1 else N] bf16
        stream: cuda.CUstream,
    ):
        max_tasks = mTaskExpert.shape[0]
        self.kernel(
            mAQ,
            mAS,
            mAOuter,
            mW,
            mS,
            mExc,
            mSlabOffs,
            mG,
            mWeights,
            mRows,
            mCounts,
            mTaskExpert,
            mTaskBegin,
            mOut,
        ).launch(
            grid=(max_tasks, self.n_tiles, 1),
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
        mAOuter: cute.Tensor,
        mW: cute.Tensor,
        mS: cute.Tensor,
        mExc: cute.Tensor,
        mSlabOffs: cute.Tensor,
        mG: cute.Tensor,
        mWeights: cute.Tensor,
        mRows: cute.Tensor,
        mCounts: cute.Tensor,
        mTaskExpert: cute.Tensor,
        mTaskBegin: cute.Tensor,
        mOut: cute.Tensor,
    ):
        task = Int32(cute.arch.block_idx()[0])
        n_tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        l2_policy = _create_pure_l2_evict_first_policy()

        if const_expr(self.use_pdl and self.is_fc1):
            cute.arch.griddepcontrol_wait()

        expert = mTaskExpert[task]
        if expert >= Int32(0):
            begin = mTaskBegin[task]
            count = mCounts[expert]
            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(self._get_shared_storage_cls())
            base_s = shared_ptr_to_u32(storage.payload.data_ptr())
            s_routes = base_s + Int32(self.off_routes)
            s_st0 = base_s + Int32(self.off_stage0)
            s_csf_sfb = base_s + Int32(self.off_csf_sfb)

            # Stage route indices for this BM tile.
            if tid < Int32(self.tile_m):
                pos = begin + tid
                r_val = Int32(-1)
                if pos < count:
                    r_val = mRows[expert, pos]
                st_shared_u32(s_routes + tid * Int32(4), r_val.to(Uint32))

            n_base = n_tile * Int32(self.tile_n)
            # If CSF enabled, decode slabs_per_tile 16-row slabs for this BN tile once into SMEM!
            if const_expr(self.has_csf):
                slab0 = n_tile * Int32(self.slabs_per_tile)
                half_cols: cutlass.Constexpr = self.k_blocks // 2
                slab_bytes: cutlass.Constexpr = 16 * (1 + half_cols)
                first_slab_idx = expert * Int32(self.num_slabs) + slab0
                fixed_base_ptr = get_ptr_as_int64(
                    mS, Int64(first_slab_idx) * Int64(slab_bytes)
                )
                # 4x vectorized u32 CSF decode (k_dim % 128 == 0 => half_cols % 4 == 0):
                # 1 u32 load (4 packed bytes) -> 8 scales -> 2 u32 SMEM stores.
                words_per_row: cutlass.Constexpr = half_cols // 4
                words_per_tile: cutlass.Constexpr = self.tile_n * words_per_row
                iters_csf: cutlass.Constexpr = (
                    words_per_tile + self.threads - 1
                ) // self.threads
                for it in cutlass.range_constexpr(iters_csf):
                    idx = tid + Int32(it * self.threads)
                    if idx < Int32(words_per_tile):
                        local_slab = idx // Int32(16 * words_per_row)
                        rem = idx - local_slab * Int32(16 * words_per_row)
                        local_row = rem // Int32(words_per_row)
                        word_col = rem - local_row * Int32(words_per_row)
                        sp = fixed_base_ptr + Int64(local_slab) * Int64(slab_bytes)
                        base_u8 = ld_global_nc_l2evict_u8(
                            sp + Int64(local_row), l2_policy
                        )
                        p = ld_global_nc_l2evict_u32(
                            sp
                            + Int64(16)
                            + Int64(local_row * half_cols + word_col * Int32(4)),
                            l2_policy,
                        )
                        b0 = (base_u8 + (p & Uint32(0xF))) & Uint32(0xFF)
                        b1 = (base_u8 + ((p >> Uint32(4)) & Uint32(0xF))) & Uint32(0xFF)
                        b2 = (base_u8 + ((p >> Uint32(8)) & Uint32(0xF))) & Uint32(0xFF)
                        b3 = (base_u8 + ((p >> Uint32(12)) & Uint32(0xF))) & Uint32(
                            0xFF
                        )
                        b4 = (base_u8 + ((p >> Uint32(16)) & Uint32(0xF))) & Uint32(
                            0xFF
                        )
                        b5 = (base_u8 + ((p >> Uint32(20)) & Uint32(0xF))) & Uint32(
                            0xFF
                        )
                        b6 = (base_u8 + ((p >> Uint32(24)) & Uint32(0xF))) & Uint32(
                            0xFF
                        )
                        b7 = (base_u8 + ((p >> Uint32(28)) & Uint32(0xF))) & Uint32(
                            0xFF
                        )
                        w0 = (
                            b0
                            | (b1 << Uint32(8))
                            | (b2 << Uint32(16))
                            | (b3 << Uint32(24))
                        )
                        w1 = (
                            b4
                            | (b5 << Uint32(8))
                            | (b6 << Uint32(16))
                            | (b7 << Uint32(24))
                        )
                        dst_off = (local_slab * Int32(16) + local_row) * Int32(
                            self.k_blocks
                        ) + word_col * Int32(8)
                        st_shared_u32(s_csf_sfb + dst_off, w0)
                        st_shared_u32(s_csf_sfb + dst_off + Int32(4), w1)
                cute.arch.barrier()

                exc_len = Int32(mExc.shape[0])
                exc_start = cutlass.max(Int32(0), mSlabOffs[first_slab_idx])
                exc_end = cutlass.min(
                    mSlabOffs[first_slab_idx + Int32(self.slabs_per_tile)], exc_len
                )
                tile_flat_base = slab0 * Int32(16 * self.k_blocks)
                tile_flat_limit = Int32(self.tile_n * self.k_blocks)
                pos = exc_start + tid
                while pos < exc_end:
                    rec = ld_global_nc_l2evict_u32(
                        get_ptr_as_int64(mExc, Int64(pos)), l2_policy
                    )
                    flat = (rec & Uint32(0xFFFFFF)).to(Int32) - tile_flat_base
                    if flat >= Int32(0) and flat < tile_flat_limit:
                        val = ((rec >> Uint32(24)) & Uint32(0xFF)).to(Uint8)
                        st_shared_u8(s_csf_sfb + flat, val)
                    pos = pos + Int32(self.threads)
            cute.arch.barrier()

            warp = tid // Int32(32)
            lane = tid % Int32(32)
            q = lane // Int32(4)
            c = lane % Int32(4)
            warp_m = warp // Int32(self.n_warps)
            warp_n = warp % Int32(self.n_warps)
            sf_a_subrow = q + ((c & Int32(1)) << Int32(3))

            acc = cute.make_rmem_tensor(
                cute.make_layout((self.m_frags, self.n_frags, 4)), Float32
            )
            for mf in cutlass.range_constexpr(self.m_frags):
                for nf in cutlass.range_constexpr(self.n_frags):
                    for d in cutlass.range_constexpr(4):
                        acc[mf, nf, d] = Float32(0.0)

            w_tile_base = get_ptr_as_int64(
                mW,
                (Int64(expert) * Int64(self.n_dim) + Int64(n_base))
                * Int64(self.k_dim // 2),
            )
            s_tile_base = get_ptr_as_int64(
                mS,
                (Int64(expert) * Int64(self.n_dim) + Int64(n_base))
                * Int64(self.k_blocks),
            )
            aq_base = get_ptr_as_int64(mAQ, Int64(0))
            as_base = get_ptr_as_int64(mAS, Int64(0))

            # Precompute thread addresses for 16B vectorized loads:
            #   BN=64, BK=256 (k_bytes=128): 8 lanes x 16B = 128B full cache line per row!
            #   BN=128, BK=128 (k_bytes=64): 4 lanes x 16B = 64B per row.
            vecs_per_row: cutlass.Constexpr = (
                self.k_bytes // 16
            )  # 8 (BN=64) or 4 (BN=128)
            vec_shift: cutlass.Constexpr = 3 if self.tile_n == 64 else 2
            sf_words_per_row: cutlass.Constexpr = (
                self.k_sf_bytes // 4
            )  # 4 (BN=64) or 2 (BN=128)
            sf_shift: cutlass.Constexpr = 2 if self.tile_n == 64 else 1
            a_vecs: cutlass.Constexpr = self.tile_m * vecs_per_row
            a_row = tid >> Int32(vec_shift)
            a_col16 = (tid & Int32(vecs_per_row - 1)) * Int32(16)
            a_route = Int32(-1)
            a_ar = Int32(0)
            if tid < Int32(a_vecs):
                a_route = ld_shared_u32(s_routes + a_row * Int32(4)).to(Int32)
                if a_route >= Int32(0):
                    a_ar = (
                        a_route // Int32(self.top_k)
                        if const_expr(self.is_fc1)
                        else a_route
                    )
            a_row_ptr = aq_base + Int64(a_ar) * Int64(self.k_dim // 2) + Int64(a_col16)

            a1_route = Int32(-1)
            a1_ar = Int32(0)
            if const_expr(self.tile_m == 128):
                a1_route = ld_shared_u32(s_routes + (a_row + Int32(64)) * Int32(4)).to(
                    Int32
                )
                if a1_route >= Int32(0):
                    a1_ar = (
                        a1_route // Int32(self.top_k)
                        if const_expr(self.is_fc1)
                        else a1_route
                    )
            a1_row_ptr = (
                aq_base + Int64(a1_ar) * Int64(self.k_dim // 2) + Int64(a_col16)
            )

            sfa_words: cutlass.Constexpr = self.tile_m * sf_words_per_row
            sfa_row = tid >> Int32(sf_shift)
            sfa_col4 = (tid & Int32(sf_words_per_row - 1)) * Int32(4)
            sfa_route = Int32(-1)
            sfa_ar = Int32(0)
            if tid < Int32(sfa_words):
                sfa_route = ld_shared_u32(s_routes + sfa_row * Int32(4)).to(Int32)
                if sfa_route >= Int32(0):
                    sfa_ar = (
                        sfa_route // Int32(self.top_k)
                        if const_expr(self.is_fc1)
                        else sfa_route
                    )
            sfa_row_ptr = (
                as_base + Int64(sfa_ar) * Int64(self.k_blocks) + Int64(sfa_col4)
            )

            b0_row = tid >> Int32(vec_shift)
            b1_row = b0_row + Int32(self.tile_n // 2)
            b_col16 = (tid & Int32(vecs_per_row - 1)) * Int32(16)
            b0_ptr = (
                w_tile_base + Int64(b0_row) * Int64(self.k_dim // 2) + Int64(b_col16)
            )
            b1_ptr = (
                w_tile_base + Int64(b1_row) * Int64(self.k_dim // 2) + Int64(b_col16)
            )
            sfb_row = tid >> Int32(sf_shift)
            sfb_col4 = (tid & Int32(sf_words_per_row - 1)) * Int32(4)
            sfb_row_ptr = (
                s_tile_base + Int64(sfb_row) * Int64(self.k_blocks) + Int64(sfb_col4)
            )

            # For FC2, task/route/CSF prologue overlapped quant_fc2; wait before reading mAQ/mAS.
            if const_expr(self.use_pdl and not self.is_fc1):
                cute.arch.griddepcontrol_wait()

            # Prologue: load ks = 0 into stage 0.
            if tid < Int32(a_vecs):
                av0 = Uint32(0)
                av1 = Uint32(0)
                av2 = Uint32(0)
                av3 = Uint32(0)
                if a_route >= Int32(0):
                    av0, av1, av2, av3 = ld_global_v4_u32(a_row_ptr)
                st_shared_v4_u32(
                    s_st0 + Int32(self.st_off_a) + tid * Int32(16), av0, av1, av2, av3
                )
            if const_expr(self.tile_m == 128):
                av4 = Uint32(0)
                av5 = Uint32(0)
                av6 = Uint32(0)
                av7 = Uint32(0)
                if a1_route >= Int32(0):
                    av4, av5, av6, av7 = ld_global_v4_u32(a1_row_ptr)
                st_shared_v4_u32(
                    s_st0 + Int32(self.st_off_a) + (tid + Int32(256)) * Int32(16),
                    av4,
                    av5,
                    av6,
                    av7,
                )
            if tid < Int32(sfa_words):
                sv = Uint32(0)
                if sfa_route >= Int32(0):
                    sv = ld_global_u32(sfa_row_ptr)
                st_shared_u32(s_st0 + Int32(self.st_off_sfa) + tid * Int32(4), sv)
            bv0, bv1, bv2, bv3 = ld_global_nc_noalloc_l2evict_v4_u32(b0_ptr, l2_policy)
            st_shared_v4_u32(
                s_st0 + Int32(self.st_off_b) + tid * Int32(16), bv0, bv1, bv2, bv3
            )
            bv4, bv5, bv6, bv7 = ld_global_nc_noalloc_l2evict_v4_u32(b1_ptr, l2_policy)
            st_shared_v4_u32(
                s_st0 + Int32(self.st_off_b) + (tid + Int32(256)) * Int32(16),
                bv4,
                bv5,
                bv6,
                bv7,
            )
            if const_expr(not self.has_csf):
                st_shared_u32(
                    s_st0 + Int32(self.st_off_sfb) + tid * Int32(4),
                    ld_global_nc_u32(sfb_row_ptr),
                )
            cute.arch.barrier()

            # Runtime K-loop (zero instruction-cache bloat / zero register spilling!).
            for ks in range(self.k_steps):
                cur_base = s_st0 + (ks & Int32(1)) * Int32(self.stage_stride)
                nxt_base = s_st0 + ((ks + Int32(1)) & Int32(1)) * Int32(
                    self.stage_stride
                )
                s_a = cur_base + Int32(self.st_off_a)
                s_b = cur_base + Int32(self.st_off_b)
                s_sfa = cur_base + Int32(self.st_off_sfa)
                s_sfb = cur_base + Int32(self.st_off_sfb)

                # Issue non-blocking global loads for ks + 1 into registers!
                pa0 = Uint32(0)
                pa1 = Uint32(0)
                pa2 = Uint32(0)
                pa3 = Uint32(0)
                pa4 = Uint32(0)
                pa5 = Uint32(0)
                pa6 = Uint32(0)
                pa7 = Uint32(0)
                psfa = Uint32(0)
                pb0 = Uint32(0)
                pb1 = Uint32(0)
                pb2 = Uint32(0)
                pb3 = Uint32(0)
                pb4 = Uint32(0)
                pb5 = Uint32(0)
                pb6 = Uint32(0)
                pb7 = Uint32(0)
                psfb = Uint32(0)
                has_next = ks + Int32(1) < Int32(self.k_steps)
                if has_next:
                    nk_byte = Int64(ks + Int32(1)) * Int64(self.k_bytes)
                    nk_blk = Int64(ks + Int32(1)) * Int64(self.k_sf_bytes)
                    if tid < Int32(a_vecs) and a_route >= Int32(0):
                        pa0, pa1, pa2, pa3 = ld_global_v4_u32(a_row_ptr + nk_byte)
                    if const_expr(self.tile_m == 128):
                        if a1_route >= Int32(0):
                            pa4, pa5, pa6, pa7 = ld_global_v4_u32(a1_row_ptr + nk_byte)
                    if tid < Int32(sfa_words) and sfa_route >= Int32(0):
                        psfa = ld_global_u32(sfa_row_ptr + nk_blk)
                    pb0, pb1, pb2, pb3 = ld_global_nc_noalloc_l2evict_v4_u32(
                        b0_ptr + nk_byte, l2_policy
                    )
                    pb4, pb5, pb6, pb7 = ld_global_nc_noalloc_l2evict_v4_u32(
                        b1_ptr + nk_byte, l2_policy
                    )
                    if const_expr(not self.has_csf):
                        psfb = ld_global_nc_u32(sfb_row_ptr + nk_blk)

                # Execute k_substeps (4 for BN=64/BK=256, 2 for BN=128/BK=128) k=64 MMA sub-steps.
                for kb in cutlass.range_constexpr(self.k_substeps):
                    k_sub = Int32(kb * 32)
                    sf_sub = Int32(kb * 4)
                    a_frag0 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    a_frag1 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    a_frag2 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    a_frag3 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    sfa_r = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )

                    for mf in cutlass.range_constexpr(self.m_frags):
                        m0 = warp_m * Int32(self.m_frags * 16) + Int32(mf * 16) + q
                        m1 = m0 + Int32(8)
                        a_frag0[mf] = ld_shared_u32(
                            s_a + m0 * Int32(self.k_bytes) + k_sub + c * Int32(4)
                        )
                        a_frag1[mf] = ld_shared_u32(
                            s_a + m1 * Int32(self.k_bytes) + k_sub + c * Int32(4)
                        )
                        a_frag2[mf] = ld_shared_u32(
                            s_a
                            + m0 * Int32(self.k_bytes)
                            + k_sub
                            + Int32(16)
                            + c * Int32(4)
                        )
                        a_frag3[mf] = ld_shared_u32(
                            s_a
                            + m1 * Int32(self.k_bytes)
                            + k_sub
                            + Int32(16)
                            + c * Int32(4)
                        )
                        sfa_r[mf] = ld_shared_u32(
                            s_sfa
                            + (
                                warp_m * Int32(self.m_frags * 16)
                                + Int32(mf * 16)
                                + sf_a_subrow
                            )
                            * Int32(self.k_sf_bytes)
                            + sf_sub
                        )

                    for nf in cutlass.range_constexpr(self.n_frags):
                        n_col = warp_n * Int32(self.n_frags * 8) + Int32(nf * 8) + q
                        b0 = ld_shared_u32(
                            s_b + n_col * Int32(self.k_bytes) + k_sub + c * Int32(4)
                        )
                        b1 = ld_shared_u32(
                            s_b
                            + n_col * Int32(self.k_bytes)
                            + k_sub
                            + Int32(16)
                            + c * Int32(4)
                        )
                        if const_expr(self.has_csf):
                            sfb = ld_shared_u32(
                                s_csf_sfb
                                + n_col * Int32(self.k_blocks)
                                + ks * Int32(self.k_sf_bytes)
                                + sf_sub
                            )
                        else:
                            sfb = ld_shared_u32(
                                s_sfb + n_col * Int32(self.k_sf_bytes) + sf_sub
                            )

                        for mf in cutlass.range_constexpr(self.m_frags):
                            d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                                acc[mf, nf, 0],
                                acc[mf, nf, 1],
                                acc[mf, nf, 2],
                                acc[mf, nf, 3],
                                a_frag0[mf],
                                a_frag1[mf],
                                a_frag2[mf],
                                a_frag3[mf],
                                b0,
                                b1,
                                sfa_r[mf],
                                sfb,
                            )
                            acc[mf, nf, 0] = d0
                            acc[mf, nf, 1] = d1
                            acc[mf, nf, 2] = d2
                            acc[mf, nf, 3] = d3

                # Commit prefetched ks+1 registers into nxt SMEM buffer and sync once.
                if has_next:
                    if tid < Int32(a_vecs):
                        st_shared_v4_u32(
                            nxt_base + Int32(self.st_off_a) + tid * Int32(16),
                            pa0,
                            pa1,
                            pa2,
                            pa3,
                        )
                    if const_expr(self.tile_m == 128):
                        st_shared_v4_u32(
                            nxt_base
                            + Int32(self.st_off_a)
                            + (tid + Int32(256)) * Int32(16),
                            pa4,
                            pa5,
                            pa6,
                            pa7,
                        )
                    if tid < Int32(sfa_words):
                        st_shared_u32(
                            nxt_base + Int32(self.st_off_sfa) + tid * Int32(4), psfa
                        )
                    st_shared_v4_u32(
                        nxt_base + Int32(self.st_off_b) + tid * Int32(16),
                        pb0,
                        pb1,
                        pb2,
                        pb3,
                    )
                    st_shared_v4_u32(
                        nxt_base
                        + Int32(self.st_off_b)
                        + (tid + Int32(256)) * Int32(16),
                        pb4,
                        pb5,
                        pb6,
                        pb7,
                    )
                    if const_expr(not self.has_csf):
                        st_shared_u32(
                            nxt_base + Int32(self.st_off_sfb) + tid * Int32(4), psfb
                        )
                    cute.arch.barrier()

            if const_expr(self.release_dependents):
                cute.arch.griddepcontrol_launch_dependents()

            # Epilogue: vectorized 8B BF16x4 fused SiTU on FC1, or fused scatter-add / BF16x2 store on FC2.
            g_ratio = nvfp4_gain_ratio(mG[expert], mG[Int32(self.num_experts) + expert])
            out_base = get_ptr_as_int64(mOut, Int64(0))
            for mf in cutlass.range_constexpr(self.m_frags):
                m_top = warp_m * Int32(self.m_frags * 16) + Int32(mf * 16) + q
                m_bot = m_top + Int32(8)
                route_top = ld_shared_u32(s_routes + m_top * Int32(4)).to(Int32)
                route_bot = ld_shared_u32(s_routes + m_bot * Int32(4)).to(Int32)

                if const_expr(self.is_fc1):
                    gain_top = Float32(0.0)
                    rw_top = Float32(0.0)
                    if route_top >= Int32(0):
                        gain_top = mAOuter[route_top // Int32(self.top_k)] * g_ratio
                        rw_top = mWeights[route_top]
                    for nf in cutlass.range_constexpr(self.n_frags):
                        y = Float32(0.0)
                        if route_top >= Int32(0):
                            y = situ_activate_f32(
                                acc[mf, nf, 0] * gain_top,
                                acc[mf, nf, 1] * gain_top,
                                rw_top,
                            )
                        y_peer1 = shfl_xor_f32(y, 1)
                        bf2 = pack_f32x2_to_bfloat2(y, y_peer1)
                        bf2_hi = shfl_xor_u32(bf2, 2)
                        if route_top >= Int32(0) and c == Int32(0):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                            )
                            out_ptr = out_base + (
                                Int64(route_top) * Int64(self.n_dim // 2)
                                + Int64(col0 >> Int32(1))
                            ) * Int64(2)
                            st_global_v2_u32(out_ptr, bf2, bf2_hi)

                    gain_bot = Float32(0.0)
                    rw_bot = Float32(0.0)
                    if route_bot >= Int32(0):
                        gain_bot = mAOuter[route_bot // Int32(self.top_k)] * g_ratio
                        rw_bot = mWeights[route_bot]
                    for nf in cutlass.range_constexpr(self.n_frags):
                        y = Float32(0.0)
                        if route_bot >= Int32(0):
                            y = situ_activate_f32(
                                acc[mf, nf, 2] * gain_bot,
                                acc[mf, nf, 3] * gain_bot,
                                rw_bot,
                            )
                        y_peer1 = shfl_xor_f32(y, 1)
                        bf2 = pack_f32x2_to_bfloat2(y, y_peer1)
                        bf2_hi = shfl_xor_u32(bf2, 2)
                        if route_bot >= Int32(0) and c == Int32(0):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                            )
                            out_ptr = out_base + (
                                Int64(route_bot) * Int64(self.n_dim // 2)
                                + Int64(col0 >> Int32(1))
                            ) * Int64(2)
                            st_global_v2_u32(out_ptr, bf2, bf2_hi)
                else:
                    if route_top >= Int32(0):
                        gain_top = mAOuter[route_top] * g_ratio
                        dst_row_top = (
                            route_top // Int32(self.top_k)
                            if const_expr(self.fused_route_sum)
                            else route_top
                        )
                        for nf in cutlass.range_constexpr(self.n_frags):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                                + c * Int32(2)
                            )
                            v0 = acc[mf, nf, 0] * gain_top
                            v1 = acc[mf, nf, 1] * gain_top
                            out_ptr = out_base + (
                                Int64(dst_row_top) * Int64(self.n_dim) + Int64(col0)
                            ) * Int64(2)
                            if const_expr(self.fused_route_sum):
                                scatter_add_bf16x2(out_ptr, v0, v1)
                            else:
                                st_global_u32(out_ptr, pack_f32x2_to_bfloat2(v0, v1))

                    if route_bot >= Int32(0):
                        gain_bot = mAOuter[route_bot] * g_ratio
                        dst_row_bot = (
                            route_bot // Int32(self.top_k)
                            if const_expr(self.fused_route_sum)
                            else route_bot
                        )
                        for nf in cutlass.range_constexpr(self.n_frags):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                                + c * Int32(2)
                            )
                            v2 = acc[mf, nf, 2] * gain_bot
                            v3 = acc[mf, nf, 3] * gain_bot
                            out_ptr = out_base + (
                                Int64(dst_row_bot) * Int64(self.n_dim) + Int64(col0)
                            ) * Int64(2)
                            if const_expr(self.fused_route_sum):
                                scatter_add_bf16x2(out_ptr, v2, v3)
                            else:
                                st_global_u32(out_ptr, pack_f32x2_to_bfloat2(v2, v3))
        elif const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()


class SituPrefillMXFP8Kernel:
    """SM120 native MXFP8 block-scaled MMA prefill GEMM with fused SiTU epilogue.

    Uses ``mxfp8_mma_m16n8k32_f32_e4m3`` (``kind::mxf8f6f4.block_scale.scale_vec::1X``),
    eliminating Triton's BF16 dequantization overhead for L20-23.
    Tile: ``BM in {16, 32, 64}``, ``BN = 128``, ``BK = 64`` (two k=32 MMA steps per K chunk),
    16B vectorized global/shared loads, and 2-stage double-buffered SMEM.
    """

    def __init__(
        self,
        *,
        n_dim: int,
        k_dim: int,
        num_experts: int,
        top_k: int,
        is_fc1: bool,
        tile_m: int = 64,
        fused_route_sum: bool = False,
        tile_n: int | None = None,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        if n_dim % 128 != 0 or k_dim % 64 != 0:
            raise ValueError(
                f"MXFP8 prefill requires n_dim % 128 == 0 and k_dim % 64 == 0, got {n_dim}, {k_dim}"
            )
        if tile_m not in (16, 32, 64, 128):
            raise ValueError(f"tile_m must be 16, 32, 64, or 128, got {tile_m}")
        if tile_n is None:
            tile_n = 64 if (tile_m in (16, 32) and k_dim % 128 == 0) else 128
        if tile_n not in (64, 128):
            raise ValueError(f"tile_n must be 64 or 128, got {tile_n}")
        if tile_n == 64 and (k_dim % 128 != 0 or tile_m not in (16, 32)):
            raise ValueError(
                "tile_n=64 requires tile_m in (16, 32) and k_dim % 128 == 0"
            )
        self.n_dim = int(n_dim)
        self.k_dim = int(k_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.is_fc1 = bool(is_fc1)
        self.tile_m = int(tile_m)
        self.fused_route_sum = bool(fused_route_sum) and not self.is_fc1
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.tile_n = int(tile_n)
        self.tile_k = 128 if self.tile_n == 64 else 64
        self.k_bytes = self.tile_k  # 128B (BN=64) or 64B (BN=128)
        self.k_substeps = self.tile_k // 32  # 4 (BN=64) or 2 (BN=128)
        self.threads = 256
        self.k_blocks = self.k_dim // 32
        self.k_steps = self.k_dim // self.tile_k
        self.n_tiles = self.n_dim // self.tile_n
        self.m_warps = 1 if self.tile_m == 16 else (4 if self.tile_m == 128 else 2)
        self.n_warps = 8 // self.m_warps
        self.m_frags = (self.tile_m // self.m_warps) // 16
        self.n_frags = (self.tile_n // self.n_warps) // 8

        smem_layout = prefill_mxfp8_smem_layout(self.k_dim, self.tile_m, self.tile_n)
        self.off_routes = smem_layout["off_routes"]
        self.off_stage0 = smem_layout["off_stage0"]
        self.st_off_a = smem_layout["st_off_a"]
        self.st_off_b = smem_layout["st_off_b"]
        self.st_off_sfa = smem_layout["st_off_sfa"]
        self.st_off_sfb = smem_layout["st_off_sfb"]
        self.stage_stride = smem_layout["stage_stride"]
        self.smem_bytes = smem_layout["smem_bytes"]
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"MXFP8 prefill (BM={self.tile_m}, BN={self.tile_n}, K={self.k_dim}) "
                f"requires {self.smem_bytes} B shared memory, exceeding SM120 limit "
                f"{SMEM_LIMIT_BYTES} B"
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
        mAQ: cute.Tensor,  # [M_act, K] u8 (E4M3FN)
        mAS: cute.Tensor,  # [M_act, K//32] u8 (UE8M0)
        mW: cute.Tensor,  # flat u8 view of [E, N, K]
        mS: cute.Tensor,  # [E, N, K//32] u8 (UE8M0)
        mWeights: cute.Tensor,  # [R] f32
        mRows: cute.Tensor,  # [E, capacity] i32
        mCounts: cute.Tensor,  # [E] i32
        mTaskExpert: cute.Tensor,  # [max_tasks] i32
        mTaskBegin: cute.Tensor,  # [max_tasks] i32
        mOut: cute.Tensor,  # [R, N//2 if is_fc1 else N] bf16
        stream: cuda.CUstream,
    ):
        max_tasks = mTaskExpert.shape[0]
        self.kernel(
            mAQ,
            mAS,
            mW,
            mS,
            mWeights,
            mRows,
            mCounts,
            mTaskExpert,
            mTaskBegin,
            mOut,
        ).launch(
            grid=(max_tasks, self.n_tiles, 1),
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
        mW: cute.Tensor,
        mS: cute.Tensor,
        mWeights: cute.Tensor,
        mRows: cute.Tensor,
        mCounts: cute.Tensor,
        mTaskExpert: cute.Tensor,
        mTaskBegin: cute.Tensor,
        mOut: cute.Tensor,
    ):
        task = Int32(cute.arch.block_idx()[0])
        n_tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])

        if const_expr(self.use_pdl and self.is_fc1):
            cute.arch.griddepcontrol_wait()

        expert = mTaskExpert[task]
        if expert >= Int32(0):
            begin = mTaskBegin[task]
            count = mCounts[expert]
            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(self._get_shared_storage_cls())
            base_s = shared_ptr_to_u32(storage.payload.data_ptr())
            s_routes = base_s + Int32(self.off_routes)
            s_st0 = base_s + Int32(self.off_stage0)

            if tid < Int32(self.tile_m):
                pos = begin + tid
                r_val = Int32(-1)
                if pos < count:
                    r_val = mRows[expert, pos]
                st_shared_u32(s_routes + tid * Int32(4), r_val.to(Uint32))
            cute.arch.barrier()

            n_base = n_tile * Int32(self.tile_n)
            warp = tid // Int32(32)
            lane = tid % Int32(32)
            q = lane // Int32(4)
            c = lane % Int32(4)
            warp_m = warp // Int32(self.n_warps)
            warp_n = warp % Int32(self.n_warps)
            sf_a_subrow = q + ((c & Int32(1)) << Int32(3))

            acc = cute.make_rmem_tensor(
                cute.make_layout((self.m_frags, self.n_frags, 4)), Float32
            )
            for mf in cutlass.range_constexpr(self.m_frags):
                for nf in cutlass.range_constexpr(self.n_frags):
                    for d in cutlass.range_constexpr(4):
                        acc[mf, nf, d] = Float32(0.0)

            w_tile_base = get_ptr_as_int64(
                mW,
                (Int64(expert) * Int64(self.n_dim) + Int64(n_base)) * Int64(self.k_dim),
            )
            aq_base = get_ptr_as_int64(mAQ, Int64(0))
            as_base = get_ptr_as_int64(mAS, Int64(0))
            s_tile_base = get_ptr_as_int64(
                mS,
                (Int64(expert) * Int64(self.n_dim) + Int64(n_base))
                * Int64(self.k_blocks),
            )

            # 16B vectorized load coordinates:
            #   BN=64, BK=128 (k_bytes=128): 8 lanes x 16B = 128B full cache line per row!
            #   BN=128, BK=64 (k_bytes=64): 4 lanes x 16B = 64B per row.
            l2_policy = create_l2_evict_first_policy()
            vecs_per_row: cutlass.Constexpr = (
                self.k_bytes // 16
            )  # 8 (BN=64) or 4 (BN=128)
            vec_shift: cutlass.Constexpr = 3 if self.tile_n == 64 else 2
            a_vecs: cutlass.Constexpr = self.tile_m * vecs_per_row
            a_row = tid >> Int32(vec_shift)
            a_col16 = (tid & Int32(vecs_per_row - 1)) * Int32(16)
            a_route = Int32(-1)
            a_ar = Int32(0)
            if tid < Int32(a_vecs):
                a_route = ld_shared_u32(s_routes + a_row * Int32(4)).to(Int32)
                if a_route >= Int32(0):
                    a_ar = (
                        a_route // Int32(self.top_k)
                        if const_expr(self.is_fc1)
                        else a_route
                    )
            a_row_ptr = aq_base + Int64(a_ar) * Int64(self.k_dim) + Int64(a_col16)

            a1_route = Int32(-1)
            a1_ar = Int32(0)
            if const_expr(self.tile_m == 128):
                a1_route = ld_shared_u32(s_routes + (a_row + Int32(64)) * Int32(4)).to(
                    Int32
                )
                if a1_route >= Int32(0):
                    a1_ar = (
                        a1_route // Int32(self.top_k)
                        if const_expr(self.is_fc1)
                        else a1_route
                    )
            a1_row_ptr = aq_base + Int64(a1_ar) * Int64(self.k_dim) + Int64(a_col16)

            sfa_route = Int32(-1)
            sfa_ar = Int32(0)
            if tid < Int32(self.tile_m):
                sfa_route = ld_shared_u32(s_routes + tid * Int32(4)).to(Int32)
                if sfa_route >= Int32(0):
                    sfa_ar = (
                        sfa_route // Int32(self.top_k)
                        if const_expr(self.is_fc1)
                        else sfa_route
                    )
            sfa_row_ptr = as_base + Int64(sfa_ar) * Int64(self.k_blocks)

            b0_row = tid >> Int32(vec_shift)
            b1_row = b0_row + Int32(self.tile_n // 2)
            b_col16 = (tid & Int32(vecs_per_row - 1)) * Int32(16)
            b0_ptr = w_tile_base + Int64(b0_row) * Int64(self.k_dim) + Int64(b_col16)
            b1_ptr = w_tile_base + Int64(b1_row) * Int64(self.k_dim) + Int64(b_col16)
            sfb_row_ptr = s_tile_base + Int64(tid) * Int64(self.k_blocks)

            # For FC2, task/route/CSF prologue overlapped quant_fc2; wait before reading mAQ/mAS.
            if const_expr(self.use_pdl and not self.is_fc1):
                cute.arch.griddepcontrol_wait()

            # Prologue: load ks = 0 into stage 0.
            if tid < Int32(a_vecs):
                av0 = Uint32(0)
                av1 = Uint32(0)
                av2 = Uint32(0)
                av3 = Uint32(0)
                if a_route >= Int32(0):
                    av0, av1, av2, av3 = ld_global_v4_u32(a_row_ptr)
                st_shared_v4_u32(
                    s_st0 + Int32(self.st_off_a) + tid * Int32(16), av0, av1, av2, av3
                )
            if const_expr(self.tile_m == 128):
                av4 = Uint32(0)
                av5 = Uint32(0)
                av6 = Uint32(0)
                av7 = Uint32(0)
                if a1_route >= Int32(0):
                    av4, av5, av6, av7 = ld_global_v4_u32(a1_row_ptr)
                st_shared_v4_u32(
                    s_st0 + Int32(self.st_off_a) + (tid + Int32(256)) * Int32(16),
                    av4,
                    av5,
                    av6,
                    av7,
                )
            if tid < Int32(self.tile_m):
                sv = Uint32(0x7F7F7F7F)
                if sfa_route >= Int32(0):
                    if const_expr(self.tile_n == 64):
                        sv = ld_global_u32(sfa_row_ptr)
                    else:
                        sv = Uint32(ld_global_u16(sfa_row_ptr))
                st_shared_u32(s_st0 + Int32(self.st_off_sfa) + tid * Int32(4), sv)
            bv0, bv1, bv2, bv3 = ld_global_nc_l2evict_v4_u32(b0_ptr, l2_policy)
            st_shared_v4_u32(
                s_st0 + Int32(self.st_off_b) + tid * Int32(16), bv0, bv1, bv2, bv3
            )
            bv4, bv5, bv6, bv7 = ld_global_nc_l2evict_v4_u32(b1_ptr, l2_policy)
            st_shared_v4_u32(
                s_st0 + Int32(self.st_off_b) + (tid + Int32(256)) * Int32(16),
                bv4,
                bv5,
                bv6,
                bv7,
            )
            if tid < Int32(self.tile_n):
                if const_expr(self.tile_n == 64):
                    sfb0 = ld_global_nc_u32(sfb_row_ptr)
                else:
                    sfb0 = ld_global_nc_u16_zext_u32(sfb_row_ptr)
                st_shared_u32(s_st0 + Int32(self.st_off_sfb) + tid * Int32(4), sfb0)
            cute.arch.barrier()

            for ks in range(self.k_steps):
                cur_base = s_st0 + (ks & Int32(1)) * Int32(self.stage_stride)
                nxt_base = s_st0 + ((ks + Int32(1)) & Int32(1)) * Int32(
                    self.stage_stride
                )
                s_a = cur_base + Int32(self.st_off_a)
                s_b = cur_base + Int32(self.st_off_b)
                s_sfa = cur_base + Int32(self.st_off_sfa)
                s_sfb = cur_base + Int32(self.st_off_sfb)

                # Prefetch ks + 1 into registers while MMAs execute on cur SMEM.
                pa0 = Uint32(0)
                pa1 = Uint32(0)
                pa2 = Uint32(0)
                pa3 = Uint32(0)
                pa4 = Uint32(0)
                pa5 = Uint32(0)
                pa6 = Uint32(0)
                pa7 = Uint32(0)
                psfa = Uint32(0x7F7F7F7F)
                pb0 = Uint32(0)
                pb1 = Uint32(0)
                pb2 = Uint32(0)
                pb3 = Uint32(0)
                pb4 = Uint32(0)
                pb5 = Uint32(0)
                pb6 = Uint32(0)
                pb7 = Uint32(0)
                psfb = Uint32(0)
                has_next = ks + Int32(1) < Int32(self.k_steps)
                if has_next:
                    nk_byte = Int64(ks + Int32(1)) * Int64(self.k_bytes)
                    if tid < Int32(a_vecs) and a_route >= Int32(0):
                        pa0, pa1, pa2, pa3 = ld_global_v4_u32(a_row_ptr + nk_byte)
                    if const_expr(self.tile_m == 128):
                        if a1_route >= Int32(0):
                            pa4, pa5, pa6, pa7 = ld_global_v4_u32(a1_row_ptr + nk_byte)
                    if tid < Int32(self.tile_m) and sfa_route >= Int32(0):
                        if const_expr(self.tile_n == 64):
                            psfa = ld_global_u32(
                                sfa_row_ptr + Int64(ks + Int32(1)) * Int64(4)
                            )
                        else:
                            psfa = Uint32(
                                ld_global_u16(
                                    sfa_row_ptr + Int64(ks + Int32(1)) * Int64(2)
                                )
                            )
                    pb0, pb1, pb2, pb3 = ld_global_nc_l2evict_v4_u32(
                        b0_ptr + nk_byte, l2_policy
                    )
                    pb4, pb5, pb6, pb7 = ld_global_nc_l2evict_v4_u32(
                        b1_ptr + nk_byte, l2_policy
                    )
                    if tid < Int32(self.tile_n):
                        if const_expr(self.tile_n == 64):
                            psfb = ld_global_nc_u32(
                                sfb_row_ptr + Int64(ks + Int32(1)) * Int64(4)
                            )
                        else:
                            psfb = ld_global_nc_u16_zext_u32(
                                sfb_row_ptr + Int64(ks + Int32(1)) * Int64(2)
                            )

                sfa_r = cute.make_rmem_tensor(cute.make_layout((self.m_frags,)), Uint32)
                for mf in cutlass.range_constexpr(self.m_frags):
                    sfa_r[mf] = ld_shared_u32(
                        s_sfa
                        + (
                            warp_m * Int32(self.m_frags * 16)
                            + Int32(mf * 16)
                            + sf_a_subrow
                        )
                        * Int32(4)
                    )
                sfb_r = cute.make_rmem_tensor(cute.make_layout((self.n_frags,)), Uint32)
                for nf in cutlass.range_constexpr(self.n_frags):
                    n_col = warp_n * Int32(self.n_frags * 8) + Int32(nf * 8) + q
                    sfb_r[nf] = ld_shared_u32(s_sfb + n_col * Int32(4))

                for kb in cutlass.range_constexpr(self.k_substeps):
                    k_sub = Int32(kb * 32)
                    a_frag0 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    a_frag1 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    a_frag2 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    a_frag3 = cute.make_rmem_tensor(
                        cute.make_layout((self.m_frags,)), Uint32
                    )
                    for mf in cutlass.range_constexpr(self.m_frags):
                        m0 = warp_m * Int32(self.m_frags * 16) + Int32(mf * 16) + q
                        m1 = m0 + Int32(8)
                        a_frag0[mf] = ld_shared_u32(
                            s_a + m0 * Int32(self.k_bytes) + k_sub + c * Int32(4)
                        )
                        a_frag1[mf] = ld_shared_u32(
                            s_a + m1 * Int32(self.k_bytes) + k_sub + c * Int32(4)
                        )
                        a_frag2[mf] = ld_shared_u32(
                            s_a
                            + m0 * Int32(self.k_bytes)
                            + k_sub
                            + Int32(16)
                            + c * Int32(4)
                        )
                        a_frag3[mf] = ld_shared_u32(
                            s_a
                            + m1 * Int32(self.k_bytes)
                            + k_sub
                            + Int32(16)
                            + c * Int32(4)
                        )

                    for nf in cutlass.range_constexpr(self.n_frags):
                        n_col = warp_n * Int32(self.n_frags * 8) + Int32(nf * 8) + q
                        b0 = ld_shared_u32(
                            s_b + n_col * Int32(self.k_bytes) + k_sub + c * Int32(4)
                        )
                        b1 = ld_shared_u32(
                            s_b
                            + n_col * Int32(self.k_bytes)
                            + k_sub
                            + Int32(16)
                            + c * Int32(4)
                        )
                        for mf in cutlass.range_constexpr(self.m_frags):
                            d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                acc[mf, nf, 0],
                                acc[mf, nf, 1],
                                acc[mf, nf, 2],
                                acc[mf, nf, 3],
                                a_frag0[mf],
                                a_frag1[mf],
                                a_frag2[mf],
                                a_frag3[mf],
                                b0,
                                b1,
                                sfa_r[mf],
                                sfb_r[nf],
                                bid_a=kb,
                                tid_a=0,
                                bid_b=kb,
                                tid_b=0,
                            )
                            acc[mf, nf, 0] = d0
                            acc[mf, nf, 1] = d1
                            acc[mf, nf, 2] = d2
                            acc[mf, nf, 3] = d3

                if has_next:
                    if tid < Int32(a_vecs):
                        st_shared_v4_u32(
                            nxt_base + Int32(self.st_off_a) + tid * Int32(16),
                            pa0,
                            pa1,
                            pa2,
                            pa3,
                        )
                    if const_expr(self.tile_m == 128):
                        st_shared_v4_u32(
                            nxt_base
                            + Int32(self.st_off_a)
                            + (tid + Int32(256)) * Int32(16),
                            pa4,
                            pa5,
                            pa6,
                            pa7,
                        )
                    if tid < Int32(self.tile_m):
                        st_shared_u32(
                            nxt_base + Int32(self.st_off_sfa) + tid * Int32(4), psfa
                        )
                    st_shared_v4_u32(
                        nxt_base + Int32(self.st_off_b) + tid * Int32(16),
                        pb0,
                        pb1,
                        pb2,
                        pb3,
                    )
                    st_shared_v4_u32(
                        nxt_base
                        + Int32(self.st_off_b)
                        + (tid + Int32(256)) * Int32(16),
                        pb4,
                        pb5,
                        pb6,
                        pb7,
                    )
                    if tid < Int32(self.tile_n):
                        st_shared_u32(
                            nxt_base + Int32(self.st_off_sfb) + tid * Int32(4), psfb
                        )
                    cute.arch.barrier()

            if const_expr(self.release_dependents):
                cute.arch.griddepcontrol_launch_dependents()

            # Epilogue: vectorized 8B BF16x4 fused SiTU on FC1, or fused scatter-add / BF16x2 store on FC2.
            out_base = get_ptr_as_int64(mOut, Int64(0))
            for mf in cutlass.range_constexpr(self.m_frags):
                m_top = warp_m * Int32(self.m_frags * 16) + Int32(mf * 16) + q
                m_bot = m_top + Int32(8)
                route_top = ld_shared_u32(s_routes + m_top * Int32(4)).to(Int32)
                route_bot = ld_shared_u32(s_routes + m_bot * Int32(4)).to(Int32)

                if const_expr(self.is_fc1):
                    rw_top = Float32(0.0)
                    if route_top >= Int32(0):
                        rw_top = mWeights[route_top]
                    for nf in cutlass.range_constexpr(self.n_frags):
                        y = Float32(0.0)
                        if route_top >= Int32(0):
                            y = situ_activate_f32(
                                acc[mf, nf, 0], acc[mf, nf, 1], rw_top
                            )
                        y_peer1 = shfl_xor_f32(y, 1)
                        bf2 = pack_f32x2_to_bfloat2(y, y_peer1)
                        bf2_hi = shfl_xor_u32(bf2, 2)
                        if route_top >= Int32(0) and c == Int32(0):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                            )
                            out_ptr = out_base + (
                                Int64(route_top) * Int64(self.n_dim // 2)
                                + Int64(col0 >> Int32(1))
                            ) * Int64(2)
                            st_global_v2_u32(out_ptr, bf2, bf2_hi)

                    rw_bot = Float32(0.0)
                    if route_bot >= Int32(0):
                        rw_bot = mWeights[route_bot]
                    for nf in cutlass.range_constexpr(self.n_frags):
                        y = Float32(0.0)
                        if route_bot >= Int32(0):
                            y = situ_activate_f32(
                                acc[mf, nf, 2], acc[mf, nf, 3], rw_bot
                            )
                        y_peer1 = shfl_xor_f32(y, 1)
                        bf2 = pack_f32x2_to_bfloat2(y, y_peer1)
                        bf2_hi = shfl_xor_u32(bf2, 2)
                        if route_bot >= Int32(0) and c == Int32(0):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                            )
                            out_ptr = out_base + (
                                Int64(route_bot) * Int64(self.n_dim // 2)
                                + Int64(col0 >> Int32(1))
                            ) * Int64(2)
                            st_global_v2_u32(out_ptr, bf2, bf2_hi)
                else:
                    if route_top >= Int32(0):
                        dst_row_top = (
                            route_top // Int32(self.top_k)
                            if const_expr(self.fused_route_sum)
                            else route_top
                        )
                        for nf in cutlass.range_constexpr(self.n_frags):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                                + c * Int32(2)
                            )
                            v0 = acc[mf, nf, 0]
                            v1 = acc[mf, nf, 1]
                            out_ptr = out_base + (
                                Int64(dst_row_top) * Int64(self.n_dim) + Int64(col0)
                            ) * Int64(2)
                            if const_expr(self.fused_route_sum):
                                scatter_add_bf16x2(out_ptr, v0, v1)
                            else:
                                st_global_u32(out_ptr, pack_f32x2_to_bfloat2(v0, v1))

                    if route_bot >= Int32(0):
                        dst_row_bot = (
                            route_bot // Int32(self.top_k)
                            if const_expr(self.fused_route_sum)
                            else route_bot
                        )
                        for nf in cutlass.range_constexpr(self.n_frags):
                            col0 = (
                                n_base
                                + warp_n * Int32(self.n_frags * 8)
                                + Int32(nf * 8)
                                + c * Int32(2)
                            )
                            v2 = acc[mf, nf, 2]
                            v3 = acc[mf, nf, 3]
                            out_ptr = out_base + (
                                Int64(dst_row_bot) * Int64(self.n_dim) + Int64(col0)
                            ) * Int64(2)
                            if const_expr(self.fused_route_sum):
                                scatter_add_bf16x2(out_ptr, v2, v3)
                            else:
                                st_global_u32(out_ptr, pack_f32x2_to_bfloat2(v2, v3))
        elif const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()
