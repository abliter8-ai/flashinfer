"""BF16 prefill projection with compensated FP32 tensor-core accumulation.

Inputs remain BF16 without activation or weight quantization. Output belongs
to the caller. Tensor descriptors keep live row counts dynamic for graph reuse.
The TMA pipeline follows B12X's MHC BF16 projection implementation.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x._lib import pipeline
import cutlass.utils as cutlass_utils
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum

from b12x._lib.compile_plan import attach_programs
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    elem_offset_2d_i64,
    get_ptr_as_int64,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.compiler import (
    DimKey,
    KernelCompileSpec,
    compile as b12x_compile,
    launch,
    run_compiled,
    tensor_key,
)
from b12x._lib.utils.device import current_cuda_stream


def _to_kernel_tensor(tensor, dtype, *, dynamic_layout=False):
    if hasattr(tensor, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        if dynamic_layout:
            shape = tuple(cute.sym_int(32) for _ in tensor.shape)
            strides = (cute.sym_int(64), 1)
        else:
            shape, strides = tuple(tensor.shape), tuple(tensor.stride())
        return make_fake_tensor(dtype, shape, strides, assumed_align=16)
    result = from_dlpack(tensor.detach(), assumed_align=16)
    result.element_type = dtype
    if dynamic_layout:
        result = result.mark_layout_dynamic(leading_dim=1)
        result.element_type = dtype
    return result


def _assume_tma_source_aligned(tensor):
    row_stride = tensor.stride[0]
    if not isinstance(row_stride, int):
        row_stride = cute.assume(row_stride, divby=8)
    return cute.make_tensor(
        tensor.iterator, cute.make_layout(tensor.shape, stride=(row_stride, 1))
    )


@cute.jit
def _warp_gemm(
    tiled_mma,
    acc,
    correction,
    fragment_a,
    fragment_b,
    shared_a,
    shared_b,
    copy_a,
    copy_b,
):
    target_a = copy_a.retile(fragment_a)
    target_b = copy_b.retile(fragment_b)
    cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
    cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
    segment = cute.make_rmem_tensor(acc.shape, Float32)
    for k in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
        if k < cute.size(shared_a.shape[2]) - 1:
            cute.copy(copy_a, shared_a[None, None, k + 1], target_a[None, None, k + 1])
            cute.copy(copy_b, shared_b[None, None, k + 1], target_b[None, None, k + 1])
        # Limit tensor-core accumulation to 16 products; retain the complete
        # projection sum in FP32 ALU registers. Compensated addition retains
        # small terms across the long reduction without tensor-core carry loss.
        segment.fill(0.0)
        cute.gemm(
            tiled_mma,
            segment,
            fragment_a[None, None, k],
            fragment_b[None, None, k],
            segment,
        )
        addend = segment.load() - correction.load()
        total = acc.load() + addend
        correction.store((total - acc.load()) - addend)
        acc.store(total)


@cute.jit
def _warp_gemm_direct(
    tiled_mma,
    acc,
    fragment_a,
    fragment_b,
    shared_a,
    shared_b,
    copy_a,
    copy_b,
):
    target_a = copy_a.retile(fragment_a)
    target_b = copy_b.retile(fragment_b)
    cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
    cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
    for k in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
        if k < cute.size(shared_a.shape[2]) - 1:
            cute.copy(copy_a, shared_a[None, None, k + 1], target_a[None, None, k + 1])
            cute.copy(copy_b, shared_b[None, None, k + 1], target_b[None, None, k + 1])
        cute.gemm(
            tiled_mma,
            acc,
            fragment_a[None, None, k],
            fragment_b[None, None, k],
            acc,
        )


class Bf16PrefillKernel:
    """TMA-fed BF16 matrix product with FP32 accumulators and runtime rows."""

    num_compute_warps = 8
    m_warps = 4
    n_warps = 2
    producer_warp = 8
    num_threads = 288
    tile_m = 64
    tile_n = 64
    tile_k = 64
    num_stages = 3
    evict_b = False
    k_chunk_flush = 0
    direct_fp32_acc = False
    vec_epilogue = False
    # Keep the long K pipeline compact so register pressure stays low.
    unroll_k = False
    # 128B swizzled TMA layouts require 128B alignment; keeping alignment at
    # 128B gives 1,792 B of headroom under SM120's 100,352 B 2-CTA/SM ceiling
    # at tile_m=64, num_stages=3 (49,280 B/CTA) and 36,992 B/CTA at tile_m=32.
    buffer_align_bytes = 128

    def __init__(
        self,
        n: int,
        k: int,
        split_k: int = 1,
        has_alpha: bool = False,
        tile_m: int | None = None,
        num_stages: int | None = None,
        *,
        tile_n: int | None = None,
        tile_k: int | None = None,
        m_warps: int | None = None,
        n_warps: int | None = None,
        evict_b: bool | None = None,
        k_chunk_flush: int | None = None,
        direct_fp32_acc: bool = False,
        vec_epilogue: bool = False,
    ):
        self.n, self.k = int(n), int(k)
        if tile_m is not None:
            self.tile_m = int(tile_m)
        if tile_n is not None:
            self.tile_n = int(tile_n)
        if tile_k is not None:
            self.tile_k = int(tile_k)
        if num_stages is not None:
            self.num_stages = int(num_stages)
        if self.n <= 0 or self.k <= 0 or self.k % self.tile_k:
            raise ValueError(
                f"BF16 prefill needs positive N and K divisible by {self.tile_k}"
            )
        if self.tile_m not in (16, 32, 48, 64, 128):
            raise ValueError("BF16 prefill supports tile_m in (16, 32, 48, 64, 128)")
        if self.num_stages not in (2, 3):
            raise ValueError("BF16 prefill supports num_stages in (2, 3)")
        if m_warps is not None or n_warps is not None:
            self.m_warps = (
                int(m_warps) if m_warps is not None else min(4, self.tile_m // 16)
            )
            self.n_warps = (
                int(n_warps)
                if n_warps is not None
                else max(1, self.num_compute_warps // self.m_warps)
            )
            self.num_compute_warps = self.m_warps * self.n_warps
        elif self.tile_m == 48:
            self.m_warps = 3
            self.n_warps = 2
            self.num_compute_warps = 6
        else:
            self.m_warps = self.tile_m // 16
            if self.num_compute_warps % self.m_warps != 0:
                raise ValueError(
                    f"BF16 prefill requires num_compute_warps ({self.num_compute_warps}) "
                    f"divisible by m_warps ({self.m_warps})"
                )
            self.n_warps = self.num_compute_warps // self.m_warps
        self.producer_warp = self.num_compute_warps
        self.num_threads = (self.num_compute_warps + 1) * 32
        self.evict_b = (
            bool(evict_b) if evict_b is not None else (self.n * self.k * 2 >= (4 << 20))
        )
        self.direct_fp32_acc = bool(direct_fp32_acc)
        self.vec_epilogue = bool(vec_epilogue)
        if k_chunk_flush is not None:
            self.k_chunk_flush = int(k_chunk_flush)
        if self.direct_fp32_acc:
            self.k_chunk_flush = 0
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.num_compute_warps * 32,
        )
        self.k_tiles = self.k // self.tile_k
        if split_k < 1 or self.k_tiles % split_k:
            raise ValueError("split K must divide the number of reduction tiles")
        self.split_k = split_k
        self.has_alpha = bool(has_alpha)
        self.slice_k_tiles = self.k_tiles // split_k
        self.n_tiles = (self.n + self.tile_n - 1) // self.tile_n
        if self.n_tiles > 65535:
            raise ValueError(
                f"BF16 prefill n_tiles ({self.n_tiles}) exceeds CUDA grid.y limit 65535"
            )

    def _get_tiled_mma(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
            (self.m_warps, self.n_warps, 1),
            permutation_mnk=(
                self.m_warps * 16,
                self.tile_n if self.n_warps == 1 else self.n_warps * 8,
                16,
            ),
        )

    def _get_smem_layouts(self) -> tuple[cute.ComposedLayout, cute.ComposedLayout]:
        a_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                cutlass.BFloat16,
                self.tile_k,
            ),
            cutlass.BFloat16,
        )
        b_layout_atom = a_layout_atom
        sA_layout = cute.tile_to_shape(
            a_layout_atom,
            (self.tile_m, self.tile_k, self.num_stages),
            order=(0, 1, 2),
        )
        sB_layout = cute.tile_to_shape(
            b_layout_atom,
            (self.tile_n, self.tile_k, self.num_stages),
            order=(0, 1, 2),
        )
        return sA_layout, sB_layout

    def _get_shared_storage_cls(
        self,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
    ):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "mbar_ptr": cute.struct.MemRange[
                cutlass.Int64,
                self.num_stages * 2,
            ],
            "sA": cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)],
                self.buffer_align_bytes,
            ],
            "sB": cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)],
                self.buffer_align_bytes,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def _launch(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
        epilogue: cutlass.Constexpr,
        epilogue_args: tuple,
        alpha: Float32,
    ):
        if const_expr(source.element_type != cutlass.BFloat16):
            raise TypeError("source must be BFloat16")
        if const_expr(weight.element_type != cutlass.BFloat16):
            raise TypeError("weight must be BFloat16")
        if const_expr(output.element_type not in (cutlass.Float32, cutlass.BFloat16)):
            raise TypeError("output must be Float32 or BFloat16")

        sA_layout, sB_layout = self._get_smem_layouts()
        tiled_mma = self._get_tiled_mma()
        SharedStorage = self._get_shared_storage_cls(sA_layout, sB_layout)
        sA_tma_layout = cute.slice_(sA_layout, (None, None, 0))
        sB_tma_layout = cute.slice_(sB_layout, (None, None, 0))
        out_tma = _assume_tma_source_aligned(source)
        fn_tma = _assume_tma_source_aligned(weight)
        tma_atom_A, tma_tensor_A = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            out_tma,
            sA_tma_layout,
            (self.tile_m, self.tile_k),
            num_multicast=1,
        )
        tma_atom_B, tma_tensor_B = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            fn_tma,
            sB_tma_layout,
            (self.tile_n, self.tile_k),
            num_multicast=1,
        )
        grid_m = (num_tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        two_cta_per_sm = (self.tile_m in (32, 48) and self.tile_k == 64) or (
            self.direct_fp32_acc
            and self.tile_m == 64
            and self.tile_n == 64
            and self.tile_k == 64
            and self.num_stages == 3
        )
        self.kernel(
            tma_tensor_A,
            tma_tensor_B,
            output,
            tma_atom_A,
            tma_atom_B,
            sA_layout,
            sB_layout,
            tiled_mma,
            SharedStorage,
            num_tokens,
            epilogue,
            epilogue_args,
            alpha,
        ).launch(
            grid=(grid_m, self.n_tiles, self.split_k),
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=2 if two_cta_per_sm else 1,
        )

    @cute.jit
    def __call__(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
        epilogue: cutlass.Constexpr = None,
        epilogue_args: tuple = (),
    ):
        self._launch(
            source,
            weight,
            output,
            num_tokens,
            stream,
            epilogue,
            epilogue_args,
            Float32(1.0),
        )

    @cute.jit
    def launch_alpha(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
        alpha: Float32,
    ):
        self._launch(
            source,
            weight,
            output,
            num_tokens,
            stream,
            None,
            (),
            alpha,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        tma_atom_A: cute.CopyAtom,
        tma_atom_B: cute.CopyAtom,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
        epilogue: cutlass.Constexpr,
        epilogue_args: tuple,
        alpha: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, k_slice = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_A)
            cpasync.prefetch_descriptor(tma_atom_B)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        tma_copy_bytes = (
            (self.tile_m + self.tile_n) * self.tile_k * cutlass.BFloat16.width // 8
        )
        load_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.num_compute_warps,
            ),
            tx_count=tma_copy_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()

        gA = cute.local_tile(
            source,
            (self.tile_m, self.tile_k),
            (None, None),
        )
        gB = cute.local_tile(
            weight,
            (self.tile_n, self.tile_k),
            (None, None),
        )
        cta_layout = cute.make_layout(1)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_A,
            0,
            cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_B,
            0,
            cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )

        if warp_idx < Int32(self.num_compute_warps):
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                self.num_stages,
            )
            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
            acc_shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n))
            acc = cute.make_rmem_tensor(acc_shape, Float32)
            acc.fill(0.0)
            accumulated = (
                None
                if self.direct_fp32_acc
                else cute.make_rmem_tensor(acc_shape, Float32)
            )
            if const_expr(not self.direct_fp32_acc):
                accumulated.fill(0.0)
            smem_copy_atom_A = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            smem_copy_atom_B = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            smem_thr_copy_A = cute.make_tiled_copy_A(
                smem_copy_atom_A,
                tiled_mma,
            ).get_slice(tidx)
            smem_thr_copy_B = cute.make_tiled_copy_B(
                smem_copy_atom_B,
                tiled_mma,
            ).get_slice(tidx)
            tSsA = smem_thr_copy_A.partition_S(sA)
            tSsB = smem_thr_copy_B.partition_S(sB)

            for k_tile in cutlass.range(self.slice_k_tiles, unroll_full=self.unroll_k):
                load_pipeline.consumer_wait(consumer_state)
                if const_expr(self.direct_fp32_acc or self.k_chunk_flush > 0):
                    _warp_gemm_direct(
                        thr_mma,
                        acc,
                        tCrA,
                        tCrB,
                        tSsA[None, None, None, consumer_state.index],
                        tSsB[None, None, None, consumer_state.index],
                        smem_thr_copy_A,
                        smem_thr_copy_B,
                    )
                else:
                    _warp_gemm(
                        thr_mma,
                        acc,
                        accumulated,
                        tCrA,
                        tCrB,
                        tSsA[None, None, None, consumer_state.index],
                        tSsB[None, None, None, consumer_state.index],
                        smem_thr_copy_A,
                        smem_thr_copy_B,
                    )
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()
                if const_expr(not self.direct_fp32_acc and self.k_chunk_flush > 0):
                    if (
                        k_tile + 1
                    ) % self.k_chunk_flush == 0 or k_tile + 1 == self.slice_k_tiles:
                        for idx in cutlass.range_constexpr(cute.size(acc)):
                            accumulated[idx] = accumulated[idx] + acc[idx]
                            acc[idx] = Float32(0.0)

            coordinates = thr_mma.partition_C(
                cute.make_identity_tensor((self.tile_m, self.tile_n))
            )
            elem_bytes = 4 if output.element_type == cutlass.Float32 else 2
            elems_per_vec = 16 // elem_bytes
            pad_elems = elems_per_vec
            row_stride_elems = self.tile_n + pad_elems
            epi_smem_bytes = self.tile_m * row_stride_elems * elem_bytes
            sa_bytes = self.tile_m * self.tile_k * self.num_stages * 2
            sb_bytes = self.tile_n * self.tile_k * self.num_stages * 2
            can_vec_store = (
                self.vec_epilogue
                and (self.n % elems_per_vec == 0)
                and (self.tile_n % elems_per_vec == 0)
                and (epi_smem_bytes <= sa_bytes or epi_smem_bytes <= sb_bytes)
            )
            if const_expr(can_vec_store):
                # Reuse dead sA (or sB for wider 64x128 FP32) for bank-conflict-free
                # coalesced 128-bit st_global_v4_u32 output stores (0 B extra SMEM).
                self.epilog_sync_barrier.arrive_and_wait()
                use_sa = epi_smem_bytes <= sa_bytes
                s_epi_raw_ptr = (
                    storage.sA.data_ptr() if use_sa else storage.sB.data_ptr()
                )
                s_epi = cute.make_tensor(
                    cute.recast_ptr(s_epi_raw_ptr, dtype=output.element_type),
                    cute.make_layout(
                        (self.tile_m, self.tile_n), stride=(row_stride_elems, 1)
                    ),
                )
                for index in cutlass.range_constexpr(cute.size(acc)):
                    coord = coordinates[index]
                    val = (
                        accumulated[index]
                        if const_expr(
                            not self.direct_fp32_acc and self.k_chunk_flush > 0
                        )
                        else acc[index]
                    )
                    if const_expr(self.has_alpha):
                        val = val * alpha
                    s_epi[coord[0], coord[1]] = val.to(output.element_type)

                self.epilog_sync_barrier.arrive_and_wait()
                s_epi_base_addr = shared_ptr_to_u32(s_epi_raw_ptr)
                vecs_per_row = self.tile_n // elems_per_vec
                total_vecs = self.tile_m * vecs_per_row
                num_compute_threads = self.num_compute_warps * 32
                out_base_row = Int64(k_slice) * Int64(num_tokens)
                for vi in cutlass.range_constexpr(
                    (total_vecs + num_compute_threads - 1) // num_compute_threads
                ):
                    vec_idx = tidx + Int32(vi * num_compute_threads)
                    if vec_idx < Int32(total_vecs):
                        r = vec_idx // Int32(vecs_per_row)
                        vc = vec_idx - r * Int32(vecs_per_row)
                        token = m_tile * Int32(self.tile_m) + r
                        col = n_tile * Int32(self.tile_n) + vc * Int32(elems_per_vec)
                        if token < num_tokens and col < Int32(self.n):
                            smem_off = (
                                r * Int32(row_stride_elems) + vc * Int32(elems_per_vec)
                            ) * Int32(elem_bytes)
                            v0, v1, v2, v3 = ld_shared_v4_u32(
                                s_epi_base_addr + smem_off
                            )
                            st_global_v4_u32(
                                get_ptr_as_int64(
                                    output,
                                    elem_offset_2d_i64(
                                        output,
                                        out_base_row + Int64(token),
                                        Int64(col),
                                    ),
                                ),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
            else:
                for index in cutlass.range_constexpr(cute.size(acc)):
                    coord = coordinates[index]
                    token = m_tile * Int32(self.tile_m) + coord[0]
                    column = n_tile * Int32(self.tile_n) + coord[1]
                    if token < num_tokens and column < Int32(self.n):
                        val = (
                            accumulated[index]
                            if const_expr(
                                not self.direct_fp32_acc and self.k_chunk_flush > 0
                            )
                            else acc[index]
                        )
                        if const_expr(self.has_alpha):
                            val = val * alpha
                        output[Int64(k_slice * num_tokens + token), Int64(column)] = (
                            val.to(output.element_type)
                        )

        elif warp_idx == Int32(self.producer_warp):
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                self.num_stages,
            )
            cache_policy = create_l2_evict_first_policy().to(Int64)
            for k_tile in cutlass.range(self.slice_k_tiles, unroll_full=self.unroll_k):
                load_pipeline.producer_acquire(producer_state)
                # Consumers read a stage with ldmatrix (generic proxy) before
                # releasing it; order those reads before the TMA refill.
                cute.arch.fence_view_async_shared()
                cute.copy(
                    tma_atom_A,
                    tAgA[(None, m_tile, k_slice * self.slice_k_tiles + k_tile)],
                    tAsA[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                if const_expr(self.evict_b):
                    cute.copy(
                        tma_atom_B,
                        tBgB[(None, n_tile, k_slice * self.slice_k_tiles + k_tile)],
                        tBsB[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                        cache_policy=cache_policy,
                    )
                else:
                    cute.copy(
                        tma_atom_B,
                        tBgB[(None, n_tile, k_slice * self.slice_k_tiles + k_tile)],
                        tBsB[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                    )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)

        if const_expr(epilogue is not None):
            cute.arch.sync_threads()
            epilogue(output, num_tokens, m_tile, *epilogue_args)


def _select_tile_m(max_rows: int, n: int) -> int:
    rows = int(max_rows)
    if 33 <= rows <= 48 and int(n) >= 8192:
        return 48
    return 32 if rows < 512 else 64


@cache
def _kernel(
    n,
    k,
    has_alpha=False,
    tile_m=64,
    num_stages=3,
    prefill_tile=None,
    direct_vec: bool = True,
    evict_b: bool | None = None,
):
    if prefill_tile is None:
        return Bf16PrefillKernel(
            n,
            k,
            has_alpha=has_alpha,
            tile_m=tile_m,
            num_stages=num_stages,
            evict_b=evict_b,
        )
    t_m, t_n, t_k, m_w, n_w = prefill_tile
    use_dv = bool(direct_vec)
    if evict_b is None:
        if not use_dv:
            resolved_evict_b = int(n) * int(k) * 2 >= (4 << 20)
        else:
            from ._tuning import bf16_prefill_default_evict_b

            resolved_evict_b = bf16_prefill_default_evict_b(
                n, k, prefill_tile=prefill_tile
            )
    else:
        resolved_evict_b = bool(evict_b)
    return Bf16PrefillKernel(
        n,
        k,
        has_alpha=has_alpha,
        tile_m=t_m,
        tile_n=t_n,
        tile_k=t_k,
        num_stages=3 if int(t_k) == 64 else 2,
        m_warps=m_w,
        n_warps=n_w,
        evict_b=resolved_evict_b,
        k_chunk_flush=0 if use_dv else 16,
        direct_fp32_acc=use_dv,
        vec_epilogue=use_dv,
    )


def supports_prefill(x, weight, out, bias) -> bool:
    """Static projection geometry and layout qualified for the tensor-core path.

    Live rows only select the scalar/tensor-core dispatch at execution. They
    never specialize a compiled callable. Smaller rows retain the scalar kernel.
    """
    return (
        bias is None
        and tuple(weight.shape) in ((384, 5120), (512, 5120), (1024, 5120))
        and x.dtype == weight.dtype == torch.bfloat16
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, weight, out))
    )


def prefill_mm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Write a contiguous BF16 matrix product into caller-owned BF16/FP32 output."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("requires x[M,K] and weight[N,K]")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("input and weight must be BF16")
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("output must be BF16 or FP32")
    if tuple(out.shape) != (x.shape[0], weight.shape[0]):
        raise ValueError("output must have shape [M,N]")
    if not x.is_cuda or weight.device != x.device or out.device != x.device:
        raise ValueError("all operands must share a CUDA device")
    if any(not t.is_contiguous() or t.data_ptr() % 16 for t in (x, weight, out)):
        raise ValueError("operands must be contiguous and 16-byte aligned")
    if torch._C._overlaps(out, x) or torch._C._overlaps(out, weight):
        raise ValueError("output must not alias either input")
    if not x.shape[0]:
        return
    args = (
        _to_kernel_tensor(x, cutlass.BFloat16, dynamic_layout=True),
        # A static singleton row collapses the swizzled TMA load to an invalid
        # one-dimensional transfer. Keep its extent dynamic in the descriptor.
        _to_kernel_tensor(
            weight, cutlass.BFloat16, dynamic_layout=weight.shape[0] == 1
        ),
        _to_kernel_tensor(
            out,
            cutlass.Float32 if out.dtype == torch.float32 else cutlass.BFloat16,
            dynamic_layout=True,
        ),
        Int32(x.shape[0]),
        current_cuda_stream(),
    )
    key = tuple(
        tensor_key(
            name,
            t,
            dims=(
                (DimKey.dynamic() if name != "weight" else DimKey.exact(t.shape[0])),
                DimKey.exact(t.shape[1]),
            ),
        )
        for name, t in (("source", x), ("weight", weight), ("output", out))
    )
    launch(
        _kernel(weight.shape[0], weight.shape[1], tile_m=32),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.bf16_prefill", 9, (*key, ("tile_m", 32))
        ),
        compile_args=args,
        runtime_args=args,
    )


def _prepared_args(x, weight, out, alpha=1.0, *, has_alpha: bool = False):
    # Match the eager descriptor's singleton-row handling during fake compilation.
    base = (
        _to_kernel_tensor(x, cutlass.BFloat16, dynamic_layout=True),
        _to_kernel_tensor(
            weight, cutlass.BFloat16, dynamic_layout=weight.shape[0] == 1
        ),
        _to_kernel_tensor(
            out,
            cutlass.Float32 if out.dtype == torch.float32 else cutlass.BFloat16,
            dynamic_layout=True,
        ),
        Int32(x.shape[0]),
        current_cuda_stream(),
    )
    return (*base, Float32(float(alpha))) if has_alpha else base


@program_cache
def compile_prefill(
    ordinal,
    max_rows,
    n,
    k,
    output_dtype,
    has_alpha: bool = False,
    prefill_tile=None,
    direct_vec: bool = True,
    evict_b: bool | None = None,
):
    """Retain the native TMA prefill launcher without allocating CUDA operands."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    has_alpha = bool(has_alpha)
    if prefill_tile is not None:
        prefill_tile = tuple(int(v) for v in prefill_tile)
    use_dv = bool(direct_vec)
    if evict_b is None:
        if not use_dv:
            resolved_evict_b = int(n) * int(k) * 2 >= (4 << 20)
        else:
            from ._tuning import bf16_prefill_default_evict_b

            resolved_evict_b = bf16_prefill_default_evict_b(
                n, k, prefill_tile=prefill_tile, device=ordinal
            )
    else:
        resolved_evict_b = bool(evict_b)
    with torch.cuda.device(ordinal), FakeTensorMode():
        device = torch.device("cuda", ordinal)
        x = torch.empty((max_rows, k), dtype=torch.bfloat16, device=device)
        weight = torch.empty((n, k), dtype=torch.bfloat16, device=device)
        out = torch.empty(
            (max_rows, n), dtype=getattr(torch, output_dtype), device=device
        )
        args = _prepared_args(x, weight, out, has_alpha=has_alpha)
        key = tuple(
            tensor_key(
                name,
                t,
                dims=(
                    DimKey.dynamic() if name != "weight" else DimKey.exact(t.shape[0]),
                    DimKey.exact(t.shape[1]),
                ),
            )
            for name, t in (("source", x), ("weight", weight), ("output", out))
        ) + (has_alpha,)
        if prefill_tile is None:
            tile_m = _select_tile_m(max_rows, n)
            kernel = _kernel(
                n,
                k,
                has_alpha=has_alpha,
                tile_m=tile_m,
                evict_b=resolved_evict_b,
            )
            spec_key = (*key, ("tile_m", tile_m), ("evict_b", resolved_evict_b))
        else:
            kernel = _kernel(
                n,
                k,
                has_alpha=has_alpha,
                prefill_tile=prefill_tile,
                direct_vec=use_dv,
                evict_b=resolved_evict_b,
            )
            spec_key = (
                *key,
                ("prefill_tile", prefill_tile),
                ("direct_vec", use_dv),
                ("evict_b", resolved_evict_b),
            )
        entry = kernel.launch_alpha if has_alpha else kernel
        raw = b12x_compile(
            entry,
            *args,
            compile_spec=KernelCompileSpec.from_key("gemm.bf16_prefill", 9, spec_key),
        )

    def run(x, weight, out, bias=None, *, alpha=1.0):
        if bias is not None:
            raise ValueError("TMA prefill projection does not consume bias")
        with torch.cuda.device(ordinal):
            run_compiled(
                raw, _prepared_args(x, weight, out, alpha=alpha, has_alpha=has_alpha)
            )

    run.evict_b = resolved_evict_b
    return attach_programs(run, raw)
