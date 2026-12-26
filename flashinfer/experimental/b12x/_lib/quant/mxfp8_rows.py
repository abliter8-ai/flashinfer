from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
)
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_u32,
    st_global_u64,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mxfp8_scale import fill_scale_mma_mtail_127
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import max_abs_32, quantize_block_fp8_mx
from b12x._lib.runtime_control import (
    raise_if_kernel_resolution_frozen,
)
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr


_THREADS = 256
_SWIGLU_DEFAULT_THREADS = 128
_GRID_CTAS_PER_SM = 4
_WARP_SUBGROUP_WIDTH = 4
SUPPORTS_SWIGLU_QUANT_MTAIL_127 = True


def swiglu_mxfp8_rows_quant_launch_options(planned_rows: int) -> tuple[int, int]:
    """Return ``(subgroup_width, threads)`` for SwiGLU MXFP8 row quantization.

    Uses 128 threads/CTA (4 warps x 40 regs x 32 lanes = 5,120 regs/CTA <= 6,144
    free regs/SM alongside W4A8MaterializedPhase1's 59,392 regs/SM) so SwiGLU
    MXFP8 co-schedules immediately without register-file starvation on SM120.
    """
    subgroup_width, _ = mxfp8_rows_quant_launch_options(planned_rows, "linear")
    return subgroup_width, _SWIGLU_DEFAULT_THREADS


class _MXFP8RowsQuantLaunch:
    def __init__(
        self,
        k: int,
        source_type: type[cutlass.Numeric],
        subgroup_width: int,
        threads: int,
        trellis_native_mma_order: bool,
        min_amax: float,
        release_dependents: bool = False,
        write_scale_rows: bool = True,
    ) -> None:
        self._k = int(k)
        self._groups_k = self._k // 32
        self._k_tiles = (self._groups_k + 3) // 4
        self._source_type = source_type
        self._subgroup_width = int(subgroup_width)
        self._threads = int(threads)
        self._warps_per_cta = self._threads // 32
        self._trellis_native_mma_order = bool(trellis_native_mma_order)
        self._min_amax = float(min_amax)
        self._release_dependents = bool(release_dependents)
        self._write_scale_rows = bool(write_scale_rows)

    @cute.jit
    def __call__(
        self,
        source_ptr: cute.Pointer,
        values_ptr: cute.Pointer,
        scale_rows_ptr: cute.Pointer,
        scale_mma_ptr: cute.Pointer,
        m: Int32,
        source_k: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        source = cute.make_tensor(
            source_ptr,
            cute.make_ordered_layout((m, source_k), order=(1, 0)),
        )
        values_u32 = cute.make_tensor(
            values_ptr,
            cute.make_ordered_layout((m, self._k // 4), order=(1, 0)),
        )
        scale_rows = cute.make_tensor(
            scale_rows_ptr,
            cute.make_ordered_layout((m, self._groups_k), order=(1, 0)),
        )
        scale_mma = cute.make_tensor(
            scale_mma_ptr,
            cute.make_layout((max(512, ((self._groups_k + 3) // 4) * 512),)),
        )
        self.kernel(source, values_u32, scale_rows, scale_mma, m, source_k).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        values_u32: cute.Tensor,
        scale_rows: cute.Tensor,
        scale_mma: cute.Tensor,
        m: Int32,
        source_k: Int32,
    ) -> None:
        if cutlass.const_expr(self._release_dependents):
            # This producer retains ordinary incoming stream ordering. Only
            # its dependent GEMM may launch early; that GEMM waits before
            # reading the values and scales written below.
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self._subgroup_width == 4):
            # Eight 4-lane subgroups per warp each quantize one 32-value block.
            # Each lane owns eight adjacent values and emits two packed words.
            warp = Int32(tidx) // Int32(32)
            lane = Int32(tidx) % Int32(32)
            subgroup = lane // Int32(4)
            lane8 = lane % Int32(4)
            group_tiles = Int32((self._groups_k + 7) // 8)
            task = Int32(bidx) * Int32(self._warps_per_cta) + warp
            total_tasks = m * group_tiles
            while task < total_tasks:
                row = task // group_tiles
                group_base = (task % group_tiles) * Int32(8)
                group = group_base + subgroup
                in_bounds = group < Int32(self._groups_k)
                values = cute.make_rmem_tensor((8,), cutlass.Float32)
                for elem in cutlass.range_constexpr(8):
                    values[elem] = cutlass.Float32(0.0)
                k0 = group * Int32(32) + lane8 * Int32(8)
                if in_bounds:
                    row_addr = get_ptr_as_int64(
                        source, Int64(row) * Int64(source_k) + Int64(k0)
                    )
                    if (k0 + Int32(8) <= source_k) and (
                        (row_addr & Int64(15)) == Int64(0)
                    ):
                        w0, w1, w2, w3 = ld_global_nc_v4_u32(row_addr)
                        if cutlass.const_expr(self._source_type is cutlass.BFloat16):
                            values[0] = u32_as_f32(w0 << Uint32(16))
                            values[1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                            values[2] = u32_as_f32(w1 << Uint32(16))
                            values[3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                            values[4] = u32_as_f32(w2 << Uint32(16))
                            values[5] = u32_as_f32(w2 & Uint32(0xFFFF0000))
                            values[6] = u32_as_f32(w3 << Uint32(16))
                            values[7] = u32_as_f32(w3 & Uint32(0xFFFF0000))
                        else:
                            values[0], values[1] = f16x2_to_f32x2(w0)
                            values[2], values[3] = f16x2_to_f32x2(w1)
                            values[4], values[5] = f16x2_to_f32x2(w2)
                            values[6], values[7] = f16x2_to_f32x2(w3)
                    else:
                        for elem in cutlass.range_constexpr(8):
                            if k0 + Int32(elem) < source_k:
                                values[elem] = cutlass.Float32(
                                    source[row, k0 + Int32(elem)]
                                )
                # Keep all warp shuffles outside `if in_bounds:` so partial
                # group tiles stay warp-uniform under full-mask shfl.sync.
                max_abs = fabs_f32(values[0])
                for elem in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
                for shift in cutlass.range_constexpr(2):
                    max_abs = fmax_f32(
                        max_abs,
                        cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                    )

                if cutlass.const_expr(self._min_amax > 0.0):
                    max_abs = fmax_f32(max_abs, cutlass.Float32(self._min_amax))
                if k0 >= source_k:
                    max_abs = cutlass.Float32(0.0)
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == cutlass.Float32(0.0):
                    scale_byte = Uint32(127)
                if in_bounds:
                    inv_scale = ue8m0_to_output_scale(scale_byte)
                    word0 = group * Int32(8) + lane8 * Int32(2)
                    q0 = cvt_f32x4_to_e4m3x4(
                        values[0] * inv_scale,
                        values[1] * inv_scale,
                        values[2] * inv_scale,
                        values[3] * inv_scale,
                    )
                    q1 = cvt_f32x4_to_e4m3x4(
                        values[4] * inv_scale,
                        values[5] * inv_scale,
                        values[6] * inv_scale,
                        values[7] * inv_scale,
                    )
                    st_global_v2_u32(
                        get_ptr_as_int64(
                            values_u32,
                            Int64(row) * Int64(self._k // 4) + Int64(word0),
                        ),
                        q0,
                        q1,
                    )
                # Pack 4 consecutive group scale bytes across the half-warp
                # (uniform shuffles across all 32 lanes).
                half_lane0 = (lane >> Int32(4)) << Int32(4)
                sb0 = scale_byte & Uint32(0xFF)
                sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
                sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
                sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
                packed_sf = (
                    sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
                )
                half_group0 = group_base + ((lane >> Int32(4)) << Int32(2))
                if half_group0 + Int32(3) < Int32(self._groups_k):
                    if (lane & Int32(15)) == Int32(0):
                        self._store_scale_u32(
                            scale_rows, scale_mma, row, half_group0, packed_sf
                        )
                elif in_bounds and lane8 == Int32(0):
                    self._store_scale(scale_rows, scale_mma, row, group, scale_byte)
                task += Int32(gdim) * Int32(self._warps_per_cta)
        elif cutlass.const_expr(self._subgroup_width == 8):
            # Four 8-lane subgroups per warp each quantize one 32-value block.
            # Every lane owns four adjacent values, giving coalesced 128-value
            # warp loads/stores and a cheap width-8 butterfly max reduction.
            warp = Int32(tidx) // Int32(32)
            lane = Int32(tidx) % Int32(32)
            subgroup = lane // Int32(8)
            lane4 = lane % Int32(8)
            group_tiles = Int32((self._groups_k + 3) // 4)
            task = Int32(bidx) * Int32(self._warps_per_cta) + warp
            total_tasks = m * group_tiles
            while task < total_tasks:
                row = task // group_tiles
                group_base = (task % group_tiles) * Int32(4)
                group = group_base + subgroup
                in_bounds = group < Int32(self._groups_k)
                values = cute.make_rmem_tensor((4,), cutlass.Float32)
                for elem in cutlass.range_constexpr(4):
                    values[elem] = cutlass.Float32(0.0)
                k0 = group * Int32(32)
                if cutlass.const_expr(not self._trellis_native_mma_order):
                    k0 += lane4 * Int32(4)
                if in_bounds:
                    if cutlass.const_expr(self._trellis_native_mma_order):
                        # Match the direct native-trellis B assignment.  Each
                        # output word contains one native EXL lane's four K
                        # values; the eight words are a permutation wholly
                        # within this K32 scale group.
                        r = Int32(0)
                        tile = Int32(0)
                        if lane4 < Int32(4):
                            r = ((lane4 & Int32(1)) << Int32(1)) | (lane4 >> Int32(1))
                        else:
                            q = lane4 - Int32(4)
                            r = ((Int32(1) - (q & Int32(1))) << Int32(1)) | (
                                q >> Int32(1)
                            )
                            tile = Int32(16)
                        base = k0 + tile + (r << Int32(1))
                        if base < source_k:
                            values[0] = cutlass.Float32(source[row, base])
                        if base + Int32(1) < source_k:
                            values[1] = cutlass.Float32(source[row, base + Int32(1)])
                        if base + Int32(8) < source_k:
                            values[2] = cutlass.Float32(source[row, base + Int32(8)])
                        if base + Int32(9) < source_k:
                            values[3] = cutlass.Float32(source[row, base + Int32(9)])
                    else:
                        row_addr = get_ptr_as_int64(
                            source, Int64(row) * Int64(source_k) + Int64(k0)
                        )
                        if (k0 + Int32(4) <= source_k) and (
                            (row_addr & Int64(7)) == Int64(0)
                        ):
                            w0, w1 = ld_global_nc_v2_u32(row_addr)
                            if cutlass.const_expr(
                                self._source_type is cutlass.BFloat16
                            ):
                                values[0] = u32_as_f32(w0 << Uint32(16))
                                values[1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                                values[2] = u32_as_f32(w1 << Uint32(16))
                                values[3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                            else:
                                values[0], values[1] = f16x2_to_f32x2(w0)
                                values[2], values[3] = f16x2_to_f32x2(w1)
                        else:
                            for elem in cutlass.range_constexpr(4):
                                if k0 + Int32(elem) < source_k:
                                    values[elem] = cutlass.Float32(
                                        source[row, k0 + Int32(elem)]
                                    )

                max_abs = fabs_f32(values[0])
                for elem in cutlass.range_constexpr(1, 4):
                    max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
                for shift in cutlass.range_constexpr(3):
                    max_abs = fmax_f32(
                        max_abs,
                        cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                    )

                if cutlass.const_expr(self._min_amax > 0.0):
                    max_abs = fmax_f32(max_abs, cutlass.Float32(self._min_amax))
                if k0 >= source_k:
                    max_abs = cutlass.Float32(0.0)
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == cutlass.Float32(0.0):
                    scale_byte = Uint32(127)
                if in_bounds:
                    inv_scale = ue8m0_to_output_scale(scale_byte)
                    payload = cvt_f32x4_to_e4m3x4(
                        values[0] * inv_scale,
                        values[1] * inv_scale,
                        values[2] * inv_scale,
                        values[3] * inv_scale,
                    )
                    values_u32[row, group * Int32(8) + lane4] = payload

                sb0 = scale_byte & Uint32(0xFF)
                sb1 = cute.arch.shuffle_sync(sb0, Int32(8))
                sb2 = cute.arch.shuffle_sync(sb0, Int32(16))
                sb3 = cute.arch.shuffle_sync(sb0, Int32(24))
                packed_sf = (
                    sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
                )
                if group_base + Int32(3) < Int32(self._groups_k):
                    if lane == Int32(0):
                        self._store_scale_u32(
                            scale_rows, scale_mma, row, group_base, packed_sf
                        )
                elif in_bounds and lane4 == Int32(0):
                    self._store_scale(scale_rows, scale_mma, row, group, scale_byte)
                task += Int32(gdim) * Int32(self._warps_per_cta)
        else:
            block = Int32(bidx) * Int32(self._threads) + Int32(tidx)
            total_blocks = m * Int32(self._groups_k)
            while block < total_blocks:
                row = block // Int32(self._groups_k)
                group = block % Int32(self._groups_k)
                k0 = group * Int32(32)
                values = cute.make_rmem_tensor((32,), cutlass.Float32)
                for elem in cutlass.range_constexpr(32):
                    values[elem] = cutlass.Float32(0.0)
                    if k0 + Int32(elem) < source_k:
                        values[elem] = cutlass.Float32(source[row, k0 + Int32(elem)])
                max_abs = max_abs_32(values)
                if cutlass.const_expr(self._min_amax > 0.0):
                    max_abs = fmax_f32(max_abs, cutlass.Float32(self._min_amax))
                if k0 >= source_k:
                    max_abs = cutlass.Float32(0.0)
                payload, scale_byte = quantize_block_fp8_mx(values, max_abs)
                if max_abs == cutlass.Float32(0.0):
                    scale_byte = Uint32(127)

                word0 = group * Int32(8)
                for word in cutlass.range_constexpr(8):
                    values_u32[row, word0 + Int32(word)] = payload[word]
                self._store_scale(scale_rows, scale_mma, row, group, scale_byte)
                block += Int32(gdim) * Int32(self._threads)
        fill_scale_mma_mtail_127(
            get_ptr_as_int64(scale_mma, Int64(0)),
            m,
            Int32(self._k_tiles),
            Int32(bidx),
            Int32(gdim),
            Int32(tidx),
            Int32(self._threads),
        )

    @cute.jit
    def _store_scale(
        self,
        scale_rows: cute.Tensor,
        scale_mma: cute.Tensor,
        row: Int32,
        group: Int32,
        scale_byte: Uint32,
    ) -> None:
        scale_u8 = Uint8(scale_byte)
        if cutlass.const_expr(self._write_scale_rows):
            scale_rows[row, group] = scale_u8
        row32 = row % Int32(32)
        row4 = (row // Int32(32)) % Int32(4)
        tile_m = row // Int32(128)
        k4 = group % Int32(4)
        tile_k = group // Int32(4)
        scale_mma_offset = (
            row32 * Int32(16)
            + row4 * Int32(4)
            + tile_m * Int32(self._k_tiles * 512)
            + k4
            + tile_k * Int32(512)
        )
        scale_mma[scale_mma_offset] = scale_u8
        if cutlass.const_expr(self._groups_k % 4 != 0):
            if group == Int32(self._groups_k - 1):
                for pad_k4 in cutlass.range_constexpr(self._groups_k % 4, 4):
                    pad_offset = (
                        row32 * Int32(16)
                        + row4 * Int32(4)
                        + tile_m * Int32(self._k_tiles * 512)
                        + Int32(pad_k4)
                        + tile_k * Int32(512)
                    )
                    scale_mma[pad_offset] = Uint8(127)

    @cute.jit
    def _store_scale_u32(
        self,
        scale_rows: cute.Tensor,
        scale_mma: cute.Tensor,
        row: Int32,
        group0: Int32,
        packed_sf: Uint32,
    ) -> None:
        if cutlass.const_expr(self._write_scale_rows):
            if cutlass.const_expr(self._groups_k % 4 == 0):
                st_global_u32(
                    get_ptr_as_int64(
                        scale_rows, Int64(row) * Int64(self._groups_k) + Int64(group0)
                    ),
                    packed_sf,
                )
            else:
                for i in cutlass.range_constexpr(4):
                    scale_rows[row, group0 + Int32(i)] = Uint8(
                        (packed_sf >> Uint32(i * 8)) & Uint32(0xFF)
                    )
        row32 = row % Int32(32)
        row4 = (row // Int32(32)) % Int32(4)
        tile_m = row // Int32(128)
        tile_k = group0 // Int32(4)
        scale_mma_offset = (
            row32 * Int32(16)
            + row4 * Int32(4)
            + tile_m * Int32(((self._groups_k + 3) // 4) * 512)
            + tile_k * Int32(512)
        )
        st_global_u32(get_ptr_as_int64(scale_mma, Int64(scale_mma_offset)), packed_sf)


@program_cache
def _get_compiled_mxfp8_rows_quant(
    k: int,
    source_dtype: torch.dtype,
    subgroup_width: int,
    threads: int,
    value_order: str,
    min_amax: float = 0.0,
    release_dependents: bool = False,
    *,
    write_scale_rows: bool = True,
    device_ordinal: int | None = None,
    sm_count: int | None = None,
) -> Callable:
    k = int(k)
    device_ordinal = (
        torch.cuda.current_device() if device_ordinal is None else device_ordinal
    )
    fixed_sm_count = None if sm_count is None else int(sm_count)
    if k <= 0 or k % 32 != 0:
        raise ValueError(f"MXFP8 CuTe quantizer requires K divisible by 32, got {k}")
    if source_dtype == torch.bfloat16:
        source_type = cutlass.BFloat16
        source_dtype_name = "bf16"
    elif source_dtype == torch.float16:
        source_type = cutlass.Float16
        source_dtype_name = "fp16"
    else:
        raise TypeError(
            f"CuTe MXFP8 quantizer requires BF16 or FP16 input, got {source_dtype}"
        )
    if subgroup_width not in (0, 4, 8):
        raise ValueError(
            f"MXFP8 CuTe quantizer subgroup width must be 0, 4, or 8, got {subgroup_width}"
        )
    if threads <= 0 or threads % 32 != 0:
        raise ValueError(
            f"MXFP8 CuTe quantizer threads must be a positive multiple of 32, got {threads}"
        )
    if value_order not in {"linear", "trellis_native_mma"}:
        raise ValueError(
            "MXFP8 CuTe quantizer value_order must be 'linear' or "
            f"'trellis_native_mma', got {value_order!r}"
        )
    if value_order == "trellis_native_mma" and subgroup_width != 8:
        raise ValueError("trellis_native_mma MXFP8 ordering requires subgroup_width=8")
    if min_amax not in (0.0, 1e-4):
        raise ValueError("MXFP8 min_amax must be 0.0 or 1e-4")
    if type(release_dependents) is not bool:
        raise TypeError("MXFP8 dependent release must be a boolean")
    if type(write_scale_rows) is not bool:
        raise TypeError("MXFP8 write_scale_rows must be a boolean")
    launch = _MXFP8RowsQuantLaunch(
        k,
        source_type,
        subgroup_width,
        threads,
        value_order == "trellis_native_mma",
        min_amax,
        release_dependents,
        write_scale_rows,
    )
    cache_key = (
        k,
        source_dtype_name,
        int(subgroup_width),
        int(threads),
        value_order,
        min_amax,
        release_dependents,
        write_scale_rows,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=cache_key,
    )
    with torch.cuda.device(device_ordinal):
        raw = b12x_compile(
            launch,
            make_ptr(source_type, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            1,
            1,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.mxfp8_quant_cute",
                6,
                cache_key,
            ),
        )

    def launch_tensors(
        source: torch.Tensor,
        values: torch.Tensor,
        scale_rows: torch.Tensor | None,
        scale_mma: torch.Tensor,
    ) -> None:
        if subgroup_width:
            groups_per_warp = 32 // subgroup_width
            total_tasks = int(source.shape[0]) * (
                (k // 32 + groups_per_warp - 1) // groups_per_warp
            )
            warps_per_cta = threads // 32
            natural_grid = max(1, (total_tasks + warps_per_cta - 1) // warps_per_cta)
            active_sm = (
                int(get_active_sm_count(device_ordinal))
                if fixed_sm_count is None
                else fixed_sm_count
            )
            grid_x = min(natural_grid, active_sm * _GRID_CTAS_PER_SM)
        else:
            total_blocks = int(source.shape[0]) * (k // 32)
            grid_x = max(1, (total_blocks + threads - 1) // threads)
        if write_scale_rows and scale_rows is None:
            raise ValueError(
                "write_scale_rows=True requires scale_rows to be allocated"
            )
        scale_rows_tensor = scale_rows if scale_rows is not None else scale_mma
        raw(
            make_ptr(
                source_type,
                source.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint32,
                values.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                scale_rows_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                scale_mma.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            int(source.shape[0]),
            int(source.shape[1]),
            grid_x,
            current_cuda_stream(),
        )

    return attach_programs(launch_tensors, raw)


def mxfp8_rows_quant_launch_options(
    planned_rows: int,
    value_order: str,
) -> tuple[int, int]:
    """Return the existing row-quantizer specialization for a declared M bound."""
    if type(planned_rows) is not int or planned_rows <= 0:
        raise ValueError("MXFP8 planned rows must be a positive integer")
    if value_order == "trellis_native_mma":
        return 8, _THREADS
    if value_order != "linear":
        raise ValueError(f"unsupported MXFP8 value order {value_order!r}")
    if planned_rows <= 8:
        return 8, 128
    return _WARP_SUBGROUP_WIDTH, _THREADS


def quantize_mxfp8_rows_cute(
    source: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor | None,
    scale_mma: torch.Tensor,
    *,
    value_order: str = "linear",
    expected_m: int | None = None,
    min_amax: float = 0.0,
    physical_k: int | None = None,
) -> None:
    """Quantize contiguous BF16 rows into dense-GEMM MXFP8 layouts.

    ``trellis_native_mma`` applies the fixed within-K32 byte permutation used
    by direct native-trellis E4M3 B fragments.  It changes neither values nor
    scale groups and avoids a separate activation transpose kernel.

    expected_m fixes the row bound used for lane-layout specialization.
    min_amax=1e-4 selects the DeepSeek V4.1 activation scale floor.
    """

    if source.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            f"CuTe MXFP8 quantizer requires BF16 or FP16 input, got {source.dtype}"
        )
    if source.ndim != 2 or not source.is_contiguous():
        raise ValueError("CuTe MXFP8 quantizer requires contiguous [M,K] input")
    planned_rows = int(source.shape[0]) if expected_m is None else expected_m
    subgroup_width, threads = mxfp8_rows_quant_launch_options(planned_rows, value_order)
    physical_k = int(source.shape[1]) if physical_k is None else int(physical_k)
    if physical_k < int(source.shape[1]) or physical_k % 32:
        raise ValueError(
            "MXFP8 CuTe quantizer physical K must be a multiple of 32 no smaller "
            f"than source K, got physical={physical_k}, source={int(source.shape[1])}"
        )
    _get_compiled_mxfp8_rows_quant(
        physical_k,
        source.dtype,
        subgroup_width,
        threads,
        value_order,
        min_amax,
        write_scale_rows=scale_rows is not None,
        device_ordinal=source.device.index,
    )(
        source,
        values,
        scale_rows,
        scale_mma,
    )


class _SwiGLUMXFP8RowsQuantLaunch:
    """Fused SwiGLU -> BF16 round -> MXFP8 E4M3 + UE8M0 (scale_rows & scale_mma)."""

    def __init__(
        self,
        width: int,
        physical_k: int,
        subgroup_width: int,
        threads: int,
        limit: float,
        round_silu: bool,
        clamp_after_silu: bool,
        swiglu_alpha: float,
        swiglu_beta: float,
        min_amax: float,
        release_dependents: bool = False,
        write_scale_rows: bool = True,
    ) -> None:
        self._width = int(width)
        self._k = int(physical_k)
        self._groups_k = self._k // 32
        self._k_tiles = (self._groups_k + 3) // 4
        self._subgroup_width = int(subgroup_width)
        self._threads = int(threads)
        self._warps_per_cta = self._threads // 32
        self._limit = float(limit)
        self._has_limit = self._limit != float("inf")
        self._round_silu = bool(round_silu)
        self._clamp_after_silu = bool(clamp_after_silu)
        self._swiglu_alpha = float(swiglu_alpha)
        self._swiglu_beta = float(swiglu_beta)
        self._min_amax = float(min_amax)
        self._release_dependents = bool(release_dependents)
        self._write_scale_rows = bool(write_scale_rows)
        self._vec_loads = (self._width % 8) == 0 and (self._k % 8) == 0

    @cute.jit
    def _swiglu_bf16(self, gate: Float32, up: Float32) -> Float32:
        if cutlass.const_expr(self._has_limit):
            if cutlass.const_expr(not self._clamp_after_silu):
                if gate > Float32(self._limit):
                    gate = Float32(self._limit)
            if up > Float32(self._limit):
                up = Float32(self._limit)
            if up < Float32(-self._limit):
                up = Float32(-self._limit)
        sig = Float32(1.0) / (
            Float32(1.0)
            + cute.math.exp(-(Float32(self._swiglu_alpha) * gate), fastmath=True)
        )
        activated = gate * sig
        if cutlass.const_expr(self._has_limit and self._clamp_after_silu):
            if activated > Float32(self._limit):
                activated = Float32(self._limit)
        if cutlass.const_expr(self._round_silu):
            activated = Float32(BFloat16(activated))
        # Exact BF16 intermediate rounding matches standalone swiglu -> quantize.
        return Float32(BFloat16(activated * (up + Float32(self._swiglu_beta))))

    @cute.jit
    def _store_scale(
        self,
        scale_rows: cute.Tensor,
        scale_mma: cute.Tensor,
        row: Int32,
        group: Int32,
        scale_byte: Uint32,
    ) -> None:
        scale_u8 = Uint8(scale_byte)
        if cutlass.const_expr(self._write_scale_rows):
            scale_rows[row, group] = scale_u8
        row32 = row % Int32(32)
        row4 = (row // Int32(32)) % Int32(4)
        tile_m = row // Int32(128)
        k4 = group % Int32(4)
        tile_k = group // Int32(4)
        scale_mma_offset = (
            row32 * Int32(16)
            + row4 * Int32(4)
            + tile_m * Int32(self._k_tiles * 512)
            + k4
            + tile_k * Int32(512)
        )
        scale_mma[scale_mma_offset] = scale_u8
        if cutlass.const_expr(self._groups_k % 4 != 0):
            if group == Int32(self._groups_k - 1):
                for pad_k4 in cutlass.range_constexpr(self._groups_k % 4, 4):
                    pad_offset = (
                        row32 * Int32(16)
                        + row4 * Int32(4)
                        + tile_m * Int32(self._k_tiles * 512)
                        + Int32(pad_k4)
                        + tile_k * Int32(512)
                    )
                    scale_mma[pad_offset] = Uint8(127)

    @cute.jit
    def _store_scale_u32(
        self,
        scale_rows: cute.Tensor,
        scale_mma: cute.Tensor,
        row: Int32,
        group0: Int32,
        packed_sf: Uint32,
    ) -> None:
        if cutlass.const_expr(self._write_scale_rows):
            if cutlass.const_expr(self._groups_k % 4 == 0):
                st_global_u32(
                    get_ptr_as_int64(
                        scale_rows, Int64(row) * Int64(self._groups_k) + Int64(group0)
                    ),
                    packed_sf,
                )
            else:
                for i in cutlass.range_constexpr(4):
                    scale_rows[row, group0 + Int32(i)] = Uint8(
                        (packed_sf >> Uint32(i * 8)) & Uint32(0xFF)
                    )
        row32 = row % Int32(32)
        row4 = (row // Int32(32)) % Int32(4)
        tile_m = row // Int32(128)
        tile_k = group0 // Int32(4)
        scale_mma_offset = (
            row32 * Int32(16)
            + row4 * Int32(4)
            + tile_m * Int32(self._k_tiles * 512)
            + tile_k * Int32(512)
        )
        st_global_u32(get_ptr_as_int64(scale_mma, Int64(scale_mma_offset)), packed_sf)

    @cute.jit
    def __call__(
        self,
        gate_up_ptr: cute.Pointer,
        values_ptr: cute.Pointer,
        scale_rows_ptr: cute.Pointer,
        scale_mma_ptr: cute.Pointer,
        m: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        gate_up = cute.make_tensor(
            gate_up_ptr,
            cute.make_ordered_layout((m, self._width * 2), order=(1, 0)),
        )
        values_u32 = cute.make_tensor(
            values_ptr,
            cute.make_ordered_layout((m, self._k // 4), order=(1, 0)),
        )
        scale_rows = cute.make_tensor(
            scale_rows_ptr,
            cute.make_ordered_layout((m, self._groups_k), order=(1, 0)),
        )
        scale_mma = cute.make_tensor(
            scale_mma_ptr,
            cute.make_layout((max(512, self._k_tiles * 512),)),
        )
        self.kernel(
            gate_up_ptr,
            values_ptr,
            gate_up,
            values_u32,
            scale_rows,
            scale_mma,
            m,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        gate_up_ptr: cute.Pointer,
        values_ptr: cute.Pointer,
        gate_up: cute.Tensor,
        values_u32: cute.Tensor,
        scale_rows: cute.Tensor,
        scale_mma: cute.Tensor,
        m: Int32,
    ) -> None:
        if cutlass.const_expr(self._release_dependents):
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        src_addr = Int64(gate_up_ptr.toint())
        val_addr = Int64(values_ptr.toint())
        if cutlass.const_expr(self._subgroup_width == 4):
            warp = Int32(tidx) // Int32(32)
            lane = Int32(tidx) % Int32(32)
            subgroup = lane // Int32(4)
            lane8 = lane % Int32(4)
            group_tiles = Int32((self._groups_k + 7) // 8)
            task = Int32(bidx) * Int32(self._warps_per_cta) + warp
            total_tasks = m * group_tiles
            while task < total_tasks:
                row = task // group_tiles
                group_base = (task % group_tiles) * Int32(8)
                group = group_base + subgroup
                in_bounds = group < Int32(self._groups_k)
                values = cute.make_rmem_tensor((8,), Float32)
                for elem in cutlass.range_constexpr(8):
                    values[elem] = Float32(0.0)
                k0 = group * Int32(32) + lane8 * Int32(8)
                if in_bounds:
                    if cutlass.const_expr(self._vec_loads):
                        if k0 < Int32(self._width):
                            row_bytes = (
                                src_addr
                                + Int64(row) * Int64(self._width * 4)
                                + Int64(k0) * Int64(2)
                            )
                            g_words = ld_global_v4_u32(row_bytes)
                            u_words = ld_global_v4_u32(
                                row_bytes + Int64(self._width * 2)
                            )
                            for word in cutlass.range_constexpr(4):
                                g_lo, g_hi = bfloat2_to_float2_scaled(
                                    g_words[word], Float32(1.0)
                                )
                                u_lo, u_hi = bfloat2_to_float2_scaled(
                                    u_words[word], Float32(1.0)
                                )
                                values[word * 2] = self._swiglu_bf16(g_lo, u_lo)
                                values[word * 2 + 1] = self._swiglu_bf16(g_hi, u_hi)
                    else:
                        for elem in cutlass.range_constexpr(8):
                            col = k0 + Int32(elem)
                            if col < Int32(self._width):
                                g_v = Float32(gate_up[row, col])
                                u_v = Float32(gate_up[row, col + Int32(self._width)])
                                values[elem] = self._swiglu_bf16(g_v, u_v)
                max_abs = fabs_f32(values[0])
                for elem in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
                for shift in cutlass.range_constexpr(2):
                    max_abs = fmax_f32(
                        max_abs,
                        cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                    )
                if cutlass.const_expr(self._min_amax > 0.0):
                    max_abs = fmax_f32(max_abs, Float32(self._min_amax))
                if (not in_bounds) or (group * Int32(32) >= Int32(self._width)):
                    max_abs = Float32(0.0)
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                if in_bounds:
                    inv_scale = ue8m0_to_output_scale(scale_byte)
                    lo = cvt_f32x4_to_e4m3x4(
                        values[0] * inv_scale,
                        values[1] * inv_scale,
                        values[2] * inv_scale,
                        values[3] * inv_scale,
                    )
                    hi = cvt_f32x4_to_e4m3x4(
                        values[4] * inv_scale,
                        values[5] * inv_scale,
                        values[6] * inv_scale,
                        values[7] * inv_scale,
                    )
                    st_global_u64(
                        val_addr + Int64(row) * Int64(self._k) + Int64(k0),
                        (Uint64(hi) << Uint64(32)) | Uint64(lo),
                    )
                # Pack 4 consecutive group scale bytes across the half-warp -> st.global.u32.
                half_lane0 = (lane >> Int32(4)) << Int32(4)
                sb0 = scale_byte & Uint32(0xFF)
                sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
                sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
                sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
                packed_sf = (
                    sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
                )
                half_group0 = group_base + ((lane >> Int32(4)) << Int32(2))
                if half_group0 + Int32(3) < Int32(self._groups_k):
                    if (lane & Int32(15)) == Int32(0):
                        self._store_scale_u32(
                            scale_rows, scale_mma, row, half_group0, packed_sf
                        )
                elif in_bounds and lane8 == Int32(0):
                    self._store_scale(scale_rows, scale_mma, row, group, scale_byte)
                task += Int32(gdim) * Int32(self._warps_per_cta)
        else:
            warp = Int32(tidx) // Int32(32)
            lane = Int32(tidx) % Int32(32)
            subgroup = lane // Int32(8)
            lane4 = lane % Int32(8)
            group_tiles = Int32((self._groups_k + 3) // 4)
            task = Int32(bidx) * Int32(self._warps_per_cta) + warp
            total_tasks = m * group_tiles
            while task < total_tasks:
                row = task // group_tiles
                group_base = (task % group_tiles) * Int32(4)
                group = group_base + subgroup
                in_bounds = group < Int32(self._groups_k)
                values = cute.make_rmem_tensor((4,), Float32)
                for elem in cutlass.range_constexpr(4):
                    values[elem] = Float32(0.0)
                k0 = group * Int32(32) + lane4 * Int32(4)
                if in_bounds:
                    for elem in cutlass.range_constexpr(4):
                        col = k0 + Int32(elem)
                        if col < Int32(self._width):
                            g_v = Float32(gate_up[row, col])
                            u_v = Float32(gate_up[row, col + Int32(self._width)])
                            values[elem] = self._swiglu_bf16(g_v, u_v)
                max_abs = fabs_f32(values[0])
                for elem in cutlass.range_constexpr(1, 4):
                    max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
                for shift in cutlass.range_constexpr(3):
                    max_abs = fmax_f32(
                        max_abs,
                        cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                    )
                if cutlass.const_expr(self._min_amax > 0.0):
                    max_abs = fmax_f32(max_abs, Float32(self._min_amax))
                if (not in_bounds) or (group * Int32(32) >= Int32(self._width)):
                    max_abs = Float32(0.0)
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                if in_bounds:
                    inv_scale = ue8m0_to_output_scale(scale_byte)
                    values_u32[row, group * Int32(8) + lane4] = cvt_f32x4_to_e4m3x4(
                        values[0] * inv_scale,
                        values[1] * inv_scale,
                        values[2] * inv_scale,
                        values[3] * inv_scale,
                    )
                sb0 = scale_byte & Uint32(0xFF)
                sb1 = cute.arch.shuffle_sync(sb0, Int32(8))
                sb2 = cute.arch.shuffle_sync(sb0, Int32(16))
                sb3 = cute.arch.shuffle_sync(sb0, Int32(24))
                packed_sf = (
                    sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
                )
                if group_base + Int32(3) < Int32(self._groups_k):
                    if lane == Int32(0):
                        self._store_scale_u32(
                            scale_rows, scale_mma, row, group_base, packed_sf
                        )
                elif in_bounds and lane4 == Int32(0):
                    self._store_scale(scale_rows, scale_mma, row, group, scale_byte)
                task += Int32(gdim) * Int32(self._warps_per_cta)
        fill_scale_mma_mtail_127(
            get_ptr_as_int64(scale_mma, Int64(0)),
            m,
            Int32(self._k_tiles),
            Int32(bidx),
            Int32(gdim),
            Int32(tidx),
            Int32(self._threads),
        )


@program_cache
def _get_compiled_swiglu_mxfp8_rows_quant(
    width: int,
    physical_k: int,
    subgroup_width: int,
    threads: int,
    limit: float,
    round_silu: bool,
    clamp_after_silu: bool,
    swiglu_alpha: float,
    swiglu_beta: float,
    min_amax: float = 0.0,
    release_dependents: bool = False,
    write_scale_rows: bool = True,
    *,
    device_ordinal: int | None = None,
    sm_count: int | None = None,
) -> Callable:
    width = int(width)
    physical_k = int(physical_k)
    device_ordinal = (
        torch.cuda.current_device() if device_ordinal is None else device_ordinal
    )
    fixed_sm_count = None if sm_count is None else int(sm_count)
    if width <= 0 or physical_k < width or physical_k % 32 != 0:
        raise ValueError(
            "SwiGLU MXFP8 quantizer requires positive width and physical_k >= width "
            f"divisible by 32, got width={width}, physical_k={physical_k}"
        )
    if subgroup_width not in (4, 8):
        raise ValueError(
            f"SwiGLU MXFP8 quantizer subgroup_width must be 4 or 8, got {subgroup_width}"
        )
    if min_amax not in (0.0, 1e-4):
        raise ValueError("MXFP8 min_amax must be 0.0 or 1e-4")
    launch = _SwiGLUMXFP8RowsQuantLaunch(
        width,
        physical_k,
        subgroup_width,
        threads,
        limit,
        round_silu,
        clamp_after_silu,
        swiglu_alpha,
        swiglu_beta,
        min_amax,
        release_dependents,
        write_scale_rows=write_scale_rows,
    )
    cache_key = (
        width,
        physical_k,
        int(subgroup_width),
        int(threads),
        None if limit == float("inf") else float(limit),
        bool(round_silu),
        bool(clamp_after_silu),
        float(swiglu_alpha),
        float(swiglu_beta),
        float(min_amax),
        bool(release_dependents),
        bool(write_scale_rows),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=cache_key,
    )
    with torch.cuda.device(device_ordinal):
        raw = b12x_compile(
            launch,
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            1,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.swiglu_mxfp8_quant_cute",
                5,
                cache_key,
            ),
        )

    def launch_tensors(
        gate_up: torch.Tensor,
        values: torch.Tensor,
        scale_rows: torch.Tensor | None,
        scale_mma: torch.Tensor,
    ) -> None:
        groups_per_warp = 32 // subgroup_width
        total_tasks = int(gate_up.shape[0]) * (
            (physical_k // 32 + groups_per_warp - 1) // groups_per_warp
        )
        warps_per_cta = threads // 32
        natural_grid = max(1, (total_tasks + warps_per_cta - 1) // warps_per_cta)
        active_sm = (
            int(get_active_sm_count(device_ordinal))
            if fixed_sm_count is None
            else fixed_sm_count
        )
        grid_x = min(natural_grid, active_sm * _GRID_CTAS_PER_SM)
        if write_scale_rows and scale_rows is None:
            raise ValueError(
                "write_scale_rows=True requires scale_rows to be allocated"
            )
        scale_rows_tensor = scale_rows if scale_rows is not None else scale_mma
        raw(
            make_ptr(
                cutlass.BFloat16,
                gate_up.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint32,
                values.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                scale_rows_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                scale_mma.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            int(gate_up.shape[0]),
            grid_x,
            current_cuda_stream(),
        )

    return attach_programs(launch_tensors, raw)


def swiglu_quantize_mxfp8_rows_cute(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor | None,
    scale_mma: torch.Tensor,
    *,
    limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    expected_m: int | None = None,
    min_amax: float = 0.0,
    release_dependents: bool = False,
    write_scale_rows: bool | None = None,
) -> None:
    """Fused SwiGLU -> BF16 round -> MXFP8 E4M3 + UE8M0 quantization."""
    if gate_up.dtype != torch.bfloat16:
        raise TypeError(
            f"SwiGLU MXFP8 quantizer requires BF16 gate_up input, got {gate_up.dtype}"
        )
    if gate_up.ndim != 2 or not gate_up.is_contiguous() or gate_up.shape[1] % 2 != 0:
        raise ValueError(
            "SwiGLU MXFP8 quantizer requires contiguous BF16 [M, 2*N] input"
        )
    if gate_up.data_ptr() % 16 != 0:
        raise ValueError("SwiGLU MXFP8 gate_up must be 16-byte aligned")
    rows = int(gate_up.shape[0])
    width = int(gate_up.shape[1]) // 2
    if (
        values.ndim != 2
        or int(values.shape[0]) != rows
        or values.dtype != torch.float8_e4m3fn
        or not values.is_contiguous()
        or values.data_ptr() % 16 != 0
    ):
        raise ValueError("SwiGLU MXFP8 values must be aligned contiguous [M, K] E4M3")
    physical_k = int(values.shape[1])
    if physical_k < width or physical_k % 32 != 0:
        raise ValueError(
            f"SwiGLU MXFP8 values K={physical_k} must be >= {width} and divisible by 32"
        )
    eff_write_scale_rows = (
        scale_rows is not None if write_scale_rows is None else bool(write_scale_rows)
    )
    if eff_write_scale_rows and scale_rows is None:
        raise ValueError("write_scale_rows=True requires scale_rows to be allocated")
    planned_rows = rows if expected_m is None else int(expected_m)
    subgroup_width, threads = swiglu_mxfp8_rows_quant_launch_options(planned_rows)
    _get_compiled_swiglu_mxfp8_rows_quant(
        width,
        physical_k,
        subgroup_width,
        threads,
        limit,
        round_silu,
        clamp_after_silu,
        swiglu_alpha,
        swiglu_beta,
        min_amax,
        release_dependents,
        write_scale_rows=eff_write_scale_rows,
        device_ordinal=gate_up.device.index,
    )(gate_up, values, scale_rows, scale_mma)


class _QuantizePackFFNShardLaunch:
    """Single-pass BF16 -> MXFP8 E4M3 + UE8M0 quantization packed with route IDs & weights.

    Row layout in ``out`` (``total_bytes = hidden + hidden // 32 + 8 * top_k`` bytes/row):
      - ``[0 .. hidden - 1]``: MXFP8 E4M3 values (``hidden`` bytes)
      - ``[hidden .. hidden + hidden // 32 - 1]``: UE8M0 row scales (``hidden // 32`` bytes)
      - ``[hidden + hidden // 32 .. + 4 * top_k]``: ``route_ids`` (``top_k`` int32s)
      - ``[hidden + hidden // 32 + 4 * top_k .. total_bytes]``: ``route_weights`` (``top_k`` f32s)

    Uses 8 4-lane subgroups per warp with ``ld.global.nc.v4.u32``, ``st.global.v2.u32`` FP8
    stores, and half-warp ``shuffle_sync`` packed ``st.global.u32`` scale stores.
    """

    def __init__(self, hidden: int, top_k: int, threads: int = 256) -> None:
        if hidden <= 0 or hidden % 128 != 0:
            raise ValueError(
                f"quantize_pack_ffn_shard requires hidden > 0 divisible by 128, got {hidden}"
            )
        if top_k <= 0:
            raise ValueError(f"quantize_pack_ffn_shard requires top_k > 0, got {top_k}")
        if threads <= 0 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a positive multiple of 32, got {threads}"
            )
        self._hidden = int(hidden)
        self._groups_k = self._hidden // 32
        self._top_k = int(top_k)
        self._total_bytes = self._hidden + self._groups_k + 8 * self._top_k
        self._threads = int(threads)
        self._warps_per_cta = self._threads // 32

    @cute.jit
    def __call__(
        self,
        src_ptr: cute.Pointer,
        ids_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        src_row_stride: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        src = cute.make_tensor(
            src_ptr,
            cute.make_layout((m, self._hidden), stride=(src_row_stride, 1)),
        )
        ids = cute.make_tensor(
            ids_ptr,
            cute.make_ordered_layout((m, self._top_k), order=(1, 0)),
        )
        weights = cute.make_tensor(
            weights_ptr,
            cute.make_ordered_layout((m, self._top_k), order=(1, 0)),
        )
        self.kernel(
            src_ptr,
            out_ptr,
            src,
            ids,
            weights,
            m,
            src_row_stride,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        src: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        m: Int32,
        src_row_stride: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        src_base = Int64(src_ptr.toint())
        out_base = Int64(out_ptr.toint())

        warp = Int32(tidx) // Int32(32)
        lane = Int32(tidx) % Int32(32)
        subgroup = lane // Int32(4)
        lane8 = lane % Int32(4)
        group_tiles = Int32((self._groups_k + 7) // 8)
        task = Int32(bidx) * Int32(self._warps_per_cta) + warp
        total_tasks = m * group_tiles

        while task < total_tasks:
            row = task // group_tiles
            group_base = (task % group_tiles) * Int32(8)
            group = group_base + subgroup
            in_bounds = group < Int32(self._groups_k)

            values = cute.make_rmem_tensor((8,), Float32)
            for elem in cutlass.range_constexpr(8):
                values[elem] = Float32(0.0)

            k0 = group * Int32(32) + lane8 * Int32(8)
            if in_bounds:
                row_addr = (
                    src_base
                    + Int64(row) * Int64(src_row_stride) * Int64(2)
                    + Int64(k0) * Int64(2)
                )
                if (row_addr & Int64(15)) == Int64(0):
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(row_addr)
                    values[0] = u32_as_f32(w0 << Uint32(16))
                    values[1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                    values[2] = u32_as_f32(w1 << Uint32(16))
                    values[3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                    values[4] = u32_as_f32(w2 << Uint32(16))
                    values[5] = u32_as_f32(w2 & Uint32(0xFFFF0000))
                    values[6] = u32_as_f32(w3 << Uint32(16))
                    values[7] = u32_as_f32(w3 & Uint32(0xFFFF0000))
                else:
                    for elem in cutlass.range_constexpr(8):
                        values[elem] = Float32(src[row, k0 + Int32(elem)])

            max_abs = fabs_f32(values[0])
            for elem in cutlass.range_constexpr(1, 8):
                max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
            for shift in cutlass.range_constexpr(2):
                max_abs = fmax_f32(
                    max_abs,
                    cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                )
            _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
            if max_abs == Float32(0.0):
                scale_byte = Uint32(127)

            out_row_addr = out_base + Int64(row) * Int64(self._total_bytes)
            if in_bounds:
                inv_scale = ue8m0_to_output_scale(scale_byte)
                q0 = cvt_f32x4_to_e4m3x4(
                    values[0] * inv_scale,
                    values[1] * inv_scale,
                    values[2] * inv_scale,
                    values[3] * inv_scale,
                )
                q1 = cvt_f32x4_to_e4m3x4(
                    values[4] * inv_scale,
                    values[5] * inv_scale,
                    values[6] * inv_scale,
                    values[7] * inv_scale,
                )
                val_addr = out_row_addr + Int64(k0)
                if cutlass.const_expr((self._total_bytes % 8) == 0):
                    st_global_v2_u32(val_addr, q0, q1)
                else:
                    st_global_u32(val_addr, q0)
                    st_global_u32(val_addr + Int64(4), q1)

            # Pack 4 consecutive group scales across the half-warp -> st.global.u32.
            half_lane0 = (lane >> Int32(4)) << Int32(4)
            sb0 = scale_byte & Uint32(0xFF)
            sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
            sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
            sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
            packed_sf = (
                sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
            )
            half_group0 = group_base + ((lane >> Int32(4)) << Int32(2))
            if half_group0 + Int32(3) < Int32(self._groups_k):
                if (lane & Int32(15)) == Int32(0):
                    st_global_u32(
                        out_row_addr + Int64(self._hidden) + Int64(half_group0),
                        packed_sf,
                    )

            # Coalesced route_ids & route_weights tail copy once per row (group_base == 0).
            if group_base == Int32(0):
                meta_base = out_row_addr + Int64(self._hidden + self._groups_k)
                if cutlass.const_expr(self._top_k <= 16):
                    if lane < Int32(self._top_k):
                        st_global_u32(
                            meta_base + Int64(lane) * Int64(4),
                            Uint32(ids[row, lane]),
                        )
                    elif lane < Int32(2 * self._top_k):
                        w_col = lane - Int32(self._top_k)
                        st_global_u32(
                            meta_base + Int64(self._top_k + w_col) * Int64(4),
                            Uint32(weights[row, w_col]),
                        )
                else:
                    for rep in cutlass.range_constexpr((self._top_k + 31) // 32):
                        k_col = Int32(rep * 32) + lane
                        if k_col < Int32(self._top_k):
                            st_global_u32(
                                meta_base + Int64(k_col) * Int64(4),
                                Uint32(ids[row, k_col]),
                            )
                            st_global_u32(
                                meta_base + Int64(self._top_k + k_col) * Int64(4),
                                Uint32(weights[row, k_col]),
                            )

            task += Int32(gdim) * Int32(self._warps_per_cta)


@program_cache
def _get_compiled_quantize_pack_ffn_shard(
    hidden: int,
    top_k: int,
    threads: int = 256,
    *,
    device_ordinal: int | None = None,
    sm_count: int | None = None,
) -> Callable:
    hidden = int(hidden)
    top_k = int(top_k)
    threads = int(threads)
    device_ordinal = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    fixed_sm_count = None if sm_count is None else int(sm_count)
    launch = _QuantizePackFFNShardLaunch(hidden, top_k, threads)
    out_align = 8 if (launch._total_bytes % 8 == 0) else 4
    cache_key = (hidden, top_k, threads, out_align)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    with torch.cuda.device(device_ordinal):
        raw = b12x_compile(
            launch,
            make_ptr(cutlass.BFloat16, 2, cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(cutlass.Uint32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Uint32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                cutlass.Uint8,
                out_align,
                cute.AddressSpace.gmem,
                assumed_align=out_align,
            ),
            1,
            hidden,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.quantize_pack_ffn_shard_cute",
                2,
                cache_key,
            ),
        )

    groups_k = hidden // 32
    group_tiles = (groups_k + 7) // 8
    warps_per_cta = threads // 32

    def launch_tensors(
        normalized: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        rows = int(normalized.shape[0])
        if rows == 0:
            return
        src = normalized if normalized.stride(1) == 1 else normalized.contiguous()
        ids = route_ids.contiguous()
        weights_u32 = route_weights.contiguous().view(torch.int32)
        total_tasks = rows * group_tiles
        natural_grid = max(1, (total_tasks + warps_per_cta - 1) // warps_per_cta)
        active_sm = (
            int(get_active_sm_count(device_ordinal))
            if fixed_sm_count is None
            else fixed_sm_count
        )
        grid_x = min(natural_grid, active_sm * _GRID_CTAS_PER_SM)
        raw(
            make_ptr(
                cutlass.BFloat16,
                src.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=2,
            ),
            make_ptr(
                cutlass.Uint32, ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                cutlass.Uint32,
                weights_u32.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Uint8,
                out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=out_align,
            ),
            rows,
            int(src.stride(0)),
            grid_x,
            current_cuda_stream(),
        )

    return attach_programs(launch_tensors, raw)


def quantize_pack_ffn_shard_cute(
    normalized: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """CuTeDSL vectorized single-pass BF16 -> MXFP8 + route_ids/weights shard packer."""
    if normalized.ndim != 2 or normalized.dtype != torch.bfloat16:
        raise ValueError(
            f"quantize_pack_ffn_shard_cute requires 2D BF16 normalized input, got {normalized.shape} {normalized.dtype}"
        )
    rows, hidden = int(normalized.shape[0]), int(normalized.shape[1])
    if hidden <= 0 or hidden % 128 != 0:
        raise ValueError(f"hidden must be > 0 and divisible by 128, got {hidden}")
    if route_ids.ndim != 2:
        raise ValueError(
            f"route_ids must be 2D [rows, top_k], got ndim={route_ids.ndim} shape={tuple(route_ids.shape)}"
        )
    if route_ids.dtype != torch.int32:
        raise ValueError(
            f"route_ids must have dtype torch.int32, got {route_ids.dtype}"
        )
    top_k = int(route_ids.shape[1])
    if top_k <= 0 or int(route_ids.shape[0]) != rows:
        raise ValueError(
            f"route_ids must have shape ({rows}, top_k) with top_k > 0, got {tuple(route_ids.shape)}"
        )
    if route_weights.ndim != 2 or tuple(route_weights.shape) != (rows, top_k):
        raise ValueError(
            f"route_weights must have shape ({rows}, {top_k}), got {tuple(route_weights.shape)}"
        )
    if route_weights.dtype != torch.float32:
        raise ValueError(
            f"route_weights must have dtype torch.float32, got {route_weights.dtype}"
        )
    total_bytes = hidden + hidden // 32 + 8 * top_k
    expected_bytes = rows * total_bytes
    if out.dtype != torch.uint8:
        raise ValueError(f"out must have dtype torch.uint8, got {out.dtype}")
    if not out.is_contiguous() or out.numel() * out.element_size() < expected_bytes:
        raise ValueError(
            f"out must be contiguous with at least {expected_bytes} bytes, "
            f"got {out.numel() * out.element_size()}"
        )
    required_align = 8 if total_bytes % 8 == 0 else 4
    if out.data_ptr() % required_align != 0:
        raise ValueError(
            f"out must be {required_align}-byte aligned for row stride {total_bytes}, "
            f"got data_ptr={out.data_ptr()}"
        )
    if (
        route_ids.device != normalized.device
        or route_weights.device != normalized.device
        or out.device != normalized.device
    ):
        raise ValueError(
            "quantize_pack_ffn_shard_cute requires normalized, route_ids, "
            "route_weights, and out to be on the same device"
        )
    if not normalized.is_cuda:
        raise ValueError("quantize_pack_ffn_shard_cute requires CUDA tensors")
    if rows == 0:
        return
    _get_compiled_quantize_pack_ffn_shard(
        hidden,
        top_k,
        device_ordinal=normalized.device.index,
    )(normalized, route_ids, route_weights, out)


@torch.library.custom_op("b12x::quantize_pack_ffn_shard", mutates_args=("out",))
def _quantize_pack_ffn_shard_custom_op(
    normalized: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    quantize_pack_ffn_shard_cute(normalized, route_ids, route_weights, out)


@_quantize_pack_ffn_shard_custom_op.register_fake
def _quantize_pack_ffn_shard_custom_op_fake(
    normalized: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    del normalized, route_ids, route_weights, out
