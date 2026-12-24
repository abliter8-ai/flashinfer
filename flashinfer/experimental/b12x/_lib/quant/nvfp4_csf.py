"""Routed lossless NVFP4 scale expansion into native F8_128x4 storage.

One grid expands gate/up and down scales. Each CTA owns a 128-row output
region, writes its fixed stream, and applies its prepartitioned exceptions
after a barrier. Output scratch is caller-owned and may be shared only by
serialized layer execution on one CUDA stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Boolean, Int32, Int64, Uint32, Uint64, T, dsl_user_op
from cutlass._mlir.dialects import nvvm

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_u8,
    ld_global_nc_u16,
    ld_global_nc_u32,
    ld_global_nc_u64,
)
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.quant.csf_routing import mapped_expert_id

_LAUNCH_PROGRAMS = {}
register_program_cache(_LAUNCH_PROGRAMS)


@dataclass(frozen=True)
class Nvfp4CsfBatch:
    fixed: torch.Tensor
    exceptions: torch.Tensor
    task_offsets: torch.Tensor
    rows: int
    columns: int
    codec: int = 0
    layout: int = 0
    value_lut: torch.Tensor | None = None
    # Planes whose rows are not a multiple of 128 or whose k-groups are not a
    # multiple of four are stored padded to the native F8_128x4 scale grid
    # (rows/columns above); these hold their unpadded geometry.
    logical_rows: int | None = None
    logical_columns: int | None = None

    @property
    def num_experts(self):
        return int(self.fixed.shape[0])

    @property
    def geometry(self):
        return self.rows, self.columns, self.codec, self.layout

    def validate(self):
        alignment = 4 if self.codec == 0 else 8
        if (
            self.rows <= 0
            or self.rows % 128
            or self.columns <= 0
            or self.columns % alignment
        ):
            raise ValueError("NVFP4-CSF requires 128-row and codec-column alignment")
        if self.rows * self.columns > (1 << (19 if self.codec == 2 else 24)):
            raise ValueError("NVFP4-CSF position field is too small for the matrix")
        if self.codec not in (0, 1, 2):
            raise ValueError("Unknown NVFP4-CSF scale codec")
        if self.layout not in (0, 1) or (self.layout and self.codec):
            raise ValueError("MMA-packed NVFP4-CSF requires the byte-window codec")
        if self.layout and (
            self.value_lut is None
            or self.value_lut.dtype != torch.uint8
            or self.value_lut.shape != (256,)
            or self.value_lut.device != self.fixed.device
            or not self.value_lut.is_contiguous()
        ):
            raise ValueError(
                "MMA-packed NVFP4-CSF requires a resident 256-byte conversion table"
            )
        slab = 128 if self.codec == 0 else 16
        expected = (self.num_experts, self.rows // slab, slab * (1 + self.columns // 2))
        if self.fixed.dtype != torch.uint8 or tuple(self.fixed.shape) != expected:
            raise ValueError("NVFP4-CSF fixed stream geometry or dtype mismatch")
        width = 3 if self.codec == 2 else 4
        if (
            self.exceptions.dtype != torch.uint8
            or self.exceptions.ndim != 1
            or self.exceptions.numel() % width
        ):
            raise ValueError("NVFP4-CSF exception stream extent or dtype mismatch")
        if self.task_offsets.dtype != torch.int64 or tuple(self.task_offsets.shape) != (
            self.num_experts,
            self.rows // 128 + 1,
        ):
            raise ValueError(
                "NVFP4-CSF requires expert-major 128-row exception partitions"
            )
        tensors = (self.fixed, self.exceptions, self.task_offsets)
        if self.fixed.device.type != "cuda" or any(
            t.device != self.fixed.device or not t.is_contiguous() for t in tensors
        ):
            raise ValueError(
                "NVFP4-CSF runtime tensors must be contiguous on one CUDA device"
            )


def make_nvfp4_csf_batch(
    fixed_planes,
    exception_planes,
    *,
    rows,
    columns,
    device,
    codec=0,
    layout=0,
    row_rotation=0,
    value_lut=None,
):
    """Upload checkpoint planes and convert their compressed layout on CUDA."""
    from ._nvfp4_csf_prepare import upload_and_convert

    return upload_and_convert(
        fixed_planes,
        exception_planes,
        rows=rows,
        columns=columns,
        device=device,
        codec=codec,
        layout=layout,
        row_rotation=row_rotation,
        value_lut=value_lut,
    )


def repack_nvfp4_csf_batch(batch, *, row_rotation, value_lut):
    """Permute resident compressed slabs for W4A16 entirely on CUDA."""
    from ._nvfp4_csf_prepare import convert_nvfp4_csf_storage

    if batch.codec or batch.layout:
        raise ValueError("MMA repacking requires native byte-window slabs")
    batch.validate()
    e, r, c = batch.num_experts, batch.rows, batch.columns
    native = batch.fixed
    bases = (
        native[:, :, :128]
        .reshape(e, r // 128, 32, 4)
        .transpose(2, 3)
        .reshape(e, r // 16, 16)
    )
    packed = native[:, :, 128:].reshape(e, r // 128, c // 4, 32, 4, 2)
    packed = packed.permute(0, 1, 4, 3, 2, 5).reshape(e, r // 16, -1)
    fixed = torch.cat((bases, packed), dim=2)
    starts = torch.cat((batch.task_offsets[:, 0], batch.task_offsets[-1:, -1]))
    return convert_nvfp4_csf_storage(
        fixed,
        batch.exceptions,
        starts,
        rows=r,
        columns=c,
        row_range=(0, batch.logical_rows or r),
        column_range=(0, batch.logical_columns or c),
        layout=1,
        row_rotation=row_rotation,
        value_lut=value_lut,
    )


class _Plane:
    def __init__(self, geometry):
        self.rows, self.columns, self.codec, self.layout = map(int, geometry)
        self.tasks = self.rows // 128
        self.tile_bytes = 16 * (1 + self.columns // 2)

    @cute.jit
    def tensors(
        self, fixed, exceptions, offsets, output, lut, experts, exception_bytes
    ):
        return (
            cute.make_tensor(
                fixed,
                cute.make_layout(
                    (Int64(experts) * Int64(self.rows // 16 * self.tile_bytes),)
                ),
            ),
            cute.make_tensor(exceptions, cute.make_layout((exception_bytes,))),
            cute.make_tensor(
                offsets, cute.make_layout((Int64(experts) * Int64(self.tasks + 1),))
            ),
            cute.make_tensor(
                output,
                cute.make_layout((Int64(experts) * Int64(self.rows * self.columns),)),
            ),
            cute.make_tensor(lut, cute.make_layout((256,))),
        )

    @cute.jit
    def output_offset(self, row, column):
        if cutlass.const_expr(self.layout == 1):
            within = (row % Int32(8)) * Int32(8) + (row % Int32(64)) // Int32(8)
            within = (
                (within & Int32(-4))
                | ((within & Int32(1)) << Int32(1))
                | ((within & Int32(2)) >> Int32(1))
            )
            return column * Int32(self.rows) + row // Int32(64) * Int32(64) + within
        return (
            (
                ((row // Int32(128)) * Int32(self.columns // 4) + column // Int32(4))
                * Int32(32)
                + row % Int32(32)
            )
            * Int32(16)
            + ((row % Int32(128)) // Int32(32)) * Int32(4)
            + column % Int32(4)
        )

    @cute.jit
    def decode(self, tensors, expert, task, tid):
        fixed, exceptions, offsets, output, lut = tensors
        output32 = cute.recast_tensor(output, cutlass.Uint32)
        if cutlass.const_expr(self.layout == 1):
            tile = (Int64(expert) * Int64(self.tasks) + Int64(task)) * Int64(
                128 * (1 + self.columns // 2)
            )
            output64 = cute.recast_tensor(output, cutlass.Uint64)
            bases64 = ld_global_nc_u64(
                get_ptr_as_int64(fixed, tile + Int64(tid % Int32(16)) * Int64(8))
            )
            pair = tid
            while pair < Int32(128 * self.columns // 8):
                spread = ld_global_nc_u32(
                    get_ptr_as_int64(fixed, tile + Int64(128) + Int64(pair) * Int64(4))
                ).to(Uint64)
                spread = (spread | (spread << Uint64(16))) & Uint64(0x0000FFFF0000FFFF)
                spread = (spread | (spread << Uint64(8))) & Uint64(0x00FF00FF00FF00FF)
                spread = (spread | (spread << Uint64(4))) & Uint64(0x0F0F0F0F0F0F0F0F)
                source = spread + bases64
                converted = Uint64(0)
                for lane in cutlass.range_constexpr(8):
                    byte = (source >> Uint64(8 * lane)) & Uint64(255)
                    converted |= ld_global_nc_u8(get_ptr_as_int64(lut, Int64(byte))).to(
                        Uint64
                    ) << Uint64(8 * lane)
                destination = (
                    Int64(expert) * Int64(self.rows * self.columns)
                    + Int64(pair // Int32(16)) * Int64(self.rows)
                    + Int64(task * 128 + (pair % Int32(16)) * 8)
                )
                output64[destination >> Int64(3)] = converted
                pair += Int32(256)
        elif cutlass.const_expr(self.codec == 0):
            tile = (Int64(expert) * Int64(self.tasks) + Int64(task)) * Int64(
                128 * (1 + self.columns // 2)
            )
            output64 = cute.recast_tensor(output, cutlass.Uint64)
            # Each thread writes two consecutive words. Their row bases repeat
            # every 128 output words, independent of the column-group iteration.
            bases = ld_global_nc_u16(
                get_ptr_as_int64(fixed, tile + Int64((tid * 2) % 128))
            ).to(Uint32)
            base0 = (bases & Uint32(255)) * Uint32(0x01010101)
            base1 = (bases >> Uint32(8)) * Uint32(0x01010101)
            output_start = (
                Int64(expert) * Int64(self.rows) + Int64(task) * Int64(128)
            ) * Int64(self.columns // 4)
            pair = tid
            while pair < Int32(128 * self.columns // 8):
                packed = ld_global_nc_u32(
                    get_ptr_as_int64(fixed, tile + Int64(128) + Int64(pair) * Int64(4))
                )
                low, high = packed & Uint32(65535), packed >> Uint32(16)
                low = (low | (low << Uint32(8))) & Uint32(0x00FF00FF)
                high = (high | (high << Uint32(8))) & Uint32(0x00FF00FF)
                low = (low | (low << Uint32(4))) & Uint32(0x0F0F0F0F)
                high = (high | (high << Uint32(4))) & Uint32(0x0F0F0F0F)
                value64 = (low + base0).to(Uint64) | (
                    (high + base1).to(Uint64) << Uint64(32)
                )
                output64[(output_start >> Int64(1)) + Int64(pair)] = value64
                pair += Int32(256)
        else:
            local = tid % Int32(128)
            row = task * Int32(128) + (local % Int32(4)) * Int32(32) + local // Int32(4)
            tile = (
                Int64(expert) * Int64(self.rows // 16) + Int64(row // Int32(16))
            ) * Int64(self.tile_bytes)
            rr = row % Int32(16)
            base = ld_global_nc_u8(get_ptr_as_int64(fixed, tile + Int64(rr))).to(Uint32)
            output_start = (
                Int64(expert) * Int64(self.rows) + Int64(task * 128)
            ) * Int64(self.columns // 4)
            word = tid
            while word < Int32(128 * self.columns // 4):
                column = (word // Int32(128)) * Int32(4)
                values = Uint32(0)
                if cutlass.const_expr(self.codec == 0):
                    address = tile + Int64(
                        16 + rr * Int32(self.columns // 2) + column // Int32(2)
                    )
                    packed = ld_global_nc_u16(get_ptr_as_int64(fixed, address)).to(
                        Uint32
                    )
                    # Spread four nibbles to bytes before adding the row base.
                    # base <= 240 prevents carries between the four byte lanes.
                    values = (packed | (packed << Uint32(8))) & Uint32(0x00FF00FF)
                    values = (values | (values << Uint32(4))) & Uint32(0x0F0F0F0F)
                    values += base * Uint32(0x01010101)
                else:
                    selector = ld_global_nc_u8(
                        get_ptr_as_int64(
                            fixed,
                            tile
                            + Int64(
                                16 + rr * Int32(self.columns // 8) + column // Int32(8)
                            ),
                        )
                    ).to(Uint32)
                    mantissa_address = tile + Int64(
                        16
                        + 16 * (self.columns // 8)
                        + rr * Int32(3 * self.columns // 8)
                        + (column // Int32(8)) * Int32(3)
                    )
                    mantissa = (
                        ld_global_nc_u8(get_ptr_as_int64(fixed, mantissa_address)).to(
                            Uint32
                        )
                        | (
                            ld_global_nc_u8(
                                get_ptr_as_int64(fixed, mantissa_address + Int64(1))
                            ).to(Uint32)
                            << Uint32(8)
                        )
                        | (
                            ld_global_nc_u8(
                                get_ptr_as_int64(fixed, mantissa_address + Int64(2))
                            ).to(Uint32)
                            << Uint32(16)
                        )
                    )
                    for lane in cutlass.range_constexpr(4):
                        cc = Uint32(column % Int32(8) + Int32(lane))
                        high = base + ((selector >> cc) & Uint32(1))
                        value = (high << Uint32(3)) | (
                            (mantissa >> (cc * Uint32(3))) & Uint32(7)
                        )
                        values |= value << Uint32(8 * lane)
                output32[output_start + Int64(word)] = values
                word += Int32(256)
        cute.arch.sync_threads()
        partition = Int64(expert) * Int64(self.tasks + 1) + Int64(task)
        entry = ld_global_nc_u64(get_ptr_as_int64(offsets, partition)).to(
            Int64
        ) + Int64(tid)
        end = ld_global_nc_u64(get_ptr_as_int64(offsets, partition + Int64(1))).to(
            Int64
        )
        while entry < end:
            if cutlass.const_expr(self.codec == 2):
                exception_address = entry * Int64(3)
                exception_packed = (
                    ld_global_nc_u8(get_ptr_as_int64(exceptions, exception_address)).to(
                        Uint32
                    )
                    | (
                        ld_global_nc_u8(
                            get_ptr_as_int64(exceptions, exception_address + Int64(1))
                        ).to(Uint32)
                        << Uint32(8)
                    )
                    | (
                        ld_global_nc_u8(
                            get_ptr_as_int64(exceptions, exception_address + Int64(2))
                        ).to(Uint32)
                        << Uint32(16)
                    )
                )
                position = exception_packed & Uint32((1 << 19) - 1)
                exception_value = exception_packed >> Uint32(19)
            else:
                exception_packed = ld_global_nc_u32(
                    get_ptr_as_int64(exceptions, entry * Int64(4))
                )
                position = exception_packed & Uint32(0xFFFFFF)
                exception_value = exception_packed >> Uint32(24)
            exception_row = Int32(position // Uint32(self.columns))
            exception_column = Int32(position % Uint32(self.columns))
            exception_destination = Int64(expert) * Int64(
                self.rows * self.columns
            ) + Int64(self.output_offset(exception_row, exception_column))
            if cutlass.const_expr(self.codec != 0):
                exception_value = (exception_value << Uint32(3)) | (
                    output[exception_destination].to(Uint32) & Uint32(7)
                )
            if cutlass.const_expr(self.layout == 1):
                output[exception_destination] = ld_global_nc_u8(
                    get_ptr_as_int64(lut, exception_value.to(Int64))
                )
            else:
                output[exception_destination] = exception_value.to(cutlass.Uint8)
            entry += Int64(256)


@dsl_user_op
def _cta_any(predicate: Boolean, threads: int, *, loc=None, ip=None) -> Boolean:
    result = Int32(
        nvvm.barrier_cta_red(
            predicate.ir_value(loc=loc, ip=ip),
            Int32(0).ir_value(loc=loc, ip=ip),
            nvvm.BarrierReduxKind.OR,
            thread_count=Int32(threads).ir_value(loc=loc, ip=ip),
            aligned=True,
            results=[T.i32()],
            loc=loc,
            ip=ip,
        )
    )
    return result != Int32(0)


_MODE2_BALLOT_MIN_CTAS = 1536


def _mode2_ballot_grid_y(experts: int, route_count: int | None = None) -> int:
    """Select the strided CTA grid_y dimension for ballot-compacted CSF mode=2.

    Returns ``experts`` when ``route_count`` is omitted or exceeds the
    sparse-activation breakeven, allowing ``_Pair.__call__`` to bypass ballot
    compaction and launch the direct 1D full-expert grid.
    """
    if route_count is None or experts <= 1:
        return max(1, experts)
    if experts <= 128:
        if route_count <= experts // 2:
            return max(1, experts // 8)
        if route_count <= experts:
            return max(1, experts // 4)
        return experts
    if route_count <= experts // 6:
        return max(1, experts // 24)
    if route_count <= experts // 4:
        return max(1, experts // 12)
    return experts


class _Pair:
    def __init__(
        self,
        first,
        second,
        indexed=False,
        fuse_tasks=False,
        packed_routes=None,
        mapped=False,
        plane_select=0,
    ):
        if plane_select not in (0, 1, 2):
            raise ValueError("plane_select must be 0, 1, or 2")
        if plane_select != 0 and packed_routes is not None:
            raise ValueError("Split-plane CSF expansion does not support packed routes")
        self.plane_select = int(plane_select)
        self.fuse_tasks = fuse_tasks
        self.mapped = mapped
        if mapped and packed_routes is not None:
            raise ValueError("Mapped CSF expansion uses standalone route packing")
        self.packed_routes = None
        if packed_routes is not None:
            from b12x._lib.quant.csf_route_pack import CsfRoutePack

            self.packed_routes = CsfRoutePack(packed_routes)
        plane = _Plane
        if indexed:
            from b12x._lib.quant.nvfp4_csf_indexed import IndexedNvfp4Plane

            plane = IndexedNvfp4Plane
        from b12x._lib.quant.nvfp4_csf_packed import PackedStoragePlane
        from b12x._lib.quant.csf_blocks import (
            CompactBlockStoragePlane,
            Nvfp4BlockStoragePlane,
        )

        readers = {
            2: PackedStoragePlane,
            3: Nvfp4BlockStoragePlane,
            4: CompactBlockStoragePlane,
            5: CompactBlockStoragePlane,
            6: CompactBlockStoragePlane,
            7: CompactBlockStoragePlane,
            8: CompactBlockStoragePlane,
            9: CompactBlockStoragePlane,
        }
        self.first = readers.get(first[3], plane)(first)
        self.second = readers.get(second[3], plane)(second)
        self.tasks_per_slot = (
            self.first.tasks
            if self.plane_select == 1
            else self.second.tasks
            if self.plane_select == 2
            else self.first.tasks + self.second.tasks
        )
        self.compact_pair = isinstance(
            self.first, CompactBlockStoragePlane
        ) and isinstance(self.second, CompactBlockStoragePlane)
        self.shared_words = 0
        if self.compact_pair:
            self.shared_words = max(
                self.first.groups_per_task * 128 if self.first.shared_exceptions else 0,
                self.second.groups_per_task * 128
                if self.second.shared_exceptions
                else 0,
                2 * self.packed_routes.rounded if self.packed_routes is not None else 0,
            )
        self.threads = max(
            getattr(self.first, "threads", 256), getattr(self.second, "threads", 256)
        )
        self.tasks_per_expert = self.first.tasks + self.second.tasks
        self.ballot_experts = int(first[6]) if self.compact_pair else 0
        self.ballot_min_grid_y = (
            (
                (_MODE2_BALLOT_MIN_CTAS + self.tasks_per_expert - 1)
                // self.tasks_per_expert
            )
            if self.compact_pair and self.tasks_per_expert > 0
            else 1
        )
        self.ballot_mode2 = (
            self.compact_pair
            and self.plane_select == 0
            and not self.fuse_tasks
            and not self.mapped
            and self.packed_routes is None
            and int(first[6]) == int(second[6])
            and 2 <= self.ballot_experts <= 1024
            and max(self.first.groups_per_task, self.second.groups_per_task) <= 16
            and self.ballot_min_grid_y < self.ballot_experts
        )
        self.ballot_words = (self.ballot_experts + 31) // 32 if self.ballot_mode2 else 0
        self.ballot_default_grid_y = (
            _mode2_ballot_grid_y(self.ballot_experts) if self.ballot_mode2 else 1
        )
        if (
            self.packed_routes is not None
            and self.packed_routes.rounded > 2 * self.threads
        ):
            raise ValueError(
                "Packed CSF route capacity exceeds twice the decoder CTA thread count"
            )

    @cute.jit
    def __call__(
        self,
        f13: cute.Pointer,
        e13: cute.Pointer,
        p13: cute.Pointer,
        o13: cute.Pointer,
        lut13: cute.Pointer,
        f2: cute.Pointer,
        e2: cute.Pointer,
        p2: cute.Pointer,
        o2: cute.Pointer,
        lut2: cute.Pointer,
        ids_ptr: cute.Pointer,
        map_ptr: cute.Pointer,
        route_experts: Int32,
        experts: Int32,
        bytes13: Int64,
        bytes2: Int64,
        capacity: Int32,
        mode: Int32,
        barrier_count_ptr: cute.Pointer,
        barrier_epoch_ptr: cute.Pointer,
        barrier_slots: Int32,
        counts_ptr: cute.Pointer,
        task_expert_ptr: cute.Pointer,
        task_begin_ptr: cute.Pointer,
        task_slots: Int32,
        task_block_m: Int32,
        packed_indices_ptr: cute.Pointer,
        packed_experts_ptr: cute.Pointer,
        packed_count_ptr: cute.Pointer,
        cta_cap: Int32,
        mode2_grid_y: Int32,
        stream: cuda.CUstream,
    ):
        first = self.first.tensors(f13, e13, p13, o13, lut13, experts, bytes13)
        second = self.second.tensors(f2, e2, p2, o2, lut2, experts, bytes2)
        ids = cute.make_tensor(ids_ptr, cute.make_layout((capacity,)))
        barrier_count = cute.make_tensor(
            barrier_count_ptr, cute.make_layout((barrier_slots,))
        )
        barrier_epoch = cute.make_tensor(
            barrier_epoch_ptr, cute.make_layout((barrier_slots,))
        )
        total_blocks = capacity * Int32(self.tasks_per_slot) + Int32(
            self.packed_routes is not None
        )
        grid_x = total_blocks
        grid_y = Int32(1)
        if cta_cap > Int32(0) and total_blocks > cta_cap:
            grid_x = cta_cap
        if cutlass.const_expr(self.ballot_mode2):
            if mode == Int32(2) and cta_cap == Int32(0):
                requested_gy = Int32(self.ballot_default_grid_y)
                if mode2_grid_y > Int32(0):
                    requested_gy = mode2_grid_y
                requested_gy = cutlass.max(requested_gy, Int32(self.ballot_min_grid_y))
                if requested_gy < experts:
                    grid_x = Int32(self.tasks_per_slot)
                    grid_y = requested_gy
                    total_blocks = Int32(0)
        self.kernel(
            first,
            second,
            ids,
            cute.make_tensor(map_ptr, cute.make_layout((route_experts,))),
            route_experts,
            experts,
            capacity,
            mode,
            barrier_count,
            barrier_epoch,
            barrier_slots,
            cute.make_tensor(counts_ptr, cute.make_layout((experts,))),
            cute.make_tensor(task_expert_ptr, cute.make_layout((task_slots,))),
            cute.make_tensor(task_begin_ptr, cute.make_layout((task_slots,))),
            task_block_m,
            packed_indices_ptr,
            packed_experts_ptr,
            packed_count_ptr,
            total_blocks,
        ).launch(
            grid=(
                grid_x,
                grid_y,
                1,
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        first,
        second,
        ids,
        mapping,
        route_experts: Int32,
        experts: Int32,
        capacity: Int32,
        mode: Int32,
        barrier_count,
        barrier_epoch,
        barrier_slots: Int32,
        counts,
        task_expert,
        task_begin,
        task_block_m: Int32,
        packed_indices_ptr: cute.Pointer,
        packed_experts_ptr: cute.Pointer,
        packed_count_ptr: cute.Pointer,
        total_blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block_id, by, _ = cute.arch.block_idx()
        grid_dim_x, grid_y, _ = cute.arch.grid_dim()
        shared = None
        ballot_smem = None
        if cutlass.const_expr(self.shared_words > 0 or self.ballot_mode2):
            smem = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(self.shared_words > 0):
                shared = smem.allocate_tensor(
                    Uint32, cute.make_layout(self.shared_words), byte_alignment=16
                )
            if cutlass.const_expr(self.ballot_mode2):
                ballot_smem = smem.allocate_tensor(
                    Int32,
                    cute.make_layout(self.ballot_experts + 1),
                    byte_alignment=16,
                )
        if cutlass.const_expr(self.ballot_mode2):
            is_ballot = Boolean(False)
            if mode == Int32(2) and total_blocks == Int32(0):
                is_ballot = Boolean(True)
        else:
            is_ballot = False
        if cutlass.const_expr(self.ballot_mode2):
            if is_ballot:
                # Ballot-compacted mode=2: grid = (tasks_per_slot, grid_y, 1).
                # Block (0, 0) folds the MoE barrier resets even when zero experts
                # are active.
                if Int32(block_id) == Int32(0) and Int32(by) == Int32(0):
                    slot_to_reset = Int32(tid)
                    while slot_to_reset < barrier_slots:
                        barrier_count[slot_to_reset] = Int32(0)
                        barrier_epoch[slot_to_reset] = Int32(0)
                        slot_to_reset += Int32(self.threads)
                # Warp 0 compacts active expert indices from ids[0..experts-1]
                # into shared memory without serial host/device prefix scans.
                if Int32(tid) < Int32(32):
                    lane = Int32(tid)
                    n_act = Int32(0)
                    for word in cutlass.range_constexpr(self.ballot_words):
                        e_id = Int32(word * 32) + lane
                        is_on = Boolean(False)
                        if e_id < experts:
                            if cutlass.const_expr(ids.element_type == cutlass.Int64):
                                is_on = ids[e_id] > Int64(0)
                            else:
                                is_on = ids[e_id] > Int32(0)
                        mask = cute.arch.vote_ballot_sync(is_on)
                        below = mask & ((Uint32(1) << lane.to(Uint32)) - Uint32(1))
                        if is_on:
                            pos = n_act + cute.arch.popc(below).to(Int32)
                            ballot_smem[pos] = e_id
                        n_act += cute.arch.popc(mask).to(Int32)
                    if lane == Int32(0):
                        ballot_smem[Int32(self.ballot_experts)] = n_act
                cute.arch.sync_threads()
                total_active = ballot_smem[Int32(self.ballot_experts)]
                gy = Int32(grid_y)
                cur_slot = Int32(by)
                task = Int32(block_id)
                if task < Int32(self.first.tasks):
                    while cur_slot < total_active:
                        expert = ballot_smem[cur_slot]
                        self.first.decode(first, expert, task, Int32(tid), shared)
                        cur_slot += gy
                else:
                    second_task = task - Int32(self.first.tasks)
                    while cur_slot < total_active:
                        expert = ballot_smem[cur_slot]
                        self.second.decode(
                            second, expert, second_task, Int32(tid), shared
                        )
                        cur_slot += gy
        if not is_ballot:
            block = Int32(block_id)
            stride = Int32(grid_dim_x)
            while block < total_blocks:
                scale_block = block
                if cutlass.const_expr(self.packed_routes is not None):
                    scale_block -= Int32(1)
                    if block == Int32(0):
                        if capacity == Int32(0):
                            slot_to_reset = Int32(tid)
                            while slot_to_reset < barrier_slots:
                                barrier_count[slot_to_reset] = Int32(0)
                                barrier_epoch[slot_to_reset] = Int32(0)
                                slot_to_reset += Int32(self.threads)
                        self.packed_routes.run(
                            ids,
                            cute.make_tensor(
                                packed_indices_ptr,
                                cute.make_layout(self.packed_routes.slots),
                            ),
                            cute.make_tensor(
                                packed_experts_ptr,
                                cute.make_layout(self.packed_routes.blocks),
                            ),
                            cute.make_tensor(packed_count_ptr, cute.make_layout(1)),
                            capacity,
                            experts,
                            Int32(tid),
                            self.threads,
                            shared,
                        )
                if scale_block >= Int32(0):
                    # The following MoE launch observes both resets through stream order.
                    # This folds its two fill launches into the scale expansion.
                    if scale_block == Int32(0):
                        slot_to_reset = Int32(tid)
                        while slot_to_reset < barrier_slots:
                            barrier_count[slot_to_reset] = Int32(0)
                            barrier_epoch[slot_to_reset] = Int32(0)
                            slot_to_reset += Int32(self.threads)
                    slot = scale_block // Int32(self.tasks_per_slot)
                    task = scale_block % Int32(self.tasks_per_slot)
                    expert = slot
                    # mode 0: potentially repeated routes; mode 1: unique IDs;
                    # mode 2: expert counts; mode 3: every expert, no route read.
                    if mode != Int32(3):
                        raw = ids[slot].to(Int64)
                        if mode == Int32(2):
                            if raw <= Int64(0):
                                expert = Int32(-1)
                        else:
                            if cutlass.const_expr(self.mapped):
                                raw = mapped_expert_id(
                                    raw, mapping, route_experts, experts
                                )
                            expert = Int32(-1)
                            if raw >= Int64(0) and raw < Int64(experts):
                                expert = raw.to(Int32)
                            if expert >= Int32(0) and (mode == Int32(0) or self.mapped):
                                duplicate = Boolean(False)
                                if cutlass.const_expr(self.packed_routes is not None):
                                    # Fused route capacity fits in <= 2 passes of the CTA threads.
                                    prior = Int32(tid)
                                    while prior < slot:
                                        duplicate = duplicate | (
                                            ids[prior].to(Int64) == raw
                                        )
                                        prior += Int32(self.threads)
                                else:
                                    prior = Int32(tid)
                                    while prior < slot:
                                        previous = ids[prior].to(Int64)
                                        if cutlass.const_expr(self.mapped):
                                            previous = mapped_expert_id(
                                                previous,
                                                mapping,
                                                route_experts,
                                                experts,
                                            )
                                        duplicate = duplicate | (previous == raw)
                                        prior += Int32(self.threads)
                                # Every thread participates when this slot maps to a local expert.
                                if _cta_any(duplicate, self.threads):
                                    expert = Int32(-1)
                    if expert >= Int32(0) and expert < experts:
                        if cutlass.const_expr(self.fuse_tasks):
                            if task == Int32(0) and Int32(tid) < Int32(32):
                                previous = Int32(tid)
                                prefix = Int32(0)
                                while previous < expert:
                                    count = counts[previous]
                                    prefix += (
                                        count + task_block_m - Int32(1)
                                    ) // task_block_m
                                    previous += Int32(32)
                                prefix = cute.arch.warp_reduction_sum(prefix)
                                tiles = (
                                    counts[expert] + task_block_m - Int32(1)
                                ) // task_block_m
                                tile = Int32(tid)
                                while tile < tiles:
                                    task_expert[prefix + tile] = expert
                                    task_begin[prefix + tile] = tile * task_block_m
                                    tile += Int32(32)
                        if cutlass.const_expr(self.plane_select == 1):
                            if cutlass.const_expr(self.compact_pair):
                                self.first.decode(
                                    first, expert, task, Int32(tid), shared
                                )
                            else:
                                self.first.decode(first, expert, task, Int32(tid))
                        elif cutlass.const_expr(self.plane_select == 2):
                            if cutlass.const_expr(self.compact_pair):
                                self.second.decode(
                                    second, expert, task, Int32(tid), shared
                                )
                            else:
                                self.second.decode(second, expert, task, Int32(tid))
                        elif cutlass.const_expr(self.compact_pair):
                            # Each CTA executes exactly one plane or route-metadata branch.
                            if task < Int32(self.first.tasks):
                                self.first.decode(
                                    first, expert, task, Int32(tid), shared
                                )
                            else:
                                self.second.decode(
                                    second,
                                    expert,
                                    task - Int32(self.first.tasks),
                                    Int32(tid),
                                    shared,
                                )
                        else:
                            if task < Int32(self.first.tasks):
                                self.first.decode(first, expert, task, Int32(tid))
                            else:
                                self.second.decode(
                                    second,
                                    expert,
                                    task - Int32(self.first.tasks),
                                    Int32(tid),
                                )
                block += stride
                if block < total_blocks:
                    cute.arch.sync_threads()


@program_cache
def compile_nvfp4_csf_pair(
    first,
    second,
    ids64=False,
    indexed=False,
    fuse_tasks=False,
    packed_routes=None,
    mapped=False,
    plane_select=0,
):
    launch = _Pair(
        first,
        second,
        indexed,
        fuse_tasks,
        packed_routes,
        mapped,
        plane_select=plane_select,
    )
    key = (
        first,
        second,
        bool(ids64),
        bool(indexed),
        bool(fuse_tasks),
        packed_routes,
        bool(mapped),
        *(("plane_select", int(plane_select)) if plane_select else ()),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    plane = (
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int64, 8, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    return b12x_compile(
        launch,
        *plane,
        *plane,
        make_ptr(
            cutlass.Int64 if ids64 else cutlass.Int32,
            8 if ids64 else 4,
            cute.AddressSpace.gmem,
            assumed_align=8 if ids64 else 4,
        ),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        1,
        1,
        1,
        1,
        0,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        1,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        0,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("quant.nvfp4_csf_pair", 16, key),
    )


def _matches_scale_output(plane, output):
    if plane.geometry[3] in range(4, 10):
        return (
            output.dtype
            in (torch.uint8, torch.int32, torch.float8_e4m3fn, torch.float8_e8m0fnu)
            and output.ndim >= 1
            and output.shape[0] == plane.num_experts
            and output.numel() * output.element_size()
            == plane.num_experts * plane.rows * plane.columns
        )
    expected = (
        (plane.num_experts, plane.columns, plane.rows)
        if plane.layout
        else (plane.num_experts, plane.rows, plane.columns)
    )
    return (
        output.dtype in (torch.uint8, torch.float8_e4m3fn)
        and tuple(output.shape) == expected
    )


def decode_nvfp4_csf_pair(
    first,
    second,
    ids,
    out13,
    out2,
    *,
    mode=0,
    program=None,
    barriers=None,
    indexed_scales=None,
    task_metadata=None,
    task_block_m=0,
    packed_routes=None,
    expert_map=None,
    plane_select=0,
    cta_cap: int | None = None,
    mode2_grid_y=0,
):
    """Launch the precompiled pair into caller-owned native NVFP4 scale grids.

    Optional task metadata contains counts, expert indices, and row starts. The
    caller clears expert indices to -1 and provides capacity for the sum of
    ceil(count / task_block_m) across experts; inactive row starts are untouched.
    Optional ``cta_cap`` caps the launched CTA count using a persistent
    grid-stride loop (0 or None keeps the uncapped one-task-per-CTA grid).
    """
    if cta_cap is not None and (isinstance(cta_cap, bool) or int(cta_cap) < 0):
        raise ValueError("NVFP4-CSF cta_cap must be a non-negative integer or None")
    resolved_cta_cap = 0 if cta_cap is None else int(cta_cap)
    if plane_select not in (0, 1, 2):
        raise ValueError("NVFP4-CSF plane_select must be 0, 1, or 2")
    if first.num_experts != second.num_experts or mode not in (0, 1, 2, 3):
        raise ValueError("NVFP4-CSF expert counts or routing mode disagree")
    if expert_map is not None and (
        expert_map.dtype != torch.int32
        or expert_map.device != first.fixed.device
        or expert_map.ndim != 1
        or not expert_map.is_contiguous()
        or packed_routes is not None
        or mode not in (0, 1)
    ):
        raise ValueError(
            "Mapped CSF expansion requires direct routes and a contiguous CUDA int32 map"
        )
    if (
        ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
        or ids.device != first.fixed.device
    ):
        raise ValueError("NVFP4-CSF routes must be contiguous CUDA int32/int64")
    for batch, out in ((first, out13), (second, out2)):
        if (
            not _matches_scale_output(batch, out)
            or not out.is_contiguous()
            or out.device != batch.fixed.device
        ):
            raise ValueError("NVFP4-CSF output must match the native scale geometry")
    if first.fixed.device != second.fixed.device:
        raise ValueError("NVFP4-CSF projections must be on one CUDA device")
    if (
        plane_select == 0
        and out13.data_ptr() < out2.data_ptr() + out2.numel() * out2.element_size()
        and out2.data_ptr() < out13.data_ptr() + out13.numel() * out13.element_size()
    ):
        raise ValueError("NVFP4-CSF output buffers must not overlap")
    capacity = first.num_experts if mode == 3 else ids.numel()
    if mode == 2 and capacity != first.num_experts:
        raise ValueError("NVFP4-CSF count routing requires one count per expert")
    if not capacity and packed_routes is None:
        if barriers is not None or task_metadata is not None:
            raise ValueError("Fused decoder writes require a nonempty decoder grid")
        return
    if barriers is not None and (
        len(barriers) != 2
        or barriers[0].numel() != barriers[1].numel()
        or any(
            t.dtype != torch.int32
            or t.numel() == 0
            or t.device != first.fixed.device
            or not t.is_contiguous()
            for t in barriers
        )
    ):
        raise ValueError(
            "Fused barrier reset requires two equally sized CUDA int32 arrays"
        )
    if task_metadata is not None and (
        len(task_metadata) != 3
        or task_block_m <= 0
        or task_metadata[0].shape != (first.num_experts,)
        or task_metadata[1].shape != task_metadata[2].shape
        or task_metadata[1].ndim != 1
        or any(
            t.dtype != torch.int32
            or not t.numel()
            or t.device != first.fixed.device
            or not t.is_contiguous()
            for t in task_metadata
        )
    ):
        raise ValueError(
            "Fused task metadata requires counts and two CUDA int32 vectors"
        )
    if packed_routes is not None and (
        mode != 0
        or program is None
        or len(packed_routes) != 3
        or packed_routes[2].numel() != 1
        or any(
            tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.device != first.fixed.device
            for tensor in packed_routes
        )
    ):
        raise ValueError(
            "Packed CSF routes require a prepared direct-route program and three CUDA int32 buffers"
        )
    if program is None:
        program = compile_nvfp4_csf_pair(
            first.geometry,
            second.geometry,
            ids.dtype == torch.int64,
            indexed_scales is not None,
            task_metadata is not None,
            mapped=expert_map is not None,
            plane_select=plane_select,
        )

    sources = []
    for index, batch in enumerate((first, second)):
        sources.extend(
            (
                batch.fixed
                if indexed_scales is None
                else indexed_scales[index].storage,
                batch.exceptions,
                batch.task_offsets,
                batch.fixed if batch.value_lut is None else batch.value_lut,
            )
        )
    handle = id(program)
    _LAUNCH_PROGRAMS[handle] = program
    _decode_pair_op(
        sources,
        ids,
        expert_map,
        out13,
        out2,
        None if barriers is None else barriers[0],
        None if barriers is None else barriers[1],
        None if task_metadata is None else task_metadata[0],
        None if task_metadata is None else task_metadata[1],
        None if task_metadata is None else task_metadata[2],
        task_block_m,
        None if packed_routes is None else packed_routes[0],
        None if packed_routes is None else packed_routes[1],
        None if packed_routes is None else packed_routes[2],
        first.num_experts,
        capacity,
        mode,
        handle,
        resolved_cta_cap,
        int(mode2_grid_y),
    )


@torch.library.custom_op(
    "b12x::nvfp4_csf_pair",
    mutates_args=(
        "out13",
        "out2",
        "barrier_count",
        "barrier_epoch",
        "task_expert",
        "task_begin",
        "packed_indices",
        "packed_experts",
        "packed_count",
    ),
)
def _decode_pair_op(
    sources: list[torch.Tensor],
    ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    out13: torch.Tensor,
    out2: torch.Tensor,
    barrier_count: torch.Tensor | None,
    barrier_epoch: torch.Tensor | None,
    counts: torch.Tensor | None,
    task_expert: torch.Tensor | None,
    task_begin: torch.Tensor | None,
    task_block_m: int,
    packed_indices: torch.Tensor | None,
    packed_experts: torch.Tensor | None,
    packed_count: torch.Tensor | None,
    num_experts: int,
    capacity: int,
    routing_mode: int,
    program_handle: int,
    cta_cap: int = 0,
    mode2_grid_y: int = 0,
) -> None:
    program = _LAUNCH_PROGRAMS[program_handle]

    def device_ptr(t, dtype, align):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    args = []
    for index, out in enumerate((out13, out2)):
        fixed, exceptions, task_offsets, value_lut = sources[
            index * 4 : (index + 1) * 4
        ]
        args.extend(
            (
                device_ptr(
                    fixed,
                    cutlass.Uint8,
                    16,
                ),
                device_ptr(exceptions, cutlass.Uint8, 16),
                device_ptr(task_offsets, cutlass.Int64, 8),
                device_ptr(out, cutlass.Uint8, 16),
                device_ptr(
                    value_lut,
                    cutlass.Uint8,
                    16,
                ),
            )
        )
    program(
        *args,
        device_ptr(
            ids,
            cutlass.Int64 if ids.dtype == torch.int64 else cutlass.Int32,
            8 if ids.dtype == torch.int64 else 4,
        ),
        device_ptr(sources[2] if expert_map is None else expert_map, cutlass.Int32, 4),
        0 if expert_map is None else expert_map.numel(),
        num_experts,
        sources[1].numel(),
        sources[5].numel(),
        capacity,
        routing_mode,
        device_ptr(
            sources[2] if barrier_count is None else barrier_count, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if barrier_epoch is None else barrier_epoch, cutlass.Int32, 4
        ),
        0 if barrier_count is None else barrier_count.numel(),
        device_ptr(sources[2] if counts is None else counts, cutlass.Int32, 4),
        device_ptr(
            sources[2] if task_expert is None else task_expert, cutlass.Int32, 4
        ),
        device_ptr(sources[2] if task_begin is None else task_begin, cutlass.Int32, 4),
        0 if task_expert is None else task_expert.numel(),
        task_block_m,
        device_ptr(
            sources[2] if packed_indices is None else packed_indices, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if packed_experts is None else packed_experts, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if packed_count is None else packed_count, cutlass.Int32, 4
        ),
        int(cta_cap),
        int(mode2_grid_y),
        current_cuda_stream(),
    )


@_decode_pair_op.register_fake
def _decode_pair_fake(
    sources,
    ids,
    expert_map,
    out13,
    out2,
    barrier_count,
    barrier_epoch,
    counts,
    task_expert,
    task_begin,
    task_block_m,
    packed_indices,
    packed_experts,
    packed_count,
    num_experts,
    capacity,
    routing_mode,
    program_handle,
    cta_cap: int = 0,
    mode2_grid_y: int = 0,
) -> None:
    pass


@dataclass(frozen=True)
class Nvfp4CsfDecoder:
    """Compressed expert planes and retained int32/int64 routing programs."""

    first: Nvfp4CsfBatch
    second: Nvfp4CsfBatch
    programs: tuple
    routing_programs: tuple
    active: torch.Tensor
    indexed_scales: tuple | None = None
    indexed_programs: tuple | None = None
    bitmap_routes: bool = False
    direct_routes: bool = False
    packed_route_geometry: tuple | None = None
    packed_route_programs: tuple | None = None
    mapped_programs: tuple | None = None
    mapped_routing_programs: tuple | None = None
    mapped_indexed_programs: tuple | None = None
    plane1_programs: tuple | None = None
    plane2_programs: tuple | None = None
    mapped_plane1_programs: tuple | None = None
    mapped_plane2_programs: tuple | None = None

    @classmethod
    def prepare(cls, first, second, out13, out2, *, indexed_scales=None):
        from b12x._lib.quant.csf_routing import compile_csf_active_experts

        for plane, output in ((first, out13), (second, out2)):
            plane.validate()
            if (
                not _matches_scale_output(plane, output)
                or output.device != plane.fixed.device
                or not output.is_contiguous()
            ):
                raise ValueError(
                    "NVFP4-CSF scratch must match native E4M3 scale storage"
                )
        if first.num_experts != second.num_experts:
            raise ValueError("NVFP4-CSF projections must have equal expert counts")
        if first.fixed.device != second.fixed.device:
            raise ValueError("NVFP4-CSF projections must be on one CUDA device")
        if (
            out13.data_ptr() < out2.data_ptr() + out2.numel() * out2.element_size()
            and out2.data_ptr()
            < out13.data_ptr() + out13.numel() * out13.element_size()
        ):
            raise ValueError("NVFP4-CSF output buffers must not overlap")
        programs = tuple(
            compile_nvfp4_csf_pair(first.geometry, second.geometry, ids64)
            for ids64 in (False, True)
        )
        return cls(
            first,
            second,
            programs,
            tuple(
                compile_csf_active_experts(
                    ids64, first.num_experts if first.geometry[3] in range(4, 10) else 0
                )
                for ids64 in (False, True)
            ),
            allocate_constant(
                (first.num_experts,), dtype=torch.int32, device=first.fixed.device
            ),
            indexed_scales=indexed_scales,
            bitmap_routes=first.geometry[3] in range(4, 10),
            indexed_programs=(
                tuple(
                    compile_nvfp4_csf_pair(first.geometry, second.geometry, ids64, True)
                    for ids64 in (False, True)
                )
                if indexed_scales is not None
                else None
            ),
            mapped_programs=tuple(
                compile_nvfp4_csf_pair(
                    first.geometry, second.geometry, ids64, mapped=True
                )
                for ids64 in (False, True)
            ),
            mapped_routing_programs=tuple(
                compile_csf_active_experts(
                    ids64,
                    first.num_experts if first.geometry[3] in range(4, 10) else 0,
                    mapped=True,
                )
                for ids64 in (False, True)
            ),
            mapped_indexed_programs=(
                tuple(
                    compile_nvfp4_csf_pair(
                        first.geometry, second.geometry, ids64, True, mapped=True
                    )
                    for ids64 in (False, True)
                )
                if indexed_scales is not None
                else None
            ),
            plane1_programs=tuple(
                compile_nvfp4_csf_pair(
                    first.geometry, second.geometry, ids64, plane_select=1
                )
                for ids64 in (False, True)
            ),
        )

    def decode_all(
        self,
        out13,
        out2,
        *,
        plane_select: int = 0,
        active=None,
        cta_cap: int | None = None,
    ):
        """Expand every expert on the current stream, as long prefills do."""
        if plane_select not in (0, 1, 2):
            raise ValueError("NVFP4-CSF plane_select must be 0, 1, or 2")
        programs = (
            self.plane1_programs
            if plane_select == 1
            else self.plane2_programs
            if plane_select == 2
            else self.programs
        )
        if plane_select in (1, 2) and programs is None:
            raise ValueError(
                f"NVFP4-CSF split-plane decode (plane_select={plane_select}) requires "
                f"prepared plane{plane_select}_programs"
            )
        ids = self.active if active is None else active
        decode_nvfp4_csf_pair(
            self.first,
            self.second,
            ids,
            out13,
            out2,
            mode=3,
            program=None if programs is None else programs[0],
            plane_select=plane_select,
            cta_cap=cta_cap,
        )

    def decode(
        self,
        ids,
        out13,
        out2,
        *,
        barriers=None,
        packed_routes=None,
        expert_map=None,
        plane_select=0,
        reuse_active=False,
    ):
        from b12x._lib.quant.csf_routing import mark_active_experts

        if plane_select not in (0, 1, 2):
            raise ValueError("NVFP4-CSF plane_select must be 0, 1, or 2")
        if packed_routes is not None:
            if plane_select != 0:
                raise ValueError(
                    "Split-plane CSF decode does not support packed routes"
                )
            geometry = self.packed_route_geometry
            if (
                geometry is None
                or self.packed_route_programs is None
                or ids.numel() > geometry[0]
                or len(packed_routes) != 3
                or packed_routes[0].numel() < geometry[2]
                or packed_routes[1].numel() < geometry[3]
                or expert_map is not None
            ):
                raise ValueError("Packed CSF routes exceed their prepared geometry")
            decode_nvfp4_csf_pair(
                self.first,
                self.second,
                ids,
                out13,
                out2,
                program=self.packed_route_programs[int(ids.dtype == torch.int64)],
                barriers=barriers,
                packed_routes=packed_routes,
            )
            return
        # Build presence once for batch decode. Repeated token routes do not
        # imply that every expert is active. Long prefills bound the scan work
        # by expanding the complete, statically sized expert set instead.
        mode = 0
        mode2_grid_y = 0
        if ids.numel() >= 16 * self.first.num_experts:
            mode = 3
            expert_map = None
        elif ids.numel() >= 64 and not self.direct_routes:
            route_count = ids.numel()
            if not reuse_active:
                routing = (
                    self.routing_programs
                    if expert_map is None
                    else self.mapped_routing_programs
                )
                mark_active_experts(
                    ids, self.active, routing[int(ids.dtype == torch.int64)], expert_map
                )
            ids, mode = self.active, 2
            mode2_grid_y = _mode2_ballot_grid_y(self.first.num_experts, route_count)
            expert_map = None
        # Short route lists retain direct duplicate checks. Equal-size spans
        # avoid assigning a large gate/up slab and a small down slab the same
        # CTA budget. Presence and full-expert expansion retain their slab grid.
        if plane_select == 1:
            indexed = False
            programs = (
                self.plane1_programs
                if expert_map is None
                else self.mapped_plane1_programs
            )
        elif plane_select == 2:
            indexed = False
            programs = (
                self.plane2_programs
                if expert_map is None
                else self.mapped_plane2_programs
            )
        else:
            indexed = self.indexed_programs is not None and mode == 0
            if expert_map is None:
                programs = self.indexed_programs if indexed else self.programs
            else:
                programs = (
                    self.mapped_indexed_programs if indexed else self.mapped_programs
                )
        if plane_select in (1, 2) and programs is None:
            kind = "mapped_" if expert_map is not None else ""
            raise ValueError(
                f"NVFP4-CSF split-plane decode (plane_select={plane_select}) requires "
                f"prepared {kind}plane{plane_select}_programs"
            )
        decode_nvfp4_csf_pair(
            self.first,
            self.second,
            ids,
            out13,
            out2,
            mode=mode,
            program=(
                None if programs is None else programs[int(ids.dtype == torch.int64)]
            ),
            barriers=barriers,
            indexed_scales=self.indexed_scales if indexed else None,
            expert_map=expert_map,
            plane_select=plane_select,
            mode2_grid_y=mode2_grid_y,
        )
