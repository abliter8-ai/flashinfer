"""Request-grouped multi-query QSA compressed-key scoring for speculative verify.

Streams each request's compressed representative keys from global memory once
across up to ``max_group_queries`` (2, 4, or 8) verify queries belonging to the
same request, eliminating redundant GDDR7 compressed-key reads during
speculative verification while preserving exact per-query causal eligibility,
DCP striping, and weighted/unweighted score semantics.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    planning,
    program_keys,
    record_program,
)
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr

_GROUPED_CACHE: dict[tuple, object] = {}
register_program_cache(_GROUPED_CACHE)
_THREADS = 128
QSA_GROUPED_SCORE_MAX_QUERIES = (2, 4, 8)


def _validate_max_group_queries(max_group_queries: int) -> int:
    if (
        type(max_group_queries) is not int
        or max_group_queries not in QSA_GROUPED_SCORE_MAX_QUERIES
    ):
        raise ValueError(
            "QSA grouped scoring requires max_group_queries in "
            f"{QSA_GROUPED_SCORE_MAX_QUERIES}, got {max_group_queries!r}"
        )
    return max_group_queries


def build_request_query_groups(
    request_ids: torch.Tensor,
    *,
    max_group_queries: int = 8,
    fixed_capacity: bool = False,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition contiguous rows sharing a request ID into <= max_group_queries chunks.

    Returns ``(group_request_ids, group_row_starts, group_row_counts)`` as
    1D ``int32`` tensors on the same device as ``request_ids``. Rows with
    negative ``request_ids`` remain isolated single-row groups so inactive
    padding rows receive exact ``-inf`` scores and zero eligible counts.

    When ``fixed_capacity=True`` or ``out`` is provided, execution uses pure
    device tensor ops with zero D2H host syncs (CUDA-graph capture safe) and
    pads unused trailing group slots with ``request=-1, start=0, count=0``.
    """
    max_q = _validate_max_group_queries(max_group_queries)
    if request_ids.ndim != 1:
        raise ValueError(
            f"request_ids must be 1D, got shape {tuple(request_ids.shape)}"
        )
    if request_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"request_ids must be int32 or int64, got {request_ids.dtype}")
    rows = int(request_ids.shape[0])
    dev = request_ids.device

    if out is not None:
        if len(out) != 3:
            raise ValueError("out must be a 3-tuple of 1D int32 tensors")
        out_req, out_start, out_count = out
        for name, t in (
            ("group_request_ids", out_req),
            ("group_row_starts", out_start),
            ("group_row_counts", out_count),
        ):
            if t.ndim != 1 or t.dtype != torch.int32 or t.device != dev:
                raise ValueError(f"out {name} must be 1D int32 on device {dev}")
            if int(t.shape[0]) < rows:
                raise ValueError(f"out {name} length {int(t.shape[0])} < rows ({rows})")
        if not (out_req.shape == out_start.shape == out_count.shape):
            raise ValueError("out tensors must have matching shapes")
    else:
        if rows == 0:
            empty = torch.empty((0,), dtype=torch.int32, device=dev)
            return empty, empty.clone(), empty.clone()
        out_req = torch.empty((rows,), dtype=torch.int32, device=dev)
        out_start = torch.empty((rows,), dtype=torch.int32, device=dev)
        out_count = torch.empty((rows,), dtype=torch.int32, device=dev)

    if rows == 0:
        out_req.fill_(-1)
        out_start.zero_()
        out_count.zero_()
        return out_req, out_start, out_count

    # Check negativity on raw int64/int32 BEFORE int32 narrowing (prevents -2**32 -> 0 wrap)
    # and snapshot req before zeroing/filling out buffers in case out aliases request_ids.
    neg = request_ids < 0
    req = torch.where(neg, -1, request_ids).to(dtype=torch.int32)
    out_req.fill_(-1)
    out_start.zero_()
    out_count.zero_()
    idx = torch.arange(rows, dtype=torch.int32, device=dev)
    run_start = torch.ones((rows,), dtype=torch.bool, device=dev)
    if rows > 1:
        run_start[1:] = neg[1:] | neg[:-1] | (req[1:] != req[:-1])

    start_marker = torch.where(run_start, idx, torch.zeros_like(idx))
    run_origin = torch.cummax(start_marker, dim=0).values
    offset_in_run = idx - run_origin
    is_group_start = run_start | ((offset_in_run % max_q) == 0)

    slot = torch.cumsum(is_group_start.to(torch.int32), dim=0) - 1
    slot_i64 = slot.to(torch.int64)
    ones = torch.ones((rows,), dtype=torch.int32, device=dev)
    out_count.scatter_add_(0, slot_i64, ones)
    out_req.scatter_(0, slot_i64, req)
    group_origin = torch.where(is_group_start, idx, torch.zeros_like(idx))
    g_start = torch.cummax(group_origin, dim=0).values
    out_start.scatter_(0, slot_i64, g_start)

    if fixed_capacity or out is not None:
        return out_req, out_start, out_count

    num_groups = int(slot[-1].item()) + 1
    return (
        out_req[:num_groups].contiguous(),
        out_start[:num_groups].contiguous(),
        out_count[:num_groups].contiguous(),
    )


@dsl_user_op
def _ld_global_cs_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Coherent 32-bit streaming global load (ld.global.cs.u32)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cs_bf16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent 16-bit streaming BF16 load widened to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; ld.global.cs.b16 b, [$1]; cvt.f32.bf16 $0, b; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cs_e4m3_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent 8-bit streaming E4M3FN load widened to FP32 via hardware cvt."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 r;\n"
            "  .reg .b16 p, h0, h1;\n"
            "  .reg .b32 h2;\n"
            "  ld.global.cs.u8 r, [$1];\n"
            "  cvt.u16.u32 p, r;\n"
            "  cvt.rn.f16x2.e4m3x2 h2, p;\n"
            "  mov.b32 {h0, h1}, h2;\n"
            "  cvt.f32.f16 $0, h0;\n"
            "}",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cs_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Coherent 16-bit streaming global load zero-extended to u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u16 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_e4m3x2_to_bf16x2(raw_u16: Uint32, *, loc=None, ip=None) -> Uint32:
    """Convert two packed E4M3FN bytes in the low 16 bits to packed BF16x2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(raw_u16).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b16 p, h0, h1, b0, b1;\n"
            "  .reg .b32 h2;\n"
            "  .reg .f32 f0, f1;\n"
            "  cvt.u16.u32 p, $1;\n"
            "  cvt.rn.f16x2.e4m3x2 h2, p;\n"
            "  mov.b32 {h0, h1}, h2;\n"
            "  cvt.f32.f16 f0, h0;\n"
            "  cvt.f32.f16 f1, h1;\n"
            "  cvt.rn.bf16.f32 b0, f0;\n"
            "  cvt.rn.bf16.f32 b1, f1;\n"
            "  mov.b32 $0, {b0, b1};\n"
            "}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _GroupedRepresentativeScoreKernel:
    """Multi-query compressed-key scorer sharing key reads across a request group."""

    def __init__(
        self,
        heads: int,
        dim: int,
        ratio: int,
        page_size: int,
        max_groups: int,
        budget: int,
        dcp_size: int,
        dcp_rank: int,
        cp_interleave: int,
        max_group_queries: int = 8,
        weighted: bool = False,
        fp8: bool = False,
        position_offset: int = 1,
        workers: int = 0,
        indices_only: bool = False,
    ):
        self.heads = int(heads)
        self.dim = int(dim)
        self.ratio = int(ratio)
        self.page_size = int(page_size)
        self.max_groups = int(max_groups)
        self.budget = int(budget)
        self.dcp_size = int(dcp_size)
        self.dcp_rank = int(dcp_rank)
        self.group_interleave = int(cp_interleave) // int(ratio)
        self.max_group_queries = _validate_max_group_queries(int(max_group_queries))
        self.lane_values = (self.dim + 31) // 32
        self.scale = 1.0 / math.sqrt(self.dim)
        self.weighted = bool(weighted)
        self.fp8 = bool(fp8)
        self.position_offset = int(position_offset)
        self.workers = int(workers)
        self.indices_only = bool(indices_only)
        self.use_mma = self.heads <= 8 and self.dim % 16 == 0
        self.pair_pack = self.use_mma and self.heads <= 4
        self.mma_slots = (
            self.max_group_queries // 2 if self.pair_pack else self.max_group_queries
        )
        self.groups = 64 if self.use_mma else 32

    @cute.jit
    def load_pair(self, pointer, offset):
        value = Uint32(0)
        if cutlass.const_expr(self.fp8):
            lo = f32_to_raw_bits(pointer[offset].to(Float32)) >> Uint32(16)
            hi = f32_to_raw_bits(pointer[offset + Int64(1)].to(Float32)) & Uint32(
                0xFFFF0000
            )
            value = (lo | hi).to(Uint32)
        else:
            address = pointer + offset
            if (address.toint().to(Int64) & Int64(3)) == Int64(0):
                value = cute.recast_ptr(address.align(4), dtype=Uint32)[0].to(Uint32)
            else:
                lo = f32_to_raw_bits(pointer[offset].to(Float32)) >> Uint32(16)
                hi = f32_to_raw_bits(pointer[offset + Int64(1)].to(Float32)) & Uint32(
                    0xFFFF0000
                )
                value = (lo | hi).to(Uint32)
        return value

    @cute.jit
    def load_cache_pair_raw(self, pointer, offset, cache_aligned):
        value = Uint32(0)
        if cache_aligned:
            if cutlass.const_expr(self.fp8):
                value = _ld_global_cs_u16((pointer + offset).toint().to(Int64))
            else:
                value = _ld_global_cs_u32((pointer + offset).toint().to(Int64))
        else:
            value = self.load_pair(pointer, offset)
        return value

    @cute.jit
    def compute_eligible(self, positions, lengths, request, row):
        eligible = Int32(0)
        if request >= Int64(0):
            position_groups = cutlass.max(
                positions[row].to(Int64) + Int64(self.position_offset), Int64(0)
            ) // Int64(self.ratio)
            sequence_groups = lengths[request].to(Int64) // Int64(self.ratio)
            global_eligible = cutlass.min(position_groups, sequence_groups).to(Int32)
            eligible = global_eligible
            if cutlass.const_expr(self.dcp_size > 1):
                round_width = Int32(self.dcp_size * self.group_interleave)
                complete_rounds = global_eligible // round_width
                remainder = global_eligible - complete_rounds * round_width
                rank_remainder = cutlass.min(
                    cutlass.max(
                        remainder - Int32(self.dcp_rank * self.group_interleave),
                        Int32(0),
                    ),
                    Int32(self.group_interleave),
                )
                eligible = (
                    complete_rounds * Int32(self.group_interleave) + rank_remainder
                )
            eligible = cutlass.min(eligible, Int32(self.max_groups))
        return eligible

    @cute.jit
    def score_mma_grouped(
        self,
        query,
        weights,
        cache,
        table,
        scores,
        request,
        row_start,
        row_count,
        page_stride,
        token_stride,
        table_stride,
        score_stride,
        group_offset,
        group_count,
        local_start,
        eligibles,
        carries,
        max_eligible,
        lane,
        warp,
    ):
        matrix_row = lane // Int32(4)
        matrix_pair = lane & Int32(3)
        warp_start = local_start + warp * Int32(16)
        if group_offset + warp_start < max_eligible:
            base = cute.make_rmem_tensor((2,), Int64)
            valid_page = cute.make_rmem_tensor((2,), Int32)
            for part in cutlass.range_constexpr(2):
                local_group = warp_start + matrix_row + Int32(part * 8)
                group = group_offset + local_group
                base[part] = Int64(0)
                valid_page[part] = Int32(0)
                if (local_group < group_count) & (group < max_eligible):
                    page = table[
                        request * table_stride
                        + (group // Int32(self.page_size)).to(Int64)
                    ].to(Int64)
                    if page >= Int64(0):
                        base[part] = (
                            page * page_stride
                            + (group % Int32(self.page_size)).to(Int64) * token_stride
                        )
                        valid_page[part] = Int32(1)

            d0s = [Float32(0.0) for _ in range(self.mma_slots)]
            d1s = [Float32(0.0) for _ in range(self.mma_slots)]
            d2s = [Float32(0.0) for _ in range(self.mma_slots)]
            d3s = [Float32(0.0) for _ in range(self.mma_slots)]

            elem_bytes = Int64(1) if cutlass.const_expr(self.fp8) else Int64(2)
            align_mask = Int64(1) if cutlass.const_expr(self.fp8) else Int64(3)
            cache_aligned = (
                (
                    Int64(cache.toint())
                    | (page_stride * elem_bytes)
                    | (token_stride * elem_bytes)
                )
                & align_mask
            ) == Int64(0)
            for tile in cutlass.range_constexpr(self.dim // 16):
                mma_column = (Int32(tile * 16) + matrix_pair * Int32(2)).to(Int64)
                # Load the 16 compressed representative keys ONCE across all W queries.
                a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if valid_page[0] != Int32(0):
                    a0 = self.load_cache_pair_raw(
                        cache, base[0] + mma_column, cache_aligned
                    )
                    a2 = self.load_cache_pair_raw(
                        cache, base[0] + mma_column + Int64(8), cache_aligned
                    )
                if valid_page[1] != Int32(0):
                    a1 = self.load_cache_pair_raw(
                        cache, base[1] + mma_column, cache_aligned
                    )
                    a3 = self.load_cache_pair_raw(
                        cache, base[1] + mma_column + Int64(8), cache_aligned
                    )
                if cutlass.const_expr(self.fp8):
                    if cache_aligned:
                        if valid_page[0] != Int32(0):
                            a0 = _cvt_e4m3x2_to_bf16x2(a0)
                            a2 = _cvt_e4m3x2_to_bf16x2(a2)
                        if valid_page[1] != Int32(0):
                            a1 = _cvt_e4m3x2_to_bf16x2(a1)
                            a3 = _cvt_e4m3x2_to_bf16x2(a3)

                if cutlass.const_expr(self.pair_pack):
                    for slot in cutlass.range_constexpr(self.mma_slots):
                        qa = Int32(slot * 2)
                        qb = qa + Int32(1)
                        if qa < row_count:
                            b0, b1 = Uint32(0), Uint32(0)
                            if matrix_row < Int32(self.heads):
                                query_base = (
                                    (row_start + qa).to(Int64)
                                    * Int64(self.heads * self.dim)
                                    + matrix_row.to(Int64) * Int64(self.dim)
                                    + mma_column
                                )
                                b0 = self.load_pair(query, query_base)
                                b1 = self.load_pair(query, query_base + Int64(8))
                            elif (matrix_row < Int32(2 * self.heads)) & (
                                qb < row_count
                            ):
                                h_b = matrix_row - Int32(self.heads)
                                query_base = (
                                    (row_start + qb).to(Int64)
                                    * Int64(self.heads * self.dim)
                                    + h_b.to(Int64) * Int64(self.dim)
                                    + mma_column
                                )
                                b0 = self.load_pair(query, query_base)
                                b1 = self.load_pair(query, query_base + Int64(8))
                            d0s[slot], d1s[slot], d2s[slot], d3s[slot] = (
                                bf16_mma_m16n8k16_f32(
                                    d0s[slot],
                                    d1s[slot],
                                    d2s[slot],
                                    d3s[slot],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    b0,
                                    b1,
                                )
                            )
                else:
                    for slot in cutlass.range_constexpr(self.mma_slots):
                        qw = Int32(slot)
                        if qw < row_count:
                            b0, b1 = Uint32(0), Uint32(0)
                            if matrix_row < Int32(self.heads):
                                query_base = (
                                    (row_start + qw).to(Int64)
                                    * Int64(self.heads * self.dim)
                                    + matrix_row.to(Int64) * Int64(self.dim)
                                    + mma_column
                                )
                                b0 = self.load_pair(query, query_base)
                                b1 = self.load_pair(query, query_base + Int64(8))
                            d0s[slot], d1s[slot], d2s[slot], d3s[slot] = (
                                bf16_mma_m16n8k16_f32(
                                    d0s[slot],
                                    d1s[slot],
                                    d2s[slot],
                                    d3s[slot],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    b0,
                                    b1,
                                )
                            )

            for slot in cutlass.range_constexpr(self.mma_slots):
                for part in cutlass.range_constexpr(2):
                    first = cutlass.max(
                        d0s[slot] if part == 0 else d2s[slot], Float32(0.0)
                    )
                    second = cutlass.max(
                        d1s[slot] if part == 0 else d3s[slot], Float32(0.0)
                    )
                    local_group = warp_start + matrix_row + Int32(part * 8)
                    group = group_offset + local_group
                    if cutlass.const_expr(self.pair_pack):
                        for sub in cutlass.range_constexpr(2):
                            w = slot * 2 + sub
                            if Int32(w) < row_count:
                                el_w = eligibles[w]
                                skip_w = (
                                    el_w <= Int32(self.budget)
                                    if cutlass.const_expr(self.indices_only)
                                    else False
                                )
                                if not skip_w:
                                    row_q = row_start + Int32(w)
                                    score = Float32(0.0)
                                    for head in cutlass.range_constexpr(self.heads):
                                        col = sub * self.heads + head
                                        value = first if (col % 2 == 0) else second
                                        value = cute.arch.shuffle_sync(
                                            value,
                                            (lane // Int32(4)) * Int32(4)
                                            + Int32(col // 2),
                                        )
                                        if cutlass.const_expr(self.weighted):
                                            value *= weights[
                                                row_q.to(Int64) * Int64(self.heads)
                                                + Int64(head)
                                            ]
                                        score = score + value
                                    if cutlass.const_expr(not self.weighted):
                                        score = score * Float32(self.scale)
                                    if (valid_page[part] == Int32(0)) | (group >= el_w):
                                        score = Float32(-float("inf"))
                                    store_ok = (
                                        group < el_w
                                        if cutlass.const_expr(self.workers > 0)
                                        else True
                                    )
                                    if (
                                        (matrix_pair == Int32(0))
                                        & (local_group < group_count)
                                        & store_ok
                                    ):
                                        scores[
                                            row_q.to(Int64) * score_stride
                                            + (carries[w] + local_group).to(Int64)
                                        ] = score
                    else:
                        w = slot
                        if Int32(w) < row_count:
                            el_w = eligibles[w]
                            skip_w = (
                                el_w <= Int32(self.budget)
                                if cutlass.const_expr(self.indices_only)
                                else False
                            )
                            if not skip_w:
                                row_q = row_start + Int32(w)
                                score = Float32(0.0)
                                for head in cutlass.range_constexpr(self.heads):
                                    value = first if (head % 2 == 0) else second
                                    value = cute.arch.shuffle_sync(
                                        value,
                                        (lane // Int32(4)) * Int32(4)
                                        + Int32(head // 2),
                                    )
                                    if cutlass.const_expr(self.weighted):
                                        value *= weights[
                                            row_q.to(Int64) * Int64(self.heads)
                                            + Int64(head)
                                        ]
                                    score = score + value
                                if cutlass.const_expr(not self.weighted):
                                    score = score * Float32(self.scale)
                                if (valid_page[part] == Int32(0)) | (group >= el_w):
                                    score = Float32(-float("inf"))
                                store_ok = (
                                    group < el_w
                                    if cutlass.const_expr(self.workers > 0)
                                    else True
                                )
                                if (
                                    (matrix_pair == Int32(0))
                                    & (local_group < group_count)
                                    & store_ok
                                ):
                                    scores[
                                        row_q.to(Int64) * score_stride
                                        + (carries[w] + local_group).to(Int64)
                                    ] = score
        elif cutlass.const_expr(self.workers == 0):
            local_group = warp_start + lane
            if (lane < Int32(16)) & (local_group < group_count):
                for w in cutlass.range_constexpr(self.max_group_queries):
                    if Int32(w) < row_count:
                        skip_w = (
                            eligibles[w] <= Int32(self.budget)
                            if cutlass.const_expr(self.indices_only)
                            else False
                        )
                        if not skip_w:
                            row_q = row_start + Int32(w)
                            scores[
                                row_q.to(Int64) * score_stride
                                + (carries[w] + local_group).to(Int64)
                            ] = Float32(-float("inf"))

    @cute.jit
    def __call__(
        self,
        pointers: tuple,
        strides: tuple,
        num_groups: Int32,
        num_rows: Int32,
        group_offset: Int32,
        group_count: Int32,
        stream: cuda.CUstream,
    ):
        blocks = (group_count + Int32(self.groups - 1)) // Int32(self.groups)
        if cutlass.const_expr(self.workers > 0):
            active_groups_est = num_groups
            if num_groups >= num_rows:
                # Fixed-capacity descriptors pad to >= num_rows slots; estimate
                # the live groups so padded launches still saturate the SMs.
                active_groups_est = cutlass.max(
                    (num_rows + Int32(self.max_group_queries - 1))
                    // Int32(self.max_group_queries),
                    Int32(1),
                )
            blocks = cutlass.min(
                blocks,
                cutlass.max(Int32(self.workers) // active_groups_est, Int32(1)),
            )
        self.kernel(pointers, strides, num_rows, group_offset, group_count).launch(
            grid=(blocks, num_groups, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        pointers: tuple,
        strides: tuple,
        num_rows: Int32,
        group_offset: Int32,
        group_count: Int32,
    ):
        _, _, group_requests, group_row_starts, group_row_counts = pointers[:5]
        _, g_idx, _ = cute.arch.block_idx()

        request = group_requests[g_idx].to(Int64)
        group_start = group_row_starts[g_idx].to(Int32)
        avail_rows = (
            cutlass.max(num_rows - group_start, Int32(0))
            if (group_start >= Int32(0)) & (group_start < num_rows)
            else Int32(0)
        )
        group_rows = cutlass.min(
            cutlass.max(group_row_counts[g_idx].to(Int32), Int32(0)), avail_rows
        )
        # Descriptors wider than max_group_queries are scored in successive
        # max_group_queries-row chunks so every described row stays exact.
        for chunk_start in cutlass.range(
            Int32(0), group_rows, Int32(self.max_group_queries), unroll=1
        ):
            self.score_rows(
                pointers,
                strides,
                request,
                group_start + chunk_start,
                cutlass.min(group_rows - chunk_start, Int32(self.max_group_queries)),
                group_offset,
                group_count,
            )

    @cute.jit
    def score_rows(
        self,
        pointers: tuple,
        strides: tuple,
        request: Int64,
        row_start: Int32,
        row_count: Int32,
        group_offset: Int32,
        group_count: Int32,
    ):
        (
            query,
            positions,
            _,
            _,
            _,
            lengths,
            cache,
            table,
            scores,
            counts,
            merges,
            weights,
        ) = pointers
        page_stride, token_stride, table_stride, score_stride = strides
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        lane = thread & Int32(31)
        warp = thread >> Int32(5)

        eligibles = [Int32(0) for _ in range(self.max_group_queries)]
        carries = [Int32(0) for _ in range(self.max_group_queries)]
        max_eligible = Int32(0)
        any_active_write = Int32(0)
        for w in cutlass.range_constexpr(self.max_group_queries):
            el = Int32(0)
            ca = Int32(0)
            if Int32(w) < row_count:
                row_q = row_start + Int32(w)
                el = self.compute_eligible(positions, lengths, request, row_q)
                ca = cutlass.min(cutlass.min(el, group_offset), Int32(self.budget))
                if el > max_eligible:
                    max_eligible = el
                if cutlass.const_expr(not self.indices_only) or el > Int32(self.budget):
                    any_active_write = Int32(1)
            eligibles[w] = el
            carries[w] = ca

        if (block == Int32(0)) & (thread < row_count):
            row_t = row_start + thread
            el_t = self.compute_eligible(positions, lengths, request, row_t)
            ca_t = cutlass.min(cutlass.min(el_t, group_offset), Int32(self.budget))
            counts[row_t] = el_t
            if cutlass.const_expr(self.indices_only):
                if el_t <= Int32(self.budget):
                    counts[row_t] = Int32(0)
            merges[row_t] = ca_t + cutlass.min(
                cutlass.max(el_t - group_offset, Int32(0)), group_count
            )

        extent = group_count
        if cutlass.const_expr(self.workers > 0):
            extent = cutlass.min(
                group_count, cutlass.max(max_eligible - group_offset, Int32(0))
            )
        if cutlass.const_expr(self.indices_only):
            if any_active_write == Int32(0):
                extent = Int32(0)

        blocks, _, _ = cute.arch.grid_dim()
        for local_start in cutlass.range(
            block * Int32(self.groups), extent, blocks * Int32(self.groups)
        ):
            if group_offset + local_start >= max_eligible:
                if cutlass.const_expr(self.workers == 0):
                    local_group = local_start + thread
                    if (thread < Int32(self.groups)) & (local_group < group_count):
                        for w in cutlass.range_constexpr(self.max_group_queries):
                            if Int32(w) < row_count:
                                skip_w = (
                                    eligibles[w] <= Int32(self.budget)
                                    if cutlass.const_expr(self.indices_only)
                                    else False
                                )
                                if not skip_w:
                                    row_q = row_start + Int32(w)
                                    scores[
                                        row_q.to(Int64) * score_stride
                                        + (carries[w] + local_group).to(Int64)
                                    ] = Float32(-float("inf"))
            elif cutlass.const_expr(self.use_mma):
                self.score_mma_grouped(
                    query,
                    weights,
                    cache,
                    table,
                    scores,
                    request,
                    row_start,
                    row_count,
                    page_stride,
                    token_stride,
                    table_stride,
                    score_stride,
                    group_offset,
                    group_count,
                    local_start,
                    eligibles,
                    carries,
                    max_eligible,
                    lane,
                    warp,
                )
            else:
                for item in cutlass.range(self.groups // (_THREADS // 32), unroll=1):
                    local_group = local_start + warp + item * Int32(_THREADS // 32)
                    group = group_offset + local_group
                    key = cute.make_rmem_tensor((self.lane_values,), Float32)
                    page_ok = Int32(0)
                    if (local_group < group_count) & (group < max_eligible):
                        logical_page = group // Int32(self.page_size)
                        page = table[
                            request * table_stride + logical_page.to(Int64)
                        ].to(Int64)
                        if page >= Int64(0):
                            page_ok = Int32(1)
                            key_base = (
                                page * page_stride
                                + (group % Int32(self.page_size)).to(Int64)
                                * token_stride
                            )
                            for part in cutlass.range_constexpr(self.lane_values):
                                dim_i = lane + Int32(part * 32)
                                val = Float32(0.0)
                                if dim_i < Int32(self.dim):
                                    if cutlass.const_expr(self.fp8):
                                        val = _ld_global_cs_e4m3_to_f32(
                                            (cache + (key_base + dim_i.to(Int64)))
                                            .toint()
                                            .to(Int64)
                                        )
                                    else:
                                        val = _ld_global_cs_bf16_to_f32(
                                            (cache + (key_base + dim_i.to(Int64)))
                                            .toint()
                                            .to(Int64)
                                        )
                                key[part] = val
                    for w in cutlass.range_constexpr(self.max_group_queries):
                        if Int32(w) < row_count:
                            el_w = eligibles[w]
                            skip_w = (
                                el_w <= Int32(self.budget)
                                if cutlass.const_expr(self.indices_only)
                                else False
                            )
                            if not skip_w:
                                row_q = row_start + Int32(w)
                                score = Float32(-float("inf"))
                                if (
                                    (page_ok != Int32(0))
                                    & (local_group < group_count)
                                    & (group < el_w)
                                ):
                                    score = Float32(0.0)
                                    for head in cutlass.range_constexpr(self.heads):
                                        dot = Float32(0.0)
                                        for part in cutlass.range_constexpr(
                                            self.lane_values
                                        ):
                                            dim_i = lane + Int32(part * 32)
                                            qv = Float32(0.0)
                                            if dim_i < Int32(self.dim):
                                                q_off = (
                                                    row_q.to(Int64)
                                                    * Int64(self.heads * self.dim)
                                                    + Int64(head * self.dim)
                                                    + dim_i.to(Int64)
                                                )
                                                qv = query[q_off].to(Float32)
                                            dot = dot + key[part] * qv
                                        for shift in cutlass.range_constexpr(5):
                                            dot = dot + cute.arch.shuffle_sync_bfly(
                                                dot, offset=16 >> shift
                                            )
                                        dot = cutlass.max(dot, Float32(0.0))
                                        if cutlass.const_expr(self.weighted):
                                            dot *= weights[
                                                row_q.to(Int64) * Int64(self.heads)
                                                + Int64(head)
                                            ]
                                        score = score + dot
                                    if cutlass.const_expr(not self.weighted):
                                        score = score * Float32(self.scale)
                                store_ok = (
                                    group < el_w
                                    if cutlass.const_expr(self.workers > 0)
                                    else True
                                )
                                if (
                                    (lane == Int32(0))
                                    & (local_group < group_count)
                                    & store_ok
                                ):
                                    scores[
                                        row_q.to(Int64) * score_stride
                                        + (carries[w] + local_group).to(Int64)
                                    ] = score


def _pointer(tensor, dtype):
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=dtype.width // 8
    )


def _validate_grouped_tensors(
    *,
    prepared_query: torch.Tensor,
    query_positions: torch.Tensor,
    group_request_ids: torch.Tensor,
    group_row_starts: torch.Tensor,
    group_row_counts: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_block_table: torch.Tensor,
    scores: torch.Tensor,
    eligible_counts: torch.Tensor,
    merge_lengths: torch.Tensor,
    caps,
    weights: torch.Tensor | None,
) -> tuple[int, int]:
    if prepared_query.ndim != 3:
        raise ValueError(
            f"prepared_query must be 3D [rows, heads, dim], got {tuple(prepared_query.shape)}"
        )
    num_rows, q_heads, q_dim = map(int, prepared_query.shape)
    if (q_heads, q_dim) != (int(caps.index_heads), int(caps.index_head_dim)):
        raise ValueError(
            f"prepared_query trailing shape {(q_heads, q_dim)} does not match "
            f"caps {(int(caps.index_heads), int(caps.index_head_dim))}"
        )
    if not prepared_query.is_contiguous():
        raise ValueError("prepared_query must be contiguous")
    if prepared_query.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError(
            f"prepared_query must be bfloat16 or float8_e4m3fn, got {prepared_query.dtype}"
        )
    if compressed_cache.dtype != prepared_query.dtype:
        raise TypeError(
            f"compressed_cache dtype {compressed_cache.dtype} must match "
            f"prepared_query dtype {prepared_query.dtype}"
        )
    if (
        compressed_cache.ndim != 3
        or int(compressed_cache.shape[1]) != int(caps.compressed_page_size)
        or int(compressed_cache.shape[2]) != q_dim
    ):
        raise ValueError(
            f"compressed_cache must be 3D [pages, {int(caps.compressed_page_size)}, {q_dim}], "
            f"got {tuple(compressed_cache.shape)}"
        )
    if compressed_cache.stride(-1) != 1:
        raise ValueError("compressed_cache last dimension must be contiguous")
    if compressed_block_table.ndim != 2 or compressed_block_table.stride(-1) != 1:
        raise ValueError("compressed_block_table must be 2D with contiguous last dim")
    if scores.ndim != 2 or int(scores.shape[0]) != num_rows or scores.stride(-1) != 1:
        raise ValueError(
            f"scores must be 2D [{num_rows}, cols] with contiguous last dim, got {tuple(scores.shape)}"
        )
    if scores.dtype != torch.float32:
        raise TypeError(f"scores must be float32, got {scores.dtype}")
    for name, t in (
        ("query_positions", query_positions),
        ("eligible_counts", eligible_counts),
        ("merge_lengths", merge_lengths),
    ):
        if t.shape != (num_rows,) or not t.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous 1D [{num_rows}], got {tuple(t.shape)}"
            )
    if sequence_lengths.ndim != 1 or not sequence_lengths.is_contiguous():
        raise ValueError("sequence_lengths must be contiguous 1D")
    for name, t in (
        ("query_positions", query_positions),
        ("group_request_ids", group_request_ids),
        ("group_row_starts", group_row_starts),
        ("group_row_counts", group_row_counts),
        ("sequence_lengths", sequence_lengths),
        ("compressed_block_table", compressed_block_table),
        ("eligible_counts", eligible_counts),
        ("merge_lengths", merge_lengths),
    ):
        if t.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must be int32 or int64, got {t.dtype}")
    if not (
        group_request_ids.ndim == 1
        and group_row_starts.ndim == 1
        and group_row_counts.ndim == 1
        and group_request_ids.shape == group_row_starts.shape == group_row_counts.shape
        and group_request_ids.is_contiguous()
        and group_row_starts.is_contiguous()
        and group_row_counts.is_contiguous()
    ):
        raise ValueError(
            "QSA grouped descriptors must be contiguous matching 1D tensors of equal length"
        )
    if weights is not None:
        if weights.shape != (num_rows, q_heads) or not weights.is_contiguous():
            raise ValueError(
                f"weights must be contiguous [{num_rows}, {q_heads}], got {tuple(weights.shape)}"
            )
        if weights.dtype != torch.float32:
            raise TypeError(f"weights must be float32, got {weights.dtype}")
    dev = prepared_query.device
    all_tensors = (
        ("query_positions", query_positions),
        ("group_request_ids", group_request_ids),
        ("group_row_starts", group_row_starts),
        ("group_row_counts", group_row_counts),
        ("sequence_lengths", sequence_lengths),
        ("compressed_cache", compressed_cache),
        ("compressed_block_table", compressed_block_table),
        ("scores", scores),
        ("eligible_counts", eligible_counts),
        ("merge_lengths", merge_lengths),
    )
    if weights is not None:
        all_tensors = (*all_tensors, ("weights", weights))
    for name, t in all_tensors:
        if t.device != dev:
            raise ValueError(f"{name} must be on device {dev}, got {t.device}")
    return num_rows, int(group_request_ids.shape[0])


def compile_score_representatives_grouped(
    *,
    prepared_query,
    query_positions,
    group_request_ids,
    group_row_starts,
    group_row_counts,
    sequence_lengths,
    compressed_cache,
    compressed_block_table,
    scores,
    eligible_counts,
    merge_lengths,
    caps,
    max_group_queries: int = 8,
    weights=None,
    position_offset: int = 1,
    bounded: bool = False,
    indices_only: bool = False,
):
    """Compile or fetch the request-grouped multi-query CuTe QSA score kernel."""
    max_q = _validate_max_group_queries(max_group_queries)
    _validate_grouped_tensors(
        prepared_query=prepared_query,
        query_positions=query_positions,
        group_request_ids=group_request_ids,
        group_row_starts=group_row_starts,
        group_row_counts=group_row_counts,
        sequence_lengths=sequence_lengths,
        compressed_cache=compressed_cache,
        compressed_block_table=compressed_block_table,
        scores=scores,
        eligible_counts=eligible_counts,
        merge_lengths=merge_lengths,
        caps=caps,
        weights=weights,
    )
    tensors = (
        prepared_query,
        query_positions,
        group_request_ids,
        group_row_starts,
        group_row_counts,
        sequence_lengths,
        compressed_cache,
        compressed_block_table,
        scores,
        eligible_counts,
        merge_lengths,
        scores if weights is None else weights,
    )
    dtype_map = {
        torch.bfloat16: BFloat16,
        torch.float8_e4m3fn: Float8E4M3FN,
        torch.float32: Float32,
        torch.int32: Int32,
        torch.int64: Int64,
    }
    types = tuple(dtype_map[tensor.dtype] for tensor in tensors)
    if indices_only and not bounded:
        raise ValueError("indices-only scoring requires bounded live-prefix execution")
    device_index = prepared_query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    workers = 2 * get_active_sm_count(device_index) if bounded else 0
    geometry = (
        int(caps.index_heads),
        int(caps.index_head_dim),
        int(caps.compress_ratio),
        int(caps.compressed_page_size),
        int(caps.max_groups),
        int(caps.group_budget),
        int(caps.dcp_size),
        int(caps.dcp_rank),
        int(caps.cp_kv_cache_interleave_size),
        max_q,
        weights is not None,
        prepared_query.dtype == torch.float8_e4m3fn,
        int(position_offset),
        workers,
        bool(indices_only),
    )
    with torch.cuda.device(device_index):
        compile_key = (geometry, tuple(t.dtype for t in tensors))
        key = (device_index, compile_key)
        raw = None if planning() else _GROUPED_CACHE.get(key)
        if raw is None:
            kernel = _GroupedRepresentativeScoreKernel(*geometry)
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=key
            )
            fake = tuple(
                make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=t.width // 8)
                for t in types
            )
            raw = b12x_compile(
                kernel,
                fake,
                (Int64(1),) * 4,
                Int32(1),
                Int32(1),
                Int32(0),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.qsa.representative_score_grouped",
                    4,
                    compile_key,
                ),
            )
            if not planning():
                _GROUPED_CACHE[key] = raw
    return raw


def launch_score_representatives_grouped(
    *,
    prepared_query,
    query_positions,
    request_ids=None,
    group_request_ids=None,
    group_row_starts=None,
    group_row_counts=None,
    sequence_lengths,
    compressed_cache,
    compressed_block_table,
    scores,
    eligible_counts,
    merge_lengths,
    group_offset: int,
    group_count: int,
    caps,
    max_group_queries: int = 8,
    weights=None,
    position_offset: int = 1,
    bounded: bool = False,
    indices_only: bool = False,
    _prepared=None,
):
    """Launch request-grouped multi-query QSA scoring over compressed keys.

    Pass either ``request_ids`` (descriptors are built on device with
    ``build_request_query_groups(..., fixed_capacity=True)``) or the explicit
    ``(group_request_ids, group_row_starts, group_row_counts)`` triple, e.g.
    preallocated via ``build_request_query_groups(..., out=...)`` for CUDA
    graph reuse. Explicit groups must cover disjoint row ranges of a single
    request; counts are clamped to the rows that exist. A count larger than
    ``max_group_queries`` is still scored exactly, in successive
    ``max_group_queries``-row chunks that each re-read the shared keys.
    """
    if group_offset < 0:
        raise ValueError(f"group_offset must be non-negative, got {group_offset}")
    if group_count < 0:
        raise ValueError(f"group_count must be non-negative, got {group_count}")
    if indices_only and group_offset != 0:
        raise ValueError("indices-only scoring does not accept segmented scores")
    max_q = _validate_max_group_queries(max_group_queries)
    if (
        group_request_ids is None
        or group_row_starts is None
        or group_row_counts is None
    ):
        if request_ids is None:
            raise ValueError(
                "QSA grouped scoring requires either request_ids or explicit "
                "(group_request_ids, group_row_starts, group_row_counts)"
            )
        if prepared_query.ndim != 3 or request_ids.shape != (
            int(prepared_query.shape[0]),
        ):
            raise ValueError(
                f"request_ids must have shape ({int(prepared_query.shape[0])},), "
                f"got {tuple(request_ids.shape)}"
            )
        group_request_ids, group_row_starts, group_row_counts = (
            build_request_query_groups(
                request_ids, max_group_queries=max_q, fixed_capacity=True
            )
        )
    num_rows, num_groups = _validate_grouped_tensors(
        prepared_query=prepared_query,
        query_positions=query_positions,
        group_request_ids=group_request_ids,
        group_row_starts=group_row_starts,
        group_row_counts=group_row_counts,
        sequence_lengths=sequence_lengths,
        compressed_cache=compressed_cache,
        compressed_block_table=compressed_block_table,
        scores=scores,
        eligible_counts=eligible_counts,
        merge_lengths=merge_lengths,
        caps=caps,
        weights=weights,
    )
    min_score_cols = min(int(group_offset), int(caps.group_budget)) + int(group_count)
    if int(scores.shape[1]) < min_score_cols:
        raise ValueError(
            f"scores columns ({int(scores.shape[1])}) < required capacity ({min_score_cols})"
        )
    if num_groups == 0 or num_rows == 0 or group_count == 0:
        return None
    if not compile_only_launches_enabled() and not prepared_query.is_cuda:
        raise ValueError(
            f"launch_score_representatives_grouped requires CUDA tensors, got {prepared_query.device}"
        )

    tensors = (
        prepared_query,
        query_positions,
        group_request_ids,
        group_row_starts,
        group_row_counts,
        sequence_lengths,
        compressed_cache,
        compressed_block_table,
        scores,
        eligible_counts,
        merge_lengths,
        scores if weights is None else weights,
    )
    dtype_map = {
        torch.bfloat16: BFloat16,
        torch.float8_e4m3fn: Float8E4M3FN,
        torch.float32: Float32,
        torch.int32: Int32,
        torch.int64: Int64,
    }
    types = tuple(dtype_map[t.dtype] for t in tensors)
    raw = (
        _prepared
        if _prepared is not None
        else compile_score_representatives_grouped(
            prepared_query=prepared_query,
            query_positions=query_positions,
            group_request_ids=group_request_ids,
            group_row_starts=group_row_starts,
            group_row_counts=group_row_counts,
            sequence_lengths=sequence_lengths,
            compressed_cache=compressed_cache,
            compressed_block_table=compressed_block_table,
            scores=scores,
            eligible_counts=eligible_counts,
            merge_lengths=merge_lengths,
            caps=caps,
            max_group_queries=max_q,
            weights=weights,
            position_offset=position_offset,
            bounded=bounded,
            indices_only=indices_only,
        )
    )
    if compile_only_launches_enabled():
        for program in program_keys(raw):
            record_program(program)
        return raw
    with torch.cuda.device(prepared_query.device):
        raw(
            tuple(_pointer(t, dt) for t, dt in zip(tensors, types, strict=True)),
            (
                Int64(compressed_cache.stride(0)),
                Int64(compressed_cache.stride(1)),
                Int64(compressed_block_table.stride(0)),
                Int64(scores.stride(0)),
            ),
            Int32(num_groups),
            Int32(num_rows),
            Int32(group_offset),
            Int32(group_count),
            current_cuda_stream(),
        )
    return raw


__all__ = [
    "QSA_GROUPED_SCORE_MAX_QUERIES",
    "build_request_query_groups",
    "compile_score_representatives_grouped",
    "launch_score_representatives_grouped",
]
