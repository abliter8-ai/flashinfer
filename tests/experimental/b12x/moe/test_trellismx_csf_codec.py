"""Tests for vectorized TrellisMX CSF scale-plane encode and decode.

Covers bit-exact parity against an independent per-expert reference, edge
cases (empty/sparse/dense/all exceptions, non-byte-aligned columns, boundary
UE8M0 values, slices with positive storage offsets, non-contiguous grids),
every validation error path, O(1) host-sync / bounded-memory invariants, and
CUDA parity when a GPU is available.
"""

from __future__ import annotations

import pytest
import torch
from torch.overrides import TorchFunctionMode

from b12x.loader._csf_source import CsfSource
from b12x.moe.fused_moe.trellismx import (
    csf_scale_source,
    decode_csf_scale_plane,
    encode_csf_scale_plane,
)


def _ref_encode_csf(
    grid: torch.Tensor, bases: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent per-expert scalar reference encoder returning (plane, arena, starts)."""

    grid_cpu = grid.detach().cpu()
    bases_cpu = bases.detach().cpu()
    segments, rows, columns = grid_cpu.shape
    bytes_per_row = (columns + 7) // 8
    delta = grid_cpu.to(torch.int16) - bases_cpu.to(torch.int16).unsqueeze(-1)
    representable = (delta == 0) | (delta == 1)
    code = torch.where(representable, delta, torch.zeros_like(delta)).to(torch.uint8)
    padded = torch.zeros(segments, rows, bytes_per_row * 8, dtype=torch.uint8)
    padded[:, :, :columns] = code
    packed = (
        padded.reshape(segments, rows, bytes_per_row, 8).to(torch.int64)
        << torch.arange(8)
    ).sum(-1)
    plane = torch.zeros(
        segments, rows // 16, 16 + 16 * bytes_per_row, dtype=torch.uint8
    )
    plane[:, :, :16] = bases_cpu.reshape(segments, rows // 16, 16)
    plane[:, :, 16:] = packed.to(torch.uint8).reshape(
        segments, rows // 16, 16 * bytes_per_row
    )
    records = []
    starts = [0]
    for e in range(segments):
        pos = (~representable[e]).reshape(-1).nonzero().squeeze(-1)
        if pos.numel():
            vals = grid_cpu[e].reshape(-1)[pos].to(torch.int64) << 24
            records.append(vals | pos)
        starts.append(starts[-1] + int(pos.numel()))
    arena = (
        torch.cat(records).to(torch.uint32)
        if records
        else torch.zeros(0, dtype=torch.uint32)
    )
    return plane, arena, torch.tensor(starts, dtype=torch.int64)


def _ref_decode_csf(
    plane: torch.Tensor,
    records: torch.Tensor,
    starts: torch.Tensor,
    *,
    rows: int,
    columns: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-expert reference decoder on CPU."""

    plane_cpu = plane.detach().cpu()
    records_cpu = records.detach().cpu()
    starts_cpu = starts.detach().cpu()
    segments = int(plane_cpu.shape[0])
    bytes_per_row = (columns + 7) // 8
    bases = plane_cpu[:, :, :16].reshape(segments, rows).contiguous()
    code_bytes = plane_cpu[:, :, 16:].reshape(segments, rows, bytes_per_row)
    shifts = torch.arange(8, dtype=torch.int16)
    codes = ((code_bytes.to(torch.int16).unsqueeze(-1) >> shifts) & 1).reshape(
        segments, rows, bytes_per_row * 8
    )[:, :, :columns]
    grid = (bases.unsqueeze(-1).to(torch.int16) + codes).to(torch.uint8)
    pos_all = records_cpu.to(torch.int64) & 0xFFFFFF
    val_all = ((records_cpu.to(torch.int64) >> 24) & 0xFF).to(torch.uint8)
    for e in range(segments):
        lo, hi = int(starts_cpu[e]), int(starts_cpu[e + 1])
        if hi > lo:
            grid[e].reshape(-1)[pos_all[lo:hi]] = val_all[lo:hi]
    return grid, bases


def _make_grid_and_bases(
    segments: int,
    rows: int,
    columns: int,
    *,
    mode: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bases = torch.randint(0, 255, (segments, rows), dtype=torch.uint8, generator=gen)
    bits = torch.randint(
        0, 2, (segments, rows, columns), dtype=torch.uint8, generator=gen
    )
    grid = bases.unsqueeze(-1) + bits
    if mode == "zero":
        return grid, bases
    if mode == "single_first":
        grid[0, 0, 0] = (int(bases[0, 0]) + 5) % 256
        return grid, bases
    if mode == "single_middle":
        e = segments // 2
        grid[e, rows // 2, columns // 2] = (int(bases[e, rows // 2]) + 7) % 256
        return grid, bases
    if mode == "single_last":
        grid[-1, -1, -1] = (int(bases[-1, -1]) + 9) % 256
        return grid, bases
    if mode == "sparse":
        mask = torch.rand((segments, rows, columns), generator=gen) < 0.04
        # Leave several experts with zero exceptions (first, middle, consecutive, last).
        if segments >= 6:
            mask[0] = False
            mask[2] = False
            mask[3] = False
            mask[-1] = False
        exc_vals = torch.randint(
            0, 256, (segments, rows, columns), dtype=torch.uint8, generator=gen
        )
        grid = torch.where(mask, exc_vals, grid)
        return grid, bases
    if mode == "dense":
        mask = torch.rand((segments, rows, columns), generator=gen) < 0.5
        exc_vals = torch.randint(
            0, 256, (segments, rows, columns), dtype=torch.uint8, generator=gen
        )
        grid = torch.where(mask, exc_vals, grid)
        return grid, bases
    if mode == "all":
        # Choose values strictly outside {base, base + 1} for every element.
        offsets = torch.arange(columns, dtype=torch.int16) % 250 + 3
        grid = ((bases.unsqueeze(-1).to(torch.int16) + offsets) % 256).to(torch.uint8)
        return grid, bases
    raise AssertionError(f"Unknown mode: {mode}")


def _starts_from_grid(grid: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
    delta = grid.to(torch.int16) - bases.to(torch.int16).unsqueeze(-1)
    exc = (delta < 0) | (delta > 1)
    counts = exc.reshape(grid.shape[0], -1).sum(dim=1, dtype=torch.int64)
    starts = torch.zeros(grid.shape[0] + 1, dtype=torch.int64, device=grid.device)
    torch.cumsum(counts, dim=0, out=starts[1:])
    return starts


def _unvalidated_csf_source(
    plane: torch.Tensor,
    records: torch.Tensor,
    starts: torch.Tensor,
    *,
    rows: int,
    columns: int,
) -> CsfSource:
    return CsfSource(
        (plane, records),
        starts,
        rows,
        columns,
        "mxfp4",
        int(plane.shape[0]),
        "csf",
    )


class _CodecOpTracer(TorchFunctionMode):
    """Counts host-syncing calls, nonzero calls, and oversized integer temporaries."""

    _HOST_SYNC_FUNCS = {
        torch.Tensor.item,
        torch.Tensor.tolist,
        torch.Tensor.__int__,
        torch.Tensor.__bool__,
    }
    _NONZERO_FUNCS = {
        torch.nonzero,
        torch.Tensor.nonzero,
    }

    def __init__(self, wide_numel_threshold: int) -> None:
        self.host_syncs = 0
        self.nonzero_calls = 0
        self.wide_int64_allocs = 0
        self.wide_int16_allocs = 0
        self._threshold = wide_numel_threshold

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in self._HOST_SYNC_FUNCS:
            self.host_syncs += 1
        elif func in self._NONZERO_FUNCS:
            self.nonzero_calls += 1
        result = func(*args, **kwargs)
        if isinstance(result, torch.Tensor):
            if result.dtype == torch.int64 and result.numel() > self._threshold:
                self.wide_int64_allocs += 1
            elif result.dtype == torch.int16 and result.numel() > self._threshold:
                self.wide_int16_allocs += 1
        return result


@pytest.mark.parametrize(
    "mode",
    ["zero", "single_first", "single_middle", "single_last", "sparse", "dense", "all"],
)
@pytest.mark.parametrize("columns", [1, 7, 8, 9, 15, 36, 160])
def test_encode_decode_bit_exact_parity_cpu(mode: str, columns: int) -> None:
    segments, rows = 8, 32
    grid, bases = _make_grid_and_bases(
        segments, rows, columns, mode=mode, seed=17 + columns
    )

    ref_plane, ref_arena, ref_starts = _ref_encode_csf(grid, bases)
    got_plane, got_arena = encode_csf_scale_plane(grid, bases)

    assert got_plane.dtype == torch.uint8
    assert got_arena.dtype == torch.uint32
    assert torch.equal(got_plane, ref_plane)
    assert torch.equal(got_arena, ref_arena)

    source = csf_scale_source(
        got_plane, got_arena, ref_starts, rows=rows, columns=columns
    )
    got_grid, got_bases = decode_csf_scale_plane(source)
    ref_grid, ref_bases = _ref_decode_csf(
        ref_plane, ref_arena, ref_starts, rows=rows, columns=columns
    )

    assert got_grid.dtype == torch.uint8
    assert got_bases.dtype == torch.uint8
    assert got_grid.is_contiguous()
    assert got_bases.is_contiguous()
    assert torch.equal(got_grid, grid)
    assert torch.equal(got_grid, ref_grid)
    assert torch.equal(got_bases, bases)
    assert torch.equal(got_bases, ref_bases)


def test_boundary_ue8m0_values_and_high_bit_uint32_records() -> None:
    """Verify base=255 wraparound guard, base=254+1, and uint32 bit-31 values."""

    base_vals = [0, 1, 127, 128, 254, 255]
    grid_vals = [0, 1, 2, 126, 127, 128, 253, 254, 255]
    rows = 32
    columns = len(grid_vals)
    segments = 2

    bases = torch.zeros((segments, rows), dtype=torch.uint8)
    grid = torch.zeros((segments, rows, columns), dtype=torch.uint8)
    for r in range(rows):
        b = base_vals[r % len(base_vals)]
        bases[:, r] = b
        for c, v in enumerate(grid_vals):
            grid[:, r, c] = v

    ref_plane, ref_arena, ref_starts = _ref_encode_csf(grid, bases)
    got_plane, got_arena = encode_csf_scale_plane(grid, bases)
    assert torch.equal(got_plane, ref_plane)
    assert torch.equal(got_arena, ref_arena)

    # Confirm base=255, value=0 is emitted as an exception (never treated as 255+1 mod 256).
    source = csf_scale_source(
        got_plane, got_arena, ref_starts, rows=rows, columns=columns
    )
    got_grid, got_bases = decode_csf_scale_plane(source)
    assert torch.equal(got_grid, grid)
    assert torch.equal(got_bases, bases)


def test_non_multiple_padding_bits_ignored_on_decode_and_zeroed_on_encode() -> None:
    """Unused trailing bits in a non-byte-aligned row must not trigger overflow on base=255."""

    segments, rows, columns = 4, 32, 36  # 4.5 bytes/row -> 4 unused high bits
    bases = torch.full((segments, rows), 255, dtype=torch.uint8)
    grid = torch.full((segments, rows, columns), 255, dtype=torch.uint8)
    plane, arena = encode_csf_scale_plane(grid, bases)
    starts = torch.zeros(segments + 1, dtype=torch.int64)

    # Encoder writes zero into unused high bits of the last byte of each row.
    code_bytes = plane[:, :, 16:].reshape(segments, rows, 5)
    assert int((code_bytes[:, :, 4] & 0xF0).max()) == 0

    # Set unused high bits in the last byte while base == 255; valid columns still have code 0.
    corrupted_pad = plane.clone()
    pad_bytes = corrupted_pad[:, :, 16:].reshape(segments, rows, 5)
    pad_bytes[:, :, 4] |= 0xF0
    corrupted_pad[:, :, 16:] = pad_bytes.reshape(segments, rows // 16, 16 * 5)

    source = csf_scale_source(corrupted_pad, arena, starts, rows=rows, columns=columns)
    decoded, decoded_bases = decode_csf_scale_plane(source)
    assert torch.equal(decoded, grid)
    assert torch.equal(decoded_bases, bases)


@pytest.mark.parametrize("chunk", [1, 3, 7, 32, 100])
def test_decode_chunk_invariance_and_cross_expert_identical_positions(
    chunk: int,
) -> None:
    segments, rows, columns = 19, 32, 36
    grid, bases = _make_grid_and_bases(segments, rows, columns, mode="sparse", seed=91)
    # Force identical exception positions (first, middle, last) across consecutive experts.
    for e in (0, 1, 6, 7, 17, 18):
        grid[e, 0, 0] = (int(bases[e, 0]) + 10) % 256
        grid[e, rows // 2, 3] = (int(bases[e, rows // 2]) + 11) % 256
        grid[e, rows - 1, columns - 1] = (int(bases[e, rows - 1]) + 12) % 256

    ref_plane, ref_arena, ref_starts = _ref_encode_csf(grid, bases)
    source = csf_scale_source(
        ref_plane, ref_arena, ref_starts, rows=rows, columns=columns
    )
    got_grid, got_bases = decode_csf_scale_plane(source, chunk=chunk)

    assert torch.equal(got_grid, grid)
    assert torch.equal(got_bases, bases)


def test_encode_expert_slice_and_non_contiguous_inputs() -> None:
    full_grid, full_bases = _make_grid_and_bases(12, 64, 36, mode="sparse", seed=202)

    # Positive storage offset slice (e0 > 0).
    sub_grid = full_grid[5:11]
    sub_bases = full_bases[5:11]
    assert sub_grid.storage_offset() > 0
    ref_plane, ref_arena, ref_starts = _ref_encode_csf(sub_grid, sub_bases)
    got_plane, got_arena = encode_csf_scale_plane(sub_grid, sub_bases)
    assert torch.equal(got_plane, ref_plane)
    assert torch.equal(got_arena, ref_arena)

    # Non-contiguous strided slice across rows and columns.
    strided_grid = full_grid[2:10, ::2, ::2]
    strided_bases = full_bases[2:10, ::2]
    assert not strided_grid.is_contiguous()
    assert not strided_bases.is_contiguous()
    ref_plane_s, ref_arena_s, ref_starts_s = _ref_encode_csf(
        strided_grid, strided_bases
    )
    got_plane_s, got_arena_s = encode_csf_scale_plane(strided_grid, strided_bases)
    assert torch.equal(got_plane_s, ref_plane_s)
    assert torch.equal(got_arena_s, ref_arena_s)

    source = csf_scale_source(
        got_plane_s,
        got_arena_s,
        ref_starts_s,
        rows=strided_grid.shape[1],
        columns=strided_grid.shape[2],
    )
    decoded, decoded_bases = decode_csf_scale_plane(source)
    assert torch.equal(decoded, strided_grid)
    assert torch.equal(decoded_bases, strided_bases)


def test_encode_zero_segments() -> None:
    grid = torch.empty((0, 32, 36), dtype=torch.uint8)
    bases = torch.empty((0, 32), dtype=torch.uint8)
    plane, arena = encode_csf_scale_plane(grid, bases)
    assert plane.shape == (0, 2, 16 + 16 * 5)
    assert plane.dtype == torch.uint8
    assert arena.shape == (0,)
    assert arena.dtype == torch.uint32


def test_decode_validation_errors_preserve_exact_semantics() -> None:
    segments, rows, columns = 4, 32, 36
    grid_elems = rows * columns
    bases = torch.full((segments, rows), 120, dtype=torch.uint8)
    grid = torch.full((segments, rows, columns), 120, dtype=torch.uint8)
    plane, _ = encode_csf_scale_plane(grid, bases)

    def _rec(pos: int, val: int = 200) -> int:
        return (val << 24) | pos

    valid_records = torch.tensor(
        [_rec(0), _rec(5), _rec(2), _rec(grid_elems - 1)], dtype=torch.uint32
    )

    # 1. Wrong starts length.
    bad_len = _unvalidated_csf_source(
        plane,
        valid_records,
        torch.tensor([0, 4], dtype=torch.int64),
        rows=rows,
        columns=columns,
    )
    with pytest.raises(ValueError, match="starts must hold 5 entries"):
        decode_csf_scale_plane(bad_len, name="w13")

    # 2. starts[0] != 0.
    bad_start0 = _unvalidated_csf_source(
        plane,
        valid_records,
        torch.tensor([1, 2, 2, 4, 4], dtype=torch.int64),
        rows=rows,
        columns=columns,
    )
    with pytest.raises(ValueError, match="starts must span every record"):
        decode_csf_scale_plane(bad_start0, name="w13")

    # 3. starts[-1] != records.numel().
    for bad_end in (3, 5):
        bad_span = _unvalidated_csf_source(
            plane,
            valid_records,
            torch.tensor([0, 2, 2, 3, bad_end], dtype=torch.int64),
            rows=rows,
            columns=columns,
        )
        with pytest.raises(ValueError, match="starts must span every record"):
            decode_csf_scale_plane(bad_span, name="w13")

    # 4. Negative segment size.
    neg_size = _unvalidated_csf_source(
        plane,
        valid_records,
        torch.tensor([0, 3, 2, 4, 4], dtype=torch.int64),
        rows=rows,
        columns=columns,
    )
    with pytest.raises(ValueError, match="segment sizes must be nonnegative"):
        decode_csf_scale_plane(neg_size, name="w13")

    # 5. Overflow: base == 255 and code == 1 (test both chunk 0 and chunk > 0).
    for bad_expert in (0, 3):
        ov_plane = plane.clone()
        ov_plane[bad_expert, 0, 0] = 255
        ov_plane[bad_expert, 0, 16] = 0x01
        ov_src = csf_scale_source(
            ov_plane,
            torch.zeros(0, dtype=torch.uint32),
            torch.zeros(segments + 1, dtype=torch.int64),
            rows=rows,
            columns=columns,
        )
        with pytest.raises(ValueError, match="exceed one UE8M0 byte"):
            decode_csf_scale_plane(ov_src, name="w13", chunk=2)

    # 6. Out-of-range exception position (at grid_elems and at max 24-bit value 0xFFFFFF).
    for bad_pos in (grid_elems, 0xFFFFFF):
        oob_records = torch.tensor([_rec(0), _rec(bad_pos)], dtype=torch.uint32)
        oob_starts = torch.tensor([0, 0, 0, 2, 2], dtype=torch.int64)
        oob_src = csf_scale_source(
            plane, oob_records, oob_starts, rows=rows, columns=columns
        )
        with pytest.raises(ValueError, match=f"position {bad_pos} is outside"):
            decode_csf_scale_plane(oob_src, name="w13")

    # 7. Unsorted AND out-of-range (first element OOB, last element in-range).
    mixed_records = torch.tensor([_rec(grid_elems + 5), _rec(1)], dtype=torch.uint32)
    mixed_starts = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int64)
    mixed_src = csf_scale_source(
        plane, mixed_records, mixed_starts, rows=rows, columns=columns
    )
    with pytest.raises(ValueError, match="sorted and unique"):
        decode_csf_scale_plane(mixed_src, name="w13")

    # 8. Duplicate position within an expert (expert 0 and expert 2).
    for bad_expert, starts_list in ((0, [0, 2, 2, 2, 2]), (2, [0, 0, 0, 2, 2])):
        dup_records = torch.tensor([_rec(5), _rec(5)], dtype=torch.uint32)
        dup_src = csf_scale_source(
            plane,
            dup_records,
            torch.tensor(starts_list, dtype=torch.int64),
            rows=rows,
            columns=columns,
        )
        with pytest.raises(
            ValueError, match=rf"sorted and unique \(expert {bad_expert}\)"
        ):
            decode_csf_scale_plane(dup_src, name="w13")

    # 9. Strictly decreasing positions within an expert.
    dec_records = torch.tensor([_rec(10), _rec(4), _rec(12)], dtype=torch.uint32)
    dec_starts = torch.tensor([0, 0, 0, 0, 3], dtype=torch.int64)
    dec_src = csf_scale_source(
        plane, dec_records, dec_starts, rows=rows, columns=columns
    )
    with pytest.raises(ValueError, match=r"sorted and unique \(expert 3\)"):
        decode_csf_scale_plane(dec_src, name="w13")


def test_encode_validation_errors() -> None:
    with pytest.raises(ValueError, match="uint8"):
        encode_csf_scale_plane(
            torch.zeros((2, 32, 8), dtype=torch.int16),
            torch.zeros((2, 32), dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="uint8"):
        encode_csf_scale_plane(
            torch.zeros((32, 8), dtype=torch.uint8),
            torch.zeros((2, 32), dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="uint8 bases"):
        encode_csf_scale_plane(
            torch.zeros((2, 32, 8), dtype=torch.uint8),
            torch.zeros((2, 16), dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="24-bit"):
        encode_csf_scale_plane(
            torch.empty((1, 4096, 4096), dtype=torch.uint8),
            torch.empty((1, 4096), dtype=torch.uint8),
        )


@pytest.mark.parametrize("segments", [8, 64])
@pytest.mark.parametrize("columns", [36, 160])
def test_decode_is_constant_sync_and_avoids_int16_code_plane(
    segments: int, columns: int
) -> None:
    """Decode must use at most one host sync regardless of expert count and chunk."""

    rows = 32
    grid, bases = _make_grid_and_bases(segments, rows, columns, mode="sparse", seed=303)
    # Guarantee every expert has at least 2 exceptions so a per-expert loop would sync every expert.
    for e in range(segments):
        grid[e, 0, 0] = (int(bases[e, 0]) + 4) % 256
        grid[e, rows - 1, columns - 1] = (int(bases[e, rows - 1]) + 5) % 256

    plane, arena = encode_csf_scale_plane(grid, bases)
    starts = _starts_from_grid(grid, bases)
    source = csf_scale_source(plane, arena, starts, rows=rows, columns=columns)

    tracer = _CodecOpTracer(wide_numel_threshold=max(arena.numel(), segments + 1))
    with tracer:
        decoded, decoded_bases = decode_csf_scale_plane(source, chunk=4)

    assert torch.equal(decoded, grid)
    assert torch.equal(decoded_bases, bases)
    assert tracer.host_syncs == 1
    assert tracer.nonzero_calls == 0
    assert tracer.wide_int16_allocs == 0


@pytest.mark.parametrize("segments", [8, 64])
@pytest.mark.parametrize("columns", [36, 160])
def test_encode_is_single_nonzero_and_avoids_int64_grid_blowup(
    segments: int, columns: int
) -> None:
    """Encode must issue one batched nonzero() and never widen the full grid to int16/int64."""

    rows = 32
    grid, bases = _make_grid_and_bases(segments, rows, columns, mode="sparse", seed=404)
    for e in range(segments):
        grid[e, 0, 0] = (int(bases[e, 0]) + 4) % 256
        grid[e, rows - 1, columns - 1] = (int(bases[e, rows - 1]) + 5) % 256
    expected_exc = int(_starts_from_grid(grid, bases)[-1])
    assert expected_exc >= 2 * segments

    tracer = _CodecOpTracer(wide_numel_threshold=expected_exc)
    with tracer:
        plane, arena = encode_csf_scale_plane(grid, bases)

    assert arena.numel() == expected_exc
    assert tracer.nonzero_calls == 1
    assert tracer.host_syncs == 0
    assert tracer.wide_int64_allocs == 0
    assert tracer.wide_int16_allocs == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["zero", "sparse", "dense", "all"])
@pytest.mark.parametrize("columns", [36, 160])
def test_encode_decode_bit_exact_parity_cuda(mode: str, columns: int) -> None:
    segments, rows = 32, 64
    grid_cpu, bases_cpu = _make_grid_and_bases(
        segments, rows, columns, mode=mode, seed=505 + columns
    )
    ref_plane, ref_arena, ref_starts = _ref_encode_csf(grid_cpu, bases_cpu)

    device = torch.device("cuda")
    grid_cuda = grid_cpu.to(device)
    bases_cuda = bases_cpu.to(device)

    got_plane, got_arena = encode_csf_scale_plane(grid_cuda, bases_cuda)
    assert got_plane.device.type == "cuda"
    assert got_arena.device.type == "cuda"
    assert torch.equal(got_plane.cpu(), ref_plane)
    assert torch.equal(got_arena.cpu(), ref_arena)

    source_cuda = csf_scale_source(
        got_plane, got_arena, ref_starts.to(device), rows=rows, columns=columns
    )
    got_grid, got_bases = decode_csf_scale_plane(source_cuda, chunk=8)
    assert got_grid.device.type == "cuda"
    assert got_bases.device.type == "cuda"
    assert torch.equal(got_grid.cpu(), grid_cpu)
    assert torch.equal(got_bases.cpu(), bases_cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_decode_validation_errors_cuda_no_device_assert() -> None:
    """Invalid CUDA slabs must raise ValueError before scattering, with zero CUDA asserts."""

    device = torch.device("cuda")
    segments, rows, columns = 4, 32, 36
    grid_elems = rows * columns
    bases = torch.full((segments, rows), 120, dtype=torch.uint8, device=device)
    grid = torch.full((segments, rows, columns), 120, dtype=torch.uint8, device=device)
    plane, _ = encode_csf_scale_plane(grid, bases)

    def _rec(pos: int, val: int = 200) -> int:
        return (val << 24) | pos

    valid_records = torch.tensor(
        [_rec(0), _rec(5), _rec(2), _rec(grid_elems - 1)],
        dtype=torch.uint32,
        device=device,
    )

    # 1. starts[-1] != records.numel()
    bad_span = _unvalidated_csf_source(
        plane,
        valid_records,
        torch.tensor([0, 2, 2, 3, 5], dtype=torch.int64, device=device),
        rows=rows,
        columns=columns,
    )
    with pytest.raises(ValueError, match="starts must span every record"):
        decode_csf_scale_plane(bad_span, name="w13")

    # 2. Negative segment size
    neg_size = _unvalidated_csf_source(
        plane,
        valid_records,
        torch.tensor([0, 3, 2, 4, 4], dtype=torch.int64, device=device),
        rows=rows,
        columns=columns,
    )
    with pytest.raises(ValueError, match="segment sizes must be nonnegative"):
        decode_csf_scale_plane(neg_size, name="w13")

    # 3. Overflow: base == 255 and code == 1
    ov_plane = plane.clone()
    ov_plane[3, 0, 0] = 255
    ov_plane[3, 0, 16] = 0x01
    ov_src = csf_scale_source(
        ov_plane,
        torch.zeros(0, dtype=torch.uint32, device=device),
        torch.zeros(segments + 1, dtype=torch.int64, device=device),
        rows=rows,
        columns=columns,
    )
    with pytest.raises(ValueError, match="exceed one UE8M0 byte"):
        decode_csf_scale_plane(ov_src, name="w13", chunk=2)

    # 4. Out-of-range exception position (0xFFFFFF would crash if scattered)
    oob_records = torch.tensor(
        [_rec(0), _rec(0xFFFFFF)], dtype=torch.uint32, device=device
    )
    oob_starts = torch.tensor([0, 0, 0, 2, 2], dtype=torch.int64, device=device)
    oob_src = csf_scale_source(
        plane, oob_records, oob_starts, rows=rows, columns=columns
    )
    with pytest.raises(ValueError, match=f"position {0xFFFFFF} is outside"):
        decode_csf_scale_plane(oob_src, name="w13")

    # 5. Duplicate position
    dup_records = torch.tensor([_rec(5), _rec(5)], dtype=torch.uint32, device=device)
    dup_starts = torch.tensor([0, 0, 0, 2, 2], dtype=torch.int64, device=device)
    dup_src = csf_scale_source(
        plane, dup_records, dup_starts, rows=rows, columns=columns
    )
    with pytest.raises(ValueError, match=r"sorted and unique \(expert 2\)"):
        decode_csf_scale_plane(dup_src, name="w13")

    # 6. Decreasing positions
    dec_records = torch.tensor([_rec(10), _rec(4)], dtype=torch.uint32, device=device)
    dec_starts = torch.tensor([0, 0, 0, 0, 2], dtype=torch.int64, device=device)
    dec_src = csf_scale_source(
        plane, dec_records, dec_starts, rows=rows, columns=columns
    )
    with pytest.raises(ValueError, match=r"sorted and unique \(expert 3\)"):
        decode_csf_scale_plane(dec_src, name="w13")

    # Verify CUDA context remains healthy (zero device-side asserts).
    torch.cuda.synchronize()
    assert int(plane.sum().item()) > 0
