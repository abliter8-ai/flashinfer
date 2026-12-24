"""SM120 tests for procedural-NPK E2M1 projection, inline CSF scales, and DeepSeek-V4.1 P8 geometry."""

from __future__ import annotations

import hashlib
import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack, make_ptr

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x._lib.utils.device import current_cuda_stream
from b12x.moe._shared.kernels.npk_state_law import (
    npk_decode_states_reference,
    packed_decode_npk_to_e4m3x8,
)
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.plan import P8ProgramSpec
from b12x.moe._shared.p8.rates import (
    CSF_ROW_BASE_ENCODING,
    PER_EXPERT_SCHEMA_V2,
    RATE_CODE,
    RATE_TILE_U32,
    csf_inline_geometry,
    decode_row_base_csf_plane,
    pack_row_base_csf_to_block_payload,
)


def _encode_row_base_csf(
    plane: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a uint8 [..., cols] UE8M0 plane into row-base + 1-bit delta + uint32 exceptions."""
    flat = plane.detach().cpu().contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    hist = torch.zeros((rows, 256), dtype=torch.int32)
    hist.scatter_add_(1, flat.to(torch.int64), torch.ones_like(flat, dtype=torch.int32))
    base = (hist[:, :-1] + hist[:, 1:]).argmax(dim=1).to(torch.uint8)
    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = (
        (bits.reshape(rows, -1, 8) << shifts)
        .sum(dim=-1, dtype=torch.int16)
        .to(torch.uint8)
        .contiguous()
    )
    exc_flat = (~in_range).reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    exceptions = flat.reshape(-1)[exc_flat].to(torch.uint8).contiguous()
    exc_index = exc_flat.to(torch.uint32).contiguous()
    return base.contiguous(), bitplane, exceptions, exc_index


class _NpkDecodeAllStates:
    def __init__(self, alphabet: str):
        self.alphabet = alphabet

    @cute.kernel
    def kernel(self, out_lo: cute.Tensor):
        tidx = cute.arch.thread_idx()[0] + cute.arch.block_idx()[0] * Int32(256)
        lo, _ = packed_decode_npk_to_e4m3x8(
            Uint32(tidx), Uint32(tidx), 4, self.alphabet
        )
        out_lo[tidx] = lo

    @cute.jit
    def __call__(self, out_lo: cute.Tensor, stream):
        self.kernel(out_lo).launch(grid=(256, 1, 1), block=(256, 1, 1), stream=stream)


class _NpkFastE2M1DecodeAllStates:
    """Exercise production f16x2 E2M1x8 decoders from npk_decode.py on all 65,536 states."""

    def __init__(self, variant: str):
        self.variant = variant

    @cute.kernel
    def kernel(self, out_packed: cute.Tensor):
        from b12x.moe._shared.p8.kernels.npk_decode import (
            packed_decode_npk_k2_fast_to_e2m1x8,
            packed_decode_npk_p25_fast_to_e2m1x8,
            packed_decode_npk_scalar32_fast_to_e2m1x8,
        )

        tidx = cute.arch.thread_idx()[0] + cute.arch.block_idx()[0] * Int32(256)
        w = Uint32(tidx)
        if cutlass.const_expr(self.variant == "k2"):
            packed = packed_decode_npk_k2_fast_to_e2m1x8(w, w, Int32(0))
        elif cutlass.const_expr(self.variant == "p25"):
            packed = packed_decode_npk_p25_fast_to_e2m1x8(w, w, Int32(0))
        elif cutlass.const_expr(self.variant == "k3"):
            packed = packed_decode_npk_scalar32_fast_to_e2m1x8(
                w, w, Int32(0), Int32(0), Int32(0), 3
            )
        elif cutlass.const_expr(self.variant == "k4"):
            packed = packed_decode_npk_scalar32_fast_to_e2m1x8(
                w, w, Int32(0), Int32(0), Int32(0), 4
            )
        else:
            raise ValueError(f"unexpected variant {self.variant!r}")
        out_packed[tidx] = packed

    @cute.jit
    def __call__(self, out_packed: cute.Tensor, stream):
        self.kernel(out_packed).launch(
            grid=(256, 1, 1), block=(256, 1, 1), stream=stream
        )


class _CsfExpandAllGroups:
    def __init__(self, geom: tuple[int, ...]):
        self.reader = CsfInlineReader(geom)
        self.sections = self.reader.plane.sections
        self.groups_per_sec = self.reader.plane.storage.groups
        self.cg = self.reader.plane.storage.column_groups
        self.sec_rows = self.reader.plane.rows

    @cute.kernel
    def kernel(self, storage: cute.Pointer, out: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        bid_g, bid_e, _ = cute.arch.block_idx()
        smem = cute.arch.alloc_smem(cutlass.Uint8, 512, alignment=16)
        group = Int32(bid_g)
        expert = Int32(bid_e)
        self.reader.stage_compressed(storage, expert, group, smem, Int32(tid))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        self.reader.expand_compressed(storage, group, smem, Int32(tid))
        sec = group // Int32(self.groups_per_sec)
        sg = group % Int32(self.groups_per_sec)
        rg = sg // Int32(self.cg)
        c = sg % Int32(self.cg)
        out_u32 = cute.recast_ptr(out, dtype=cutlass.Uint32)
        smem_addr = smem.toint().to(Int32)
        for q in cutlass.range_constexpr(4):
            row_in_tile = Int32(tid) * Int32(4) + Int32(q)
            w = ld_shared_u32(smem_addr + row_in_tile * Int32(4))
            dst_idx = (
                (Int64(expert) * Int64(self.sections) + Int64(sec))
                * Int64(self.sec_rows)
                + Int64(rg * Int32(128) + row_in_tile)
            ) * Int64(self.cg) + Int64(c)
            st_global_u32((out_u32 + dst_idx).toint(), w)

    @cute.jit
    def __call__(
        self,
        storage: cute.Pointer,
        out: cute.Pointer,
        n_groups: Int32,
        n_experts: Int32,
        stream,
    ):
        self.kernel(storage, out).launch(
            grid=(n_groups, n_experts, 1), block=(32, 1, 1), stream=stream
        )


def _require_sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 GPU required")


@pytest.mark.parametrize("alphabet", ["e4m3", "e2m1"])
def test_npk_inline_ptx_matches_reference_all_65536_states(alphabet: str) -> None:
    _require_sm120()
    dev = torch.device("cuda")
    out_lo = torch.empty(65536, dtype=torch.int32, device=dev)
    runner = _NpkDecodeAllStates(alphabet)
    runner(from_dlpack(out_lo), current_cuda_stream())
    torch.cuda.synchronize()
    got_u8 = ((out_lo.cpu() >> 24) & 0xFF).to(torch.uint8)
    ref_u8 = npk_decode_states_reference(
        torch.arange(65536, dtype=torch.int32), alphabet=alphabet
    )
    got_canon = torch.where(got_u8 == 0x80, torch.zeros_like(got_u8), got_u8)
    ref_canon = torch.where(ref_u8 == 0x80, torch.zeros_like(ref_u8), ref_u8)
    assert torch.equal(got_canon, ref_canon), (
        f"{alphabet} mismatch count: {int((got_canon != ref_canon).sum().item())}/65536"
    )


@pytest.mark.parametrize("variant", ["k2", "p25", "k3", "k4"])
def test_npk_fast_f16x2_e2m1_decoders_match_reference_all_65536_states(
    variant: str,
) -> None:
    """Production f16x2 HMUL2+HFMA2 E2M1x8 decoders match CPU reference with 0/65536 diffs on SM120."""
    _require_sm120()
    from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER

    # E2M1 nibble (0..15) -> canonical E4M3FN byte (-0.0 canonicalized to 0x00).
    e2m1_to_e4m3 = torch.tensor(
        [
            0x00,
            0x30,
            0x38,
            0x3C,
            0x40,
            0x44,
            0x48,
            0x4C,
            0x00,
            0xB0,
            0xB8,
            0xBC,
            0xC0,
            0xC4,
            0xC8,
            0xCC,
        ],
        dtype=torch.uint8,
    )
    dev = torch.device("cuda")
    out_packed = torch.empty(65536, dtype=torch.int32, device=dev)
    runner = _NpkFastE2M1DecodeAllStates(variant)
    runner(from_dlpack(out_packed), current_cuda_stream())
    torch.cuda.synchronize()
    packed_cpu = out_packed.cpu().to(torch.int64) & 0xFFFFFFFF

    states = torch.arange(65536, dtype=torch.int32)
    ref_u8 = npk_decode_states_reference(states, alphabet="e2m1")
    ref_canon = torch.where(ref_u8 == 0x80, torch.zeros_like(ref_u8), ref_u8)

    if variant == "p25":
        # w6 holds the unmixed low 16-bit state in bits [27:24]; w7 holds the
        # pair-mixed state in bits [31:28]. Verify both across all 65,536 states.
        got_w6 = e2m1_to_e4m3[(packed_cpu >> 24) & 0xF]
        assert torch.equal(got_w6, ref_canon), (
            f"p25 w6 mismatch count: {int((got_w6 != ref_canon).sum().item())}/65536"
        )
        mixed_states = (
            (states.to(torch.int64) * PAIR_MIX_MULTIPLIER + PAIR_MIX_INCREMENT) & 0xFFFF
        ).to(torch.int32)
        ref_mixed = npk_decode_states_reference(mixed_states, alphabet="e2m1")
        ref_mixed_canon = torch.where(
            ref_mixed == 0x80, torch.zeros_like(ref_mixed), ref_mixed
        )
        got_w7 = e2m1_to_e4m3[(packed_cpu >> 28) & 0xF]
        assert torch.equal(got_w7, ref_mixed_canon), (
            f"p25 w7 mismatch count: {int((got_w7 != ref_mixed_canon).sum().item())}/65536"
        )
    else:
        # w7 holds the low 16-bit state in bits [31:28] (for k3/k4, w3 also holds it in [15:12]).
        got_w7 = e2m1_to_e4m3[(packed_cpu >> 28) & 0xF]
        assert torch.equal(got_w7, ref_canon), (
            f"{variant} w7 mismatch count: {int((got_w7 != ref_canon).sum().item())}/65536"
        )
        if variant in ("k3", "k4"):
            got_w3 = e2m1_to_e4m3[(packed_cpu >> 12) & 0xF]
            assert torch.equal(got_w3, ref_canon), (
                f"{variant} w3 mismatch count: {int((got_w3 != ref_canon).sum().item())}/65536"
            )


@pytest.mark.parametrize(
    ("experts", "rows", "cols", "group_rows"),
    [
        (8, 2304, 160, 1152),  # W13 geometry (C divisible by 8, 2 sections)
        (8, 5120, 36, None),  # W2 geometry (C divisible by 4 but not 8, 1 section)
    ],
)
def test_row_base_csf_inline_block_payload_roundtrip(
    experts: int, rows: int, cols: int, group_rows: int | None
) -> None:
    _require_sm120()
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(17)
    base_val = torch.randint(
        115, 130, (experts, rows, 1), generator=gen, dtype=torch.int32
    )
    delta = torch.randint(0, 2, (experts, rows, cols), generator=gen, dtype=torch.int32)
    plane = (base_val + delta).to(torch.uint8)
    # Inject ~6% multi-step exceptions across rows and columns.
    exc_mask = torch.rand((experts, rows, cols), generator=gen) < 0.06
    exc_vals = torch.randint(
        105, 142, (experts, rows, cols), generator=gen, dtype=torch.int32
    ).to(torch.uint8)
    plane = torch.where(exc_mask, exc_vals, plane)

    rb, bp, ex, ei = _encode_row_base_csf(plane)
    # Force an exception-free row encoded explicitly with base 247 and zero deltas
    # (and a row with base 246 + 0/1 deltas reaching 247) so the UE8M0 clamp ceiling
    # is verified end-to-end on SM120 hardware.
    row_247 = 0
    row_246 = 1
    ei_i64 = ei.to(torch.int64)
    keep = (ei_i64 < row_247 * cols) | (ei_i64 >= (row_246 + 1) * cols)
    ex = ex[keep].contiguous()
    ei = ei[keep].contiguous()
    rb[row_247] = 247
    bp[row_247].zero_()
    plane[0, row_247, :] = 247
    rb[row_246] = 246
    bp[row_246].fill_(0xAA)
    plane[0, row_246, :] = torch.tensor(
        [246 + (c & 1) for c in range(cols)], dtype=torch.uint8
    )
    assert torch.equal(
        decode_row_base_csf_plane(rb, bp, ex, ei, shape=(experts, rows, cols)), plane
    )

    payload = pack_row_base_csf_to_block_payload(
        rb,
        bp,
        ex,
        ei,
        experts=experts,
        rows=rows,
        columns=cols,
        group_rows=group_rows,
        device=dev,
    )
    sections = 1 if group_rows is None else rows // group_rows
    sec_rows = rows if group_rows is None else group_rows
    geom = csf_inline_geometry(
        experts=experts, section_rows=sec_rows, columns=cols, sections=sections
    )
    out = torch.empty((experts, rows, cols), dtype=torch.uint8, device=dev)
    runner = _CsfExpandAllGroups(geom)
    runner(
        make_ptr(
            cutlass.Uint8,
            payload.storage.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Uint8, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        Int32(sections * (sec_rows // 128) * (cols // 4)),
        Int32(experts),
        current_cuda_stream(),
    )
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), plane)


def test_p8_program_spec_supports_dsv41_geometry_and_csf_inline() -> None:
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec_a = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e4m3",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    spec_b = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    assert spec_a.csf_inline_scales is True
    assert spec_a.alphabet == "e4m3"
    assert spec_b.alphabet == "e2m1"
    assert spec_a != spec_b
    assert (spec_b.experts, spec_b.hidden, spec_b.intermediate, spec_b.topk) == (
        384,
        5120,
        1152,
        6,
    )


def test_p8_csf_inline_rejects_direct_tile_m_32() -> None:
    from b12x.moe._shared.p8.plan import P8LaunchConfig, launch_spec
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8_BACKEND,
        P8_TUNING,
        TrellisMxP8Query,
        _p8_parameter_space,
        _validate_p8_config,
    )

    assert P8_TUNING.query_schema_version == 39
    query_csf = TrellisMxP8Query(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        csf_inline_scales=True,
    )
    space_csf = _p8_parameter_space(query_csf, device=None)
    assert all(cfg["direct_tile_m"] == 0 for cfg in space_csf.configurations())

    bad_cfg = P8LaunchConfig(
        backend=P8_BACKEND,
        direct_tile_m=32,
        grouped_tile_m=0,
        fc1_pipeline_stages=2,
        fc1_warps=4,
        rp2_stride=192,
        mac=0,
    )
    with pytest.raises(ValueError, match="direct_tile_m=32 is unsupported"):
        _validate_p8_config(query_csf, bad_cfg, device=None)

    opts_csf = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec_csf = P8ProgramSpec.from_options(
        opts_csf,
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    with pytest.raises(ValueError, match="direct_tile_m=32 is unsupported"):
        launch_spec(spec_csf, bad_cfg)

    query_dense = TrellisMxP8Query(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        csf_inline_scales=False,
    )
    space_dense = _p8_parameter_space(query_dense, device=None)
    assert {cfg["direct_tile_m"] for cfg in space_dense.configurations()} == {0, 32}
    _validate_p8_config(query_dense, bad_cfg, device=None)


def test_p8_e384_and_m256_csf_smem_budgets_fit_default_48kib() -> None:
    from b12x.moe._shared.p8.kernels.grouped_fc2_grid376 import (
        P8CoupledPrefillFC2Kernel,
    )
    from b12x.moe._shared.p8.kernels.route_hoist_prefill import (
        P8CoupledPrefillFC1Kernel,
        P8MixedPartitionKernel,
    )

    assert P8MixedPartitionKernel.shared_words >= 2592

    fc1 = P8CoupledPrefillFC1Kernel(trellis_bits=4)
    assert fc1.coop_super_offset >= 388 * 4
    assert fc1.coop_shared_bytes <= 49152

    fc2 = P8CoupledPrefillFC2Kernel(trellis_bits=4)
    assert fc2.coop_super_offset >= 388 * 4
    assert fc2.coop_shared_bytes <= 49152
    assert fc2.coop_n64_asfa_bytes == fc2.coop_n64_sfb_offset + 512
    assert fc2.coop_n64_dec_b_start + 2 * fc2.coop_n64_dec_b_slot_bytes <= 49152


@pytest.mark.parametrize("route_dtype", [torch.float32, torch.float16])
def test_p8_coupled_topk6_reducer_matches_reference(route_dtype: torch.dtype) -> None:
    _require_sm120()
    from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(41)
    m, hidden, experts, inter = 37, 5120, 384, 1152
    routes6 = (
        torch.randn((m, 6, hidden), generator=gen, device=dev, dtype=torch.float32)
        * 0.25
    )
    if route_dtype == torch.float16:
        routes6 = routes6.to(torch.float16)
    weights6 = torch.rand((m, 6), generator=gen, device=dev, dtype=torch.float32)
    weights6[0, 2] = 0.0
    weights6[5, 0] = 0.0

    # Pad to topk=8 with two dropped (-1) routes carrying positive nonzero weights
    # and poisoned NaN partials, plus a 4-byte-aligned (non-16-byte-aligned)
    # contiguous FP32 weight view storage[1:].view(m, 8), so topk==6 is verified
    # bit-for-bit against topk==8 while also exercising dropped-ID skipping and
    # 4-byte-aligned scalar weight loads.
    ids6 = torch.randint(
        0, experts, (m, 6), generator=gen, device=dev, dtype=torch.int32
    )
    ids8 = torch.cat(
        (ids6, torch.full((m, 2), -1, device=dev, dtype=torch.int32)), dim=1
    ).contiguous()
    poison = torch.full((m, 2, hidden), float("nan"), device=dev, dtype=route_dtype)
    routes8 = torch.cat((routes6, poison), dim=1).contiguous()
    weights8_aligned = torch.cat(
        (
            weights6,
            torch.full((m, 2), 0.75, device=dev, dtype=torch.float32),
        ),
        dim=1,
    ).contiguous()
    w8_storage = torch.empty(m * 8 + 1, device=dev, dtype=torch.float32)
    weights8 = w8_storage[1:].view(m, 8)
    weights8.copy_(weights8_aligned)
    assert weights8.is_contiguous() and weights8.data_ptr() % 4 == 0
    assert weights8.data_ptr() % 16 != 0
    scale_component = (
        0.5
        + torch.rand(
            hidden + experts * 3 * inter + hidden,
            generator=gen,
            device=dev,
            dtype=torch.float32,
        )
        * 1.5
    ).to(torch.float16)

    out6 = torch.empty((m, hidden), device=dev, dtype=torch.bfloat16)
    out8 = torch.empty((m, hidden), device=dev, dtype=torch.bfloat16)
    k6 = P8CoupledTopKSumKernel(topk=6, hidden=hidden, experts=experts)
    k8 = P8CoupledTopKSumKernel(topk=8, hidden=hidden, experts=experts)
    stream = current_cuda_stream()
    if route_dtype == torch.float32:
        k6(
            make_ptr(
                cutlass.Float32,
                routes6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Int32,
                ids6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.BFloat16,
                out6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            stream,
        )
        k8(
            make_ptr(
                cutlass.Float32,
                routes8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Int32,
                ids8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.BFloat16,
                out8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            stream,
        )
    else:
        k6.launch_fp16(
            make_ptr(
                cutlass.Uint16,
                routes6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Int32,
                ids6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Float16,
                scale_component.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            Int32(inter),
            stream,
        )
        k8.launch_fp16(
            make_ptr(
                cutlass.Uint16,
                routes8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Int32,
                ids8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Float16,
                scale_component.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            Int32(inter),
            stream,
        )
    torch.cuda.synchronize()
    assert torch.isfinite(out6).all()
    assert torch.equal(out6, out8)


def test_p8_native_compile_version_and_contract_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin glm53.p8.native.tp compile version (42), option pruning, and carveout/signatures."""
    import dataclasses
    import inspect
    import json

    from b12x.moe._shared.kernels import w4a8_npk_decode
    from b12x.moe._shared.p8 import options as p8_options
    from b12x.moe._shared.p8 import p8_native_kernel
    from b12x.moe._shared.p8.kernels import npk_decode, p8_small_m
    from b12x.moe.fused_moe import _tuning

    # Candidate contract version stays >= #69 (81).
    assert _tuning.TUNING.candidate_contract_version >= 81

    # Pruned P8 options are completely absent from P8RuntimeOptions and P8ProgramSpec.
    pruned = {
        "fc1_warp_quant",
        "tile_major_tasks",
        "fc1_a_swizzle_rotate",
        "fc1_exact_staging",
    }
    opt_fields = {f.name for f in dataclasses.fields(p8_options.P8RuntimeOptions)}
    spec_fields = {f.name for f in dataclasses.fields(P8ProgramSpec)}
    assert pruned.isdisjoint(opt_fields)
    assert pruned.isdisjoint(spec_fields)
    assert "csf_inline_scales" in opt_fields
    assert "csf_inline_scales" in spec_fields
    assert p8_options.GLM53_PER_EXPERT_SERVING_OPTIONS == dataclasses.replace(
        p8_options.GLM53_SERVING_OPTIONS,
        compact_scale_storage=True,
        compact_input_storage=True,
    )

    # p8_small_m launch uses preferred_smem_carveout=100 alongside min_blocks_per_mp=2.
    small_m_src = inspect.getsource(p8_small_m.P8SmallMPhase2Kernel.__call__)
    assert "min_blocks_per_mp=2" in small_m_src
    assert "preferred_smem_carveout=100" in small_m_src

    # Unused allow_k4 parameter is removed from w4a8_trellis_task_pair_words.
    assert (
        "allow_k4"
        not in inspect.signature(npk_decode.w4a8_trellis_task_pair_words).parameters
    )

    # Non-P8 W4A8 NPK decode declares alphabet parameter and rejects non-e4m3.
    assert (
        "alphabet"
        in inspect.signature(
            w4a8_npk_decode._w4a8_trellis_pair_words_codebook
        ).parameters
    )
    assert (
        "alphabet"
        in inspect.signature(w4a8_npk_decode._w4a8_npk_decode_both).parameters
    )

    # Pin glm53.p8.native.tp compile version (42) via CPU-only _build_arm trace capture.
    captured_specs = []

    def _fake_compile(*_args, **kwargs):
        captured_specs.append(kwargs["compile_spec"])
        return object()

    monkeypatch.setattr(p8_native_kernel, "b12x_compile", _fake_compile)
    monkeypatch.setattr(p8_native_kernel, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(p8_native_kernel, "attach_programs", lambda obj, *_a: obj)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    p8_native_kernel._build_arm(spec, (True, True, 16, 192, False, False))
    assert len(captured_specs) == 1
    compile_spec = captured_specs[0]
    assert compile_spec.kernel_id == "glm53.p8.native.tp"
    assert p8_native_kernel.P8_NATIVE_COMPILE_VERSION == 51
    assert compile_spec.version == p8_native_kernel.P8_NATIVE_COMPILE_VERSION
    payload = json.loads(compile_spec.json_key)
    field_map = (
        dict(payload["facts"])
        if isinstance(payload["facts"], list)
        else payload["facts"]
    )
    assert field_map["csf_inline_scales"] == 1
    assert field_map["alphabet"] == "e2m1"
    assert field_map["experts"] == 384
    assert "swiglu_limit" in field_map
    assert "strip_reduce" not in field_map
    assert pruned.isdisjoint(field_map)


@pytest.mark.parametrize(
    ("alphabet", "compander"), [("e2m1", "1.4"), ("hybrid", "2.0")]
)
def test_non_p8_trellismx_fallback_rejects_non_e4m3_alphabet(
    alphabet: str, compander: str
) -> None:
    """Unattached non-e4m3 TrellisMX bundles must fail closed on non-P8 fallback."""
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts

    gen = torch.Generator().manual_seed(7)
    experts, hidden, inter, bits, top_k = 32, 512, 256, 4, 4
    tensors = {
        "w13_trellis": torch.randint(
            0,
            1 << 15,
            (2, experts, hidden // 16, inter // 16, 16 * bits),
            generator=gen,
            dtype=torch.int16,
        ),
        "w2_trellis": torch.randint(
            0,
            1 << 15,
            (experts, inter // 16, hidden // 16, 16 * bits),
            generator=gen,
            dtype=torch.int16,
        ),
        "w13_scale_ue8m0": torch.full(
            (experts, 2 * inter, hidden // 32), 127, dtype=torch.uint8
        ),
        "w2_scale_ue8m0": torch.full(
            (experts, hidden, inter // 32), 127, dtype=torch.uint8
        ),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * inter), dtype=torch.float16
        ),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
    }
    metadata = {
        "law": "procedural-npk",
        "compander_scale": compander,
        "alphabet": alphabet,
        "scale": "ue8m0-k32",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "activation": "silu-cap10",
        "bits": str(bits),
        "hidden": str(hidden),
        "experts_start": "0",
        "experts_end": str(experts),
        "intermediate_per_rank": str(inter),
        "topk": str(top_k),
        "world_size": "1",
        "slice_begin": "0",
        "slice_end": str(inter),
        "schema": "test-trellismx-sidecar.v1",
    }
    prepared = prepare_trellismx_experts(
        tensors,
        metadata,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        device=torch.device("cpu"),
    )
    assert prepared._impl.representation.value.trellis_alphabet == alphabet
    with pytest.raises(ValueError, match="alphabet='e4m3' only"):
        moe.plan_execution(
            experts=prepared,
            capacity=moe.ExecutionCapacity(max_tokens=8, top_k=top_k),
        )


def test_p8_admitted_top12_geometry_has_nonempty_space_and_valid_default() -> None:
    """Admitted top-k=12 geometry (E=384, M=16, direct_tokens=16) has a nonempty space and legal default."""
    from b12x.moe._shared.p8.launch import P8LaunchConfig
    from b12x.moe._shared.p8.plan import p8_scratch_layout_for
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8_BACKEND,
        P8_TUNING,
        TrellisMxP8Query,
        _p8_parameter_space,
        _validate_p8_config,
    )

    for csf_inline in (False, True):
        for num_tokens, top_k, expected_stride in (
            (16, 12, 256),
            (17, 12, 256),
            (16, 16, 320),
            (16, 384, 6208),
        ):
            query = TrellisMxP8Query(
                backend=P8_BACKEND,
                package="b12x",
                options="dsv41",
                num_experts=384,
                hidden_size=4096,
                intermediate_size=512,
                top_k=top_k,
                num_tokens=num_tokens,
                bits=4,
                rate_set=("k2", "k3", "k4"),
                direct_tokens=16,
                csf_inline_scales=csf_inline,
            )
            space = _p8_parameter_space(query, device=None)
            configs = [cfg for _, cfg in P8_TUNING.choices(query, None)]
            assert len(configs) > 0, (csf_inline, num_tokens, top_k)
            assert len(list(space.configurations())) > 0
            default = P8_TUNING.default_config(query, None)
            assert default.rp2_stride == expected_stride
            assert default in configs
            P8_TUNING.validate_config(query, default, None)
            with pytest.raises(ValueError, match="must exceed"):
                _validate_p8_config(query, P8LaunchConfig.serving(), None)

    spec_top12 = P8ProgramSpec.from_options(
        P8RuntimeOptions(),
        rate_set=("k2", "k3", "k4"),
        alphabet="hybrid",
        experts=384,
        hidden=4096,
        intermediate=512,
        topk=12,
    )
    assert spec_top12.rp2_stride == 256
    layout = p8_scratch_layout_for(spec_top12, 16)
    assert layout.region("packed_a").nbytes // spec_top12.hidden >= 256 + 16
    assert layout.region("scale_flat").nbytes >= (256 + 16) * (spec_top12.hidden // 32)


def test_row_base_csf_pack_preserves_valid_base_247() -> None:
    """Packing preserves UE8M0 base 247 with zero deltas and clears saturated increments."""
    from b12x.moe._shared.p8.rates import decode_csf_block_payload_storage

    experts, rows, cols = 2, 256, 16
    total_rows = experts * rows
    rb = torch.full((total_rows,), 127, dtype=torch.uint8)
    bp = torch.zeros((total_rows, cols // 8), dtype=torch.uint8)

    # Row 0: exception-free base 247, zero deltas -> must decode to 247 everywhere.
    rb[0] = 247
    bp[0] = 0
    # Row 1: saturated base 247 with nonzero delta bits -> increments cleared -> 247 everywhere.
    rb[1] = 247
    bp[1] = 0xFF
    # Row 2: saturated base 250 with delta bits -> clamped to 247, increments cleared -> 247.
    rb[2] = 250
    bp[2] = 0xAA
    # Row 3: base 246 with alternating 0/1 deltas -> decodes to 246 and 247.
    rb[3] = 246
    bp[3] = 0xAA
    # Row 4: base 247 with an in-range exception (120) and an above-ceiling exception (250 -> 247).
    rb[4] = 247
    bp[4] = 0
    ex = torch.tensor([120, 250], dtype=torch.uint8)
    ei = torch.tensor([4 * cols + 3, 4 * cols + 9], dtype=torch.uint32)

    payload = pack_row_base_csf_to_block_payload(
        rb,
        bp,
        ex,
        ei,
        experts=experts,
        rows=rows,
        columns=cols,
        group_rows=128,
        device=torch.device("cpu"),
    )
    decoded = decode_csf_block_payload_storage(
        payload.storage,
        experts=experts,
        section_rows=128,
        columns=cols,
        sections=2,
    )
    assert torch.equal(decoded[0, 0], torch.full((cols,), 247, dtype=torch.uint8))
    assert torch.equal(decoded[0, 1], torch.full((cols,), 247, dtype=torch.uint8))
    assert torch.equal(decoded[0, 2], torch.full((cols,), 247, dtype=torch.uint8))
    assert torch.equal(
        decoded[0, 3],
        torch.tensor([246 + (c & 1) for c in range(cols)], dtype=torch.uint8),
    )
    expected_row4 = torch.full((cols,), 247, dtype=torch.uint8)
    expected_row4[3] = 120
    expected_row4[9] = 247
    assert torch.equal(decoded[0, 4], expected_row4)


def test_decode_csf_block_payload_expert_chunk_cuda_and_oob() -> None:
    """Chunked CSF decode handles exceptions on CUDA (avoiding uint16 index_cuda) and rejects high-bit OOB positions."""
    from b12x.moe._shared.p8.rates import (
        decode_csf_block_payload_expert_chunk,
        decode_csf_block_payload_storage,
        validate_csf_block_payload_storage,
    )

    experts, rows, cols, sec_rows = 4, 256, 16, 128
    gen = torch.Generator(device="cpu").manual_seed(41)
    base_val = torch.randint(
        118, 130, (experts, rows, 1), generator=gen, dtype=torch.int32
    )
    delta = torch.randint(0, 2, (experts, rows, cols), generator=gen, dtype=torch.int32)
    plane = (base_val + delta).to(torch.uint8)
    exc_mask = torch.rand((experts, rows, cols), generator=gen) < 0.08
    exc_vals = torch.randint(
        105, 145, (experts, rows, cols), generator=gen, dtype=torch.int32
    ).to(torch.uint8)
    plane = torch.where(exc_mask, exc_vals, plane)
    # Guarantee boundary group positions (0 and 511) are exercised as exceptions.
    plane[0, 0, 0] = 99
    plane[0, 127, 3] = 160
    plane[3, 255, 15] = 175
    rb, bp, ex, ei = _encode_row_base_csf(plane)
    assert ex.numel() > 0

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        payload = pack_row_base_csf_to_block_payload(
            rb,
            bp,
            ex,
            ei,
            experts=experts,
            rows=rows,
            columns=cols,
            group_rows=sec_rows,
            device=dev,
        )
        chunk0 = decode_csf_block_payload_expert_chunk(
            payload.storage,
            experts=experts,
            section_rows=sec_rows,
            columns=cols,
            sections=2,
            expert_start=0,
            expert_end=2,
        )
        chunk1 = decode_csf_block_payload_expert_chunk(
            payload.storage,
            experts=experts,
            section_rows=sec_rows,
            columns=cols,
            sections=2,
            expert_start=2,
            expert_end=4,
        )
        assert chunk0.device.type == dev.type
        assert chunk1.device.type == dev.type
        assert torch.equal(torch.cat((chunk0, chunk1), dim=0).cpu(), plane)

        decoded = decode_csf_block_payload_storage(
            payload.storage,
            experts=experts,
            section_rows=sec_rows,
            columns=cols,
            sections=2,
            chunk_experts=2,
        )
        assert decoded.device.type == dev.type
        assert torch.equal(decoded.cpu(), plane)

        # Corrupt the first exception position to 0xFFFF (-1 as int16) and confirm unsigned mask catches OOB.
        layout, _, _ = validate_csf_block_payload_storage(
            payload.storage,
            experts=experts,
            section_rows=sec_rows,
            columns=cols,
            sections=2,
        )
        bad_storage = payload.storage.clone()
        bad_storage[layout.source_records : layout.source_records + 2].fill_(0xFF)
        with pytest.raises(ValueError, match="exception position out of bounds"):
            decode_csf_block_payload_expert_chunk(
                bad_storage,
                experts=experts,
                section_rows=sec_rows,
                columns=cols,
                sections=2,
                expert_start=0,
                expert_end=experts,
            )


@pytest.mark.parametrize(
    "bad_indices",
    [
        [5, 5],  # duplicate coordinate
        [10, 5],  # descending coordinates
    ],
)
def test_row_base_csf_rejects_duplicate_and_descending_exception_indices(
    bad_indices: list[int],
) -> None:
    """Both dense and inline CSF loaders enforce strictly increasing exception indices."""
    from b12x.moe._shared.p8.rates import sha256_row_base_csf_plane

    experts, rows, cols = 2, 256, 16
    total_rows = experts * rows
    rb = torch.full((total_rows,), 127, dtype=torch.uint8)
    bp = torch.zeros((total_rows, cols // 8), dtype=torch.uint8)
    ex = torch.tensor([120, 121], dtype=torch.uint8)
    ei = torch.tensor(bad_indices, dtype=torch.uint32)

    with pytest.raises(ValueError, match="strictly increasing"):
        decode_row_base_csf_plane(rb, bp, ex, ei, shape=(experts, rows, cols))
    with pytest.raises(ValueError, match="strictly increasing"):
        sha256_row_base_csf_plane(rb, bp, ex, ei, shape=(experts, rows, cols))
    with pytest.raises(ValueError, match="strictly increasing"):
        pack_row_base_csf_to_block_payload(
            rb,
            bp,
            ex,
            ei,
            experts=experts,
            rows=rows,
            columns=cols,
            group_rows=128,
            device=torch.device("cpu"),
        )


def _synthetic_per_expert_v2_csf_sidecar(
    *,
    alphabet: str = "e2m1",
    compander_scale: str | None = "1.4",
    experts: int = 4,
    hidden: int = 512,
    intermediate: int = 128,
    world_size: int = 2,
    layer: int = 0,
    rank: int = 0,
):
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER

    gen = torch.Generator(device="cpu").manual_seed(29)
    rates_order = ("k2", "k3")
    counts = {"k2": 2, "p25": 0, "k3": 2, "k4": 0}
    expert_rate_u8 = torch.tensor(
        [RATE_CODE["k2"], RATE_CODE["k2"], RATE_CODE["k3"], RATE_CODE["k3"]],
        dtype=torch.uint8,
    )
    expert_slot_u16 = torch.tensor([0, 1, 0, 1], dtype=torch.uint16)

    w13_scale = torch.randint(
        118,
        132,
        (experts, 2 * intermediate, hidden // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w2_scale = torch.randint(
        118,
        132,
        (experts, hidden, intermediate // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_scale)
    w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_scale)

    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate_u8,
        "expert_slot_u16": expert_slot_u16,
        "w13_scale_csf_base": w13_rb,
        "w13_scale_csf_bitplane": w13_bp,
        "w13_scale_csf_exceptions": w13_ex,
        "w13_scale_csf_exc_index": w13_ei,
        "w2_scale_csf_base": w2_rb,
        "w2_scale_csf_bitplane": w2_bp,
        "w2_scale_csf_exceptions": w2_ex,
        "w2_scale_csf_exc_index": w2_ei,
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * intermediate), dtype=torch.float16
        ),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        count = counts[rate]
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (2, count, hidden // 16, intermediate // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (count, intermediate // 16, hidden // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
    metadata: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": str(layer),
        "rank": str(rank),
        "tp_size": str(world_size),
        "world_size": str(world_size),
        "law": "procedural-npk",
        "alphabet": alphabet,
        "scale": "ue8m0-k32",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "b" * 64,
        "csf_encoding": CSF_ROW_BASE_ENCODING,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        **{f"experts_{rate}": str(count) for rate, count in counts.items()},
    }
    if compander_scale is not None:
        metadata["compander_scale"] = compander_scale
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])
    return tensors, metadata


@pytest.mark.parametrize("csf_inline", [False, True])
def test_p8_native_honors_csf_scale_digests_in_dense_and_inline_modes(
    csf_inline: bool,
) -> None:
    """Declared W13/W2 UE8M0 SHA-256 digests are enforced identically in dense and inline CSF modes."""
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource

    tensors, metadata = _synthetic_per_expert_v2_csf_sidecar()
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=csf_inline,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=torch.device("cpu"),
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=2,
        hidden=512,
        intermediate=128,
        options=opts,
    )
    assert rt.csf_inline_scales is csf_inline
    assert rt.alphabet == "e2m1"

    for key in ("sha256_w13_scale_ue8m0", "sha256_w2_scale_ue8m0"):
        stale_meta = dict(metadata)
        stale_meta[key] = "0" * 64
        with pytest.raises(
            RuntimeError,
            match=f"expanded CSF scale hash mismatch for {key.removeprefix('sha256_')}",
        ):
            P8NativeTPMoE(
                P8TensorSource(tensors, stale_meta),
                device=torch.device("cpu"),
                tp_rank=0,
                world_size=2,
                layer=0,
                topk=2,
                hidden=512,
                intermediate=128,
                options=opts,
            )


@pytest.mark.parametrize(
    ("alphabet", "compander", "match"),
    [
        ("e2m1", "2.0", "compander_scale must be 1.4"),
        ("hybrid", "1.4", "compander_scale must be 2.0"),
        ("e4m3", "1.4", "compander_scale must be 2.0"),
        ("e2m1", None, "missing required field 'compander_scale'"),
    ],
)
def test_p8_native_validates_per_expert_v2_compander_scale(
    alphabet: str, compander: str | None, match: str
) -> None:
    """Direct P8NativeTPMoE construction rejects inconsistent alphabet/compander_scale metadata."""
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource

    tensors, metadata = _synthetic_per_expert_v2_csf_sidecar(
        alphabet=alphabet, compander_scale=compander
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    with pytest.raises(RuntimeError, match=match):
        P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            device=torch.device("cpu"),
            tp_rank=0,
            world_size=2,
            layer=0,
            topk=2,
            hidden=512,
            intermediate=128,
            options=opts,
        )


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["--bench", "--bench-iters", "0"], "--bench-iters must be positive"),
        (["--bench", "--bench-warmup", "-1"], "--bench-warmup must be non-negative"),
    ],
)
def test_p8_example_cli_validates_bench_arguments(args: list[str], match: str) -> None:
    """Example CLI rejects non-positive --bench-iters and negative --bench-warmup before loading."""
    import subprocess
    import sys
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[4]
        / "examples"
        / "experimental"
        / "b12x_trellismx_p8_runtime.py"
    )
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert match in proc.stderr


def _synthetic_per_expert_v2_dense_sidecar(
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    rates_order: tuple[str, ...] = ("k2", "k4"),
    alphabet: str = "e4m3",
    world_size: int = 2,
    layer: int = 0,
    rank: int = 0,
):
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER

    gen = torch.Generator(device="cpu").manual_seed(71)
    counts = {r: 0 for r in ("k2", "p25", "k3", "k4")}
    expert_rate = torch.empty(experts, dtype=torch.uint8)
    expert_slot = torch.empty(experts, dtype=torch.uint16)
    for e in range(experts):
        r = rates_order[e % len(rates_order)]
        expert_rate[e] = RATE_CODE[r]
        expert_slot[e] = counts[r]
        counts[r] += 1
    w13_scale = torch.randint(
        120,
        124,
        (experts, 2 * intermediate, hidden // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w2_scale = torch.randint(
        120,
        124,
        (experts, hidden, intermediate // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate,
        "expert_slot_u16": expert_slot,
        "w13_scale_ue8m0": w13_scale,
        "w2_scale_ue8m0": w2_scale,
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * intermediate), dtype=torch.float16
        ),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        cnt = counts[rate]
        if cnt == 0:
            continue
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (2, cnt, hidden // 16, intermediate // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (cnt, intermediate // 16, hidden // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
    metadata: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": str(layer),
        "rank": str(rank),
        "tp_size": str(world_size),
        "world_size": str(world_size),
        "law": "procedural-npk",
        "alphabet": alphabet,
        "compander_scale": "2.0" if alphabet in ("e4m3", "hybrid") else "1.4",
        "scale": "ue8m0-k32",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "b" * 64,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        **{f"experts_{r}": str(c) for r, c in counts.items()},
    }
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])
    return tensors, metadata


def test_p8_direct_split_k_large_batch_no_scale_overlap() -> None:
    """Direct RP2 split-K partials start past all live residual scale rows (M=192, H=5120, I=256)."""
    _require_sm120()
    from b12x.moe._shared.p8.launch import P8LaunchConfig
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )

    dev = torch.device("cuda")
    experts, hidden, intermediate, topk, tokens = 64, 5120, 256, 1, 192
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=tokens,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    assert rt.program_spec.rp2_stride == 256

    torch.manual_seed(101)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (torch.arange(tokens, device=dev, dtype=torch.int32) % experts).reshape(
        tokens, topk
    )
    w = torch.ones(tokens, topk, device=dev, dtype=torch.float32)

    # Split-K=4 direct RP2 (tile_m=16, live residual scales occupy 71,680 bytes > 65,536).
    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, tokens, 0), tokens
    )
    (spec_split,) = rt.scratch_specs(dev, tokens)
    scratch_split = torch.full(
        (spec_split.nbytes,), 0x5A, dtype=torch.uint8, device=dev
    )
    out_split = torch.empty_like(x)
    rt(x, w, ids, out=out_split, scratch=scratch_split)

    # Unsplit direct RP2 reference (direct_tile_m=32 disables FC1 split-K while keeping exact RP2 math).
    cfg_unsplit = P8LaunchConfig(direct_tile_m=32, rp2_stride=256)
    unsplit_spec = rt.launch_spec(cfg_unsplit)
    rt.install_compiled_programs(
        compile_p8_programs(unsplit_spec, tokens, 0), tokens, cfg_unsplit
    )
    (spec_unsplit,) = rt.scratch_specs(dev, tokens, cfg_unsplit)
    scratch_unsplit = torch.full(
        (spec_unsplit.nbytes,), 0x5A, dtype=torch.uint8, device=dev
    )
    out_unsplit = torch.empty_like(x)
    rt(x, w, ids, out=out_unsplit, scratch=scratch_unsplit, config=cfg_unsplit)
    torch.cuda.synchronize()

    assert torch.isfinite(out_split).all()
    diff = (out_split.float() - out_unsplit.float()).abs()
    rms = float(out_unsplit.float().pow(2).mean().sqrt().item())
    assert rms > 0.1
    assert float(diff.max().item()) <= 0.0625
    assert float(diff[153:].max().item()) <= 0.0625


def test_p8_direct_single_expert_more_tasks_than_ctas() -> None:
    """Single-expert direct RP2 with >752 FC2 tasks keeps its work counter disjoint from expert_tile_base[1]."""
    _require_sm120()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )

    dev = torch.device("cuda")
    experts, hidden, intermediate, topk, tokens = 1, 1024, 256, 1, 129
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=192,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )

    torch.manual_seed(202)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = torch.zeros(tokens, topk, device=dev, dtype=torch.int32)
    w = torch.ones(tokens, topk, device=dev, dtype=torch.float32)

    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, tokens, 0), tokens
    )
    (spec_batch,) = rt.scratch_specs(dev, tokens)
    scratch_batch = torch.full(
        (spec_batch.nbytes,), 0x5A, dtype=torch.uint8, device=dev
    )
    out_batch = torch.empty_like(x)
    rt(x, w, ids, out=out_batch, scratch=scratch_batch)

    rt.install_compiled_programs(compile_p8_programs(rt.program_spec, 1, 0), 1)
    (spec_one,) = rt.scratch_specs(dev, 1)
    scratch_one = torch.zeros((spec_one.nbytes,), dtype=torch.uint8, device=dev)
    out_per_token = torch.empty_like(x)
    for i in range(tokens):
        rt(
            x[i : i + 1],
            w[i : i + 1],
            ids[i : i + 1],
            out=out_per_token[i : i + 1],
            scratch=scratch_one,
        )
    torch.cuda.synchronize()

    assert torch.isfinite(out_batch).all()
    diff = (out_batch.float() - out_per_token.float()).abs()
    assert float(out_per_token.float().pow(2).mean().sqrt().item()) > 0.1
    assert float(diff.max().item()) <= 0.0625


def test_p8_csf_inline_grouped_m32_policy_and_rejection(monkeypatch) -> None:
    """Small-intermediate or uniform inline CSF promotes grouped policy to M64 and rejects grouped_tile_m=32."""
    from b12x.moe._shared.p8 import p8_native_kernel
    from b12x.moe._shared.p8.launch import P8LaunchConfig
    from b12x.moe._shared.p8.plan import arm_key, launch_spec
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8_BACKEND,
        TrellisMxP8Query,
        _p8_parameter_space,
        _validate_p8_config,
    )

    opts_csf = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec_i128_csf = P8ProgramSpec.from_options(
        opts_csf,
        rate_set=("k2", "p25", "k3", "k4"),
        alphabet="e2m1",
        experts=4,
        hidden=512,
        intermediate=128,
        topk=2,
    )
    # Default grouped policy at 17 tokens promotes M32 -> M64 when I < 256.
    assert arm_key(spec_i128_csf, True, False, 17)[2] == 64

    # Mixed-rate I >= 256 keeps CSF-capable grouped M32 (M16 1-plane path) at 17 tokens.
    spec_i256_csf = P8ProgramSpec.from_options(
        opts_csf,
        rate_set=("k2", "p25", "k3", "k4"),
        alphabet="e2m1",
        experts=4,
        hidden=512,
        intermediate=256,
        topk=2,
    )
    assert arm_key(spec_i256_csf, True, False, 17)[2] == 32

    # Uniform-rate inline CSF cannot use M16 1-plane even at I >= 256 -> promotes to M64.
    spec_uniform_csf = P8ProgramSpec.from_options(
        opts_csf,
        rate_set=("k4",),
        alphabet="e4m3",
        experts=4,
        hidden=512,
        intermediate=256,
        topk=2,
    )
    assert arm_key(spec_uniform_csf, True, False, 17)[2] == 64

    # Non-E4M3 dense at I=128 also promotes grouped M32 -> M64 instead of falling back to E4M3-only dynamic kernel.
    spec_i128_e2m1_dense = P8ProgramSpec.from_options(
        P8RuntimeOptions(compact_scale_storage=True, compact_input_storage=True),
        rate_set=("k2", "p25", "k3", "k4"),
        alphabet="e2m1",
        experts=4,
        hidden=512,
        intermediate=128,
        topk=2,
    )
    assert arm_key(spec_i128_e2m1_dense, True, False, 17)[2] == 64

    # Explicit grouped_tile_m=32 is rejected before compilation on options, launch_spec, and tuning validation.
    opts_bad_m32 = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        grouped_tile_m=32,
    )
    with pytest.raises(ValueError, match="grouped_tile_m=32 is unsupported"):
        P8ProgramSpec.from_options(
            opts_bad_m32,
            rate_set=("k2", "p25", "k3", "k4"),
            alphabet="e4m3",
            experts=4,
            hidden=512,
            intermediate=128,
            topk=2,
        )
    bad_cfg = P8LaunchConfig(grouped_tile_m=32)
    with pytest.raises(ValueError, match="grouped_tile_m=32 is unsupported"):
        launch_spec(spec_i128_csf, bad_cfg)
    with pytest.raises(ValueError, match="grouped_tile_m=32 is unsupported"):
        launch_spec(spec_uniform_csf, bad_cfg)
    with pytest.raises(ValueError, match="grouped_tile_m=32 is unsupported"):
        launch_spec(spec_i128_e2m1_dense, bad_cfg)

    # _build_arm itself fails closed before invoking b12x_compile if forced onto a non-CSF M32 arm.
    compile_calls = []
    monkeypatch.setattr(
        p8_native_kernel,
        "b12x_compile",
        lambda *_a, **_kw: compile_calls.append(1) or object(),
    )
    with pytest.raises(ValueError, match="csf_inline_scales=True is unsupported"):
        p8_native_kernel._build_arm(spec_i128_csf, (True, False, 32, 0, 0, 0))
    assert compile_calls == []

    # Tuning space excludes grouped_tile_m=32 for both M=17 and M=512 when I=128 inline CSF (or e2m1 dense).
    for num_tokens in (17, 512):
        for csf_inline, alphabet in ((True, "e4m3"), (True, "e2m1"), (False, "e2m1")):
            q_i128 = TrellisMxP8Query(
                backend=P8_BACKEND,
                package="b12x.moe._shared.p8",
                options="small",
                num_experts=4,
                hidden_size=512,
                intermediate_size=128,
                top_k=2,
                num_tokens=num_tokens,
                bits=4,
                rate_set=("k2", "p25", "k3", "k4"),
                direct_tokens=16,
                csf_inline_scales=csf_inline,
                alphabet=alphabet,
            )
            space = _p8_parameter_space(q_i128, device=None)
            assert {cfg["grouped_tile_m"] for cfg in space.configurations()} == {0}
            with pytest.raises(ValueError, match="grouped_tile_m=32 is unsupported"):
                _validate_p8_config(q_i128, bad_cfg, device=None)
            _validate_p8_config(q_i128, P8LaunchConfig(grouped_tile_m=64), device=None)

    # Mixed-rate I=256 inline CSF at M=512 still admits grouped_tile_m=32 in tuning and validation.
    q_i256 = TrellisMxP8Query(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=4,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
        num_tokens=512,
        bits=4,
        rate_set=("k2", "p25", "k3", "k4"),
        direct_tokens=16,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    space_i256 = _p8_parameter_space(q_i256, device=None)
    assert {cfg["grouped_tile_m"] for cfg in space_i256.configurations()} == {0, 32}
    _validate_p8_config(q_i256, bad_cfg, device=None)


@pytest.mark.parametrize(
    ("alphabet", "compander", "compact_input"),
    [
        ("e2m1", "1.4", True),
        ("e4m3", "2.0", True),
        ("e2m1", "1.4", False),
    ],
)
def test_p8_native_csf_inline_vs_dense_17_tokens_small_intermediate(
    alphabet: str, compander: str, compact_input: bool
) -> None:
    """17-token launch on the 4-expert H=512 I=128 CSF fixture matches expanded dense scales on SM120."""
    _require_sm120()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.moe._shared.p8.plan import arm_key

    dev = torch.device("cuda")
    tokens, hidden, intermediate, topk = 17, 512, 128, 2
    tensors, metadata = _synthetic_per_expert_v2_csf_sidecar(
        alphabet=alphabet, compander_scale=compander
    )

    torch.manual_seed(303)
    x = (
        torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
    ).contiguous()
    ids = torch.randint(0, 4, (tokens, topk), device=dev, dtype=torch.int32)
    for row in range(tokens):
        if ids[row, 0] == ids[row, 1]:
            ids[row, 1] = (ids[row, 0] + 1) % 4
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    )

    outputs = {}
    for csf_inline in (False, True):
        opts = P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=compact_input,
            csf_inline_scales=csf_inline,
        )
        rt = P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            device=dev,
            tp_rank=0,
            world_size=2,
            layer=0,
            topk=topk,
            hidden=hidden,
            intermediate=intermediate,
            options=opts,
        )
        if csf_inline or alphabet != "e4m3":
            assert arm_key(rt.program_spec, True, False, tokens)[2] == 64
        rt.install_compiled_programs(
            compile_p8_programs(rt.program_spec, tokens, 0), tokens
        )
        (scratch_spec,) = rt.scratch_specs(dev, tokens)
        scratch = torch.full(
            (scratch_spec.nbytes,), 0x5A, dtype=torch.uint8, device=dev
        )
        out = torch.empty_like(x)
        rt(x, w, ids, out=out, scratch=scratch)
        torch.cuda.synchronize()
        outputs[csf_inline] = out

        # Reuse the exact same scratch without clearing, drop both routes of one
        # token via -1 expert IDs while retaining positive nonzero weights, and
        # verify that token's output is all zeros (no stale partial leakage).
        dropped_tok = min(3, tokens - 1)
        ids_dropped = ids.clone()
        ids_dropped[dropped_tok] = -1
        assert bool((w[dropped_tok] > 0).all().item())
        out_dropped = torch.full_like(x, float("nan"))
        rt(x, w, ids_dropped, out=out_dropped, scratch=scratch)
        torch.cuda.synchronize()
        assert torch.equal(
            out_dropped[dropped_tok], torch.zeros_like(out_dropped[dropped_tok])
        )
        keep_mask = torch.arange(tokens, device=dev) != dropped_tok
        assert torch.equal(out_dropped[keep_mask], out[keep_mask])

    out_dense = outputs[False]
    out_inline = outputs[True]
    assert torch.isfinite(out_dense).all()
    assert torch.isfinite(out_inline).all()
    rms = float(out_dense.float().pow(2).mean().sqrt().item())
    assert rms > 1.0
    diff = (out_inline.float() - out_dense.float()).abs()
    if alphabet == "e2m1":
        assert float(diff.max().item()) == 0.0
    else:
        cosine = float(
            torch.nn.functional.cosine_similarity(
                out_inline.float().flatten(), out_dense.float().flatten(), dim=0
            ).item()
        )
        assert cosine >= 0.99999
        assert float(diff.max().item()) <= 1.0


def test_p8_non_e4m3_rejects_dx2_non_deterministic_and_aligns_m32_gate() -> None:
    """Non-E4M3 rejects dx2 / non-deterministic / non-coupled up front and shares one M32 gate."""
    from b12x.moe._shared.p8.launch import P8LaunchConfig
    from b12x.moe._shared.p8.plan import (
        P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE,
        grouped_m32_uses_m16_1plane,
        supports_grouped_m16_1plane,
    )
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8_BACKEND,
        TrellisMxP8Query,
        _p8_parameter_space,
        _query_grouped_m32_supported,
        _validate_p8_config,
    )

    assert P8_GROUPED_M16_1PLANE_MIN_INTERMEDIATE == 256

    for alphabet in ("e2m1", "hybrid"):
        opts_dx2 = P8RuntimeOptions(down_remainder="dx2")
        with pytest.raises(ValueError, match="unsupported with down_remainder='dx2'"):
            P8ProgramSpec.from_options(
                opts_dx2,
                rate_set=("k2", "p25", "k3", "k4"),
                alphabet=alphabet,
                experts=4,
                hidden=512,
                intermediate=512,
                topk=2,
            )

        opts_nondet = P8RuntimeOptions(deterministic_output=False)
        with pytest.raises(ValueError, match="deterministic_output=True"):
            P8ProgramSpec.from_options(
                opts_nondet,
                rate_set=("k2", "p25", "k3", "k4"),
                alphabet=alphabet,
                experts=4,
                hidden=512,
                intermediate=512,
                topk=2,
            )

        with pytest.raises(ValueError, match="full_coupled=True"):
            P8ProgramSpec.from_options(
                P8RuntimeOptions(),
                rate_set=("k2", "p25", "k3", "k4"),
                alphabet=alphabet,
                experts=4,
                hidden=512,
                intermediate=512,
                topk=2,
                full_coupled=False,
            )

    # Planner, tuning space, and validator agree across every admitted (alphabet, csf, rate_set, I).
    for alphabet in ("e4m3", "e2m1", "hybrid"):
        for csf_inline in (False, True):
            for rate_set in (("k4",), ("k2", "p25", "k3", "k4")):
                for intermediate in (128, 256, 512):
                    opts = P8RuntimeOptions(
                        compact_scale_storage=True,
                        compact_input_storage=True,
                        csf_inline_scales=csf_inline,
                        small_m_scheduler=(len(rate_set) > 1 or alphabet == "e4m3"),
                    )
                    spec = P8ProgramSpec.from_options(
                        opts,
                        rate_set=rate_set,
                        alphabet=alphabet,
                        experts=4,
                        hidden=512,
                        intermediate=intermediate,
                        topk=2,
                    )
                    query = TrellisMxP8Query(
                        backend=P8_BACKEND,
                        package="b12x.moe._shared.p8",
                        options="check",
                        num_experts=4,
                        hidden_size=512,
                        intermediate_size=intermediate,
                        top_k=2,
                        num_tokens=512,
                        bits=4,
                        rate_set=rate_set,
                        direct_tokens=16 if opts.small_m_scheduler else 0,
                        csf_inline_scales=csf_inline,
                        alphabet=alphabet,
                    )
                    expected_m16 = supports_grouped_m16_1plane(
                        full_coupled=True,
                        deterministic_output=True,
                        p8_down_remainder=False,
                        per_expert_rates=len(rate_set) > 1,
                        intermediate=intermediate,
                    )
                    assert grouped_m32_uses_m16_1plane(spec) is expected_m16
                    expected_m32 = (
                        True
                        if (not csf_inline and alphabet == "e4m3")
                        else expected_m16
                    )
                    assert _query_grouped_m32_supported(query) is expected_m32
                    space = _p8_parameter_space(query, device=None)
                    tiles = {cfg["grouped_tile_m"] for cfg in space.configurations()}
                    cfg_m32 = P8LaunchConfig(grouped_tile_m=32)
                    if expected_m32:
                        assert 32 in tiles
                        _validate_p8_config(query, cfg_m32, device=None)
                    else:
                        assert 32 not in tiles
                        with pytest.raises(
                            ValueError, match="grouped_tile_m=32 is unsupported"
                        ):
                            _validate_p8_config(query, cfg_m32, device=None)


def test_p8_non_e4m3_small_m_one_token_validation_and_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-E4M3 specs validate the 1-token arm up front and build every capacity arm cleanly."""
    from b12x.moe._shared.p8 import p8_native_kernel
    from b12x.moe._shared.p8.plan import arm_key, p8_capacity_launch_rows, select_arm

    compile_calls = []
    monkeypatch.setattr(
        p8_native_kernel,
        "b12x_compile",
        lambda *_a, **_kw: compile_calls.append(1) or object(),
    )
    monkeypatch.setattr(p8_native_kernel, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(p8_native_kernel, "attach_programs", lambda obj, *_a: obj)

    for alphabet in ("e2m1", "hybrid"):
        # With small_m_scheduler=True, down_remainder="rp" / "none", uniform rate,
        # narrow fc1_tile_n, fc1_broadcast_a=False, and force_materialized=False
        # cannot run the 1-token E2M1/hybrid small-M kernel and fail closed up front.
        for bad_opts in (
            P8RuntimeOptions(down_remainder="rp"),
            P8RuntimeOptions(down_remainder="none"),
            P8RuntimeOptions(fc1_tile_n=64),
            P8RuntimeOptions(fc1_broadcast_a=False),
            P8RuntimeOptions(force_materialized=False),
        ):
            with pytest.raises(ValueError, match=f"alphabet={alphabet!r}"):
                P8ProgramSpec.from_options(
                    bad_opts,
                    rate_set=("k2", "k3"),
                    alphabet=alphabet,
                    experts=4,
                    hidden=512,
                    intermediate=128,
                    topk=2,
                )

        with pytest.raises(ValueError, match="per-expert rates"):
            P8ProgramSpec.from_options(
                P8RuntimeOptions(down_remainder="rp2"),
                rate_set=("k4",),
                alphabet=alphabet,
                experts=4,
                hidden=512,
                intermediate=128,
                topk=2,
            )

        # With small_m_scheduler=True + down_remainder="rp2" + per-expert rates,
        # every arm enumerated for capacities 1 and 17 builds cleanly without error.
        ok_rp2_spec = P8ProgramSpec.from_options(
            P8RuntimeOptions(down_remainder="rp2", csf_inline_scales=True),
            rate_set=("k2", "k3"),
            alphabet=alphabet,
            experts=4,
            hidden=512,
            intermediate=128,
            topk=2,
        )
        for cap in (1, 17):
            for rows in p8_capacity_launch_rows(ok_rp2_spec, cap):
                mat, sm = select_arm(ok_rp2_spec, rows)
                key = arm_key(ok_rp2_spec, mat, sm, rows)
                p8_native_kernel._build_arm(ok_rp2_spec, key)

        # With small_m_scheduler=False, down_remainder="rp" / "none" and uniform
        # rates are admitted, m=1 promotes to grouped M64, and every capacity arm builds.
        for dr, rset in (
            ("rp", ("k2", "k3")),
            ("none", ("k2", "k3")),
            ("none", ("k4",)),
        ):
            grouped_spec = P8ProgramSpec.from_options(
                P8RuntimeOptions(
                    down_remainder=dr,
                    small_m_scheduler=False,
                    csf_inline_scales=True,
                ),
                rate_set=rset,
                alphabet=alphabet,
                experts=4,
                hidden=512,
                intermediate=128,
                topk=2,
            )
            assert select_arm(grouped_spec, 1) == (True, False)
            assert arm_key(grouped_spec, True, False, 1)[2] == 64
            for cap in (1, 17):
                for rows in p8_capacity_launch_rows(grouped_spec, cap):
                    mat, sm = select_arm(grouped_spec, rows)
                    key = arm_key(grouped_spec, mat, sm, rows)
                    p8_native_kernel._build_arm(grouped_spec, key)

    # Uniform K2 rejects small_m_scheduler=True up front (both dense and inline CSF)
    # and routes cleanly to grouped M64 at m=1 when small_m_scheduler=False.
    for csf_inline in (False, True):
        with pytest.raises(ValueError, match="k2.*small_m_scheduler"):
            P8ProgramSpec.from_options(
                P8RuntimeOptions(
                    small_m_scheduler=True,
                    csf_inline_scales=csf_inline,
                ),
                rate_set=("k2",),
                alphabet="e4m3",
                experts=4,
                hidden=512,
                intermediate=256,
                topk=2,
            )
        k2_grouped = P8ProgramSpec.from_options(
            P8RuntimeOptions(
                down_remainder="none",
                small_m_scheduler=False,
                csf_inline_scales=csf_inline,
            ),
            rate_set=("k2",),
            alphabet="e4m3",
            experts=4,
            hidden=512,
            intermediate=256,
            topk=2,
        )
        assert select_arm(k2_grouped, 1) == (True, False)
        assert arm_key(k2_grouped, True, False, 1)[2] == 64
        for cap in (1, 17):
            for rows in p8_capacity_launch_rows(k2_grouped, cap):
                mat, sm = select_arm(k2_grouped, rows)
                key = arm_key(k2_grouped, mat, sm, rows)
                p8_native_kernel._build_arm(k2_grouped, key)
    assert len(compile_calls) > 0


@pytest.mark.parametrize(("alphabet", "compander"), [("e2m1", 1.4), ("hybrid", 2.0)])
def test_p8_native_grouped_fallback_non_e4m3_one_token_constructor_and_run(
    alphabet: str, compander: float
) -> None:
    """Real P8NativeTPMoE accepts grouped fallback (small_m_scheduler=False, down_remainder='none', force_materialized=None) at m=1."""
    _require_sm120()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.moe._shared.p8.plan import arm_key, select_arm

    dev = torch.device("cuda")
    tokens, hidden, intermediate, topk = 1, 512, 128, 2
    tensors, metadata = _synthetic_per_expert_v2_csf_sidecar(
        alphabet=alphabet, compander_scale=compander
    )

    torch.manual_seed(909)
    x = (
        torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
    ).contiguous()
    ids = torch.tensor([[0, 2]], device=dev, dtype=torch.int32)
    w = torch.tensor([[0.6, 0.4]], device=dev, dtype=torch.float32)

    outputs = {}
    for csf_inline in (False, True):
        opts = P8RuntimeOptions(
            down_remainder="none",
            small_m_scheduler=False,
            force_materialized=None,
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=csf_inline,
        )
        rt = P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            device=dev,
            tp_rank=0,
            world_size=2,
            layer=0,
            topk=topk,
            hidden=hidden,
            intermediate=intermediate,
            options=opts,
        )
        assert select_arm(rt.program_spec, tokens) == (True, False)
        assert arm_key(rt.program_spec, True, False, tokens)[2] == 64
        rt.install_compiled_programs(
            compile_p8_programs(rt.program_spec, tokens, 0), tokens
        )
        (scratch_spec,) = rt.scratch_specs(dev, tokens)
        scratch = torch.full(
            (scratch_spec.nbytes,), 0x5A, dtype=torch.uint8, device=dev
        )
        out = torch.empty_like(x)
        rt(x, w, ids, out=out, scratch=scratch)
        torch.cuda.synchronize()
        outputs[csf_inline] = out

    assert torch.isfinite(outputs[False]).all()
    assert torch.isfinite(outputs[True]).all()
    assert float(outputs[False].float().pow(2).mean().sqrt().item()) > 1.0
    assert torch.equal(outputs[True], outputs[False])


def test_p8_native_grouped_unaligned_weights_and_dropped_routes_topk8() -> None:
    """SM120 8-route grouped E2M1 handles 4-byte-aligned offset weights and -1 routes on reused scratch."""
    _require_sm120()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.moe._shared.p8.plan import arm_key

    dev = torch.device("cuda")
    tokens, hidden, intermediate, experts, topk = 17, 512, 128, 8, 8
    gen = torch.Generator(device="cpu").manual_seed(77)
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER

    rates_order = ("k2", "k3")
    counts = {"k2": 4, "p25": 0, "k3": 4, "k4": 0}
    w13_scale = torch.randint(
        118,
        132,
        (experts, 2 * intermediate, hidden // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w2_scale = torch.randint(
        118,
        132,
        (experts, hidden, intermediate // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_scale)
    w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_scale)
    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": torch.tensor(
            [RATE_CODE["k2"]] * 4 + [RATE_CODE["k3"]] * 4, dtype=torch.uint8
        ),
        "expert_slot_u16": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.uint16),
        "w13_scale_csf_base": w13_rb,
        "w13_scale_csf_bitplane": w13_bp,
        "w13_scale_csf_exceptions": w13_ex,
        "w13_scale_csf_exc_index": w13_ei,
        "w2_scale_csf_base": w2_rb,
        "w2_scale_csf_bitplane": w2_bp,
        "w2_scale_csf_exceptions": w2_ex,
        "w2_scale_csf_exc_index": w2_ei,
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * intermediate), dtype=torch.float16
        ),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (2, 4, hidden // 16, intermediate // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (4, intermediate // 16, hidden // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
    metadata: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": "0",
        "rank": "0",
        "tp_size": "2",
        "world_size": "2",
        "law": "procedural-npk",
        "alphabet": "e2m1",
        "compander_scale": "1.4",
        "scale": "ue8m0-k32",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "d" * 64,
        "csf_encoding": CSF_ROW_BASE_ENCODING,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        **{f"experts_{rate}": str(count) for rate, count in counts.items()},
    }
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])

    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=True,
        ),
    )
    assert arm_key(rt.program_spec, True, False, tokens)[2] == 64
    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, tokens, 0), tokens
    )
    (scratch_spec,) = rt.scratch_specs(dev, tokens)
    scratch = torch.full((scratch_spec.nbytes,), 0x5A, dtype=torch.uint8, device=dev)

    torch.manual_seed(808)
    x = (
        torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
    ).contiguous()
    ids = (
        torch.arange(topk, device=dev, dtype=torch.int32)
        .unsqueeze(0)
        .expand(tokens, -1)
        .contiguous()
    )
    w_aligned = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()
    # Contiguous 4-byte-aligned offset view: storage[1:].view(17, 8).
    w_storage = torch.empty(tokens * topk + 1, device=dev, dtype=torch.float32)
    w_offset = w_storage[1:].view(tokens, topk)
    w_offset.copy_(w_aligned)
    assert w_offset.is_contiguous() and w_offset.data_ptr() % 4 == 0
    assert w_offset.data_ptr() % 16 != 0

    out_aligned = torch.empty_like(x)
    out_offset = torch.empty_like(x)
    rt(x, w_aligned, ids, out=out_aligned, scratch=scratch)
    rt(x, w_offset, ids, out=out_offset, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.isfinite(out_offset).all()
    assert torch.equal(out_offset, out_aligned)

    # Reuse the same scratch with all 8 routes of token 5 set to -1 and positive weights.
    ids_dropped = ids.clone()
    ids_dropped[5] = -1
    out_dropped = torch.full_like(x, float("nan"))
    rt(x, w_offset, ids_dropped, out=out_dropped, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.equal(out_dropped[5], torch.zeros_like(out_dropped[5]))
    keep = torch.arange(tokens, device=dev) != 5
    assert torch.equal(out_dropped[keep], out_aligned[keep])


def _synthetic_uniform_coupled_csf_sidecar(
    *,
    bits: int = 4,
    experts: int = 4,
    hidden: int = 512,
    intermediate: int = 256,
    world_size: int = 2,
    layer: int = 0,
    rank: int = 0,
):
    from b12x.moe._shared.p8.p8_coupled_scales import (
        COMPOSITION_TARGET,
        COUPLED_CAST_ORDER,
        COUPLED_COMPONENT,
        COUPLED_SCHEMA,
        SIGN_DRAW,
        SIGN_GENERATOR,
        TRANSFORM_ID,
        rank_local_coupled_signs,
        tensor_sha256,
    )

    gen = torch.Generator(device="cpu").manual_seed(41 + bits)
    words = 2 * RATE_TILE_U32[f"k{bits}"]
    w13_trellis = torch.randint(
        -32768,
        32767,
        (2, experts, hidden // 16, intermediate // 16, words),
        generator=gen,
        dtype=torch.int16,
    )
    w2_trellis = torch.randint(
        -32768,
        32767,
        (experts, intermediate // 16, hidden // 16, words),
        generator=gen,
        dtype=torch.int16,
    )
    w13_scale = torch.randint(
        118,
        132,
        (experts, 2 * intermediate, hidden // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w2_scale = torch.randint(
        118,
        132,
        (experts, hidden, intermediate // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_scale)
    w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_scale)

    tensors: dict[str, torch.Tensor] = {
        "w13_trellis": w13_trellis,
        "w2_trellis": w2_trellis,
        "w13_scale_csf_base": w13_rb,
        "w13_scale_csf_bitplane": w13_bp,
        "w13_scale_csf_exceptions": w13_ex,
        "w13_scale_csf_exc_index": w13_ei,
        "w2_scale_csf_base": w2_rb,
        "w2_scale_csf_bitplane": w2_bp,
        "w2_scale_csf_exceptions": w2_ex,
        "w2_scale_csf_exc_index": w2_ei,
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * intermediate), dtype=torch.float16
        ),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
    }
    signs = rank_local_coupled_signs(
        intermediate=intermediate, rank=rank, world_size=world_size
    )
    metadata: dict[str, str] = {
        "schema": COUPLED_SCHEMA.replace("tp4", f"tp{world_size}"),
        "layer": str(layer),
        "rank": str(rank),
        "world_size": str(world_size),
        "bits": str(bits),
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "law": "procedural-mcg-alpha2",
        "ldlq": "false",
        "source_design_sha256": "a" * 64,
        "encoder_transform_sha256": "c" * 64,
        "component": COUPLED_COMPONENT,
        "composition_target": COMPOSITION_TARGET,
        "boundary": COMPOSITION_TARGET,
        "cast_order": COUPLED_CAST_ORDER,
        "full_coupled": "true",
        "h512": "normalized-sylvester-512-v1",
        "h128": "normalized-sylvester-128-v1",
        "transform_id": TRANSFORM_ID,
        "fc1_interleave": "slot0-atom32-slot1-atom32-v1",
        "sign_generator": SIGN_GENERATOR,
        "sign_draw": str(SIGN_DRAW),
        "sign_pre_axis": "1",
        "sign_post_axis": "2",
        "activation": "silu-cap10",
        "global_intermediate": str(intermediate * world_size),
        "local_atom_begin": str(rank * (intermediate // 32)),
        "tp_slice": "contiguous-atom32-v1",
        "gate_up_suh_shared": "true",
        "down_svh_shared": "true",
        "coupled_signs_shared": "true",
        "signed_scales": "true",
        "sha256_coupled_signs_fp16": tensor_sha256(signs),
        "csf_encoding": CSF_ROW_BASE_ENCODING,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
    }
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])
    return tensors, metadata


@pytest.mark.parametrize(
    ("bits", "tokens", "down_remainder", "small_m_scheduler"),
    [
        (2, 1, "rp2", True),
        (2, 1, "rp2", False),
        (2, 17, "rp2", False),
        (3, 1, "rp2", True),
        (4, 1, "rp2", True),
        (5, 1, "rp2", True),
        (4, 1, "none", True),
        (4, 17, "rp2", True),
    ],
)
def test_p8_native_uniform_csf_inline_vs_dense_small_m_and_prefill(
    bits: int, tokens: int, down_remainder: str, small_m_scheduler: bool
) -> None:
    """Uniform-rate inline CSF matches expanded dense scales (and rejects uniform K2 small-M up front)."""
    _require_sm120()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.moe._shared.p8.plan import arm_key, select_arm

    dev = torch.device("cuda")
    hidden, intermediate, topk = 512, 256, 2
    tensors, metadata = _synthetic_uniform_coupled_csf_sidecar(
        bits=bits, hidden=hidden, intermediate=intermediate
    )

    if bits == 2 and small_m_scheduler:
        for csf_inline in (False, True):
            opts = P8RuntimeOptions(
                down_remainder=down_remainder,
                small_m_scheduler=True,
                compact_scale_storage=True,
                compact_input_storage=True,
                csf_inline_scales=csf_inline,
            )
            with pytest.raises(ValueError, match="k2.*small_m_scheduler"):
                P8NativeTPMoE(
                    P8TensorSource(tensors, metadata),
                    device=dev,
                    tp_rank=0,
                    world_size=2,
                    layer=0,
                    topk=topk,
                    hidden=hidden,
                    intermediate=intermediate,
                    expected_transform_sha256="c" * 64,
                    options=opts,
                )
        return

    torch.manual_seed(404 + bits + tokens)
    x = (
        torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
    ).contiguous()
    ids = torch.randint(0, 4, (tokens, topk), device=dev, dtype=torch.int32)
    for row in range(tokens):
        if ids[row, 0] == ids[row, 1]:
            ids[row, 1] = (ids[row, 0] + 1) % 4
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    )

    outputs = {}
    for csf_inline in (False, True):
        opts = P8RuntimeOptions(
            down_remainder=down_remainder,
            small_m_scheduler=small_m_scheduler,
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=csf_inline,
        )
        rt = P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            device=dev,
            tp_rank=0,
            world_size=2,
            layer=0,
            topk=topk,
            hidden=hidden,
            intermediate=intermediate,
            expected_transform_sha256="c" * 64,
            options=opts,
        )
        materialized, small_m = select_arm(rt.program_spec, tokens)
        if tokens == 1 and small_m_scheduler:
            assert materialized is True and small_m is True
            assert arm_key(rt.program_spec, materialized, small_m, tokens)[2] == 16
        else:
            assert materialized is True and small_m is False
            if csf_inline or tokens == 1:
                assert arm_key(rt.program_spec, materialized, small_m, tokens)[2] == 64
        rt.install_compiled_programs(
            compile_p8_programs(rt.program_spec, tokens, 0), tokens
        )
        (scratch_spec,) = rt.scratch_specs(dev, tokens)
        scratch = torch.full(
            (scratch_spec.nbytes,), 0x5A, dtype=torch.uint8, device=dev
        )
        out = torch.empty_like(x)
        rt(x, w, ids, out=out, scratch=scratch)
        torch.cuda.synchronize()
        outputs[csf_inline] = out

        # Reuse the exact same scratch without clearing, drop both routes of one
        # token via -1 expert IDs while retaining positive nonzero weights, and
        # verify that token's output is all zeros (no stale partial leakage).
        dropped_tok = min(3, tokens - 1)
        ids_dropped = ids.clone()
        ids_dropped[dropped_tok] = -1
        assert bool((w[dropped_tok] > 0).all().item())
        out_dropped = torch.full_like(x, float("nan"))
        rt(x, w, ids_dropped, out=out_dropped, scratch=scratch)
        torch.cuda.synchronize()
        assert torch.equal(
            out_dropped[dropped_tok], torch.zeros_like(out_dropped[dropped_tok])
        )
        keep_mask = torch.arange(tokens, device=dev) != dropped_tok
        assert torch.equal(out_dropped[keep_mask], out[keep_mask])

    out_dense = outputs[False]
    out_inline = outputs[True]
    assert torch.isfinite(out_dense).all()
    assert torch.isfinite(out_inline).all()
    rms = float(out_dense.float().pow(2).mean().sqrt().item())
    assert rms > 1.0
    if tokens == 1:
        assert torch.equal(out_inline, out_dense), (
            f"uniform k{bits} m=1 inline CSF vs dense max_abs="
            f"{float((out_inline.float() - out_dense.float()).abs().max().item())}"
        )
    else:
        cosine = float(
            torch.nn.functional.cosine_similarity(
                out_inline.float().flatten(), out_dense.float().flatten(), dim=0
            ).item()
        )
        assert cosine >= 0.99999
