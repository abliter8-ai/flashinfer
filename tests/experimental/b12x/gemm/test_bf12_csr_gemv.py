"""Unit and GPU tests for bit-exact lossless BF12 + CSR Tensor-Core GEMV."""

from __future__ import annotations

import pytest
import torch

from b12x.gemm import bf12_csr_gemv as bf12_mod
from b12x.gemm import bf16_gemv
from b12x.gemm.bf12_csr_gemv import (
    BF12CSRGemvConfig,
    BF12CSRGemvQuery,
    BF12CSRWeight,
    bf12_csr_gemv,
    bind,
    compile_bf12_csr_gemv,
    mm,
    pack_bf12_csr_weight,
    plan,
    query_from_call,
    select_schedule,
    unpack_bf12_csr_weight,
)
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def _assert_bit_exact_roundtrip(weight: torch.Tensor) -> BF12CSRWeight:
    packed = pack_bf12_csr_weight(weight)
    unpacked = unpack_bf12_csr_weight(packed)
    assert unpacked.shape == weight.shape
    assert unpacked.dtype == torch.bfloat16
    assert unpacked.device == weight.device
    assert unpacked.is_contiguous()
    assert torch.equal(unpacked.view(torch.uint16), weight.view(torch.uint16))
    return packed


def _make_bf16_weight_with_outliers(
    n: int,
    k: int,
    device: torch.device,
    *,
    seed: int = 0,
    extra_outlier_rows: dict[int, int] | None = None,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    w = (
        torch.randn((n, k), generator=gen, device=device, dtype=torch.float32) * 0.05
    ).to(torch.bfloat16)
    if extra_outlier_rows:
        for row_idx, count in extra_outlier_rows.items():
            # Inject large values across distinct extreme exponents so they land in CSR.
            cols = torch.arange(count, device=device) % k
            vals = torch.tensor(
                [
                    float(2.0 ** (12 + (i % 16))) * (1.0 if i % 2 == 0 else -1.0)
                    for i in range(count)
                ],
                dtype=torch.bfloat16,
                device=device,
            )
            w[row_idx, cols] = vals
    return w.contiguous()


def _assert_gemv_close(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> None:
    assert actual.dtype == output_dtype
    assert actual.shape == reference.shape
    if actual.numel() == 0:
        return
    diff = (actual.float() - reference.float()).abs()
    ref_norm = reference.float().norm().item()
    rel = diff.norm().item() / max(ref_norm, 1e-6)
    if output_dtype == torch.float32:
        assert rel < 2e-5, (
            f"FP32 relative error too large: rel={rel:.3e}, max={diff.max().item():.3e}"
        )
    else:
        assert rel < 3e-3, (
            f"BF16 relative error too large: rel={rel:.3e}, max={diff.max().item():.3e}"
        )


# ---------------------------------------------------------------------------
# Bit-exact pack / unpack and serialization tests (CPU + GPU)
# ---------------------------------------------------------------------------


def test_pack_unpack_all_65536_bf16_bit_patterns():
    device = require_b12x()
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    weight = all_u16.view(torch.bfloat16).reshape(256, 256).contiguous()
    packed = _assert_bit_exact_roundtrip(weight)
    assert packed.exp_lut[15] == 0
    # 256 exponents exist in all_u16; top 15 + +0.0 stay dense, rest go to CSR.
    assert packed.nnz > 0


def test_pack_unpack_special_values_zeros_negzero_subnormals_extremes():
    device = require_b12x()

    # 1. All +0.0 -> zero CSR entries.
    zeros = torch.zeros((32, 256), dtype=torch.bfloat16, device=device)
    p_zero = _assert_bit_exact_roundtrip(zeros)
    assert p_zero.nnz == 0

    # 2. All -0.0 -> preserved bit-for-bit as 0x8000.
    neg_zeros = torch.full((32, 256), 0x8000, dtype=torch.uint16, device=device).view(
        torch.bfloat16
    )
    p_neg_zero = _assert_bit_exact_roundtrip(neg_zeros)
    assert p_neg_zero.nnz == 0
    assert 0 in p_neg_zero.exp_lut[:15]

    # 3. Rare -0.0 and subnormals forced into CSR (15 other exponents dominate).
    # Build 15 dominant exponents [100..114] across 64 rows x 256 cols, plus
    # explicit +0.0, -0.0, smallest/largest subnormals, min/max finite BF16.
    u16 = torch.empty((64, 256), dtype=torch.uint16, device=device)
    for idx in range(15):
        exp = 100 + idx
        u16[idx * 4 : (idx + 1) * 4, :] = (exp << 7) | (idx + 1)
    u16[60:, :] = (100 << 7) | 3
    specials = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # +min subnormal
        0x8001,  # -min subnormal
        0x007F,  # +max subnormal
        0x807F,  # -max subnormal
        0x0080,  # +min normal
        0x8080,  # -min normal
        0x7F7F,  # +max finite BF16
        0xFF7F,  # -max finite BF16
        0x7F80,  # +inf
        0xFF80,  # -inf
        0x7FC1,  # qNaN payload
        0xFF81,  # negative NaN payload
    ]
    for col, bits in enumerate(specials):
        u16[0, col] = bits
    w_special = u16.view(torch.bfloat16).contiguous()
    p_special = _assert_bit_exact_roundtrip(w_special)
    # +0.0 stays dense (code 15), while the 13 non-+0.0 specials land in CSR.
    assert p_special.nnz == len(specials) - 1


def test_pack_unpack_non_contiguous_exponents_and_high_outlier_rows():
    device = require_b12x()

    # Non-contiguous exponent distribution spanning [10, 25, 40, ..., 235] (16 exponents).
    exps = [10 + 15 * i for i in range(16)]
    u16 = torch.empty((64, 256), dtype=torch.uint16, device=device)
    for i, exp in enumerate(exps):
        u16[i * 4 : (i + 1) * 4, :] = ((i & 1) << 15) | (exp << 7) | ((i * 7) & 0x7F)
    _assert_bit_exact_roundtrip(u16.view(torch.bfloat16).contiguous())

    # High-outlier rows (>64 outliers in a single row) against 15 dominant exponents.
    u16_high = torch.empty((48, 512), dtype=torch.uint16, device=device)
    for idx in range(15):
        u16_high[idx * 3 : (idx + 1) * 3, :] = ((110 + idx) << 7) | (idx + 1)
    u16_high[45:, :] = (110 << 7) | 1
    for row_idx, count in ((0, 96), (15, 140), (31, 72)):
        for c in range(count):
            outlier_exp = 140 + (c % 20)
            u16_high[row_idx, c] = (
                ((c & 1) << 15) | (outlier_exp << 7) | ((c * 3) & 0x7F)
            )
    packed = _assert_bit_exact_roundtrip(u16_high.view(torch.bfloat16).contiguous())
    row_counts = packed.csr_row_ptr[1:] - packed.csr_row_ptr[:-1]
    assert int(row_counts[0].item()) == 96
    assert int(row_counts[15].item()) == 140
    assert int(row_counts[31].item()) == 72


def test_weight_serialization_roundtrip_cpu_and_cuda():
    device = require_b12x()
    w = _make_bf16_weight_with_outliers(
        64, 256, device, seed=11, extra_outlier_rows={3: 20}
    )
    packed = _assert_bit_exact_roundtrip(w)

    tensors = packed.tensors()
    meta = packed.metadata()
    assert set(tensors.keys()) == {"packed_dense", "csr_row_ptr", "csr_col_val"}
    assert meta["out_features"] == 64
    assert meta["in_features"] == 256
    assert len(meta["exp_lut"]) == 16

    cpu_packed = packed.to("cpu")
    assert cpu_packed.device.type == "cpu"
    rebuilt_cpu = BF12CSRWeight.from_tensors(
        cpu_packed.packed_dense,
        cpu_packed.csr_row_ptr,
        cpu_packed.csr_col_val,
        exp_lut=meta["exp_lut"],
    )
    assert rebuilt_cpu.shape == (64, 256)
    assert torch.equal(
        unpack_bf12_csr_weight(rebuilt_cpu).view(torch.uint16),
        w.cpu().view(torch.uint16),
    )

    rebuilt_gpu = rebuilt_cpu.to(device)
    assert torch.equal(
        unpack_bf12_csr_weight(rebuilt_gpu).view(torch.uint16),
        w.view(torch.uint16),
    )


# ---------------------------------------------------------------------------
# GEMV numerical parity across M, output_dtype, schedules, and edge shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "m",
    [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 96, 128, 192],
)
def test_bf12_csr_gemv_parity_across_m_and_dtypes(m: int, output_dtype: torch.dtype):
    device = require_b12x()
    n, k = 128, 512
    w = _make_bf16_weight_with_outliers(
        n, k, device, seed=101, extra_outlier_rows={0: 75, 17: 90, 63: 68}
    )
    packed = pack_bf12_csr_weight(w)

    gen = torch.Generator(device=device).manual_seed(202 + m)
    x = (
        torch.randn((m, k), generator=gen, device=device, dtype=torch.float32) * 0.5
    ).to(torch.bfloat16)

    out = bf12_csr_gemv(x, packed, output_dtype=output_dtype)
    ref_fp32 = torch.mm(x.float(), w.float().T)
    _assert_gemv_close(out, ref_fp32, output_dtype=output_dtype)

    # Caller-owned output buffer must be updated in-place and match.
    out_buf = torch.full((m, n), -7.0, dtype=output_dtype, device=device)
    returned = bf12_csr_gemv(x, packed, out=out_buf)
    assert returned is out_buf
    if m > 0:
        assert torch.equal(out_buf, out)


def test_bf12_csr_gemv_edge_shapes_small_k_small_n_and_zero_nnz():
    device = require_b12x()

    # N=16 (< n_groups=4 * 16), K=128 (warps_per_n clamped to 1 -> 0-SMEM path).
    for n, k in ((16, 128), (16, 256), (48, 384), (32, 128)):
        w = _make_bf16_weight_with_outliers(
            n, k, device, seed=n + k, extra_outlier_rows={0: 80}
        )
        packed = pack_bf12_csr_weight(w)
        for m in (1, 16, 33, 64, 70):
            x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.25
            out = bf12_csr_gemv(x, packed, output_dtype=torch.float32)
            ref = torch.mm(x.float(), w.float().T)
            _assert_gemv_close(out, ref, output_dtype=torch.float32)

    # All-zero weight (nnz == 0, csr_col_val empty tensor).
    w_zero = torch.zeros((64, 256), dtype=torch.bfloat16, device=device)
    p_zero = pack_bf12_csr_weight(w_zero)
    assert p_zero.nnz == 0
    for m in (1, 17, 64, 80):
        x = torch.randn((m, 256), device=device, dtype=torch.bfloat16)
        out = bf12_csr_gemv(x, p_zero, output_dtype=torch.float32)
        assert torch.equal(
            out, torch.zeros((m, 64), dtype=torch.float32, device=device)
        )


def test_bf12_csr_gemv_parity_vs_b12x_bf16_gemv_and_production_shapes():
    device = require_b12x()
    # Representative GDP wqkv and TP-style projection shapes.
    for n, k, out_dtype in (
        (16896, 3072, torch.bfloat16),
        (4096, 3072, torch.float32),
    ):
        w = _make_bf16_weight_with_outliers(
            n, k, device, seed=n, extra_outlier_rows={0: 70, n - 1: 70}
        )
        packed = pack_bf12_csr_weight(w)
        for m in (1, 8, 32, 64):
            x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
            out_bf12 = bf12_csr_gemv(x, packed, output_dtype=out_dtype)
            out_b16 = torch.empty((m, n), dtype=out_dtype, device=device)

            def _make_call(state, x=x, w=w, out=out_b16):
                flags = None
                fbytes = int(getattr(state, "persistent_flags_bytes", 0) or 0)
                if fbytes > 0:
                    flags = torch.zeros(
                        (fbytes // 4,), dtype=torch.uint32, device=device
                    )
                run_fn = (
                    (lambda: state.run(x, w, out=out, flags=flags))
                    if flags is not None
                    else (lambda: state.run(x, w, out=out))
                )
                return PreparedCall(run=run_fn)

            with PreparationSession(device=device, autotune=False) as session:
                decl = bf16_gemv.plan(
                    bf16_gemv.query_from_call(x, w, out=out_b16, output_dtype=out_dtype)
                )
                session.prepare((decl.request(name="ref", prepare_call=_make_call),))
                bf16_gemv.bind(decl, x, w, out=out_b16).run()

            ref_fp32 = torch.mm(x.float(), w.float().T)
            _assert_gemv_close(out_bf12, ref_fp32, output_dtype=out_dtype)
            _assert_gemv_close(out_bf12, out_b16, output_dtype=out_dtype)


def test_runtime_lut_reuses_single_compiled_kernel():
    device = require_b12x()
    n, k, m = 64, 256, 8

    # Construct two weights with completely disjoint exponent ranges so their exp_luts differ.
    w_a = (torch.randn((n, k), device=device, dtype=torch.float32) * 0.01).to(
        torch.bfloat16
    )
    w_b = (torch.randn((n, k), device=device, dtype=torch.float32) * 16.0).to(
        torch.bfloat16
    )
    p_a = pack_bf12_csr_weight(w_a)
    p_b = pack_bf12_csr_weight(w_b)
    assert p_a.exp_lut != p_b.exp_lut

    x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
    bf12_mod.clear_caches()
    out_a = bf12_csr_gemv(x, p_a, output_dtype=torch.float32, specialize_lut=False)
    info_after_a = compile_bf12_csr_gemv.cache_info()
    out_b = bf12_csr_gemv(x, p_b, output_dtype=torch.float32, specialize_lut=False)
    info_after_b = compile_bf12_csr_gemv.cache_info()

    assert info_after_b.misses == info_after_a.misses
    assert info_after_b.hits == info_after_a.hits + 1
    _assert_gemv_close(
        out_a, torch.mm(x.float(), w_a.float().T), output_dtype=torch.float32
    )
    _assert_gemv_close(
        out_b, torch.mm(x.float(), w_b.float().T), output_dtype=torch.float32
    )

    # Specialized default mode matches runtime-LUT mode and rejects mismatched LUTs on prepared plans.
    out_a_spec = bf12_csr_gemv(x, p_a, output_dtype=torch.float32, specialize_lut=True)
    assert torch.equal(out_a_spec, out_a)
    with PreparationSession(device=device, autotune=False) as session:
        decl = plan(
            query_from_call(x, p_a, output_dtype=torch.float32, specialize_lut=True)
        )
        session.prepare(
            (
                decl.request(
                    name="spec", prepare_call=lambda st: st.prepare_call(x, p_a)
                ),
            )
        )
        with pytest.raises(ValueError, match="exp_lut differs"):
            mm(x, p_b, plan=decl)


# ---------------------------------------------------------------------------
# PreparationSession, CUDA Graph capture/replay, and zero-allocation checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 16, 32, 64, 96, 128, 192])
def test_cudagraph_capture_and_mutated_replay_zero_alloc(m: int):
    device = require_b12x()
    n, k = 128, 512
    w = _make_bf16_weight_with_outliers(
        n, k, device, seed=55 + m, extra_outlier_rows={0: 70, 64: 80}
    )
    packed = pack_bf12_csr_weight(w)

    x_live = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
    out_live = torch.empty((m, n), dtype=torch.float32, device=device)

    # Warm up compilation outside graph capture.
    bf12_csr_gemv(x_live, packed, out=out_live)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bf12_csr_gemv(x_live, packed, out=out_live)

    for step in range(3):
        gen = torch.Generator(device=device).manual_seed(900 + m * 10 + step)
        new_x = (
            torch.randn((m, k), generator=gen, device=device, dtype=torch.float32) * 0.5
        ).to(torch.bfloat16)
        x_live.copy_(new_x)
        out_live.zero_()

        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before

        ref = torch.mm(new_x.float(), w.float().T)
        _assert_gemv_close(out_live, ref, output_dtype=torch.float32)


def test_preparation_session_plan_bind_mm_and_cudagraph():
    device = require_b12x()
    n, k, max_m = 128, 512, 96
    w = _make_bf16_weight_with_outliers(
        n, k, device, seed=77, extra_outlier_rows={1: 72}
    )
    packed = pack_bf12_csr_weight(w)
    x_cap = torch.randn((max_m, k), device=device, dtype=torch.bfloat16) * 0.5
    out_cap = torch.empty((max_m, n), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        decl = plan(query_from_call(x_cap, packed, out=out_cap))
        session.prepare(
            (
                decl.request(
                    name="bf12_proj",
                    prepare_call=lambda st: st.prepare_call(x_cap, packed, out=out_cap),
                ),
            )
        )
        # Direct bind().run()
        binding = bind(decl, x_cap, packed, out=out_cap)
        binding.run()
        _assert_gemv_close(
            out_cap, torch.mm(x_cap.float(), w.float().T), output_dtype=torch.bfloat16
        )

        # Prepared mm() with both caller-owned and allocated output, and live M < max_m.
        x_small = torch.randn((19, k), device=device, dtype=torch.bfloat16) * 0.5
        out_small = mm(x_small, packed, plan=decl)
        _assert_gemv_close(
            out_small,
            torch.mm(x_small.float(), w.float().T),
            output_dtype=torch.bfloat16,
        )

        # Prepared bf12_csr_gemv(..., plan=decl) with M == 0 no-op.
        x_empty = torch.empty((0, k), device=device, dtype=torch.bfloat16)
        out_empty = bf12_csr_gemv(x_empty, packed, plan=decl)
        assert out_empty.shape == (0, n)
        assert out_empty.dtype == torch.bfloat16

        # Graph capture of prepared bind().run() with zero allocations on replay.
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            binding.run()

        x_live = torch.randn((max_m, k), device=device, dtype=torch.bfloat16) * 0.5
        x_cap.copy_(x_live)
        out_cap.zero_()
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        _assert_gemv_close(
            out_cap, torch.mm(x_live.float(), w.float().T), output_dtype=torch.bfloat16
        )

        # Exceeding prepared max_rows fails cleanly.
        x_too_big = torch.randn((max_m + 1, k), device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="exceeds"):
            mm(x_too_big, packed, plan=decl)


def test_non_default_cuda_stream_execution():
    device = require_b12x()
    n, k, m = 64, 256, 16
    w = _make_bf16_weight_with_outliers(n, k, device, seed=31)
    packed = pack_bf12_csr_weight(w)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.5
    out = torch.empty((m, n), dtype=torch.float32, device=device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    bf12_csr_gemv(x, packed, out=out, cuda_stream=stream)
    stream.synchronize()
    _assert_gemv_close(
        out, torch.mm(x.float(), w.float().T), output_dtype=torch.float32
    )


# ---------------------------------------------------------------------------
# Strict input validation error tests
# ---------------------------------------------------------------------------


def test_validation_errors():
    device = require_b12x()

    # Bad weight dtypes, dims, contiguity, and geometry.
    with pytest.raises(ValueError, match="bfloat16"):
        pack_bf12_csr_weight(torch.zeros((16, 128), dtype=torch.float16, device=device))
    with pytest.raises(ValueError, match="2-D"):
        pack_bf12_csr_weight(
            torch.zeros((16, 128, 1), dtype=torch.bfloat16, device=device)
        )
    with pytest.raises(ValueError, match="contiguous"):
        pack_bf12_csr_weight(
            torch.zeros((128, 16), dtype=torch.bfloat16, device=device).T
        )
    with pytest.raises(ValueError, match="divisible by 16"):
        pack_bf12_csr_weight(
            torch.zeros((18, 128), dtype=torch.bfloat16, device=device)
        )
    with pytest.raises(ValueError, match="divisible by 128"):
        pack_bf12_csr_weight(
            torch.zeros((16, 192), dtype=torch.bfloat16, device=device)
        )
    with pytest.raises(ValueError, match="<= 65535"):
        pack_bf12_csr_weight(
            torch.zeros((16, 65664), dtype=torch.bfloat16, device="cpu")
        )

    w = torch.zeros((32, 256), dtype=torch.bfloat16, device=device)
    packed = pack_bf12_csr_weight(w)

    # Invalid exp_lut invariants.
    with pytest.raises(ValueError, match="length 16"):
        BF12CSRWeight(
            packed_dense=packed.packed_dense,
            csr_row_ptr=packed.csr_row_ptr,
            csr_col_val=packed.csr_col_val,
            exp_lut=(0,) * 15,
            out_features=32,
            in_features=256,
        )
    with pytest.raises(ValueError, match="must be 0"):
        BF12CSRWeight(
            packed_dense=packed.packed_dense,
            csr_row_ptr=packed.csr_row_ptr,
            csr_col_val=packed.csr_col_val,
            exp_lut=(0,) * 15 + (1,),
            out_features=32,
            in_features=256,
        )

    # Bad x dtype, device, contiguity, alignment, K mismatch.
    x_ok = torch.zeros((4, 256), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="bfloat16"):
        bf12_csr_gemv(x_ok.float(), packed)
    with pytest.raises(ValueError, match="CUDA"):
        bf12_csr_gemv(x_ok.cpu(), packed.to("cpu"))
    with pytest.raises(ValueError, match="device"):
        bf12_csr_gemv(x_ok, packed.to("cpu"))
    with pytest.raises(ValueError, match="contiguous"):
        bf12_csr_gemv(
            torch.zeros((256, 4), dtype=torch.bfloat16, device=device).T, packed
        )
    with pytest.raises(ValueError, match="in_features"):
        bf12_csr_gemv(
            torch.zeros((4, 128), dtype=torch.bfloat16, device=device), packed
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        buf = torch.zeros((4 * 256 + 1,), dtype=torch.bfloat16, device=device)
        bf12_csr_gemv(buf[1:].view(4, 256), packed)

    # Bad output dtype, shape, contiguity, alignment.
    with pytest.raises(ValueError, match="bfloat16 or float32"):
        bf12_csr_gemv(x_ok, packed, output_dtype=torch.float16)
    with pytest.raises(ValueError, match="out shape"):
        bf12_csr_gemv(
            x_ok, packed, out=torch.empty((4, 64), dtype=torch.bfloat16, device=device)
        )
    with pytest.raises(ValueError, match="output_dtype disagrees"):
        bf12_csr_gemv(
            x_ok,
            packed,
            out=torch.empty((4, 32), dtype=torch.bfloat16, device=device),
            output_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="contiguous"):
        bf12_csr_gemv(
            x_ok,
            packed,
            out=torch.empty((32, 4), dtype=torch.bfloat16, device=device).T,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        obuf = torch.zeros((4 * 32 + 1,), dtype=torch.bfloat16, device=device)
        bf12_csr_gemv(x_ok, packed, out=obuf[1:].view(4, 32))

    # Misaligned packed_dense (32-byte alignment required for v8.b32 loads).
    pbuf = torch.zeros(
        (packed.packed_dense.numel() + 16,), dtype=torch.uint8, device=device
    )
    misaligned_packed = BF12CSRWeight(
        packed_dense=pbuf[16:].view(packed.packed_dense.shape),
        csr_row_ptr=packed.csr_row_ptr,
        csr_col_val=packed.csr_col_val,
        exp_lut=packed.exp_lut,
        out_features=32,
        in_features=256,
    )
    with pytest.raises(ValueError, match="32-byte aligned"):
        bf12_csr_gemv(x_ok, misaligned_packed)

    # Schedule & query contract sanity.
    assert select_schedule(1) == (24, 1, 2)
    assert select_schedule(16) == (24, 1, 2)
    assert select_schedule(17) == (8, 1, 4)
    assert select_schedule(32) == (8, 1, 4)
    assert select_schedule(33) == (3, 4, 2)
    assert select_schedule(64) == (3, 4, 2)
    assert select_schedule(65) == (2, 4, 2)
    assert select_schedule(96) == (2, 4, 2)
    assert select_schedule(97) == (1, 6, 1)
    assert select_schedule(128) == (1, 6, 1)
    q = BF12CSRGemvQuery(max_rows=16, in_features=256, out_features=32)
    cfg = BF12CSRGemvConfig(warps_per_n=24, n_groups=1, smem_m_tiles=2)
    assert cfg.to_dict() == {"warps_per_n": 24, "n_groups": 1, "smem_m_tiles": 2}
    assert q.output_dtype == "bfloat16"


def test_is_supported_cpu_mocked_and_gpu(monkeypatch):
    from b12x._lib import gating
    from b12x.gemm import bf12_csr_gemv as bf12_mod

    monkeypatch.setattr(gating, "is_b12x", lambda _device=None: True)
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: True)
    assert bf12_mod.is_supported(torch.device("cpu")) is True

    monkeypatch.undo()
    if torch.cuda.is_available():
        device = require_b12x()
        assert bf12_mod.is_supported(device) is True


def test_canonical_exp_lut_ordering_and_shared_plan():
    exps = list(range(109, 124))
    vals_a = []
    vals_b = []
    for idx, e in enumerate(exps):
        vals_a.extend([(e << 7) | 1] * (idx + 1))
        vals_b.extend([(e << 7) | 1] * (len(exps) - idx))
    n, k = 16, 128
    u16_a = torch.tensor(
        (vals_a * (n * k // len(vals_a) + 1))[: n * k], dtype=torch.uint16
    ).view(n, k)
    u16_b = torch.tensor(
        (vals_b * (n * k // len(vals_b) + 1))[: n * k], dtype=torch.uint16
    ).view(n, k)
    p_a = pack_bf12_csr_weight(u16_a.view(torch.bfloat16))
    p_b = pack_bf12_csr_weight(u16_b.view(torch.bfloat16))
    assert p_a.exp_lut == p_b.exp_lut
    assert p_a.exp_lut[:15] == tuple(exps)
    assert p_a.exp_lut[15] == 0

    if torch.cuda.is_available():
        device = require_b12x()
        p_a_gpu = p_a.to(device)
        p_b_gpu = p_b.to(device)
        x = torch.randn((4, k), device=device, dtype=torch.bfloat16)
        with PreparationSession(device=device, autotune=False) as session:
            decl = plan(query_from_call(x, p_a_gpu, output_dtype=torch.float32))
            session.prepare(
                (
                    decl.request(
                        name="canonical_lut",
                        prepare_call=lambda st: st.prepare_call(x, p_a_gpu),
                    ),
                )
            )
            out_a = mm(x, p_a_gpu, plan=decl)
            out_b = mm(x, p_b_gpu, plan=decl)
        _assert_gemv_close(
            out_a,
            torch.mm(x.float(), u16_a.view(torch.bfloat16).to(device).float().T),
            output_dtype=torch.float32,
        )
        _assert_gemv_close(
            out_b,
            torch.mm(x.float(), u16_b.view(torch.bfloat16).to(device).float().T),
            output_dtype=torch.float32,
        )


def test_prepared_string_output_dtype():
    device = require_b12x()
    n, k, m = 32, 128, 4
    w = _make_bf16_weight_with_outliers(n, k, device, seed=19)
    packed = pack_bf12_csr_weight(w)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    ref = torch.mm(x.float(), w.float().T)

    with PreparationSession(device=device, autotune=False) as session:
        decl = plan(query_from_call(x, packed, output_dtype="float32"))
        session.prepare(
            (
                decl.request(
                    name="str_dtype", prepare_call=lambda st: st.prepare_call(x, packed)
                ),
            )
        )
        out_alloc = bf12_csr_gemv(x, packed, plan=decl, output_dtype="float32")
        out_buf = torch.empty((m, n), device=device, dtype=torch.float32)
        out_ret = bf12_csr_gemv(
            x, packed, out=out_buf, plan=decl, output_dtype="float32"
        )
        assert out_ret is out_buf
        with pytest.raises(ValueError, match="output_dtype disagrees"):
            mm(x, packed, plan=decl, out=out_buf, output_dtype="bfloat16")

    _assert_gemv_close(out_alloc, ref, output_dtype=torch.float32)
    _assert_gemv_close(out_buf, ref, output_dtype=torch.float32)


def test_widened_schedules_parallel_reduction_and_distributed_csr_parity():
    device = require_b12x()
    n, k = 128, 4096
    w = _make_bf16_weight_with_outliers(
        n, k, device, seed=313, extra_outlier_rows={0: 110, 15: 96, 63: 80, 127: 72}
    )
    packed = pack_bf12_csr_weight(w)

    schedule_cases = [
        (1, (24, 1, 2), torch.float32),
        (16, (32, 1, 2), torch.float32),
        (16, (16, 2, 2), torch.bfloat16),
        (16, (12, 2, 2), torch.float32),
        (16, (6, 4, 2), torch.float32),
        (24, (8, 2, 2), torch.float32),  # two-stage + multi-pass (3 tiles, smt=2)
        (48, (4, 4, 2), torch.float32),  # single-stage + multi-pass
        (48, (3, 4, 2), torch.bfloat16),
        (80, (2, 4, 4), torch.float32),
        (112, (2, 6, 2), torch.bfloat16),  # partial N-tile tail (8 tiles, ng=6)
        (128, (1, 8, 1), torch.float32),  # zero-SMEM wide n_groups
    ]
    for m, sched, out_dtype in schedule_cases:
        gen = torch.Generator(device=device).manual_seed(500 + m + sched[0])
        x = (
            torch.randn((m, k), generator=gen, device=device, dtype=torch.float32) * 0.5
        ).to(torch.bfloat16)
        out = torch.full((m, n), float("nan"), dtype=out_dtype, device=device)
        bf12_csr_gemv(x, packed, out=out, schedule=sched)
        ref = torch.mm(x.float(), w.float().T)
        _assert_gemv_close(out, ref, output_dtype=out_dtype)

    # Non-divisor two-stage reduction (W=7 -> stage1_groups=4, 7 % 4 != 0) + partial N-tile.
    w_odd = _make_bf16_weight_with_outliers(
        48, 896, device, seed=707, extra_outlier_rows={0: 85, 15: 70}
    )
    p_odd = pack_bf12_csr_weight(w_odd)
    x_odd = (torch.randn((16, 896), device=device, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    out_odd = torch.full((16, 48), float("nan"), dtype=torch.float32, device=device)
    bf12_csr_gemv(x_odd, p_odd, out=out_odd, schedule=(7, 2, 2))
    _assert_gemv_close(
        out_odd, torch.mm(x_odd.float(), w_odd.float().T), output_dtype=torch.float32
    )


def test_preparation_session_autotune_default_and_audit_cudagraph_zero_owner_leak(
    tmp_path,
):
    import gc
    import weakref

    device = require_b12x()
    n, k, m = 256, 1024, 16
    w = _make_bf16_weight_with_outliers(
        n, k, device, seed=811, extra_outlier_rows={0: 70, 31: 65}
    )
    packed = pack_bf12_csr_weight(w)
    x = (torch.randn((m, k), device=device, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    out = torch.full((m, n), float("nan"), dtype=torch.float32, device=device)
    bench_x_ref = None

    def _prepare_call(st):
        return PreparedCall(run=lambda: st.run(x, packed, out=out), output=out)

    def _benchmark_call(st):
        nonlocal bench_x_ref
        bx = x.clone()
        bo = torch.empty_like(out)
        bench_x_ref = weakref.ref(bx)
        return PreparedCall(
            run=lambda: st.run(bx, packed, out=bo),
            produce=lambda: bx.copy_(x),
            output=bo,
            owners=(bx, bo),
        )

    with PreparationSession(
        device=device, autotune=True, cache_dir=tmp_path / "default"
    ) as session:
        q = BF12CSRGemvQuery(
            max_rows=m,
            in_features=k,
            out_features=n,
            output_dtype="float32",
            exp_lut=packed.exp_lut,
            autotune_effort="default",
        )
        decl = plan(q)
        session.prepare(
            (
                decl.request(
                    name="bf12_default_tune",
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            )
        )
        assert decl._prepared.owners == ()
        gc.collect()
        assert bench_x_ref is not None and bench_x_ref() is None

        binding = bind(decl, x, packed, out=out)
        binding.run()
        torch.cuda.synchronize()
        _assert_gemv_close(
            out, torch.mm(x.float(), w.float().T), output_dtype=torch.float32
        )

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            binding.run()
        session.freeze()

        x_next = (torch.randn((m, k), device=device, dtype=torch.float32) * 0.5).to(
            torch.bfloat16
        )
        x.copy_(x_next)
        out.zero_()
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        _assert_gemv_close(
            out, torch.mm(x_next.float(), w.float().T), output_dtype=torch.float32
        )

    gc.collect()
    assert bench_x_ref is not None and bench_x_ref() is None

    # Audit effort on a compact shape exercises every legal unique effective config.
    n_a, k_a, m_a = 64, 256, 8
    w_a = _make_bf16_weight_with_outliers(
        n_a, k_a, device, seed=812, extra_outlier_rows={0: 40}
    )
    p_a = pack_bf12_csr_weight(w_a)
    x_a = (torch.randn((m_a, k_a), device=device, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    out_a = torch.full((m_a, n_a), float("nan"), dtype=torch.float32, device=device)
    with PreparationSession(
        device=device, autotune=True, cache_dir=tmp_path / "audit"
    ) as session:
        q_a = BF12CSRGemvQuery(
            max_rows=m_a,
            in_features=k_a,
            out_features=n_a,
            output_dtype="float32",
            exp_lut=p_a.exp_lut,
            autotune_effort="audit",
        )
        decl_a = plan(q_a)
        session.prepare(
            (
                decl_a.request(
                    name="bf12_audit_tune",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_a, p_a, out=out_a), output=out_a
                    ),
                    benchmark_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_a, p_a, out=out_a),
                        produce=lambda: x_a.fill_(0.05),
                        output=out_a,
                    ),
                ),
            )
        )
        mm(x_a, p_a, plan=decl_a, out=out_a)
        torch.cuda.synchronize()
        _assert_gemv_close(
            out_a, torch.mm(x_a.float(), w_a.float().T), output_dtype=torch.float32
        )


def test_cuda_chunked_pack_bit_exact_and_peak_temp_memory_bound(monkeypatch):
    import gc

    from b12x.gemm.bf12_csr_gemv import _weight as weight_mod

    device = require_b12x()

    # Forced multi-chunk parity on CUDA across all 65,536 BF16 bit patterns.
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    w_all = all_u16.view(torch.bfloat16).reshape(256, 256).contiguous()
    p_single = pack_bf12_csr_weight(w_all)
    monkeypatch.setattr(weight_mod, "_PACK_CHUNK_TARGET_ELEMENTS", 48 * 256)
    p_multi = pack_bf12_csr_weight(w_all)
    assert p_multi.exp_lut == p_single.exp_lut
    assert torch.equal(p_multi.packed_dense, p_single.packed_dense)
    assert torch.equal(p_multi.csr_row_ptr, p_single.csr_row_ptr)
    assert torch.equal(p_multi.csr_col_val, p_single.csr_col_val)
    monkeypatch.undo()

    # Peak temporary CUDA allocation stays bounded (< 160 MiB) on an 8192 x 5120 weight
    # (80 MiB BF16 -> 60 MiB packed; unchunked would allocate > 680 MiB temporaries).
    n, k = 8192, 5120
    gen = torch.Generator(device=device).manual_seed(919)
    w_big = (
        torch.randn((n, k), generator=gen, device=device, dtype=torch.float32) * 0.05
    ).to(torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    packed = pack_bf12_csr_weight(w_big)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)
    temp_mib = (peak - before - packed.total_bytes) / (1024 * 1024)
    assert temp_mib < 160.0, (
        f"chunked CUDA pack temporary VRAM too high: {temp_mib:.1f} MiB"
    )
    assert torch.equal(
        unpack_bf12_csr_weight(packed).view(torch.uint16), w_big.view(torch.uint16)
    )
