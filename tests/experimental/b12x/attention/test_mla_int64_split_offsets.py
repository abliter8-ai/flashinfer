"""Regression tests for Int64 partial-output and split-merge element offsets.

Verifies on CPU (via SM120 PTX compilation of static >2^31-element layouts) and
on CUDA (with real >2^31-element allocations and unchanged attention references)
that split-K MLA and paged merge kernels never overflow signed 32-bit element
offsets on Kimi prefill4096-scale partial tensors (e.g. 4096 x 64 x 32 x 512).
"""

from __future__ import annotations

import gc
import os
import re
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Int32
from cutlass.cute.runtime import make_fake_tensor

from b12x.attention._shared.mla.bitmask_verify import BitmaskSplitMergeKernel
from b12x.attention._shared.mla.merge import SparseMLASplitDecodeMergeKernel
from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
from b12x.attention.paged.merge import (
    LagunaVerifierMergeKernel,
    PagedPersistentMergeKernel,
)

_INT32_MAX = (1 << 31) - 1
_SIGNED_ELEM_WIDEN_RE = re.compile(r"mul\.wide\.s32\s+%rd\d+,\s+%r\d+,\s+(?:2|4);")


def _compile_ptx(tmp_path: Path, subdir: str, entry, *args) -> str:
    out_dir = tmp_path / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    cute.compile(
        entry,
        *args,
        options=f"--keep-ptx --gpu-arch {os.environ.get('CUTE_DSL_ARCH', 'sm_120a')} --dump-dir {out_dir}",
    )
    ptx_files = sorted(out_dir.glob("*.ptx"))
    assert ptx_files, f"expected PTX output in {out_dir}"
    return "\n".join(path.read_text() for path in ptx_files)


def test_int32_overflow_boundary_geometry():
    rows, heads, splits, dim = 4096, 64, 32, 512
    total_elems = rows * heads * splits * dim
    assert total_elems == 1 << 32
    assert total_elems > _INT32_MAX

    # Chunk-major stride: slot=16 overflows signed Int32 even at row=0, head=0.
    chunk_stride = rows * heads * dim
    assert 16 * chunk_stride == 1 << 31
    assert 16 * chunk_stride > _INT32_MAX

    # Contiguous stride: row=2048 overflows signed Int32 even at head=0, slot=0.
    row_stride = heads * splits * dim
    assert 2048 * row_stride == 1 << 31
    assert 2048 * row_stride > _INT32_MAX


def test_sparse_mla_merge_static_over_2g_elems_emits_64bit_ptx(tmp_path):
    """Static chunk-major (4096, 64, 32, 512) must not use 32-bit shift/add offsets."""
    rows, heads, splits, dim = 4096, 64, 32, 512
    tmp_output = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, splits, dim),
        (heads * dim, dim, rows * heads * dim, 1),
        assumed_align=16,
    )
    tmp_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads, splits),
        (heads * splits, splits, 1),
        assumed_align=4,
    )
    num_chunks_ptr = make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4)
    output = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )

    for vector_partials in (True, False):
        kernel = SparseMLASplitDecodeMergeKernel(
            static_num_chunks=splits,
            vector_output=vector_partials,
            vector_partials=vector_partials,
            use_pdl=False,
        )
        ptx = _compile_ptx(
            tmp_path,
            f"sparse_merge_vec_{int(vector_partials)}",
            kernel,
            tmp_output,
            tmp_lse,
            num_chunks_ptr,
            output,
            cuda.CUstream(0),
        )
        # Signed 32->64 widening (`mul.wide.s32 ..., 2`) sign-extends bit 31 at slot 16
        # (-4 GiB OOB). Int64 offsets emit unsigned `mul.wide.u32` (for <=2^32 elems) or
        # full 64-bit `shl.b64`/`mad.lo.s64`.
        assert not _SIGNED_ELEM_WIDEN_RE.search(ptx), (
            f"found signed 32-bit element offset widening in sparse MLA merge PTX "
            f"(vector_partials={vector_partials})"
        )

    # Also test >2^32 elements (4096 x 64 x 64 x 512 == 2^33) to prove full 64-bit math.
    big_splits = 64
    big_tmp = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, big_splits, dim),
        (heads * dim, dim, rows * heads * dim, 1),
        assumed_align=16,
    )
    big_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads, big_splits),
        (heads * big_splits, big_splits, 1),
        assumed_align=4,
    )
    big_ptx = _compile_ptx(
        tmp_path,
        "sparse_merge_over_4g",
        SparseMLASplitDecodeMergeKernel(
            static_num_chunks=big_splits,
            vector_output=True,
            vector_partials=True,
            use_pdl=False,
        ),
        big_tmp,
        big_lse,
        num_chunks_ptr,
        output,
        cuda.CUstream(0),
    )
    assert not _SIGNED_ELEM_WIDEN_RE.search(big_ptx)
    assert re.search(r"(shl\.b64|mad\.lo\.s64)", big_ptx)


def test_bitmask_split_merge_static_over_2g_elems_emits_64bit_ptx(tmp_path):
    """Static (4096, 64, 32, 512) BitmaskSplitMergeKernel must use 64-bit offsets."""
    rows, heads, splits, dim = 4096, 64, 32, 512
    mid_out = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, splits, dim),
        (heads * dim, dim, rows * heads * dim, 1),
        assumed_align=16,
    )
    mid_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads, splits),
        (heads * splits, splits, 1),
        assumed_align=4,
    )
    attn_sink = make_fake_tensor(cutlass.Float32, (heads,), (1,), assumed_align=4)
    live_counts = make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4)
    output = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    out_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads),
        (heads, 1),
        assumed_align=4,
    )

    kernel = BitmaskSplitMergeKernel(
        num_heads=heads,
        num_splits=splits,
        verify_width=4,
        has_attn_sink=False,
        return_lse=True,
        lse_is_natural=False,
        has_live_counts=False,
    )
    ptx = _compile_ptx(
        tmp_path,
        "bitmask_split_merge",
        kernel,
        mid_out,
        mid_lse,
        attn_sink,
        live_counts,
        output,
        out_lse,
        Int32(rows),
        cuda.CUstream(0),
    )
    assert not _SIGNED_ELEM_WIDEN_RE.search(ptx)


def test_dense_mla_merge_static_over_2g_elems_emits_64bit_ptx(tmp_path):
    """Static Kimi prefill4096 DenseMlaMergeKernel must use 64-bit offsets."""
    rows, heads, splits, dim = 4096, 64, 32, 512
    partial_output = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, splits, dim),
        (heads * splits * dim, splits * dim, dim, 1),
        assumed_align=16,
    )
    partial_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads, splits),
        (heads * splits, splits, 1),
        assumed_align=4,
    )
    output = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    final_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads),
        (heads, 1),
        assumed_align=4,
    )
    kernel = DenseMlaMergeKernel(num_splits=splits, value_dim=dim, partial_fp32=False)
    ptx = _compile_ptx(
        tmp_path,
        "dense_mla_merge",
        kernel,
        partial_output,
        partial_lse,
        output,
        final_lse,
        Int32(splits),
        cuda.CUstream(0),
    )
    assert not _SIGNED_ELEM_WIDEN_RE.search(ptx)


def test_paged_merge_static_over_2g_elems_emits_64bit_ptx(tmp_path):
    """PagedPersistentMergeKernel fallback and single-split paths must use 64-bit offsets."""
    total_rows, splits, heads, dim = 4096, 32, 64, 512
    partial_rows = total_rows * splits
    mv_partial = make_fake_tensor(
        cutlass.Float32,
        (partial_rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse_partial = make_fake_tensor(
        cutlass.Float32,
        (partial_rows, heads),
        (heads, 1),
        assumed_align=4,
    )
    merge_indptr = make_fake_tensor(
        cutlass.Int32, (total_rows + 1,), (1,), assumed_align=4
    )
    cache_seqlens = make_fake_tensor(
        cutlass.Int32, (total_rows,), (1,), assumed_align=4
    )
    kv_chunk_size_ptr = make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4)
    mo = make_fake_tensor(
        cutlass.BFloat16,
        (total_rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse = make_fake_tensor(
        cutlass.Float32,
        (heads, total_rows),
        (total_rows, 1),
        assumed_align=4,
    )
    kernel = PagedPersistentMergeKernel(
        dtype=cutlass.BFloat16,
        dtype_partial=cutlass.Float32,
        head_dim=dim,
        vec_size=16,
        bdx=32,
        bdy=4,
        persistent_ctas=128,
    )
    ptx = _compile_ptx(
        tmp_path,
        "paged_merge",
        kernel,
        mv_partial,
        mlse_partial,
        merge_indptr,
        cache_seqlens,
        kv_chunk_size_ptr,
        mo,
        mlse,
        None,
        cuda.CUstream(0),
    )
    # Stride heads * dim == 32768 == 1 << 15; partial_rows == 131072 overflows Int32 at 65536.
    # Unfixed Int32 crd2idx/subscripts shift partial_idx in 32-bit (`shl.b32 ..., 15`) before
    # widening; 64-bit offsets widen `partial_idx` directly (`mul.wide.s32 ..., 131072` / `shl.b64`).
    assert not re.search(r"shl\.b32\s+%r\d+,\s+%r\d+,\s+15;", ptx)
    assert not re.search(r"mul\.wide\.s32\s+%rd\d+,\s+%r\d+,\s+2;", ptx)
    assert re.search(r"(mul\.wide\.s32\s+%rd\d+,\s+%r\d+,\s+131072;|shl\.b64)", ptx)


def test_laguna_verifier_merge_static_over_2g_elems_emits_64bit_ptx(tmp_path):
    """LagunaVerifierMergeKernel must not emit signed 32-bit element widening."""
    # 24 heads x 128 dim = 3072 elements/partial row; 704000 partial rows > 2^31 elems.
    heads, dim = 24, 128
    max_chunks = 32
    total_rows = 22000
    partial_rows = total_rows * max_chunks
    assert partial_rows * heads * dim > _INT32_MAX

    mv_partial = make_fake_tensor(
        cutlass.BFloat16,
        (partial_rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse_partial = make_fake_tensor(
        cutlass.Float32,
        (partial_rows, heads),
        (heads, 1),
        assumed_align=4,
    )
    cache_seqlens = make_fake_tensor(
        cutlass.Int32, (total_rows,), (1,), assumed_align=4
    )
    mo = make_fake_tensor(
        cutlass.BFloat16,
        (total_rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse = make_fake_tensor(
        cutlass.Float32,
        (heads, total_rows),
        (total_rows, 1),
        assumed_align=4,
    )
    kernel = LagunaVerifierMergeKernel(persistent_ctas=128)
    ptx = _compile_ptx(
        tmp_path,
        "laguna_verifier_merge",
        kernel,
        mv_partial,
        mlse_partial,
        cache_seqlens,
        mo,
        mlse,
        cuda.CUstream(0),
    )
    assert not _SIGNED_ELEM_WIDEN_RE.search(ptx)


def _reference_merge_rows(
    tmp_output: torch.Tensor,
    tmp_lse: torch.Tensor,
    row_indices: list[int],
) -> torch.Tensor:
    out_rows = []
    for row in row_indices:
        partials = tmp_output[row].float()  # [H, S, D]
        lse = tmp_lse[row].float()  # [H, S]
        lse_max = lse.max(dim=-1, keepdim=True).values
        weights = torch.where(
            torch.isneginf(lse),
            torch.zeros_like(lse),
            torch.exp2(lse - lse_max),
        )
        denom = weights.sum(dim=-1, keepdim=True)
        norm_w = torch.where(denom > 0, weights / denom, torch.zeros_like(weights))
        merged = (partials * norm_w.unsqueeze(-1)).sum(dim=1)
        out_rows.append(merged.to(torch.bfloat16))
    return torch.stack(out_rows, dim=0)


@pytest.mark.parametrize("layout_kind", ["chunk_major", "contiguous", "non_unit_inner"])
def test_sparse_mla_merge_over_2g_elems_cuda(layout_kind):
    """Live CUDA check on >2^31-element partial tensor (8 GiB BF16, 4096x64x32x512)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 12 * (1 << 30):
        pytest.skip(f"need >=12 GiB free VRAM, got {free_bytes / (1 << 30):.1f} GiB")

    from b12x.attention._shared.mla.merge import run_sparse_mla_split_decode_merge

    device = torch.device("cuda")
    rows, heads, splits, dim = 4096, 64, 32, 512
    storage = torch.zeros(
        rows * heads * splits * dim, dtype=torch.bfloat16, device=device
    )
    if layout_kind == "chunk_major":
        tmp_output = storage.as_strided(
            (rows, heads, splits, dim),
            (heads * dim, dim, rows * heads * dim, 1),
        )
    elif layout_kind == "contiguous":
        tmp_output = storage.view(rows, heads, splits, dim)
    else:
        # Non-unit inner dim stride exercises scalar fallback (vector_partials=False).
        tmp_output = storage.as_strided(
            (rows, heads, splits, dim),
            (heads * dim * splits, dim * splits, 1, splits),
        )

    tmp_lse = torch.full(
        (rows, heads, splits), float("-inf"), dtype=torch.float32, device=device
    )
    num_chunks_ptr = torch.tensor([splits], dtype=torch.int32, device=device)
    output = torch.empty((rows, heads, dim), dtype=torch.bfloat16, device=device)

    probe_rows = [0, 1, 2047, 2048, 4095]
    gen = torch.Generator(device=device).manual_seed(1234)
    for row in probe_rows:
        # Exercise both low slots (<16) and high slots (>=16, past Int32 boundary).
        for slot in (0, 15, 16, 31):
            tmp_output[row, :, slot, :].normal_(0.0, 0.5, generator=gen)
            tmp_lse[row, :, slot].normal_(0.2 * slot, 0.5, generator=gen)

    run_sparse_mla_split_decode_merge(
        tmp_output=tmp_output,
        tmp_lse=tmp_lse,
        num_chunks_ptr=num_chunks_ptr,
        output=output,
        num_chunks=splits,
    )
    torch.cuda.synchronize()

    expected = _reference_merge_rows(tmp_output, tmp_lse, probe_rows)
    actual = torch.stack([output[row] for row in probe_rows], dim=0)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_dense_mla_kimi_prefill4096_split_parity_cuda():
    """Live CUDA check of dense_mla Kimi prefill4096 with 2^32 partial elements."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 12 * (1 << 30):
        pytest.skip(f"need >=12 GiB free VRAM, got {free_bytes / (1 << 30):.1f} GiB")

    from b12x.attention import dense_mla
    from b12x.attention.dense_mla._tuning import DenseMlaConfig
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda")
    if not dense_mla.is_supported(device):
        pytest.skip("dense_mla requires SM120/SM121")

    total_q = 4096
    heads = 64
    page_size = 64
    cache_tokens = 4096
    num_pages = cache_tokens // page_size
    num_splits = 32

    caps = dense_mla.Caps(
        device=device,
        mode="extend",
        kv_dtype=torch.bfloat16,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=total_q,
        max_batch=1,
        max_cache_tokens=cache_tokens,
        max_page_table_width=num_pages,
        num_cache_pages=num_pages,
        causal=True,
        partial_dtype=torch.bfloat16,
    )
    decl = dense_mla.plan(caps, override=DenseMlaConfig(max_splits=num_splits))

    gen = torch.Generator(device=device).manual_seed(4096)
    q = (
        torch.randn(
            (total_q, heads, 576), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    kv_cache = (
        torch.randn(
            (num_pages, page_size, 576),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.1
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([cache_tokens], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32, device=device)
    output = torch.empty((total_q, heads, 512), dtype=torch.bfloat16, device=device)
    binding_kwargs = dict(
        q=q,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )

    shared_scratch = None

    def prepare_call(state):
        nonlocal shared_scratch
        (scratch_spec,) = state.scratch_specs()
        shared_scratch = torch.empty(
            scratch_spec.shape, dtype=scratch_spec.dtype, device=scratch_spec.device
        )
        prepared_binding = state.bind(scratch=shared_scratch, **binding_kwargs)
        state.prime(prepared_binding)
        return PreparedCall(
            run=lambda: state.run(prepared_binding),
            output=output,
            owners=(shared_scratch, prepared_binding),
        )

    session = PreparationSession(device=device, autotune=False)
    result = None
    try:
        result = session.prepare(
            (
                decl.request(
                    name="dense-mla-kimi-prefill4096-2g-elems",
                    prepare_call=prepare_call,
                ),
            )
        )
        assert shared_scratch is not None
        binding = dense_mla.bind(decl, scratch=shared_scratch, **binding_kwargs)
        assert binding.scratch.partial_output is not None
        assert (
            binding.scratch.partial_output.numel()
            == total_q * heads * binding.scratch.num_splits * 512
        )
        assert binding.scratch.partial_output.numel() > (1 << 31)
        out, lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)

        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()

        probe_rows = [0, 1, 2047, 2048, 4095]
        kv_flat = kv_cache.reshape(cache_tokens, 576).float()
        v_flat = kv_flat[:, :512]
        for row in probe_rows:
            scores = (q[row].float() @ kv_flat[: row + 1].T) * binding.sm_scale
            ref_lse = torch.logsumexp(scores, dim=-1)
            ref_out = (torch.softmax(scores, dim=-1) @ v_flat[: row + 1]).to(
                torch.bfloat16
            )
            torch.testing.assert_close(out[row], ref_out, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(lse[row], ref_lse, atol=2e-2, rtol=2e-2)
    finally:
        if result is not None:
            result.close()
        session.close()


@torch.inference_mode()
def test_paged_persistent_merge_over_2g_elems_cuda():
    """Live CUDA check of PagedPersistentMergeKernel past 2^31 partial elements."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 10 * (1 << 30):
        pytest.skip(f"need >=10 GiB free VRAM, got {free_bytes / (1 << 30):.1f} GiB")

    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention.paged._forward import _to_kernel_tensor

    device = torch.device("cuda")
    heads = 32
    head_dim = 256
    # Row 262144 begins at element offset 262144 * 32 * 256 = 2^31 (Int32 overflow!).
    boundary_partial = 262144
    nnz = boundary_partial + 3
    total_rows = boundary_partial + 3

    partial_o = torch.zeros((nnz, heads, head_dim), dtype=torch.bfloat16, device=device)
    partial_lse = torch.zeros((nnz, heads), dtype=torch.float32, device=device)

    # Row 0: 0 splits (empty path).
    # Rows 1..boundary_partial: 1 split each (partial_idx = row - 1).
    # Row boundary_partial + 1: 1 split at partial_idx = boundary_partial (offset = 2^31).
    # Row boundary_partial + 2: 2 splits at partial_idx = boundary_partial + 1..2 (> 2^31).
    merge_indptr = torch.empty(total_rows + 1, dtype=torch.int32, device=device)
    merge_indptr[0] = 0
    merge_indptr[1 : boundary_partial + 2] = torch.arange(
        0, boundary_partial + 1, dtype=torch.int32, device=device
    )
    merge_indptr[boundary_partial + 2] = boundary_partial + 1
    merge_indptr[boundary_partial + 3] = boundary_partial + 3

    gen = torch.Generator(device=device).manual_seed(2048)
    for pidx in (0, boundary_partial, boundary_partial + 1, boundary_partial + 2):
        partial_o[pidx].normal_(0.0, 0.5, generator=gen)
        partial_lse[pidx].normal_(0.5, 1.0, generator=gen)

    cache_seqlens = torch.full((total_rows,), 64, dtype=torch.int32, device=device)
    kv_chunk_size_ptr = torch.tensor([64], dtype=torch.int32, device=device)
    output = torch.full(
        (total_rows, heads, head_dim), -77.0, dtype=torch.bfloat16, device=device
    )
    lse = torch.full((heads, total_rows), -99.0, dtype=torch.float32, device=device)
    total_rows_ptr = torch.tensor([total_rows], dtype=torch.int32, device=device)

    kernel = PagedPersistentMergeKernel(
        cutlass.BFloat16,
        cutlass.BFloat16,
        head_dim=head_dim,
        vec_size=head_dim // 32,
        persistent_ctas=32,
    )
    args = (
        _to_kernel_tensor(partial_o, cutlass.BFloat16),
        _to_kernel_tensor(partial_lse, cutlass.Float32),
        _to_kernel_tensor(merge_indptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(cache_seqlens, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(kv_chunk_size_ptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, cutlass.BFloat16),
        _to_kernel_tensor(lse, cutlass.Float32),
        _to_kernel_tensor(total_rows_ptr, cutlass.Int32, assumed_align=4),
        current_cuda_stream(),
    )
    compiled = b12x_compile(kernel, *args)
    compiled(*args)
    torch.cuda.synchronize(device)

    # Row 0: empty split -> zero output, -inf LSE.
    assert torch.all(output[0] == 0)
    assert torch.all(torch.isneginf(lse[:, 0]))

    # Row boundary_partial + 1: single split at partial_idx = boundary_partial (offset 2^31).
    single_row = boundary_partial + 1
    torch.testing.assert_close(
        output[single_row], partial_o[boundary_partial], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        lse[:, single_row], partial_lse[boundary_partial], atol=1e-4, rtol=1e-4
    )

    # Row boundary_partial + 2: 2-split merge past 2^31 elements (base-2 LSE).
    merge_row = boundary_partial + 2
    p_out = partial_o[boundary_partial + 1 : boundary_partial + 3].float()
    p_lse = partial_lse[boundary_partial + 1 : boundary_partial + 3].float()
    lse_max = p_lse.max(dim=0).values
    w = torch.pow(2.0, p_lse - lse_max)
    w_sum = w.sum(dim=0)
    ref_out = ((p_out * w[:, :, None]).sum(dim=0) / w_sum[:, None]).to(torch.bfloat16)
    ref_lse = torch.log2(w_sum) + lse_max
    torch.testing.assert_close(output[merge_row], ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[:, merge_row], ref_lse, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "stride_kind", ["row_padded", "non_unit_inner", "misaligned_unit"]
)
@torch.inference_mode()
def test_paged_persistent_merge_non_contiguous_output_and_lse_cuda(stride_kind):
    """Verify stride-based mO/mLSE stores across 0, 1, and >=2 splits (head_dim=128, vec_size=4)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention.paged._forward import _merge_vector_output_ok, _to_kernel_tensor

    device = torch.device("cuda")
    counts = [0, 1, 3, 2]
    total_rows = len(counts)
    heads = 6
    head_dim = 128
    nnz = sum(counts)

    gen = torch.Generator(device=device).manual_seed(777)
    partial_o = (
        torch.randn(
            (nnz, heads, head_dim), dtype=torch.float32, device=device, generator=gen
        )
        * 0.5
    ).to(torch.bfloat16)
    partial_lse = (
        torch.randn((nnz, heads), dtype=torch.float32, device=device, generator=gen)
        * 1.5
    )
    indptr_list = [0]
    for c in counts:
        indptr_list.append(indptr_list[-1] + c)
    merge_indptr = torch.tensor(indptr_list, dtype=torch.int32, device=device)
    cache_seqlens = torch.full((total_rows,), 64, dtype=torch.int32, device=device)
    kv_chunk_size_ptr = torch.tensor([64], dtype=torch.int32, device=device)
    total_rows_ptr = torch.tensor([total_rows], dtype=torch.int32, device=device)

    if stride_kind == "row_padded":
        # Extra padded head & row stride: unit inner stride, aligned -> vector_output=True.
        out_backing = torch.full(
            (total_rows * 2, heads + 2, head_dim),
            -77.0,
            dtype=torch.bfloat16,
            device=device,
        )
        output = out_backing[::2, :heads, :]
        assert _merge_vector_output_ok(output) is True
    elif stride_kind == "non_unit_inner":
        # Non-unit inner stride along head_dim -> vector_output=False scalar fallback.
        out_backing = torch.full(
            (total_rows, heads, head_dim * 2),
            -77.0,
            dtype=torch.bfloat16,
            device=device,
        )
        output = out_backing[:, :, ::2]
        assert _merge_vector_output_ok(output) is False
    else:
        # Unit inner stride but 2-byte misaligned data_ptr -> vector_output=False scalar fallback.
        out_backing = torch.full(
            (total_rows * heads * head_dim + 2,),
            -77.0,
            dtype=torch.bfloat16,
            device=device,
        )
        output = out_backing[1 : 1 + total_rows * heads * head_dim].view(
            total_rows, heads, head_dim
        )
        assert output.data_ptr() % 8 == 2
        assert _merge_vector_output_ok(output) is False

    lse_backing = torch.full(
        (heads + 2, total_rows * 2), -99.0, dtype=torch.float32, device=device
    )
    lse = lse_backing[:heads, ::2]

    kernel = PagedPersistentMergeKernel(
        cutlass.BFloat16,
        cutlass.BFloat16,
        head_dim=head_dim,
        vec_size=head_dim // 32,  # 4 -> exercises _st_global_v2_u32 & scalar fallback
        persistent_ctas=4,
        vector_output=_merge_vector_output_ok(output),
    )
    args = (
        _to_kernel_tensor(partial_o, cutlass.BFloat16),
        _to_kernel_tensor(partial_lse, cutlass.Float32),
        _to_kernel_tensor(merge_indptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(cache_seqlens, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(kv_chunk_size_ptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(
            output,
            cutlass.BFloat16,
            assumed_align=16
            if _merge_vector_output_ok(output)
            else output.element_size(),
        ),
        _to_kernel_tensor(lse, cutlass.Float32),
        _to_kernel_tensor(total_rows_ptr, cutlass.Int32, assumed_align=4),
        current_cuda_stream(),
    )
    compiled = b12x_compile(kernel, *args)
    compiled(*args)
    torch.cuda.synchronize(device)

    # Canary padding outside the strided view must remain untouched.
    if stride_kind == "row_padded":
        assert torch.all(out_backing[1::2] == -77.0)
        assert torch.all(out_backing[:, heads:] == -77.0)
    elif stride_kind == "non_unit_inner":
        assert torch.all(out_backing[:, :, 1::2] == -77.0)
    else:
        assert out_backing[0].item() == -77.0
        assert out_backing[-1].item() == -77.0
    assert torch.all(lse_backing[heads:] == -99.0)
    assert torch.all(lse_backing[:, 1::2] == -99.0)

    # Validate 0, 1, and >=2 split rows against base-2 LSE reference.
    assert torch.all(output[0] == 0)
    assert torch.all(torch.isneginf(lse[:, 0]))
    torch.testing.assert_close(output[1], partial_o[0], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse[:, 1], partial_lse[0], atol=1e-4, rtol=1e-4)
    for row_idx in (2, 3):
        s0, s1 = indptr_list[row_idx], indptr_list[row_idx + 1]
        p_out = partial_o[s0:s1].float()
        p_lse = partial_lse[s0:s1].float()
        lse_max = p_lse.max(dim=0).values
        w = torch.pow(2.0, p_lse - lse_max)
        w_sum = w.sum(dim=0)
        ref_out = ((p_out * w[:, :, None]).sum(dim=0) / w_sum[:, None]).to(
            torch.bfloat16
        )
        ref_lse = torch.log2(w_sum) + lse_max
        torch.testing.assert_close(output[row_idx], ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse[:, row_idx], ref_lse, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "stride_kind", ["row_padded", "non_unit_inner", "misaligned_unit"]
)
@torch.inference_mode()
def test_laguna_verifier_merge_non_contiguous_output_and_lse_cuda(stride_kind):
    """Verify LagunaVerifierMergeKernel stride-based mO/mLSE stores across 0, 1, and >=2 splits."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention.paged._forward import _merge_vector_output_ok, _to_kernel_tensor

    device = torch.device("cuda")
    heads = 24
    head_dim = 128
    # LagunaVerifierMergeKernel groups 8 verify rows per request (request_idx = row_idx // 8)
    # and derives active splits from ceil(cache_seqlens[request_idx] / 64):
    # rows 0..7 -> 0 splits, rows 8..15 -> 1 split, rows 16..23 -> 3 splits.
    max_chunks = 4
    rows_per_req = 8
    total_rows = 3 * rows_per_req
    gen = torch.Generator(device=device).manual_seed(888)
    partial_o = (
        torch.randn(
            (total_rows * max_chunks, heads, head_dim),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 0.5
    ).to(torch.bfloat16)
    partial_lse = (
        torch.randn(
            (total_rows * max_chunks, heads),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 1.5
    )
    cache_seqlens = torch.tensor([0, 64, 192], dtype=torch.int32, device=device)

    if stride_kind == "row_padded":
        out_backing = torch.full(
            (total_rows * 2, heads + 4, head_dim),
            -77.0,
            dtype=torch.bfloat16,
            device=device,
        )
        output = out_backing[::2, :heads, :]
        assert _merge_vector_output_ok(output) is True
    elif stride_kind == "non_unit_inner":
        out_backing = torch.full(
            (total_rows, heads, head_dim * 2),
            -77.0,
            dtype=torch.bfloat16,
            device=device,
        )
        output = out_backing[:, :, ::2]
        assert _merge_vector_output_ok(output) is False
    else:
        out_backing = torch.full(
            (total_rows * heads * head_dim + 2,),
            -77.0,
            dtype=torch.bfloat16,
            device=device,
        )
        output = out_backing[1 : 1 + total_rows * heads * head_dim].view(
            total_rows, heads, head_dim
        )
        assert output.data_ptr() % 8 == 2
        assert _merge_vector_output_ok(output) is False

    lse_backing = torch.full(
        (heads + 4, total_rows * 2), -99.0, dtype=torch.float32, device=device
    )
    lse = lse_backing[:heads, ::2]

    kernel = LagunaVerifierMergeKernel(
        persistent_ctas=total_rows * heads,
        vector_output=_merge_vector_output_ok(output),
    )
    args = (
        _to_kernel_tensor(partial_o, cutlass.BFloat16),
        _to_kernel_tensor(partial_lse, cutlass.Float32),
        _to_kernel_tensor(cache_seqlens, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(
            output,
            cutlass.BFloat16,
            assumed_align=16
            if _merge_vector_output_ok(output)
            else output.element_size(),
        ),
        _to_kernel_tensor(lse, cutlass.Float32),
        current_cuda_stream(),
    )
    compiled = b12x_compile(kernel, *args)
    compiled(*args)
    torch.cuda.synchronize(device)

    if stride_kind == "row_padded":
        assert torch.all(out_backing[1::2] == -77.0)
        assert torch.all(out_backing[:, heads:] == -77.0)
    elif stride_kind == "non_unit_inner":
        assert torch.all(out_backing[:, :, 1::2] == -77.0)
    else:
        assert out_backing[0].item() == -77.0
        assert out_backing[-1].item() == -77.0
    assert torch.all(lse_backing[heads:] == -99.0)
    assert torch.all(lse_backing[:, 1::2] == -99.0)

    assert torch.all(output[:rows_per_req] == 0)
    assert torch.all(torch.isneginf(lse[:, :rows_per_req]))
    for row_idx in range(rows_per_req, 2 * rows_per_req):
        s0 = row_idx * max_chunks
        torch.testing.assert_close(output[row_idx], partial_o[s0], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(
            lse[:, row_idx], partial_lse[s0], atol=1e-4, rtol=1e-4
        )
    for row_idx in range(2 * rows_per_req, 3 * rows_per_req):
        s0 = row_idx * max_chunks
        p_out = partial_o[s0 : s0 + 3].float()
        p_lse = partial_lse[s0 : s0 + 3].float()
        lse_max = p_lse.max(dim=0).values
        w = torch.pow(2.0, p_lse - lse_max)
        w_sum = w.sum(dim=0)
        ref_out = ((p_out * w[:, :, None]).sum(dim=0) / w_sum[:, None]).to(
            torch.bfloat16
        )
        ref_lse = torch.log2(w_sum) + lse_max
        torch.testing.assert_close(output[row_idx], ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse[:, row_idx], ref_lse, atol=2e-3, rtol=2e-3)


@torch.inference_mode()
def test_paged_persistent_merge_fp32_non_async_over_2g_elems_cuda():
    """Live CUDA check of PagedPersistentMergeKernel non-async FP32 partial fallback past 2^31 elems."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 14 * (1 << 30):
        pytest.skip(f"need >=14 GiB free VRAM, got {free_bytes / (1 << 30):.1f} GiB")

    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention.paged._forward import _to_kernel_tensor

    device = torch.device("cuda")
    heads = 32
    head_dim = 256
    boundary_partial = 262144  # 262144 * 32 * 256 == 2^31 elements (8.0 GiB FP32)
    nnz = boundary_partial + 3
    total_rows = boundary_partial + 3

    partial_o = torch.zeros((nnz, heads, head_dim), dtype=torch.float32, device=device)
    partial_lse = torch.zeros((nnz, heads), dtype=torch.float32, device=device)

    merge_indptr = torch.empty(total_rows + 1, dtype=torch.int32, device=device)
    merge_indptr[0] = 0
    merge_indptr[1 : boundary_partial + 2] = torch.arange(
        0, boundary_partial + 1, dtype=torch.int32, device=device
    )
    merge_indptr[boundary_partial + 2] = boundary_partial + 1
    merge_indptr[boundary_partial + 3] = boundary_partial + 3

    gen = torch.Generator(device=device).manual_seed(4099)
    for pidx in (0, boundary_partial, boundary_partial + 1, boundary_partial + 2):
        partial_o[pidx].normal_(0.0, 0.5, generator=gen)
        partial_lse[pidx].normal_(0.5, 1.0, generator=gen)

    cache_seqlens = torch.full((total_rows,), 64, dtype=torch.int32, device=device)
    kv_chunk_size_ptr = torch.tensor([64], dtype=torch.int32, device=device)
    output = torch.full(
        (total_rows, heads, head_dim), -77.0, dtype=torch.bfloat16, device=device
    )
    lse = torch.full((heads, total_rows), -99.0, dtype=torch.float32, device=device)
    total_rows_ptr = torch.tensor([total_rows], dtype=torch.int32, device=device)

    kernel = PagedPersistentMergeKernel(
        cutlass.BFloat16,
        cutlass.Float32,  # forces can_stage_async=False scalar fallback path
        head_dim=head_dim,
        vec_size=head_dim // 32,
        persistent_ctas=32,
    )
    assert (kernel.vec_size * kernel.dtype_partial.width // 8) == 32
    args = (
        _to_kernel_tensor(partial_o, cutlass.Float32),
        _to_kernel_tensor(partial_lse, cutlass.Float32),
        _to_kernel_tensor(merge_indptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(cache_seqlens, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(kv_chunk_size_ptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(output, cutlass.BFloat16),
        _to_kernel_tensor(lse, cutlass.Float32),
        _to_kernel_tensor(total_rows_ptr, cutlass.Int32, assumed_align=4),
        current_cuda_stream(),
    )
    compiled = b12x_compile(kernel, *args)
    compiled(*args)
    torch.cuda.synchronize(device)

    merge_row = boundary_partial + 2
    p_out = partial_o[boundary_partial + 1 : boundary_partial + 3]
    p_lse = partial_lse[boundary_partial + 1 : boundary_partial + 3]
    lse_max = p_lse.max(dim=0).values
    w = torch.pow(2.0, p_lse - lse_max)
    w_sum = w.sum(dim=0)
    ref_out = ((p_out * w[:, :, None]).sum(dim=0) / w_sum[:, None]).to(torch.bfloat16)
    ref_lse = torch.log2(w_sum) + lse_max
    torch.testing.assert_close(output[merge_row], ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[:, merge_row], ref_lse, atol=2e-3, rtol=2e-3)


def test_merge_vector_output_ok_alignment_and_rebind(tmp_path):
    """Verify _merge_vector_output_ok checks live alignment/strides without stale caching."""
    from b12x.attention.paged._forward import _merge_vector_output_ok

    backing = torch.empty((4 * 6 * 128 + 4,), dtype=torch.bfloat16)
    aligned = backing[: 4 * 6 * 128].view(4, 6, 128)
    assert _merge_vector_output_ok(aligned) is True

    # Rebind the exact same tensor object to a 2-byte misaligned storage offset.
    aligned.set_(backing.untyped_storage(), 1, (4, 6, 128), (6 * 128, 128, 1))
    assert aligned.data_ptr() % 8 == 2
    assert _merge_vector_output_ok(aligned) is False

    # Non-unit inner stride and misaligned row stride must also return False.
    non_unit = torch.empty((4, 6, 256), dtype=torch.bfloat16)[:, :, ::2]
    assert _merge_vector_output_ok(non_unit) is False
    odd_row = torch.empty((4, 6, 129), dtype=torch.bfloat16)[:, :, :128]
    assert _merge_vector_output_ok(odd_row) is False

    # Confirm PTX emits st.global.v2.u32 when vector_output=True and omits it when False.
    args = (
        make_fake_tensor(
            cutlass.BFloat16, (16, 6, 128), (6 * 128, 128, 1), assumed_align=16
        ),
        make_fake_tensor(cutlass.Float32, (16, 6), (6, 1), assumed_align=4),
        make_fake_tensor(cutlass.Int32, (5,), (1,), assumed_align=4),
        make_fake_tensor(cutlass.Int32, (4,), (1,), assumed_align=4),
        make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4),
        make_fake_tensor(
            cutlass.BFloat16, (4, 6, 128), (6 * 128, 128, 1), assumed_align=16
        ),
        make_fake_tensor(cutlass.Float32, (6, 4), (4, 1), assumed_align=4),
        None,
        cuda.CUstream(0),
    )
    ptx_vec = _compile_ptx(
        tmp_path,
        "paged_merge_vec_true",
        PagedPersistentMergeKernel(
            dtype=cutlass.BFloat16,
            dtype_partial=cutlass.BFloat16,
            head_dim=128,
            vec_size=4,
            persistent_ctas=4,
            vector_output=True,
        ),
        *args,
    )
    ptx_scalar = _compile_ptx(
        tmp_path,
        "paged_merge_vec_false",
        PagedPersistentMergeKernel(
            dtype=cutlass.BFloat16,
            dtype_partial=cutlass.BFloat16,
            head_dim=128,
            vec_size=4,
            persistent_ctas=4,
            vector_output=False,
        ),
        *args,
    )
    assert "st.global.v2.u32" in ptx_vec
    assert "st.global.v2.u32" not in ptx_scalar


def test_paged_forward_merge_output_alignment_and_prepared_replay(monkeypatch):
    """Verify paged_attention_forward eager/compile/prepared-replay output_align and fail-closed checks."""
    from types import SimpleNamespace

    import cuda.bindings.driver as cuda
    import pytest
    from torch._subclasses.fake_tensor import FakeTensorMode

    import b12x.attention.paged._forward as pf
    from b12x.attention.paged.merge import LagunaVerifierMergeKernel

    # 1. Explicit meta and FakeTensor guard in _merge_vector_output_ok.
    meta_ok = torch.empty((4, 6, 128), dtype=torch.bfloat16, device="meta")
    assert pf._merge_vector_output_ok(meta_ok) is True
    meta_non_unit = torch.empty((4, 6, 256), dtype=torch.bfloat16, device="meta")[
        :, :, ::2
    ]
    assert pf._merge_vector_output_ok(meta_non_unit) is False
    with FakeTensorMode():
        fake_ok = torch.empty((4, 6, 128), dtype=torch.bfloat16)
        fake_non_unit = torch.empty((4, 6, 256), dtype=torch.bfloat16)[:, :, ::2]
        assert pf._merge_vector_output_ok(fake_ok) is True
        assert pf._merge_vector_output_ok(fake_non_unit) is False

    # Construct 16B-aligned, 8B-only-aligned (% 16 == 8), 2B-misaligned (% 8 == 2),
    # non-unit-inner BF16 outputs, and an FP32 output on CPU.
    backing = torch.empty((4 * 6 * 128 + 16,), dtype=torch.bfloat16)
    base_off = (16 - (backing.data_ptr() % 16)) % 16 // 2
    out_16b = backing[base_off : base_off + 4 * 6 * 128].view(4, 6, 128)
    out_8b = backing[base_off + 4 : base_off + 4 + 4 * 6 * 128].view(4, 6, 128)
    out_2b = backing[base_off + 1 : base_off + 1 + 4 * 6 * 128].view(4, 6, 128)
    assert out_16b.data_ptr() % 16 == 0
    assert out_8b.data_ptr() % 16 == 8
    assert out_2b.data_ptr() % 8 == 2
    out_non_unit = torch.empty((4, 6, 256), dtype=torch.bfloat16)[:, :, ::2]
    out_fp32 = torch.empty((4, 6, 128), dtype=torch.float32)

    # Minimal CPU tensors and stub plan/workspace to exercise paged_attention_forward.
    q = torch.empty((4, 6, 128), dtype=torch.bfloat16)
    k_cache = torch.empty((2, 16, 2, 128), dtype=torch.bfloat16)
    v_cache = torch.empty((2, 16, 2, 128), dtype=torch.bfloat16)
    page_table = torch.zeros((4, 2), dtype=torch.int32)
    cache_seqlens = torch.full((4,), 16, dtype=torch.int32)
    cu_seqlens_q = torch.arange(5, dtype=torch.int32)
    tmp_output = torch.empty((8, 6, 128), dtype=torch.bfloat16)
    tmp_lse = torch.empty((8, 6), dtype=torch.float32)
    lse = torch.empty((6, 4), dtype=torch.float32)
    request_indices = torch.zeros((8,), dtype=torch.int32)
    qo_tile_indices = torch.zeros((8,), dtype=torch.int32)
    kv_tile_indices = torch.zeros((8,), dtype=torch.int32)
    merge_indptr = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    o_indptr = torch.arange(5, dtype=torch.int32)
    kv_chunk_size_ptr = torch.tensor([16], dtype=torch.int32)
    total_num_rows_ptr = torch.tensor([4], dtype=torch.int32)
    block_valid_mask = torch.ones((8,), dtype=torch.uint8)

    def _make_binding(out_tensor: torch.Tensor):
        plan = SimpleNamespace(
            mode="decode",
            split_kv=True,
            page_size=16,
            head_dim_qk=128,
            head_dim_vo=128,
            num_q_heads=6,
            num_kv_heads=2,
            gqa_group_size=3,
            total_q=4,
            padded_batch_size=4,
            enable_cuda_graph=False,
            window_left=-1,
            kv_dtype=torch.bfloat16,
            q_dtype=torch.bfloat16,
            cta_tile_q=16,
            cta_tile_kv=64,
            qo_tile_indices=(0,),
            new_batch_size=8,
            max_kv_len=16,
            use_fp8_kv=False,
            kv_chunk_size=16,
            causal=True,
            graph_ctas_per_sm=1,
            msa_block_sparse=False,
            num_qo_tiles=1,
            page_table_shape=(4, 2),
            total_num_partial_rows=8,
        )
        workspace = SimpleNamespace(
            plan=plan,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            tmp_output=tmp_output,
            tmp_lse=tmp_lse,
            lse=lse,
            request_indices=request_indices,
            qo_tile_indices=qo_tile_indices,
            kv_tile_indices=kv_tile_indices,
            merge_indptr=merge_indptr,
            o_indptr=o_indptr,
            kv_chunk_size_ptr=kv_chunk_size_ptr,
            total_num_rows_ptr=total_num_rows_ptr,
            block_valid_mask=block_valid_mask,
            kv_window_start_tokens=torch.zeros((4,), dtype=torch.int32),
            current_lse_view=lambda: lse.transpose(0, 1),
            total_q_capacity=4,
            device=torch.device("cpu"),
            use_cuda_graph=False,
            mode="decode",
            fixed_capacity=False,
            _decode_graph_chunk_pages_lut=None,
            _use_regular_decode_graph_replay=False,
            _prepared_optional_buffers={
                "attention_sink_bias": torch.empty(0, dtype=torch.float32),
                "relative_attention_bias": torch.empty(0, dtype=torch.bfloat16),
                "relative_bias_factors": torch.empty(0, dtype=torch.bfloat16),
                "relative_bias_projection": torch.empty(0, dtype=torch.bfloat16),
                "q2k_indices": torch.empty(0, dtype=torch.int32),
            },
            _live_plane_tma_desc_cache=None,
            _live_plane_tma_descs=None,
            _prepared_plane_tma_descs=(
                None,
                None,
                torch.zeros((2,), dtype=torch.int64),
                torch.zeros((2,), dtype=torch.int64),
            ),
            _plan_output=None,
            _plan_q=None,
        )
        return SimpleNamespace(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            scratch=workspace,
            output=out_tensor,
            q2k_indices=None,
            k_descale=None,
            v_descale=None,
            attention_sink_bias=None,
            relative_attention_bias=None,
            relative_bias_factors=None,
            relative_bias_projection=None,
            plan=None,
        )

    recorded_aligns: list[tuple[int, int]] = []
    launched: list[tuple[object, object]] = []
    compiled: list[tuple[object, object]] = []
    replayed: list[object] = []

    def _fake_to_kernel_tensor(tensor, dtype, *, assumed_align=16, dynamic_rank1=False):
        if tensor is not None:
            recorded_aligns.append((id(tensor), assumed_align))
        return ("KT", id(tensor) if tensor is not None else None, assumed_align)

    monkeypatch.setattr(pf, "current_cuda_stream", lambda: cuda.CUstream(0))
    monkeypatch.setattr(pf, "default_paged_persistent_ctas", lambda **kw: 4)
    monkeypatch.setattr(pf, "_to_kernel_tensor", _fake_to_kernel_tensor)
    monkeypatch.setattr(
        pf,
        "select_paged_forward_traits_from_plan",
        lambda plan, **kw: SimpleNamespace(
            cta_tile_q=16,
            cta_tile_kv=64,
            num_mma_q=1,
            num_mma_kv=1,
            num_mma_d_qk=4,
            num_mma_d_vo=4,
            num_warps_q=1,
            num_warps_kv=4,
            num_threads=128,
            head_dim_qk=128,
            head_dim_vo=128,
            upcast_stride_q=128,
            upcast_stride_k=128,
            upcast_stride_v=128,
            upcast_stride_o=128,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            o_dtype=torch.bfloat16,
            q_smem_bytes=4096,
            shared_storage_bytes=32768,
            num_ctas_per_sm=1,
            max_smem_per_threadblock=101376,
            use_tma=False,
        ),
    )
    monkeypatch.setattr(
        pf,
        "_resolve_native_fp8_attention_mma_flags",
        lambda **kw: (False, False, False),
    )
    monkeypatch.setattr(
        pf, "_build_forward_kernel", lambda *a, **kw: SimpleNamespace(use_tma=False)
    )
    monkeypatch.setattr(
        pf,
        "b12x_launch",
        lambda kernel, *, compile_spec, compile_args, runtime_args: launched.append(
            (kernel, compile_spec)
        ),
    )
    monkeypatch.setattr(
        pf,
        "b12x_compile",
        lambda kernel, *args, compile_spec: (
            compiled.append((kernel, compile_spec)) or ("COMPILED", kernel)
        ),
    )
    monkeypatch.setattr(
        pf,
        "run_compiled",
        lambda program, args: replayed.append((program, args)),
    )

    # 2. Eager dispatch: 16B and 8B BF16 share assumed_align=8 and identical merge_spec key;
    # non_unit_inner / misaligned BF16 use assumed_align=2; FP32 uses assumed_align=4.
    eager_results = {}
    for label, out_tensor, expect_vec, expect_align in [
        ("bf16_16b", out_16b, True, 8),
        ("bf16_8b", out_8b, True, 8),
        ("bf16_2b", out_2b, False, 2),
        ("bf16_non_unit", out_non_unit, False, 2),
        ("fp32", out_fp32, False, 4),
    ]:
        recorded_aligns.clear()
        launched.clear()
        pf.paged_attention_forward(binding=_make_binding(out_tensor))
        assert len(launched) == 2
        merge_kernel, merge_spec = launched[1]
        assert merge_kernel.vector_output is expect_vec, label
        out_aligns = [a for tid, a in recorded_aligns if tid == id(out_tensor)]
        assert out_aligns == [expect_align], (label, out_aligns)
        eager_results[label] = merge_spec.hash_key

    assert eager_results["bf16_16b"] == eager_results["bf16_8b"]
    assert eager_results["bf16_16b"] != eager_results["bf16_2b"]

    # 3. Prepared compile + replay with vector_output=True:
    # compiles with assumed_align=8, replays 8B-aligned with assumed_align=8,
    # and fails closed with ValueError on 2B-misaligned or non_unit_inner output.
    vec_launchers = pf._PagedLaunchers(controls={})
    recorded_aligns.clear()
    compiled.clear()
    pf.paged_attention_forward(
        binding=_make_binding(out_16b),
        _compile_only=True,
        _collect_launchers=vec_launchers,
    )
    assert vec_launchers.merge_kernel.vector_output is True
    assert [a for tid, a in recorded_aligns if tid == id(out_16b)] == [8]

    recorded_aligns.clear()
    replayed.clear()
    pf.paged_attention_forward(binding=_make_binding(out_8b), _launchers=vec_launchers)
    assert len(replayed) == 2
    assert [a for tid, a in recorded_aligns if tid == id(out_8b)] == [8]

    rebound = backing[base_off : base_off + 4 * 6 * 128].view(4, 6, 128)
    rebound.set_(
        backing.untyped_storage(), base_off + 1, (4, 6, 128), (6 * 128, 128, 1)
    )
    assert rebound.data_ptr() % 8 == 2
    for bad_out in (rebound, out_non_unit, out_fp32):
        replayed.clear()
        with pytest.raises(ValueError, match="8-byte-aligned unit-strided BF16 output"):
            pf.paged_attention_forward(
                binding=_make_binding(bad_out), _launchers=vec_launchers
            )
        # Forward ran, merge was blocked before launching.
        assert len(replayed) == 1

    # 4. Prepared compile + replay with vector_output=False (non-unit BF16 and FP32):
    # replays cleanly with assumed_align == output.element_size().
    for out_tensor, expect_align in [(out_non_unit, 2), (out_2b, 2), (out_fp32, 4)]:
        scalar_launchers = pf._PagedLaunchers(controls={})
        recorded_aligns.clear()
        pf.paged_attention_forward(
            binding=_make_binding(out_tensor),
            _compile_only=True,
            _collect_launchers=scalar_launchers,
        )
        assert scalar_launchers.merge_kernel.vector_output is False
        assert [a for tid, a in recorded_aligns if tid == id(out_tensor)] == [
            expect_align
        ]
        recorded_aligns.clear()
        replayed.clear()
        pf.paged_attention_forward(
            binding=_make_binding(out_tensor), _launchers=scalar_launchers
        )
        assert len(replayed) == 2
        assert [a for tid, a in recorded_aligns if tid == id(out_tensor)] == [
            expect_align
        ]

    # 5. Prepared Laguna verifier replay path also enforces output_align=8 and fails closed.
    laguna_route = list(vec_launchers.route)
    laguna_route[7] = True  # use_laguna_verify_kernel
    laguna_route[9] = False  # laguna_verify_use_tma
    laguna_launchers = pf._PagedLaunchers(
        controls={},
        traits=vec_launchers.traits,
        route=tuple(laguna_route),
        forward_kernel=vec_launchers.forward_kernel,
        forward=vec_launchers.forward,
        merge_kernel=LagunaVerifierMergeKernel(
            4, two_wave_b1=False, vector_output=True
        ),
        merge=("COMPILED", "laguna_merge"),
    )
    recorded_aligns.clear()
    replayed.clear()
    pf.paged_attention_forward(
        binding=_make_binding(out_8b), _launchers=laguna_launchers
    )
    assert len(replayed) == 2
    assert [a for tid, a in recorded_aligns if tid == id(out_8b)] == [8]
    replayed.clear()
    with pytest.raises(ValueError, match="8-byte-aligned unit-strided BF16 output"):
        pf.paged_attention_forward(
            binding=_make_binding(out_2b), _launchers=laguna_launchers
        )
    assert len(replayed) == 1
