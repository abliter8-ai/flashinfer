"""Contract, SASS, and GPU parity tests for coherent ld.global.cs compressed-key
cache streaming in attention/qsa/_score_grouped_cute.py.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_GROUPED_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "qsa"
    / "_score_grouped_cute.py"
)


def _find_func(
    tree: ast.AST, name: str, *, class_name: str | None = None
) -> ast.FunctionDef:
    container: ast.AST = tree
    if class_name is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                container = node
                break
        else:
            raise AssertionError(f"Class {class_name!r} not found")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or tree}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_qsa_grouped_score_cache_streaming_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _GROUPED_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_GROUPED_PATH))

    expected_ptx = {
        "_ld_global_cs_u32": ("ld.global.cs.u32 $0, [$1];", "=r,l", True),
        "_ld_global_cs_u16": ("ld.global.cs.u16 $0, [$1];", "=r,l", True),
        "_ld_global_cs_bf16_to_f32": ("ld.global.cs.b16 b, [$1];", "=f,l", True),
        "_ld_global_cs_e4m3_to_f32": ("ld.global.cs.u8 r, [$1];", "=f,l", True),
        "_cvt_e4m3x2_to_bf16x2": ("cvt.rn.f16x2.e4m3x2 h2, p;", "=r,r", False),
    }
    for fn_name, (ptx_sub, constraints, side_effects) in expected_ptx.items():
        seg = ast.get_source_segment(src, _find_func(tree, fn_name)) or ""
        assert ptx_sub in seg, f"{fn_name} missing PTX {ptx_sub!r}"
        assert f'"{constraints}"' in seg
        assert f"has_side_effects={side_effects}" in seg

    load_cache_calls = _called_names(
        _find_func(
            tree, "load_cache_pair_raw", class_name="_GroupedRepresentativeScoreKernel"
        )
    )
    assert "_ld_global_cs_u32" in load_cache_calls
    assert "_ld_global_cs_u16" in load_cache_calls

    mma_calls = _called_names(
        _find_func(
            tree, "score_mma_grouped", class_name="_GroupedRepresentativeScoreKernel"
        )
    )
    assert "load_cache_pair_raw" in mma_calls
    assert "_cvt_e4m3x2_to_bf16x2" in mma_calls
    # Queries continue using default-cached load_pair.
    assert "load_pair" in mma_calls

    rows_calls = _called_names(
        _find_func(tree, "score_rows", class_name="_GroupedRepresentativeScoreKernel")
    )
    assert "_ld_global_cs_e4m3_to_f32" in rows_calls
    assert "_ld_global_cs_bf16_to_f32" in rows_calls

    assert (
        '"attention.qsa.representative_score_grouped",\n                    4,' in src
    )


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_qsa_grouped_score_cache_streaming_sass_parity_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify LDG.E.EF SASS, reference parity across all finite E4M3FN encodings,
    unaligned odd-stride fallback, and CUDA-graph replay on MMA and scalar paths.
    """
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.attention.qsa import _score_cute, _score_grouped_cute
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    _score_grouped_cute._GROUPED_CACHE.clear()
    _score_cute._CACHE.clear()

    try:
        B, W, D, ratio, psize = 2, 4, 128, 4, 16
        num_groups = 64
        seqlen = num_groups * ratio
        pages_per_req = num_groups // psize
        total_pages = B * pages_per_req
        rows = B * W

        for H, cdtype, odd_stride in (
            (4, torch.bfloat16, False),
            (4, torch.float8_e4m3fn, False),
            (4, torch.bfloat16, True),
            (12, torch.bfloat16, False),
            (12, torch.float8_e4m3fn, False),
        ):
            torch.manual_seed(31 + H + int(odd_stride))
            if cdtype == torch.float8_e4m3fn:
                q = (
                    (torch.randn((rows, H, D), device=device) * 0.25)
                    .clamp(-2.0, 2.0)
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                )
                # Populate with every finite E4M3FN byte encoding (0..255 excluding 0x7F/0xFF NaN).
                finite_bytes = torch.tensor(
                    [b for b in range(256) if (b & 0x7F) != 0x7F],
                    dtype=torch.uint8,
                    device=device,
                )
                n_elem = total_pages * psize * D
                raw = finite_bytes[
                    torch.arange(n_elem, device=device) % finite_bytes.numel()
                ]
                cache = raw.view(torch.float8_e4m3fn).view(total_pages, psize, D)
            else:
                q = (
                    torch.randn((rows, H, D), dtype=torch.bfloat16, device=device) * 0.2
                ).contiguous()
                if odd_stride:
                    # Odd element stride triggers the unaligned fallback cleanly.
                    backing = (
                        torch.randn(
                            (total_pages, psize, D + 1),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.2
                    )
                    cache = backing[:, :, 1:]
                else:
                    cache = (
                        torch.randn(
                            (total_pages, psize, D),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.2
                    )

            q_pos = torch.tensor(
                [seqlen - W + j for _ in range(B) for j in range(W)],
                dtype=torch.int32,
                device=device,
            )
            req_ids = torch.tensor(
                [r for r in range(B) for _ in range(W)],
                dtype=torch.int32,
                device=device,
            )
            g_req = torch.arange(B, dtype=torch.int32, device=device)
            g_start = torch.arange(0, rows, W, dtype=torch.int32, device=device)
            g_cnt = torch.full((B,), W, dtype=torch.int32, device=device)
            seq_lens = torch.full((B,), seqlen, dtype=torch.int32, device=device)
            table = (
                torch.arange(total_pages, dtype=torch.int32, device=device)
                .view(B, pages_per_req)
                .contiguous()
            )
            weights = torch.ones((rows, H), dtype=torch.float32, device=device)
            caps = SimpleNamespace(
                index_heads=H,
                index_head_dim=D,
                compress_ratio=ratio,
                compressed_page_size=psize,
                max_groups=num_groups,
                group_budget=32,
                dcp_size=1,
                dcp_rank=0,
                cp_kv_cache_interleave_size=16,
            )

            scores = torch.full(
                (rows, num_groups), float("nan"), dtype=torch.float32, device=device
            )
            counts = torch.zeros((rows,), dtype=torch.int32, device=device)
            merges = torch.zeros((rows,), dtype=torch.int32, device=device)

            ref_scores = torch.zeros_like(scores)
            ref_counts = torch.zeros_like(counts)
            ref_merges = torch.zeros_like(merges)
            _score_cute.launch_score_representatives(
                prepared_query=q,
                query_positions=q_pos,
                request_ids=req_ids,
                sequence_lengths=seq_lens,
                compressed_cache=cache,
                compressed_block_table=table,
                scores=ref_scores,
                eligible_counts=ref_counts,
                merge_lengths=ref_merges,
                group_offset=0,
                group_count=num_groups,
                caps=caps,
                weights=weights,
            )

            _score_grouped_cute.launch_score_representatives_grouped(
                prepared_query=q,
                query_positions=q_pos,
                group_request_ids=g_req,
                group_row_starts=g_start,
                group_row_counts=g_cnt,
                sequence_lengths=seq_lens,
                compressed_cache=cache,
                compressed_block_table=table,
                scores=scores,
                eligible_counts=counts,
                merge_lengths=merges,
                group_offset=0,
                group_count=num_groups,
                caps=caps,
                max_group_queries=W,
                weights=weights,
            )
            torch.cuda.synchronize()
            assert torch.equal(counts, ref_counts)
            assert torch.equal(merges, ref_merges)
            assert torch.allclose(scores, ref_scores, atol=1e-4, rtol=1e-4)
            eager_scores = scores.clone()

            # CUDA-graph replay bit-exact parity
            graph = torch.cuda.CUDAGraph()
            scores.fill_(float("nan"))
            with torch.cuda.graph(graph):
                _score_grouped_cute.launch_score_representatives_grouped(
                    prepared_query=q,
                    query_positions=q_pos,
                    group_request_ids=g_req,
                    group_row_starts=g_start,
                    group_row_counts=g_cnt,
                    sequence_lengths=seq_lens,
                    compressed_cache=cache,
                    compressed_block_table=table,
                    scores=scores,
                    eligible_counts=counts,
                    merge_lengths=merges,
                    group_offset=0,
                    group_count=num_groups,
                    caps=caps,
                    max_group_queries=W,
                    weights=weights,
                )
            scores.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(scores, eager_scores)

        # Verify LDG.E.EF emission and STACK:0 on all 4 grouped cubins (H=4/12 x bf16/fp8).
        objs = sorted(cache_dir.rglob("*.o"))
        ef_cubins = 0
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                if "LDG.E.EF" in sass:
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    assert "STACK:0" in res, (
                        f"Unexpected stack spill in {obj.name}:\n{res}"
                    )
                    ef_cubins += 1
        assert ef_cubins >= 4, f"Expected >= 4 grouped EF cubins, found {ef_cubins}"
    finally:
        _score_grouped_cute._GROUPED_CACHE.clear()
        _score_cute._CACHE.clear()
        b12x_comp.clear_compile_cache()
