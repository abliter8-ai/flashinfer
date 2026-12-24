"""Contract, SASS, and GPU parity tests for dynamic L2::cache_hint compressed-key
cache streaming in attention/qsa/_score_cute.py.
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess

import pytest

_SCORE_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "qsa"
    / "_score_cute.py"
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


def test_qsa_score_cache_streaming_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _SCORE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_SCORE_PATH))

    expected_ptx = {
        "_selp_l2_policy": ("selp.b64 $0, $2, $3, p;", "=l,r,l,l", False),
        "_ld_global_l2_u32_pred": (
            "@p ld.global.L2::cache_hint.u32 $0, [$2], $3;",
            "=&r,r,l,l",
            True,
        ),
        "_ld_global_l2_u16_pred": (
            "@p ld.global.L2::cache_hint.u16 $0, [$2], $3;",
            "=&r,r,l,l",
            True,
        ),
        "_ld_global_l2_u16": (
            "ld.global.L2::cache_hint.u16 $0, [$1], $2;",
            "=r,l,l",
            True,
        ),
        "_ld_global_l2_u8": (
            "ld.global.L2::cache_hint.u8 $0, [$1], $2;",
            "=r,l,l",
            True,
        ),
        "_cvt_u16_bf16_to_f32": ("cvt.f32.bf16 $0, b;", "=f,r", False),
        "_cvt_u8_e4m3_to_f32": ("cvt.rn.f16x2.e4m3x2 h2, p;", "=f,r", False),
        "_cvt_e4m3x2_to_bf16x2": ("cvt.rn.f16x2.e4m3x2 h2, p;", "=r,r", False),
    }
    for fn_name, (ptx_sub, constraints, side_effects) in expected_ptx.items():
        seg = ast.get_source_segment(src, _find_func(tree, fn_name)) or ""
        assert ptx_sub in seg, f"{fn_name} missing PTX {ptx_sub!r}"
        assert f'"{constraints}"' in seg
        assert f"has_side_effects={side_effects}" in seg

    kernel_calls = _called_names(
        _find_func(tree, "kernel", class_name="_RepresentativeScoreKernel")
    )
    assert "_selp_l2_policy" in kernel_calls
    assert "create_l2_evict_normal_policy" in kernel_calls
    assert "create_l2_evict_first_policy" in kernel_calls

    # Verify selp argument order: when_true = evict_normal (shared request), when_false = evict_first (decode).
    kernel_seg = (
        ast.get_source_segment(
            src, _find_func(tree, "kernel", class_name="_RepresentativeScoreKernel")
        )
        or ""
    )
    assert (
        "_selp_l2_policy(\n"
        "            shared_req,\n"
        "            create_l2_evict_normal_policy(),\n"
        "            create_l2_evict_first_policy(),\n"
        "        )" in kernel_seg
    )

    mma_calls = _called_names(
        _find_func(tree, "score_mma", class_name="_RepresentativeScoreKernel")
    )
    assert "_ld_global_l2_u32_pred" in mma_calls
    assert "_ld_global_l2_u16_pred" in mma_calls
    assert "_cvt_e4m3x2_to_bf16x2" in mma_calls
    # Queries remain default-cached via load_pair.
    assert "load_pair" in mma_calls

    tile_calls = _called_names(
        _find_func(tree, "score_tile", class_name="_RepresentativeScoreKernel")
    )
    assert "_ld_global_l2_u8" in tile_calls
    assert "_ld_global_l2_u16" in tile_calls
    assert "_cvt_u8_e4m3_to_f32" in tile_calls
    assert "_cvt_u16_bf16_to_f32" in tile_calls

    assert '"attention.qsa.representative_score",\n                    5,' in src


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def _reference_scores(
    torch, q, cache, table, q_pos, req_ids, seq_lens, weights, ratio, psize, ng
):
    """Independent FP32 reference for QSA representative scoring."""
    rows, H, D = q.shape
    qf = q.float()
    cf = cache.float()
    out = torch.full((rows, ng), float("-inf"), dtype=torch.float32, device=q.device)
    for r in range(rows):
        req = int(req_ids[r].item())
        pos = int(q_pos[r].item())
        slen = int(seq_lens[req].item())
        elig = min(min(pos + 1, slen) // ratio, ng)
        for g in range(elig):
            page = int(table[req, g // psize].item())
            if page < 0:
                continue
            k = cf[page, g % psize]
            dots = (qf[r] * k.unsqueeze(0)).sum(dim=-1).clamp(min=0.0)
            out[r, g] = (dots * weights[r]).sum()
    return out


def test_qsa_score_cache_streaming_sass_parity_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify FP32 reference parity across decode and shared-request prefill,
    all 254 finite E4M3FN encodings, odd-stride unaligned fallback, CUDA-graph
    replay bit-exactness, STACK:0, and L2 cache-policy descriptor emission.
    """
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.attention.qsa import _score_cute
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
    _score_cute._CACHE.clear()

    try:
        D, ratio, psize, ng = 128, 4, 16, 64
        seqlen = ng * ratio
        ppr = ng // psize

        for H, B, R, cdtype, odd_stride in (
            (4, 3, 1, torch.bfloat16, False),
            (4, 1, 4, torch.bfloat16, False),
            (4, 3, 1, torch.float8_e4m3fn, False),
            (4, 1, 4, torch.float8_e4m3fn, False),
            (4, 2, 1, torch.bfloat16, True),
            (12, 2, 1, torch.bfloat16, False),
            (12, 1, 3, torch.float8_e4m3fn, False),
        ):
            rows = B * R
            total_pages = B * ppr
            torch.manual_seed(41 + H + B * 7 + R + int(odd_stride))
            if cdtype == torch.float8_e4m3fn:
                q = (
                    (torch.randn((rows, H, D), device=device) * 0.25)
                    .clamp(-2.0, 2.0)
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                )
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
                [seqlen - R + j for _ in range(B) for j in range(R)],
                dtype=torch.int32,
                device=device,
            )
            req_ids = torch.tensor(
                [b for b in range(B) for _ in range(R)],
                dtype=torch.int32,
                device=device,
            )
            seq_lens = torch.full((B,), seqlen, dtype=torch.int32, device=device)
            table = (
                torch.arange(total_pages, dtype=torch.int32, device=device)
                .view(B, ppr)
                .contiguous()
            )
            weights = torch.ones((rows, H), dtype=torch.float32, device=device)
            caps = SimpleNamespace(
                index_heads=H,
                index_head_dim=D,
                compress_ratio=ratio,
                compressed_page_size=psize,
                max_groups=ng,
                group_budget=32,
                dcp_size=1,
                dcp_rank=0,
                cp_kv_cache_interleave_size=16,
            )

            scores = torch.full(
                (rows, ng), float("nan"), dtype=torch.float32, device=device
            )
            counts = torch.zeros((rows,), dtype=torch.int32, device=device)
            merges = torch.zeros((rows,), dtype=torch.int32, device=device)

            _score_cute.launch_score_representatives(
                prepared_query=q,
                query_positions=q_pos,
                request_ids=req_ids,
                sequence_lengths=seq_lens,
                compressed_cache=cache,
                compressed_block_table=table,
                scores=scores,
                eligible_counts=counts,
                merge_lengths=merges,
                group_offset=0,
                group_count=ng,
                caps=caps,
                weights=weights,
            )
            torch.cuda.synchronize()
            ref = _reference_scores(
                torch,
                q,
                cache,
                table,
                q_pos,
                req_ids,
                seq_lens,
                weights,
                ratio,
                psize,
                ng,
            )
            assert torch.allclose(scores, ref, atol=2e-2, rtol=2e-2)
            eager_scores = scores.clone()

            graph = torch.cuda.CUDAGraph()
            scores.fill_(float("nan"))
            with torch.cuda.graph(graph):
                _score_cute.launch_score_representatives(
                    prepared_query=q,
                    query_positions=q_pos,
                    request_ids=req_ids,
                    sequence_lengths=seq_lens,
                    compressed_cache=cache,
                    compressed_block_table=table,
                    scores=scores,
                    eligible_counts=counts,
                    merge_lengths=merges,
                    group_offset=0,
                    group_count=ng,
                    caps=caps,
                    weights=weights,
                )
            scores.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(scores, eager_scores)

        # Verify STACK:0 and L2 policy descriptor loads across all 4 compiled cubins.
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) == 4
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                desc_regs = set(re.findall(r"LDG\.E[^\n]*desc\[(U?R\d+)\]", sass))
                assert len(desc_regs) >= 2, (
                    f"Expected distinct default and L2::cache_hint descriptors in {obj.name}, got {desc_regs}"
                )
    finally:
        _score_cute._CACHE.clear()
        b12x_comp.clear_compile_cache()
