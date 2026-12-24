"""Tests for single-tile L1::no_allocate L2::evict_first TensorCore router weights."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ROUTER_PROJ_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "moe"
    / "_router_projection.py"
)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _find_method(tree: ast.AST, cls_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {cls_name}.{method_name} not found")


def test_router_projection_streaming_ast_and_compile_spec():
    src = _ROUTER_PROJ_PATH.read_text()
    tree = ast.parse(src)

    expected = {
        "_ld_global_nc_noalloc_evict_first_v4_u32": (
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32"
        ),
        "_ld_global_nc_noalloc_evict_first_v8_b32": (
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32"
        ),
    }
    for fn_name, opcode in expected.items():
        fn = _find_function(tree, fn_name)
        asm_calls = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "inline_asm"
        ]
        assert len(asm_calls) == 1, fn_name
        call = asm_calls[0]
        assert isinstance(call.args[2], ast.Constant) and opcode in str(
            call.args[2].value
        )
        side_effects = {
            kw.arg: kw.value for kw in call.keywords if kw.arg == "has_side_effects"
        }
        assert isinstance(side_effects["has_side_effects"], ast.Constant)
        assert side_effects["has_side_effects"].value is True

    tc_proj = _find_method(tree, "TensorCoreRouterKernel", "project_tile")
    tc_calls = {
        n.func.id
        for n in ast.walk(tc_proj)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {
        "_ld_global_nc_noalloc_evict_first_v8_b32",
        "_ld_global_nc_noalloc_evict_first_v4_u32",
        "ld_global_nc_v4_u32",
    } <= tc_calls

    spec_calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_key"
        and len(n.args) >= 2
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "moe.router_projection"
    ]
    assert len(spec_calls) == 1
    assert (
        isinstance(spec_calls[0].args[1], ast.Constant)
        and spec_calls[0].args[1].value == 3
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_router_projection_streaming_gpu_parity_cudagraph_and_sass(
    monkeypatch, tmp_path
):
    from b12x._lib import compiler as b12x_compiler
    from b12x.moe._router_projection import compile_router
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    device = torch.device("cuda:0")

    def _run_case(fn, x, w, topk, rpt):
        R, E = x.shape[0], w.shape[0]
        logits = torch.full((R, E), float("nan"), dtype=torch.float32, device=device)
        counters = torch.zeros(
            ((R + rpt - 1) // rpt,), dtype=torch.int32, device=device
        )
        sel = torch.full((R, topk), float("nan"), dtype=torch.float32, device=device)
        ids = torch.full((R, topk), -1, dtype=torch.int32, device=device)
        scores = torch.full((R, topk), float("nan"), dtype=torch.float32, device=device)
        fn(x, w, logits, counters, sel, ids, scores)
        torch.cuda.synchronize()
        ref = torch.matmul(x.float(), w.float().T)
        torch.testing.assert_close(logits, ref, atol=2e-2, rtol=2e-2)
        assert torch.isfinite(sel).all()
        assert torch.isfinite(scores).all()
        assert (ids >= 0).all() and (ids < E).all()
        return logits, sel, ids, scores

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    b12x_compiler.clear_compile_cache()
    try:
        torch.manual_seed(729)
        # 1. TensorCoreRouterKernel chunk_k=64: single-tile (aligned + 16B-only unaligned) & multi-tile + CUDAGraph.
        K, E, topk, rpt = 512, 128, 8, 8
        fn_tc = compile_router(
            hidden=K,
            experts=E,
            top_k=topk,
            rows_per_tile=rpt,
            projection="tensor_core",
            device=device,
        )
        x_single = torch.randn((4, K), dtype=torch.bfloat16, device=device) * 0.2
        w_aligned = torch.randn((E, K), dtype=torch.bfloat16, device=device) * 0.2
        assert w_aligned.data_ptr() % 32 == 0
        out_aligned = _run_case(fn_tc, x_single, w_aligned, topk, rpt)

        # 16-byte-only aligned weight tensor (% 32 == 16) exercises v4 streaming fallback.
        w_pad = torch.empty((E * K + 8,), dtype=torch.bfloat16, device=device)
        w_unaligned16 = w_pad[8:].view(E, K)
        assert w_unaligned16.data_ptr() % 32 == 16
        w_unaligned16.copy_(w_aligned)
        out_unaligned = _run_case(fn_tc, x_single, w_unaligned16, topk, rpt)
        for a, b in zip(out_aligned, out_unaligned, strict=True):
            assert torch.equal(a, b)

        # Multi-row-tile (R=24 > rpt=8) exercises default-cached branch.
        x_multi = torch.randn((24, K), dtype=torch.bfloat16, device=device) * 0.2
        _run_case(fn_tc, x_multi, w_aligned, topk, rpt)

        # CUDAGraph capture & replay on single-tile decode.
        g_logits = torch.full((4, E), float("nan"), dtype=torch.float32, device=device)
        g_counters = torch.zeros((1,), dtype=torch.int32, device=device)
        g_sel = torch.full((4, topk), float("nan"), dtype=torch.float32, device=device)
        g_ids = torch.full((4, topk), -1, dtype=torch.int32, device=device)
        g_scores = torch.full(
            (4, topk), float("nan"), dtype=torch.float32, device=device
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn_tc(x_single, w_aligned, g_logits, g_counters, g_sel, g_ids, g_scores)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_logits, out_aligned[0])
        assert torch.equal(g_ids, out_aligned[2])

        # 2. TensorCoreRouterKernel chunk_k=32 (small hidden K=64).
        fn_tc32 = compile_router(
            hidden=64,
            experts=64,
            top_k=4,
            rows_per_tile=8,
            projection="tensor_core",
            device=device,
        )
        x32 = torch.randn((4, 64), dtype=torch.bfloat16, device=device) * 0.2
        w32 = torch.randn((64, 64), dtype=torch.bfloat16, device=device) * 0.2
        _run_case(fn_tc32, x32, w32, 4, 8)
        _run_case(
            fn_tc32,
            torch.randn((16, 64), dtype=torch.bfloat16, device=device) * 0.2,
            w32,
            4,
            8,
        )

        # 3. SASS & resource usage audit.
        if cuobjdump is not None:
            saw_v8_ef = False
            saw_v4_na = False
            for obj_path in sorted(tmp_path.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    if "TensorCoreRouterKernel" not in sass:
                        continue
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    assert "STACK:0" in res, res
                    m = re.search(r"REG:(\d+)", res)
                    assert m is not None and int(m.group(1)) <= 48, res
                    if "LDG.E.NA.EFL2.256" in sass:
                        saw_v8_ef = True
                    if "LDG.E.NA.128" in sass:
                        saw_v4_na = True
            assert saw_v8_ef, "Expected LDG.E.NA.EFL2.256 in TensorCoreRouterKernel"
            assert saw_v4_na, "Expected LDG.E.NA.128 in TensorCoreRouterKernel"
    finally:
        b12x_compiler.clear_compile_cache()
