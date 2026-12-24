"""Tests for L1::no_allocate L2::evict_first weight streaming in SplitKRouterGemvKernel."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SPLITK_ROUTER_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "moe"
    / "_inkling2_splitk_router.py"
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


def test_inkling2_splitk_router_streaming_ast():
    tree = ast.parse(_SPLITK_ROUTER_PATH.read_text())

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

    kernel_fn = _find_method(tree, "SplitKRouterGemvKernel", "kernel")
    called = {
        n.func.id
        for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {
        "_ld_global_nc_noalloc_evict_first_v8_b32",
        "_ld_global_nc_noalloc_evict_first_v4_u32",
        "create_l2_evict_first_policy",
        "ld_global_nc_v4_u32_pure",
    } <= called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_inkling2_splitk_router_streaming_gpu_parity_cudagraph_and_sass(
    monkeypatch, tmp_path
):
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64

    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.moe._inkling2_splitk_router import SplitKRouterGemvKernel
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    device = torch.device("cuda:0")

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    b12x_compiler.clear_compile_cache()
    try:
        torch.manual_seed(730)
        R, K, N, S = 4, 2304, 128, 6
        x = torch.randn((R, K), dtype=torch.bfloat16, device=device) * 0.25
        w_aligned = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.25
        assert w_aligned.data_ptr() % 32 == 0

        kernel = SplitKRouterGemvKernel(N, K, S)
        compiled = b12x_compile(
            kernel,
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int32(R),
            Int64(K),
            Int64(K),
            current_cuda_stream(),
        )

        # 1. 32-byte aligned fast path (256-bit v8.b32).
        p_aligned = torch.full(
            (S, R, N), float("nan"), dtype=torch.float32, device=device
        )
        kernel.launch(compiled, x, w_aligned, p_aligned)
        torch.cuda.synchronize()
        ref = x.float() @ w_aligned.float().T
        torch.testing.assert_close(p_aligned.sum(dim=0), ref, atol=5e-2, rtol=5e-2)

        # 2. 16-byte-only aligned base pointer (% 32 == 16) fallback.
        w_pad = torch.empty((N * K + 8,), dtype=torch.bfloat16, device=device)
        w_unaligned_base = w_pad[8:].view(N, K)
        assert w_unaligned_base.data_ptr() % 32 == 16
        w_unaligned_base.copy_(w_aligned)
        p_unaligned_base = torch.full(
            (S, R, N), float("nan"), dtype=torch.float32, device=device
        )
        kernel.launch(compiled, x, w_unaligned_base, p_unaligned_base)
        torch.cuda.synchronize()
        assert torch.equal(p_aligned, p_unaligned_base)

        # 3. 16-byte-only aligned row stride (stride(0) = K + 8 -> odd multiple of 16B) fallback.
        w_strided_buf = torch.zeros((N, K + 8), dtype=torch.bfloat16, device=device)
        w_strided_buf[:, :K].copy_(w_aligned)
        w_unaligned_stride = w_strided_buf[:, :K]
        assert w_unaligned_stride.stride(0) % 16 == 8
        p_unaligned_stride = torch.full(
            (S, R, N), float("nan"), dtype=torch.float32, device=device
        )
        kernel.launch(compiled, x, w_unaligned_stride, p_unaligned_stride)
        torch.cuda.synchronize()
        assert torch.equal(p_aligned, p_unaligned_stride)

        # 4. CUDAGraph capture & replay.
        p_graph = torch.full(
            (S, R, N), float("nan"), dtype=torch.float32, device=device
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernel.launch(compiled, x, w_aligned, p_graph)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(p_graph, p_aligned)

        # 5. SASS & resource usage audit.
        if cuobjdump is not None:
            found = False
            for obj_path in sorted(tmp_path.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    if "SplitKRouterGemvKernel" not in sass:
                        continue
                    found = True
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    assert "STACK:0" in res, res
                    m = re.search(r"REG:(\d+)", res)
                    assert m is not None and int(m.group(1)) <= 96, res
                    assert "LDG.E.NA.EFL2.256" in sass
                    assert "LDG.E.NA.128" in sass
            assert found, "No SplitKRouterGemvKernel cubin found in compile cache"
    finally:
        b12x_compiler.clear_compile_cache()
