"""Tests for dynamic TMA L2::cache_hint B-weight streaming in mtp_feedback prefill."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PREFILL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "mtp_feedback"
    / "_cute_prefill.py"
)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def test_mtp_feedback_prefill_streaming_ast_and_compile_spec():
    tree = ast.parse(_PREFILL_PATH.read_text())

    selp_fn = _find_function(tree, "_selp_l2_policy")
    selp_calls = [
        n
        for n in ast.walk(selp_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(selp_calls) == 1
    ptx_str = str(selp_calls[0].args[2].value)
    assert "setp.ne.s32 p, $1, 0;" in ptx_str
    assert "selp.u64 $0, $2, $3, p;" in ptx_str

    kernel_cls = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "MTPPrefillBf16GemmKernel"
    )
    kernel_fn = _find_function(kernel_cls, "kernel")
    called = {
        n.func.id
        for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {
        "_selp_l2_policy",
        "create_l2_evict_first_policy",
        "create_l2_evict_normal_policy",
    } <= called

    copy_calls = [
        n
        for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "copy"
        and n.args
        and isinstance(n.args[0], ast.Name)
    ]
    a_copies = [c for c in copy_calls if c.args[0].id == "tma_atom_a"]
    b_copies = [c for c in copy_calls if c.args[0].id == "tma_atom_b"]
    assert len(a_copies) == 1
    assert len(b_copies) == 1
    assert not any(kw.arg == "cache_policy" for kw in a_copies[0].keywords)
    assert any(kw.arg == "cache_policy" for kw in b_copies[0].keywords)

    spec_versions = [
        n.args[1].value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_key"
        and len(n.args) >= 2
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "sequence.mtp_feedback.prefill_bf16_gemm"
        and isinstance(n.args[1], ast.Constant)
    ]
    assert len(spec_versions) == 1 and spec_versions[0] >= 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mtp_feedback_prefill_streaming_gpu_parity_and_cudagraph():
    from b12x.sequence.mtp_feedback import _cute_prefill as mp
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(733)
    N, K = 512, 512
    # Exercise single-M-tile (tile_m=16 and tile_m=64), multi-M-tile,
    # fused add_token_path epilogue, and CUDAGraph replay.
    for rows, live, add_tp in (
        (16, 4, False),
        (64, 48, False),
        (128, 128, False),
        (64, 64, True),
    ):
        x = (
            torch.randn((rows, K), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        w = (
            torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        tp = (
            (
                torch.randn((rows, N), dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            if add_tp
            else None
        )
        out = torch.full((rows, N), float("nan"), dtype=torch.bfloat16, device=device)
        fn = mp.compile_mtp_prefill_bf16_gemm(
            rows,
            N,
            K,
            device=device,
            streams=1,
            add_token_path=add_tp,
        )
        fn(x, w, out, token_path=tp, live_rows=live)
        torch.cuda.synchronize()
        ref = torch.matmul(x[:live].float(), w.float().t()).to(torch.bfloat16)
        if add_tp:
            ref = (ref.float() + tp[:live].float()).to(torch.bfloat16)
        torch.testing.assert_close(out[:live], ref, atol=2e-2, rtol=2e-2)

        if rows == 64 and add_tp:
            out_g = torch.full(
                (rows, N), float("nan"), dtype=torch.bfloat16, device=device
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(x, w, out_g, token_path=tp, live_rows=live)
            g.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_g[:live], out[:live], atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mtp_feedback_prefill_streaming_sass_and_resource_audit(monkeypatch, tmp_path):
    from b12x._lib import compiler as b12x_compiler
    from b12x.sequence.mtp_feedback import _cute_prefill as mp
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    device = require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    # Audit reachable Qwen hidden_size=2048 across decode (rows=16 -> tile_m=16)
    # and prefill capacity (rows=1024 -> tile_m=128) tile tiers.
    cases = ((16, 2048, 2048), (1024, 2048, 2048))
    k_tile = 64
    for idx, (rows, N, K) in enumerate(cases):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(case_dir))
        b12x_compiler.clear_compile_cache()
        mp._KERNEL_CACHE.clear()
        try:
            mp.compile_mtp_prefill_bf16_gemm(
                rows,
                N,
                K,
                device=device,
                streams=4,
                add_token_path=False,
            )
            checked = 0
            k_tiles = K // k_tile
            for obj_path in sorted(case_dir.rglob("*.o")):
                for cidx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = case_dir / f"{obj_path.stem}_{cidx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                        text=True,
                    )
                    assert "STACK:0" in res, res
                    utma = [l for l in sass.splitlines() if "UTMALDG" in l]
                    n_urz = sum("desc[URZ]" in l for l in utma)
                    n_dyn = sum(bool(re.search(r"desc\[UR\d+\]", l)) for l in utma)
                    # A loads stay default-cached (URZ); B loads carry dynamic L2::cache_hint (UR<n>).
                    assert n_urz == k_tiles and n_dyn == k_tiles, (
                        rows,
                        n_urz,
                        n_dyn,
                        k_tiles,
                    )
                    checked += 1
            assert checked == 1, checked
        finally:
            b12x_compiler.clear_compile_cache()
            mp._KERNEL_CACHE.clear()
