"""Tests for dynamic TMA L2::cache_hint KV streaming in relative_prefill."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_prefill"
    / "_kernel.py"
)
_PREPARATION_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_prefill"
    / "_preparation.py"
)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def test_relative_prefill_kv_streaming_ast_and_compile_version():
    tree = ast.parse(_KERNEL_PATH.read_text())

    selp_fn = _find_function(tree, "_selp_l2_policy")
    selp_calls = [
        n
        for n in ast.walk(selp_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(selp_calls) == 1
    assert "selp.u64" in str(selp_calls[0].args[2].value)

    kernel_cls = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "RelativePrefillKernel"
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

    tma_copy_with_policy = [
        n
        for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "copy"
        and any(kw.arg == "cache_policy" for kw in n.keywords)
    ]
    assert len(tma_copy_with_policy) == 6

    prep_tree = ast.parse(_PREPARATION_PATH.read_text())
    versions = [
        n.value.value
        for n in ast.walk(prep_tree)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "_COMPILE_VERSION"
        and isinstance(n.value, ast.Constant)
    ]
    assert len(versions) == 1 and versions[0] >= 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_relative_prefill_kv_streaming_gpu_parity_cudagraph_and_sass(
    monkeypatch, tmp_path
):
    from b12x._lib import compiler as b12x_compiler
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill import _preparation as rp_prep
    from tests.experimental.b12x.attention.test_relative_prefill_grid import (
        _batched_relative_prefill_fp32_ref,
    )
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
    rp_prep.compile_relative_prefill.cache_clear()
    try:
        torch.manual_seed(732)
        D, P, rel_ext = 128, 128, 256
        scale = 1.0 / math.sqrt(D)

        # Cover: (1) grouped single-Q-tile extend (allow_stream_kv=True, stream_kv=True) + CUDAGraph,
        # (2) grouped multi-Q-tile prefill (allow_stream_kv=True, stream_kv=False),
        # (3) MHA group_size=1 single-Q-tile extend (allow_stream_kv=True, stream_kv=True),
        # (4) ungrouped GQA>1 extend (allow_stream_kv=False, default desc[URZ]).
        for B, qo, kv, hq, hkv in (
            (1, 64, 512, 24, 8),
            (1, 128, 512, 24, 8),
            (1, 4, 512, 8, 8),
            (1, 4, 512, 24, 8),
        ):
            T = B * qo
            npr = (kv + P - 1) // P
            total_pages = B * npr
            q = (
                torch.randn((T, hq, D), dtype=torch.bfloat16, device=device) * 0.2
            ).contiguous()
            k_c = (
                torch.randn(
                    (total_pages, P, hkv, D), dtype=torch.bfloat16, device=device
                )
                * 0.2
            ).to(torch.float8_e4m3fn)
            v_c = (
                torch.randn(
                    (total_pages, P, hkv, D), dtype=torch.bfloat16, device=device
                )
                * 0.2
            ).to(torch.float8_e4m3fn)
            pt = torch.arange(total_pages, dtype=torch.int32, device=device).view(
                B, npr
            )
            lengths = torch.full((B,), kv, dtype=torch.int32, device=device)
            cu_q = torch.arange(0, (B + 1) * qo, qo, dtype=torch.int32, device=device)
            bias = (
                torch.randn((T, hq, rel_ext), dtype=torch.bfloat16, device=device) * 0.1
            ).contiguous()
            gate = (
                torch.randn((T, hq, D), dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            sink = (
                torch.randn((1, hq), dtype=torch.bfloat16, device=device) * 0.5
            ).contiguous()
            out = torch.full_like(q, float("nan"))

            caps = rp.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim=D,
                page_size=P,
                rel_extent=rel_ext,
                max_batch=B,
                max_total_q=T,
            )
            pl = rp.plan(caps)
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in pl.scratch_specs()
            ]
            bd = rp.bind(
                pl,
                scratch=scratch,
                q=q,
                k_cache=k_c,
                v_cache=v_c,
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out,
                softmax_scale=scale,
            )
            rp.run(bd)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            ref = _batched_relative_prefill_fp32_ref(
                q=q,
                k_cache=k_c,
                v_cache=v_c,
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu_q,
                bias=bias,
                gate=gate,
                sink=sink,
                scale=scale,
            )
            torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2.5e-2)

            if qo == 64 and hq == 24:
                out_g = torch.full_like(q, float("nan"))
                bd_g = rp.bind(
                    pl,
                    scratch=scratch,
                    q=q,
                    k_cache=k_c,
                    v_cache=v_c,
                    page_table=pt,
                    lengths=lengths,
                    cu_seqlens_q=cu_q,
                    bias=bias,
                    gate=gate,
                    sink=sink,
                    gated=out_g,
                    softmax_scale=scale,
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    rp.run(bd_g)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_g, out)

        if cuobjdump is not None:
            dynamic_desc_cubins = 0
            default_urz_cubins = 0
            for obj_path in sorted(tmp_path.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    if "RelativePrefillKernel" not in sass:
                        continue
                    utma_lines = [l for l in sass.splitlines() if "UTMALDG" in l]
                    assert len(utma_lines) == 6
                    if any(re.search(r"desc\[UR\d+\]", l) for l in utma_lines):
                        assert all(re.search(r"desc\[UR\d+\]", l) for l in utma_lines)
                        dynamic_desc_cubins += 1
                    else:
                        assert all("desc[URZ]" in l for l in utma_lines)
                        default_urz_cubins += 1
            assert dynamic_desc_cubins >= 2, (
                f"Expected >=2 dynamic-desc cubins, got {dynamic_desc_cubins}"
            )
            assert default_urz_cubins >= 1, (
                f"Expected >=1 default-URZ cubin, got {default_urz_cubins}"
            )
    finally:
        b12x_compiler.clear_compile_cache()
        rp_prep.compile_relative_prefill.cache_clear()
