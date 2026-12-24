"""Tests for streaming L2::evict_first weight loads in BF16 MLA query projection."""

from __future__ import annotations

import ast
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

_KERNEL_PATH = (
    Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "mla_query_projection"
    / "_bf16.py"
)


def _tl_load_calls(tree: ast.AST, func_name: str) -> list[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            calls: list[ast.Call] = []
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and isinstance(child.func.value, ast.Name)
                    and child.func.value.id == "tl"
                    and child.func.attr == "load"
                ):
                    calls.append(child)
            return calls
    raise AssertionError(f"Function {func_name!r} not found in {_KERNEL_PATH}")


def _kwarg_str(call: ast.Call, name: str) -> str | None:
    for kw in call.keywords:
        if (
            kw.arg == name
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    return None


def test_bf16_mla_query_kernel_evict_first_only_on_weight_tile():
    tree = ast.parse(_KERNEL_PATH.read_text(encoding="utf-8"))
    calls = _tl_load_calls(tree, "_mla_query_projection_bf16_kernel")
    by_ptr: dict[str, list[str | None]] = {}
    for call in calls:
        assert call.args and isinstance(call.args[0], ast.Name)
        by_ptr.setdefault(call.args[0].id, []).append(
            _kwarg_str(call, "eviction_policy")
        )

    assert by_ptr.get("w_ptrs") == ["evict_first"], (
        f"Expected w_ptrs tl.load to set eviction_policy=evict_first, got {by_ptr}"
    )
    for cached_ptr in ("q_ptrs", "pe_ptrs", "q_scale_ptr"):
        assert cached_ptr in by_ptr, f"Missing expected tl.load({cached_ptr})"
        assert all(policy is None for policy in by_ptr[cached_ptr]), (
            f"Expected {cached_ptr} loads to stay default-cached, got {by_ptr[cached_ptr]}"
        )


@pytest.mark.parametrize(
    ("max_rows", "output_dtype"),
    [(16, "bfloat16"), (32, "float8_e4m3fn")],
)
def test_bf16_mla_query_compiled_ptx_and_sass_emit_evict_first(
    max_rows: int, output_dtype: str
):
    from b12x.gemm.mla_query_projection._preparation import compile_bf16
    from b12x.gemm.mla_query_projection._tuning import ProjectionQuery, TUNING
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    query = ProjectionQuery(
        heads=16,
        max_rows=max_rows,
        weight_format="bf16",
        output_dtype=output_dtype,
        b_major="n",
        sf_axis="n",
    )
    compiled = compile_bf16(TUNING.encode_query(query), 0)
    ptx = compiled.asm["ptx"]
    assert "L2::evict_first" in ptx
    assert "ld.global.L1::evict_first.L2::cache_hint" in ptx

    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(compiled.asm["cubin"])
        cubin_path = Path(f.name)
    try:
        sass = subprocess.check_output(
            [cuobjdump, "--dump-sass", str(cubin_path)], text=True
        )
        res = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
        )
    finally:
        cubin_path.unlink(missing_ok=True)

    ef_loads = [
        line
        for line in sass.splitlines()
        if re.search(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", line)
    ]
    assert len(ef_loads) >= 6, f"Expected >=6 LDG.E.*.EF loads, got {len(ef_loads)}"
    assert "STACK:0" in res, f"Unexpected stack usage:\n{res}"


@pytest.mark.parametrize("heads", [8, 11, 16])
@pytest.mark.parametrize("m", [1, 16, 32])
@pytest.mark.parametrize("output_dtype_name", ["bfloat16", "float8_e4m3fn"])
def test_bf16_mla_query_gpu_parity_and_cudagraph(
    heads: int, m: int, output_dtype_name: str
):
    import torch

    from b12x.gemm import mla_query_projection
    from b12x.gemm.mla_query_projection._tuning import ProjectionQuery
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    output_dtype = getattr(torch, output_dtype_name)
    torch.manual_seed(100 + heads * 17 + m)
    q_nope = torch.randn(heads, m, 192, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(heads, 192, 512, device="cuda", dtype=torch.bfloat16) * 0.05
    q_pe = torch.randn(m, heads, 64, device="cuda", dtype=torch.bfloat16)
    q_scale = (
        torch.tensor([0.037], device="cuda", dtype=torch.float32)
        if output_dtype == torch.float8_e4m3fn
        else None
    )

    out_eager = torch.empty(m, heads, 576, device="cuda", dtype=output_dtype)
    out_graph = torch.empty(m, heads, 576, device="cuda", dtype=output_dtype)
    if output_dtype == torch.bfloat16:
        out_eager.fill_(float("nan"))
        out_graph.fill_(float("nan"))
    else:
        out_eager.view(torch.uint8).fill_(0x7F)
        out_graph.view(torch.uint8).fill_(0x7F)

    query = ProjectionQuery(
        heads=heads,
        max_rows=m,
        weight_format="bf16",
        output_dtype=output_dtype_name,
        b_major="n",
        sf_axis="n",
    )
    plan = mla_query_projection.plan(query)
    request = plan.request(
        name="mla_ef",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(q_nope, weight, q_pe, out_eager, q_scale=q_scale)
        ),
    )
    session = PreparationSession(autotune=False)
    result = session.prepare((request,))
    try:
        mla_query_projection.run(
            q_nope, weight, q_pe, out_eager, plan=plan, q_scale=q_scale
        )
        torch.cuda.synchronize()

        projected_fp32 = torch.bmm(q_nope.float(), weight.float()).to(torch.bfloat16)
        expected_bf16 = torch.cat((projected_fp32.transpose(0, 1), q_pe), dim=-1)
        if output_dtype == torch.bfloat16:
            assert torch.isfinite(out_eager).all()
            torch.testing.assert_close(out_eager, expected_bf16, rtol=0.02, atol=0.02)
        else:
            expected_fp8 = (
                (expected_bf16.float() / q_scale).clamp(-448.0, 448.0).to(output_dtype)
            )
            got_u8 = out_eager.view(torch.uint8)
            exp_u8 = expected_fp8.view(torch.uint8)
            mismatches = got_u8 != exp_u8
            assert int(mismatches.sum()) <= max(1, out_eager.numel() // 1000)
            if mismatches.any():
                ulp_diff = (got_u8[mismatches].int() - exp_u8[mismatches].int()).abs()
                val_diff = (
                    out_eager.float()[mismatches] - expected_fp8.float()[mismatches]
                ).abs()
                assert bool(((ulp_diff <= 1) | (val_diff <= 1.0 / 256.0)).all())

        # Capture and replay under CUDA graph.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mla_query_projection.run(
                q_nope, weight, q_pe, out_graph, plan=plan, q_scale=q_scale
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph.view(torch.uint8), out_eager.view(torch.uint8))
    finally:
        result.close()
        session.close()
