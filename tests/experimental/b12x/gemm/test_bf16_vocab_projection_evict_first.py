"""Tests for L2::evict_first weight streaming in BF16 vocabulary projection."""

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
    / "bf16_vocab_projection"
    / "_kernel.py"
)


def _tl_load_calls(tree: ast.AST, func_name: str) -> list[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return [
                child
                for child in ast.walk(node)
                if isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and isinstance(child.func.value, ast.Name)
                and child.func.value.id == "tl"
                and child.func.attr == "load"
            ]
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


def _base_ptr_name(expr: ast.AST) -> str:
    # Unwrap left-nested BinOp additions (e.g. `weight + vocab_row * K + offsets`).
    cur = expr
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Add):
        cur = cur.left
    assert isinstance(cur, ast.Name), f"Unexpected pointer expression: {ast.dump(expr)}"
    return cur.id


def test_vocab_projection_kernels_evict_first_only_on_weight_loads():
    tree = ast.parse(_KERNEL_PATH.read_text(encoding="utf-8"))
    for func_name in ("_row_kernel", "_row_loop_kernel"):
        calls = _tl_load_calls(tree, func_name)
        by_base: dict[str, list[str | None]] = {}
        for call in calls:
            assert call.args
            by_base.setdefault(_base_ptr_name(call.args[0]), []).append(
                _kwarg_str(call, "eviction_policy")
            )
        assert by_base.get("weight") == ["evict_first"], (
            f"{func_name} must stream weight with eviction_policy='evict_first', got {by_base}"
        )
        assert by_base.get("source") == [None], (
            f"{func_name} must keep source activations default-cached, got {by_base}"
        )


@pytest.mark.parametrize(
    ("algorithm", "in_features", "block_k", "num_warps", "min_ef"),
    [
        ("row", 2880, 4096, 8, 2),
        ("row", 4096, 4096, 8, 2),
        ("loop", 4096, 1024, 4, 4),
        ("loop", 4096, 512, 4, 8),
    ],
)
def test_vocab_projection_compiled_ptx_and_sass_emit_evict_first(
    algorithm: str,
    in_features: int,
    block_k: int,
    num_warps: int,
    min_ef: int,
):
    from b12x.gemm.bf16_vocab_projection._preparation import compile_vocab_projection
    from b12x.gemm.bf16_vocab_projection._tuning import (
        Bf16VocabProjectionConfig,
        Bf16VocabProjectionQuery,
    )
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    query = Bf16VocabProjectionQuery(
        dtype="bfloat16",
        max_tokens=1,
        in_features=in_features,
        out_features=32768,
    )
    config = Bf16VocabProjectionConfig(
        backend="triton",
        algorithm=algorithm,
        block_k=block_k,
        num_warps=num_warps,
    )
    compiled = compile_vocab_projection(
        {
            "dtype": query.dtype,
            "max_tokens": query.max_tokens,
            "in_features": query.in_features,
            "out_features": query.out_features,
        },
        config.to_dict(),
        0,
    )["projection"]

    ptx = compiled.asm["ptx"]
    assert "L2::evict_first" in ptx
    assert "ld.global.L1::evict_first.L2::cache_hint" in ptx

    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        tf.write(compiled.asm["cubin"])
        cubin_path = Path(tf.name)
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
    assert len(ef_loads) >= min_ef, (
        f"Expected >={min_ef} LDG.E.*.EF loads for {algorithm} BK={block_k}, got {len(ef_loads)}"
    )
    assert "STACK:0" in res, f"Unexpected stack usage:\n{res}"


@pytest.mark.parametrize(
    ("algorithm", "rows", "in_features", "out_features", "block_k", "num_warps"),
    [
        ("row", 1, 2880, 16384, 4096, 8),
        ("row", 4, 4096, 16384, 4096, 8),
        ("loop", 1, 4096, 16384, 1024, 4),
        ("loop", 2, 2880, 16384, 512, 4),
    ],
)
def test_vocab_projection_streaming_gpu_parity_and_cudagraph(
    algorithm: str,
    rows: int,
    in_features: int,
    out_features: int,
    block_k: int,
    num_warps: int,
):
    import torch

    from b12x.gemm import bf16_vocab_projection as projection
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda")
    torch.manual_seed(77 + rows + in_features)
    source = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16) * 0.1
    weight = (
        torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)
        * 0.05
    )

    declaration = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=rows,
            in_features=in_features,
            out_features=out_features,
        ),
        override=projection.Bf16VocabProjectionConfig(
            backend="triton",
            algorithm=algorithm,
            block_k=block_k,
            num_warps=num_warps,
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="vocab_ef",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, weight)
                    ),
                ),
            )
        )
        binding = projection.bind(declaration, source=source, weight=weight)
        out_eager = projection.run(binding)
        torch.cuda.synchronize()

        expected = (source.float() @ weight.float().t()).to(torch.bfloat16)
        assert torch.isfinite(out_eager).all()
        torch.testing.assert_close(out_eager, expected, rtol=2e-2, atol=2e-2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = projection.run(binding)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph.view(torch.uint16), out_eager.view(torch.uint16))
