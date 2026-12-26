"""Tests for 256-bit/128-bit L1::no_allocate L2::evict_first weight streaming in FusedRouterTopKKernel."""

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
    / "moe"
    / "_fused_router_topk.py"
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
            raise AssertionError(f"Class {class_name!r} not found in {_KERNEL_PATH}")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or _KERNEL_PATH}")


def _called_names(func: ast.FunctionDef) -> list[str]:
    names: list[str] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names


def test_fused_router_topk_streams_weights_with_pinned_evict_first_while_caching_x():
    source = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    v8_seg = (
        ast.get_source_segment(
            source, _find_func(tree, "_ld_global_noalloc_evict_first_v8_b32_pinned")
        )
        or ""
    )
    assert "ld.global.L1::no_allocate.L2::evict_first.v8.b32" in v8_seg
    assert "has_side_effects=True" in v8_seg

    v4_seg = (
        ast.get_source_segment(
            source, _find_func(tree, "_ld_global_noalloc_evict_first_v4_u32_pinned")
        )
        or ""
    )
    assert "createpolicy.fractional.L2::evict_first.b64" in v4_seg
    assert "ld.global.L1::no_allocate.L2::cache_hint.v4.u32" in v4_seg
    assert "has_side_effects=True" in v4_seg

    load_w8 = _find_func(tree, "_load_w8", class_name="FusedRouterTopKKernel")
    lw_calls = _called_names(load_w8)
    assert "_ld_global_noalloc_evict_first_v8_b32_pinned" in lw_calls
    assert "_ld_global_noalloc_evict_first_v4_u32_pinned" in lw_calls

    kernel_fn = _find_func(tree, "kernel", class_name="FusedRouterTopKKernel")
    k_calls = _called_names(kernel_fn)
    assert k_calls.count("_load_w8") == 6
    assert "ld_global_nc_v4_u32" not in k_calls
    assert "_ld_global_nc_prefetch_v4_u32" not in k_calls

    # Activations in _mma_chunk_64 remain default-cached.
    mma_fn = _find_func(tree, "_mma_chunk_64", class_name="FusedRouterTopKKernel")
    mma_calls = _called_names(mma_fn)
    assert "ld_global_v4_u32" in mma_calls
    assert "ld_global_nc_v4_u32" in mma_calls


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


@pytest.mark.parametrize(
    ("experts", "hidden", "split_k", "use_dsmem", "min_v8", "min_v4"),
    [
        (256, 7168, 2, False, 14, 28),
        (128, 4096, 2, True, 8, 16),
    ],
)
def test_fused_router_topk_compiled_sass_emits_v8_a32_and_v4_a16(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    experts: int,
    hidden: int,
    split_k: int,
    use_dsmem: bool,
    min_v8: int,
    min_v4: int,
):
    torch = _require_sm12x_gpu()
    from b12x._lib.compiler import clear_compile_cache
    from b12x.moe import _fused_router_topk as mod
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    if use_dsmem:
        monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    clear_compile_cache()
    mod.compile_fused_router_topk.cache_clear()
    try:
        mod.compile_fused_router_topk(
            torch.cuda.current_device(),
            hidden=hidden,
            experts=experts,
            top_k=8,
            max_rows=8,
            split_k=split_k,
            use_pdl=True,
            use_dsmem=use_dsmem,
        )
        objs = sorted(tmp_path.rglob("*.o"))
        assert len(objs) == 2, f"Expected 2 compiled objects (a32+a16), got {len(objs)}"
        seen: set[str] = set()
        for obj in objs:
            cubins = _extract_em_cuda_cubins(obj)
            assert cubins, f"No EM_CUDA cubin in {obj}"
            for cubin in cubins:
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                    tf.write(cubin)
                    cubin_path = Path(tf.name)
                try:
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                        text=True,
                    )
                finally:
                    cubin_path.unlink(missing_ok=True)
                assert "STACK:0" in res, f"Unexpected stack usage:\n{res}"
                v8 = len(re.findall(r"\bLDG\.E\.NA\.EFL2\.256\b", sass))
                v4 = len(
                    [
                        line
                        for line in sass.splitlines()
                        if re.search(r"\bLDG\.E\.NA\.128\b", line) and "desc[UR" in line
                    ]
                )
                if v8 > 0:
                    assert v8 >= min_v8, f"Expected >={min_v8} v8 loads, got {v8}"
                    seen.add("a32")
                else:
                    assert v4 >= min_v4, f"Expected >={min_v4} v4 loads, got {v4}"
                    seen.add("a16")
        assert seen == {"a32", "a16"}
    finally:
        clear_compile_cache()
        mod.compile_fused_router_topk.cache_clear()


@pytest.mark.parametrize(
    ("experts", "hidden", "rows", "split_k", "use_pdl", "use_dsmem"),
    [
        (256, 4096, 1, 2, True, False),
        (256, 7168, 4, 2, False, False),
        (128, 4096, 2, 2, True, True),
    ],
)
def test_fused_router_topk_a32_and_a16_slice_parity_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
    experts: int,
    hidden: int,
    rows: int,
    split_k: int,
    use_pdl: bool,
    use_dsmem: bool,
):
    torch = _require_sm12x_gpu()
    from b12x.moe import _fused_router_topk as mod
    from b12x.moe._shared.routing import route_topk
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    if use_dsmem:
        monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    device = torch.device("cuda")
    torch.manual_seed(404 + experts + rows)
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.1
    # Allocate padded buffer to construct both 32B-aligned and 16B-only weight views.
    w_a32 = torch.randn(experts, hidden, device=device, dtype=torch.bfloat16) * 0.05
    w_buf = torch.empty(experts * hidden + 8, device=device, dtype=torch.bfloat16)
    assert (w_buf.data_ptr() & 31) == 0
    w_a16 = w_buf[8:].view(experts, hidden)
    w_a16.copy_(w_a32)
    assert (w_a32.data_ptr() & 31) == 0
    assert (w_a16.data_ptr() & 31) == 16

    cb = torch.randn(experts, device=device, dtype=torch.float32) * 0.01
    max_rows = max(8, rows)
    n_tiles = (experts + 15) // 16
    partials = torch.empty(
        (n_tiles, split_k, max_rows, 16), device=device, dtype=torch.float32
    )
    counter = torch.zeros((n_tiles + 1,), device=device, dtype=torch.int32)

    runner = mod.compile_fused_router_topk(
        torch.cuda.current_device(),
        hidden=hidden,
        experts=experts,
        top_k=8,
        max_rows=max_rows,
        split_k=split_k,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )

    def _run_once(w_tensor):
        rl = torch.full(
            (rows, experts), float("nan"), device=device, dtype=torch.float32
        )
        tl = torch.full((rows, 8), float("nan"), device=device, dtype=torch.float32)
        ti = torch.full((rows, 8), -1, device=device, dtype=torch.int32)
        tw = torch.full((rows, 8), float("nan"), device=device, dtype=torch.float32)
        runner(
            x,
            w_tensor,
            partials,
            counter,
            tl,
            ti,
            tw,
            router_logits=rl,
            correction_bias=cb,
        )
        torch.cuda.synchronize()
        return rl, tl, ti, tw

    rl32, tl32, ti32, tw32 = _run_once(w_a32)
    rl16, tl16, ti16, tw16 = _run_once(w_a16)

    # Bit-exact agreement between 32B-aligned v8 and 16B-only v4 fallback.
    assert torch.equal(rl32.view(torch.int32), rl16.view(torch.int32))
    assert torch.equal(ti32, ti16)
    assert torch.equal(tw32.view(torch.int32), tw16.view(torch.int32))

    # Numerical parity against FP32 reference + route_topk.
    ref_logits = x.float() @ w_a32.float().t()
    assert torch.isfinite(rl32).all()
    torch.testing.assert_close(rl32, ref_logits, rtol=1e-2, atol=1e-2)
    ref_tl = torch.empty((rows, 8), device=device, dtype=torch.float32)
    ref_ids = torch.empty((rows, 8), device=device, dtype=torch.int32)
    ref_weights = torch.empty((rows, 8), device=device, dtype=torch.float32)
    route_topk(
        rl32,
        ref_tl,
        ref_ids,
        ref_weights,
        renormalize=True,
        score_func="sigmoid",
        correction_bias=cb,
    )
    torch.cuda.synchronize()
    assert torch.equal(ti32, ref_ids)
    torch.testing.assert_close(tw32, ref_weights, rtol=1e-5, atol=1e-5)

    # Capture and replay under CUDA graph for both a32 and a16 alignment paths.
    for w_tensor, ref_rl, ref_ti, ref_tw in (
        (w_a32, rl32, ti32, tw32),
        (w_a16, rl16, ti16, tw16),
    ):
        rl_g = torch.full(
            (rows, experts), float("nan"), device=device, dtype=torch.float32
        )
        tl_g = torch.full((rows, 8), float("nan"), device=device, dtype=torch.float32)
        ti_g = torch.full((rows, 8), -1, device=device, dtype=torch.int32)
        tw_g = torch.full((rows, 8), float("nan"), device=device, dtype=torch.float32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner(
                x,
                w_tensor,
                partials,
                counter,
                tl_g,
                ti_g,
                tw_g,
                router_logits=rl_g,
                correction_bias=cb,
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(rl_g.view(torch.int32), ref_rl.view(torch.int32))
        assert torch.equal(ti_g, ref_ti)
        assert torch.equal(tw_g.view(torch.int32), ref_tw.view(torch.int32))
