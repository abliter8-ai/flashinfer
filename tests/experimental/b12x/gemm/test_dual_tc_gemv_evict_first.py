"""Contract, SASS, and SM12x GPU verification for streaming weight loads in DualBf16TCGemvKernel."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

from ..conftest import require_b12x

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DUAL_TC_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "bf16_gemv"
    / "_dual_tc.py"
)


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {cls.name}.{name} not found")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                names.add(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                names.add(child.func.attr)
    return names


def test_dual_tc_kernel_version_bumped():
    """KernelCompileSpec version must reflect 256-bit streaming weight loads."""
    tree = ast.parse(_DUAL_TC_PATH.read_text(encoding="utf-8"))
    version = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id == "_DUAL_TC_KERNEL_VERSION"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, int)
            ):
                version = node.value.value
    assert version is not None and version >= 7


def test_dual_tc_evict_first_ast_contracts():
    """DualBf16TCGemvKernel must stream weights via _load_w8 with hoisted policy and keep x cached."""
    tree = ast.parse(_DUAL_TC_PATH.read_text(encoding="utf-8"))
    cls = _find_class(tree, "DualBf16TCGemvKernel")
    load_fn = _find_method(cls, "_load_w8")
    kernel_fn = _find_method(cls, "kernel")

    load_calls = _called_names(load_fn)
    assert "ld_global_nc_noalloc_evict_first_v8_b32" in load_calls
    assert "ld_global_nc_noalloc_evict_first_v4_u32" in load_calls
    assert "ld_global_evict_v8_u32" in load_calls
    assert "ld_global_evict_v4_u32" in load_calls

    kernel_calls = _called_names(kernel_fn)
    assert "_load_w8" in kernel_calls
    assert "create_l2_evict_first_policy" in kernel_calls
    assert "ld_global_nc_v4_u32" in kernel_calls
    assert "ld_global_v4_u32" in kernel_calls

    for node in ast.walk(kernel_fn):
        if isinstance(node, ast.For):
            assert "create_l2_evict_first_policy" not in _called_names(node)


def _dump_sass_lines(cache_dir: Path, cb_dir: Path, cuobjdump: str) -> list[str]:
    from ..test_sm120_decode_pdl import _extract_em_cuda_cubins

    obj_files = sorted(cache_dir.rglob("*.o"))
    assert obj_files, f"expected compiled .o artifacts in {cache_dir}"
    lines: list[str] = []
    for ob in obj_files:
        for idx, cubin in enumerate(_extract_em_cuda_cubins(ob)):
            cb = cb_dir / f"{ob.stem}_{idx}.cubin"
            cb.write_bytes(cubin)
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", str(cb)], text=True
            )
            lines.extend(sass.splitlines())
    return lines


def test_dual_tc_sass_v8_and_v4_evict_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Verify 256-bit EFL2 weight SASS on 32B-aligned cubins (PDL off/on) and distinct descriptors on 16B cubins."""
    require_b12x()
    from ..test_sm120_decode_pdl import _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    import cutlass.cute as cute
    import torch
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32

    from b12x._lib.compiler import (
        KernelCompileSpec,
        clear_compile_cache,
        compile as b12x_compile,
    )
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.gemm.bf16_gemv import _dual_tc

    n_a, n_b, k = 1024, 256, 1024

    def _compile_case(tag: str, *, use_pdl: bool, w_aligned32: bool) -> list[str]:
        d = tmp_path / f"c_{tag}"
        cb = tmp_path / f"cb_{tag}"
        d.mkdir()
        cb.mkdir()
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d))
        clear_compile_cache()
        wa_al = 32 if w_aligned32 else 16
        try:
            with torch.cuda.device(0):
                b12x_compile(
                    _dual_tc.DualBf16TCGemvKernel(
                        n_a,
                        n_b,
                        k,
                        max_rows=8,
                        split_k=1,
                        use_pdl=use_pdl,
                        use_dsmem=False,
                        out_a_fp32=False,
                        w_aligned32=w_aligned32,
                    ),
                    make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(
                        BFloat16, wa_al, cute.AddressSpace.gmem, assumed_align=wa_al
                    ),
                    make_ptr(
                        BFloat16, wa_al, cute.AddressSpace.gmem, assumed_align=wa_al
                    ),
                    make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
                    make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    Int32(1),
                    Int64(k),
                    Int64(k),
                    Int64(k),
                    Int64(n_a),
                    Int64(n_b),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "gemm.bf16_projection.dual_tc_test_sass",
                        _dual_tc._DUAL_TC_KERNEL_VERSION,
                        (tag, use_pdl, w_aligned32),
                    ),
                )
            return _dump_sass_lines(d, cb, cuobjdump)
        finally:
            clear_compile_cache()

    # 1. PDL=False, 32B aligned: 256-bit NA.EFL2 weight loads + 128-bit cached x loads
    sass_nopdl_a32 = _compile_case("nopdl_a32", use_pdl=False, w_aligned32=True)
    assert any("LDG.E.NA.EFL2.256" in ln for ln in sass_nopdl_a32)
    assert any("LDG.E.128" in ln and "EFL2" not in ln for ln in sass_nopdl_a32)

    # 2. PDL=True, 32B aligned: 256-bit coherent EFL2 weight loads + 128-bit cached x loads
    sass_pdl_a32 = _compile_case("pdl_a32", use_pdl=True, w_aligned32=True)
    assert any("LDG.E.EFL2.256" in ln for ln in sass_pdl_a32)
    assert any("LDG.E.128" in ln and "EFL2" not in ln for ln in sass_pdl_a32)

    # 3. PDL=False, 16B aligned: L1::no_allocate 128-bit weights with distinct descriptor vs cached x
    sass_nopdl_a16 = _compile_case("nopdl_a16", use_pdl=False, w_aligned32=False)
    assert any("LDG.E.NA.128" in ln for ln in sass_nopdl_a16)
    descs: set[str] = set()
    for ln in sass_nopdl_a16:
        if "LDG.E" in ln and "128" in ln:
            descs.update(re.findall(r"desc\[(UR\w+)\]", ln))
    assert len(descs) >= 2, (
        f"expected >= 2 distinct LDG.E.128 descriptors, got {sorted(descs)}"
    )


@pytest.mark.parametrize(
    ("m", "n_a", "n_b", "k", "split_k", "use_pdl", "out_a_fp32", "align_offset"),
    [
        (1, 2048, 256, 4096, 1, False, False, 0),
        (8, 2048, 256, 4096, 1, True, False, 0),
        (16, 4096, 512, 4096, 1, False, True, 0),
        (4, 512, 384, 4096, 2, False, False, 0),
        (4, 512, 384, 4096, 2, True, False, 0),
        (1, 2048, 256, 4096, 1, False, False, 16),
        (8, 2048, 256, 4096, 1, True, False, 16),
    ],
)
def test_dual_tc_evict_first_gpu_parity_and_cudagraph(
    m: int,
    n_a: int,
    n_b: int,
    k: int,
    split_k: int,
    use_pdl: bool,
    out_a_fp32: bool,
    align_offset: int,
):
    """Parity against FP32 matmul and CUDAGraph replay across 32B/16B weights, PDL off/on, and split-K."""
    require_b12x()
    import torch

    from b12x.gemm.bf16_gemv import _dual_tc

    dev = torch.device("cuda:0")
    torch.manual_seed(17 + m + align_offset + int(use_pdl))
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.25

    def _make_weight(rows: int):
        raw = torch.empty(rows * k * 2 + 32, dtype=torch.uint8, device=dev)
        w = (
            raw[align_offset : align_offset + rows * k * 2]
            .view(torch.bfloat16)
            .view(rows, k)
        )
        w.copy_(torch.randn(rows, k, dtype=torch.bfloat16, device=dev) * 0.25)
        expected_rem = 16 if align_offset == 16 else 0
        assert (w.data_ptr() & 31) == expected_rem
        return w

    w_a = _make_weight(n_a)
    w_b = _make_weight(n_b)
    oa_dtype = torch.float32 if out_a_fp32 else torch.bfloat16

    ref_a = (x.float() @ w_a.float().T).to(oa_dtype)
    ref_b = x.float() @ w_b.float().T

    scratch = (
        torch.empty(
            _dual_tc.dual_tc_scratch_numel(n_a, n_b, m, split_k),
            dtype=torch.float32,
            device=dev,
        )
        if split_k > 1
        else None
    )
    flags = (
        torch.zeros(
            _dual_tc.dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=dev
        )
        if split_k > 1
        else None
    )

    launcher = _dual_tc.compile_dual_tc_projection(
        0,
        m,
        split_k,
        n_a,
        n_b,
        k,
        use_pdl=use_pdl,
        use_dsmem=False,
        out_a_fp32=out_a_fp32,
    )
    oa_eager = torch.full((m, n_a), float("nan"), dtype=oa_dtype, device=dev)
    ob_eager = torch.full((m, n_b), float("nan"), dtype=torch.float32, device=dev)
    launcher(x, w_a, w_b, oa_eager, ob_eager, scratch=scratch, flags=flags)
    torch.cuda.synchronize()
    assert torch.isfinite(oa_eager).all() and torch.isfinite(ob_eager).all()
    torch.testing.assert_close(oa_eager, ref_a, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(ob_eager, ref_b, rtol=2e-2, atol=2e-2)

    oa_graph = torch.full((m, n_a), float("nan"), dtype=oa_dtype, device=dev)
    ob_graph = torch.full((m, n_b), float("nan"), dtype=torch.float32, device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launcher(x, w_a, w_b, oa_graph, ob_graph, scratch=scratch, flags=flags)
    oa_graph.fill_(float("nan"))
    ob_graph.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(oa_graph, oa_eager)
    assert torch.equal(ob_graph, ob_eager)
