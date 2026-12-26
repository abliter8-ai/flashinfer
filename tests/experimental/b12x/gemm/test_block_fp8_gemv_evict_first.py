"""Contract, SASS, and SM12x GPU verification for streaming weight loads in BlockFP8Gemv."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

from ..conftest import require_b12x

_REPO_ROOT = Path(__file__).resolve().parents[4]
_GEMV_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "blockscaled"
    / "_block_fp8_gemv.py"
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


def test_block_fp8_gemv_kernel_version_bumped():
    """KernelCompileSpec version must be bumped for streaming weight-load codegen."""
    tree = ast.parse(_GEMV_PATH.read_text(encoding="utf-8"))
    version = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id == "_KERNEL_VERSION"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, int)
            ):
                version = node.value.value
    assert version is not None and version >= 3


def test_block_fp8_gemv_evict_first_ast_contracts():
    """BlockFP8Gemv must stream weights with L1::no_allocate L2::evict_first and keep activations cached."""
    tree = ast.parse(_GEMV_PATH.read_text(encoding="utf-8"))
    gemv_cls = _find_class(tree, "BlockFP8Gemv")
    kernel_fn = _find_method(gemv_cls, "kernel")

    calls = _called_names(kernel_fn)
    assert "ld_global_nc_noalloc_evict_first_v8_b32" in calls
    assert "ld_global_nc_noalloc_evict_first_v4_u32" in calls
    assert "create_l2_evict_first_policy" in calls
    assert "ld_global_nc_v4_u32" in calls

    # create_l2_evict_first_policy must be hoisted outside the K-block loop.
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


def test_block_fp8_gemv_sass_v8_and_v4_evict_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """32B-aligned cubin emits 256-bit EFL2 weight loads; 16B-only cubin emits distinct A vs W descriptors."""
    require_b12x()
    from ..test_sm120_decode_pdl import _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    import cutlass.cute as cute
    import torch
    from cutlass import Int32

    from b12x._lib.compiler import (
        KernelCompileSpec,
        clear_compile_cache,
        compile as b12x_compile,
    )
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.gemm.blockscaled import _block_fp8_gemv

    n, k = 1024, 1024

    # 1. 32B-aligned cubin: 256-bit NA.EFL2 weight loads + 128-bit cached activation loads
    d_a32 = tmp_path / "c_a32"
    cb_a32 = tmp_path / "cb_a32"
    d_a32.mkdir()
    cb_a32.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_a32))
    clear_compile_cache()
    try:
        fake_a32 = tuple(
            make_ptr(dt, 32, cute.AddressSpace.gmem, assumed_align=al)
            for dt, al in zip(
                _block_fp8_gemv._TYPES, _block_fp8_gemv._ALIGN_A32, strict=True
            )
        )
        with torch.cuda.device(0):
            b12x_compile(
                _block_fp8_gemv.BlockFP8Gemv(n, k, w_aligned32=True),
                *fake_a32,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.block_fp8.gemv.test_sass",
                    _block_fp8_gemv._KERNEL_VERSION,
                    (n, k, True),
                ),
            )
        sass_a32 = _dump_sass_lines(d_a32, cb_a32, cuobjdump)
        v8_ef = [
            ln for ln in sass_a32 if "LDG.E" in ln and "EFL2" in ln and "256" in ln
        ]
        act_128 = [ln for ln in sass_a32 if "LDG.E.128" in ln and "EFL2" not in ln]
        assert v8_ef, "expected 256-bit EFL2 weight loads in w_aligned32=True cubin"
        assert act_128, (
            "expected cached 128-bit activation loads in w_aligned32=True cubin"
        )
    finally:
        clear_compile_cache()

    # 2. 16B-only cubin: distinct descriptors for NA hinted weights vs cached activations
    d_a16 = tmp_path / "c_a16"
    cb_a16 = tmp_path / "cb_a16"
    d_a16.mkdir()
    cb_a16.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_a16))
    clear_compile_cache()
    try:
        fake_a16 = tuple(
            make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=al)
            for dt, al in zip(
                _block_fp8_gemv._TYPES, _block_fp8_gemv._ALIGN, strict=True
            )
        )
        with torch.cuda.device(0):
            b12x_compile(
                _block_fp8_gemv.BlockFP8Gemv(n, k, w_aligned32=False),
                *fake_a16,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.block_fp8.gemv.test_sass",
                    _block_fp8_gemv._KERNEL_VERSION,
                    (n, k, False),
                ),
            )
        sass_a16 = _dump_sass_lines(d_a16, cb_a16, cuobjdump)
        na_loads = [ln for ln in sass_a16 if "LDG.E.NA.128" in ln]
        descs: set[str] = set()
        for ln in sass_a16:
            if "LDG.E" in ln and "128" in ln:
                descs.update(re.findall(r"desc\[(UR\w+)\]", ln))
        assert na_loads, (
            "expected L1::no_allocate 128-bit weight loads in w_aligned32=False cubin"
        )
        assert len(descs) >= 2, (
            f"expected >= 2 distinct LDG.E.128 descriptors (cached lhs vs evict-first rhs), got {sorted(descs)}"
        )
    finally:
        clear_compile_cache()


def _reference_block_fp8(lhs, lhs_scale, rhs, rhs_scale):
    import torch

    m, k = lhs.shape
    n = rhs.shape[0]
    blocks = k // 128
    lhs_f = lhs.to(torch.float32).view(m, blocks, 128) * lhs_scale.unsqueeze(-1)
    rhs_f = rhs.to(torch.float32).view(n, blocks, 128)
    rhs_s = rhs_scale.repeat_interleave(128, dim=0)[:n].unsqueeze(-1)
    return (lhs_f.reshape(m, k) @ (rhs_f * rhs_s).reshape(n, k).T).to(torch.bfloat16)


@pytest.mark.parametrize(
    ("m", "n", "k", "align_offset"),
    [
        (1, 1536, 4096, 0),
        (4, 3072, 7168, 0),
        (8, 4096, 4096, 0),
        (5, 3712, 4096, 0),
        (1, 2048, 4096, 16),
        (8, 1536, 4096, 16),
    ],
)
def test_block_fp8_gemv_evict_first_gpu_parity_and_cudagraph(
    m: int,
    n: int,
    k: int,
    align_offset: int,
):
    """Parity against FP32 reference and CUDAGraph replay for both 32B-aligned and 16B-only rhs pointers."""
    require_b12x()
    import torch

    from b12x.gemm.blockscaled import _block_fp8_gemv
    from b12x._lib.program_cache import PreparationProgramCache

    dev = torch.device("cuda:0")
    torch.manual_seed(42 + m + align_offset)
    lhs = (torch.randn(m, k, device=dev) * 0.25).to(torch.float8_e4m3fn)
    lhs_scale = torch.rand(m, k // 128, dtype=torch.float32, device=dev) + 0.5
    rhs_raw = torch.empty(n * k + 32, dtype=torch.uint8, device=dev)
    rhs_slice = (
        rhs_raw[align_offset : align_offset + n * k]
        .view(torch.float8_e4m3fn)
        .view(n, k)
    )
    rhs_slice.copy_((torch.randn(n, k, device=dev) * 0.25).to(torch.float8_e4m3fn))
    if align_offset == 16:
        assert (rhs_slice.data_ptr() & 31) == 16
    else:
        assert (rhs_slice.data_ptr() & 31) == 0
    rhs_scale = (
        torch.rand((n + 127) // 128, k // 128, dtype=torch.float32, device=dev) + 0.5
    )

    ref = _reference_block_fp8(lhs, lhs_scale, rhs_slice, rhs_scale)

    with PreparationProgramCache().activate():
        program = _block_fp8_gemv.compile_block_fp8_gemv(0, n, k)
        out_eager = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        program(lhs, lhs_scale, rhs_slice, rhs_scale, out_eager)
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()
        torch.testing.assert_close(out_eager, ref, rtol=2e-2, atol=2e-2)

        out_graph = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            program(lhs, lhs_scale, rhs_slice, rhs_scale, out_graph)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)
