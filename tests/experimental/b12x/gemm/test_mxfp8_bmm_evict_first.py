"""Contract, SASS, and SM12x GPU verification for L2::evict_first B loads in mxfp8_bmm."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

from ..conftest import require_b12x

_REPO_ROOT = Path(__file__).resolve().parents[4]
_BMM_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "_shared"
    / "mxfp8_bmm.py"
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


def test_mxfp8_bmm_kernel_versions_bumped():
    """Compile-cache versions must reflect the L2::evict_first single-M-tile codegen."""
    source = _BMM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    versions: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id in ("_KERNEL_VERSION", "_MLA_QUERY_KERNEL_VERSION")
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, int)
            ):
                versions[target.id] = node.value.value
    assert versions["_KERNEL_VERSION"] >= 4
    assert versions["_MLA_QUERY_KERNEL_VERSION"] >= 3


def test_mxfp8_bmm_evict_first_ast_contracts():
    """All three MXFP8 BMM kernels must hoist L2::evict_first policy and use cp.async L2 hints for B."""
    source = _BMM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    tiny_cls = _find_class(tree, "_Mxfp8Kernel")
    mla_cls = _find_class(tree, "_Mxfp8MlaQueryKernel")
    prefill_cls = _find_class(tree, "_Mxfp8PrefillKernel")

    # _Mxfp8Kernel: hoisted policy in kernel(), hinted B and scale copies in _stage_tile()
    tiny_kernel_calls = _called_names(_find_method(tiny_cls, "kernel"))
    assert "create_l2_evict_first_policy" in tiny_kernel_calls
    tiny_stage_calls = _called_names(_find_method(tiny_cls, "_stage_tile"))
    assert "cp_async4_shared_global_l2hint" in tiny_stage_calls
    assert "cp_async_u32_shared_global_l2hint" in tiny_stage_calls
    assert "create_l2_evict_first_policy" not in tiny_stage_calls

    # _Mxfp8MlaQueryKernel: hoisted policy in kernel_mla_query()
    mla_kernel_calls = _called_names(_find_method(mla_cls, "kernel_mla_query"))
    assert "create_l2_evict_first_policy" in mla_kernel_calls

    # _Mxfp8PrefillKernel: hoisted policy in kernel(), hinted B in _stage_tile(), hinted scales in preload
    pf_kernel_calls = _called_names(_find_method(prefill_cls, "kernel"))
    assert "create_l2_evict_first_policy" in pf_kernel_calls
    assert "cp_async_u32_shared_global_l2hint" in pf_kernel_calls
    pf_stage_calls = _called_names(_find_method(prefill_cls, "_stage_tile"))
    assert "cp_async4_shared_global_l2hint" in pf_stage_calls
    assert "create_l2_evict_first_policy" not in pf_stage_calls


def _ldgsts_descs(cache_dir: Path, cubin_dir: Path, cuobjdump: str) -> set[str]:
    from ..test_sm120_decode_pdl import _extract_em_cuda_cubins

    objs = sorted(cache_dir.rglob("*.o"))
    assert objs, f"no compiled objects produced in {cache_dir}"
    descs: set[str] = set()
    for obj in objs:
        for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
            cb = cubin_dir / f"{obj.stem}_{idx}.cubin"
            cb.write_bytes(cubin)
            out = subprocess.check_output(
                [cuobjdump, "--dump-sass", str(cb)],
                text=True,
                stderr=subprocess.STDOUT,
            )
            for ln in out.splitlines():
                if "LDGSTS" in ln:
                    descs.update(re.findall(r"desc\[(UR\w+)\]", ln))
    return descs


def test_mxfp8_bmm_sass_evict_first_single_vs_multi_m_tile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Tiny and MLA-query single-M-tile cubins emit distinct A vs B LDGSTS descriptors; multi-M-tile keeps one."""
    require_b12x()
    from ..test_sm120_decode_pdl import _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    import torch
    from b12x._lib.compiler import clear_compile_cache
    from b12x.gemm._shared import mxfp8_bmm

    dev = torch.device("cuda:0")
    G, N, K = 64, 256, 512

    # 1. Tiny kernel single M-tile (M=8 <= tile_m=16): A normal vs B evict-first
    d_single = tmp_path / "c_single"
    cb_single = tmp_path / "cb_single"
    d_single.mkdir()
    cb_single.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_single))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        launch_single = mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=G,
            m=8,
            n=N,
            k=K,
            device=dev,
            schedule="tiny",
        )
        assert isinstance(launch_single.kernel, mxfp8_bmm._Mxfp8Kernel)
        descs_single = _ldgsts_descs(d_single, cb_single, cuobjdump)
        assert len(descs_single) >= 2, (
            f"expected >= 2 distinct LDGSTS descriptors for M=8 tiny (A normal vs B evict-first), "
            f"got {sorted(descs_single)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()

    # 2. Tiny kernel multi-M-tile (M=48 > tile_m=32, grid_y=2): B stays unhinted (1 descriptor)
    d_multi = tmp_path / "c_multi"
    cb_multi = tmp_path / "cb_multi"
    d_multi.mkdir()
    cb_multi.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_multi))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        launch_multi = mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=G,
            m=48,
            n=N,
            k=K,
            device=dev,
            schedule="tiny",
        )
        assert isinstance(launch_multi.kernel, mxfp8_bmm._Mxfp8Kernel)
        descs_multi = _ldgsts_descs(d_multi, cb_multi, cuobjdump)
        assert len(descs_multi) == 1, (
            f"expected 1 LDGSTS descriptor for M=48 tiny (multi-M-tile B reuse), got {sorted(descs_multi)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()

    # 3. _Mxfp8MlaQueryKernel (M=8, b_major='n'): A normal vs B+scales evict-first
    d_mla = tmp_path / "c_mla"
    cb_mla = tmp_path / "cb_mla"
    d_mla.mkdir()
    cb_mla.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_mla))
    clear_compile_cache()
    mxfp8_bmm.clear_mla_query_projection_caches()
    try:
        a_q = torch.randn(G, 8, 192, dtype=torch.bfloat16, device=dev) * 0.2
        b_q = (torch.randn(G, 192, 512, device=dev) * 0.2).to(torch.float8_e4m3fn)
        s_q = torch.full((G, 192, 512 // 32), 127, dtype=torch.uint8, device=dev)
        q_pe = torch.randn(8, G, 64, dtype=torch.bfloat16, device=dev) * 0.2
        out_q = torch.empty(8, G, 576, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run_mla_query_projection(
            a_q, b_q, s_q, q_pe, None, out_q, b_major="n", sf_axis="n"
        )
        torch.cuda.synchronize()
        descs_mla = _ldgsts_descs(d_mla, cb_mla, cuobjdump)
        assert len(descs_mla) >= 2, (
            f"expected >= 2 distinct LDGSTS descriptors for mla_query_projection, got {sorted(descs_mla)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_mla_query_projection_caches()


def test_mxfp8_bmm_prefill_sass_evict_first_single_vs_multi_m_tile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Prefill kernel emits distinct A vs B LDGSTS descriptors at grid_m=1 (M=64) and one at grid_m=2 (M=128)."""
    require_b12x()
    from b12x.gemm._shared._mxfp8_bmm_policy import supports_ptx92_e4m3_to_bf16

    if not supports_ptx92_e4m3_to_bf16():
        pytest.skip("_Mxfp8PrefillKernel requires PTX 9.2 (CUDA/NVRTC >= 13.2)")

    from ..test_sm120_decode_pdl import _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    import torch
    from b12x._lib.compiler import clear_compile_cache
    from b12x.gemm._shared import mxfp8_bmm

    dev = torch.device("cuda:0")
    G, N, K = 64, 256, 512
    b_vals = (torch.randn(G, N, K, device=dev) * 0.2).to(torch.float8_e4m3fn)
    b_scales = torch.full((G, N, K // 32), 127, dtype=torch.uint8, device=dev)

    # 1. Prefill single M-tile (M=64, grid_m=1): A normal vs B+scales evict-first
    d_pf1 = tmp_path / "c_pf1"
    cb_pf1 = tmp_path / "cb_pf1"
    d_pf1.mkdir()
    cb_pf1.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_pf1))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        launch_pf1 = mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=G,
            m=64,
            n=N,
            k=K,
            device=dev,
        )
        assert isinstance(launch_pf1.kernel, mxfp8_bmm._Mxfp8PrefillKernel)
        a = torch.randn(G, 64, K, dtype=torch.bfloat16, device=dev) * 0.2
        out = torch.empty(G, 64, N, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run(a, b_vals, b_scales, out, b_major="k", sf_axis="k")
        torch.cuda.synchronize()
        descs_pf1 = _ldgsts_descs(d_pf1, cb_pf1, cuobjdump)
        assert len(descs_pf1) >= 2, (
            f"expected >= 2 distinct LDGSTS descriptors for M=64 prefill (grid_m=1), got {sorted(descs_pf1)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()

    # 2. Prefill multi-M-tile (M=128, grid_m=2): B stays unhinted (1 descriptor)
    d_pf2 = tmp_path / "c_pf2"
    cb_pf2 = tmp_path / "cb_pf2"
    d_pf2.mkdir()
    cb_pf2.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d_pf2))
    clear_compile_cache()
    mxfp8_bmm.clear_caches()
    try:
        launch_pf2 = mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=G,
            m=128,
            n=N,
            k=K,
            device=dev,
        )
        assert isinstance(launch_pf2.kernel, mxfp8_bmm._Mxfp8PrefillKernel)
        a = torch.randn(G, 128, K, dtype=torch.bfloat16, device=dev) * 0.2
        out = torch.empty(G, 128, N, dtype=torch.bfloat16, device=dev)
        mxfp8_bmm._run(a, b_vals, b_scales, out, b_major="k", sf_axis="k")
        torch.cuda.synchronize()
        descs_pf2 = _ldgsts_descs(d_pf2, cb_pf2, cuobjdump)
        assert len(descs_pf2) == 1, (
            f"expected 1 LDGSTS descriptor for M=128 prefill (grid_m=2), got {sorted(descs_pf2)}"
        )
    finally:
        clear_compile_cache()
        mxfp8_bmm.clear_caches()


def _dequant_mxfp8_b(b_vals, b_scales, b_major: str):
    import torch

    vals_f32 = b_vals.to(torch.float32)
    scale_f32 = torch.pow(2.0, b_scales.to(torch.float32) - 127.0)
    if b_major == "k":
        return (vals_f32 * scale_f32.repeat_interleave(32, dim=-1)).transpose(1, 2)
    return vals_f32 * scale_f32.repeat_interleave(32, dim=-1)


@pytest.mark.parametrize(
    ("name", "g", "m", "n", "k", "b_major"),
    [
        ("g64_m1_bn_512x192", 64, 1, 512, 192, "n"),
        ("g64_m8_bn_512x256", 64, 8, 512, 256, "n"),
        ("g64_m16_bn_512x256", 64, 16, 512, 256, "n"),
        ("g64_m32_bn_512x192", 64, 32, 512, 192, "n"),
        ("g64_m1_bk_256x512", 64, 1, 256, 512, "k"),
        ("g64_m16_bk_256x512", 64, 16, 256, 512, "k"),
        ("g64_m32_bk_256x512", 64, 32, 256, 512, "k"),
        ("g64_m64_bk_256x512_prefill_gm1", 64, 64, 256, 512, "k"),
        ("g64_m128_bk_256x512_prefill_gm2", 64, 128, 256, 512, "k"),
    ],
)
def test_mxfp8_bmm_evict_first_gpu_parity_and_cudagraph(
    name: str,
    g: int,
    m: int,
    n: int,
    k: int,
    b_major: str,
):
    """Numerical parity against independent FP32 dequant reference and CUDAGraph replay."""
    require_b12x()
    import torch
    from b12x.gemm._shared import mxfp8_bmm

    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    a = torch.randn(g, m, k, dtype=torch.bfloat16, device=dev) * 0.25
    if b_major == "k":
        b_vals = (torch.randn(g, n, k, device=dev) * 0.25).to(torch.float8_e4m3fn)
        b_scales = torch.randint(
            125, 130, (g, n, k // 32), dtype=torch.uint8, device=dev
        )
    else:
        b_vals = (torch.randn(g, k, n, device=dev) * 0.25).to(torch.float8_e4m3fn)
        b_scales = torch.randint(
            125, 130, (g, k, n // 32), dtype=torch.uint8, device=dev
        )

    ref = torch.bmm(
        a.to(torch.float32), _dequant_mxfp8_b(b_vals, b_scales, b_major)
    ).to(torch.bfloat16)

    out_eager = torch.full((g, m, n), float("nan"), dtype=torch.bfloat16, device=dev)
    mxfp8_bmm._run(a, b_vals, b_scales, out_eager, b_major=b_major, sf_axis=b_major)
    torch.cuda.synchronize()
    assert torch.isfinite(out_eager).all()
    torch.testing.assert_close(out_eager, ref, rtol=2e-2, atol=2e-2)

    out_graph = torch.full((g, m, n), float("nan"), dtype=torch.bfloat16, device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mxfp8_bmm._run(a, b_vals, b_scales, out_graph, b_major=b_major, sf_axis=b_major)
    out_graph.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager)
