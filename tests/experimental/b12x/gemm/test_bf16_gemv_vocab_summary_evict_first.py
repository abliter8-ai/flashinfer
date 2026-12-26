"""Contract, SASS, and SM12x GPU verification for L2::evict_first weight loads in bf16_gemv vocab summary."""

from __future__ import annotations

import ast
import contextlib
import re
import subprocess
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x
from ..test_sm120_decode_pdl import _extract_em_cuda_cubins, _find_cuobjdump

_REPO_ROOT = Path(__file__).resolve().parents[4]
_VS_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "bf16_gemv"
    / "_vocab_summary.py"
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


def _call_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                names.append(n.func.id)
            elif isinstance(n.func, ast.Attribute):
                names.append(n.func.attr)
    return names


def test_vocab_summary_compile_spec_versions_bumped():
    """Verify Stage-1 compile spec versions were bumped for L2::evict_first weight streaming."""
    tree = ast.parse(_VS_PATH.read_text(encoding="utf-8"))
    found_tma_ver = None
    found_tc_ver = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_key"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
        ):
            if (
                isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "gemm.bf16_vocab_summary.tma_large_m"
            ):
                found_tma_ver = node.args[1].value
            elif isinstance(node.args[0], ast.Name) and node.args[0].id == "spec_name":
                found_tc_ver = node.args[1].value
    assert found_tma_ver is not None and found_tma_ver >= 5
    assert found_tc_ver is not None and found_tc_ver >= 2


def test_vocab_summary_evict_first_ast_contracts():
    """Verify all three Stage-1 kernels stream weights with L2::evict_first while keeping x cached."""
    tree = ast.parse(_VS_PATH.read_text(encoding="utf-8"))

    # 1. TensorCoreVocabSummarySmallMKernel: hoisted policy, v8 noalloc evict_first + v4 l2_hint fallback, x cached
    small_kernel = _find_method(
        _find_class(tree, "TensorCoreVocabSummarySmallMKernel"), "kernel"
    )
    small_calls = _call_names(small_kernel)
    assert "ld_global_nc_noalloc_evict_first_v8_b32" in small_calls
    assert "ld_global_nc_l2_hint_v4_u32" in small_calls
    assert "create_l2_evict_first_policy" in small_calls
    assert "ld_global_nc_v4_u32" in small_calls  # activation x loads remain cached
    for loop in [n for n in ast.walk(small_kernel) if isinstance(n, ast.For)]:
        assert "create_l2_evict_first_policy" not in _call_names(loop), (
            "create_l2_evict_first_policy() must be hoisted outside loops in SmallM"
        )

    # 2. TensorCoreVocabSummaryLargeMKernel: hoisted policy gated on grid_y > 1, L1 preserved (l2_hint_v4)
    large_kernel = _find_method(
        _find_class(tree, "TensorCoreVocabSummaryLargeMKernel"), "kernel"
    )
    large_calls = _call_names(large_kernel)
    assert "create_l2_evict_first_policy" in large_calls
    assert "create_l2_evict_normal_policy" in large_calls
    assert "ld_global_nc_l2_hint_v4_u32" in large_calls
    assert "ld_global_nc_v4_u32" in large_calls  # activation x loads remain cached
    for loop in [n for n in ast.walk(large_kernel) if isinstance(n, ast.For)]:
        loop_calls = _call_names(loop)
        assert "create_l2_evict_first_policy" not in loop_calls
        assert "create_l2_evict_normal_policy" not in loop_calls

    # 3. TmaVocabSummaryLargeMKernel: hoisted b_policy gated on grid_m > 1, tma_atom_B hinted, tma_atom_A unhinted
    tma_kernel = _find_method(
        _find_class(tree, "TmaVocabSummaryLargeMKernel"), "kernel"
    )
    tma_calls = _call_names(tma_kernel)
    assert "create_l2_evict_first_policy" in tma_calls
    assert "create_l2_evict_normal_policy" in tma_calls
    for loop in [n for n in ast.walk(tma_kernel) if isinstance(n, ast.For)]:
        loop_calls = _call_names(loop)
        assert "create_l2_evict_first_policy" not in loop_calls
        assert "create_l2_evict_normal_policy" not in loop_calls

    tma_copies: list[tuple[str, str | None]] = []
    for n in ast.walk(tma_kernel):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "copy"
            and n.args
            and isinstance(n.args[0], ast.Name)
            and n.args[0].id in {"tma_atom_A", "tma_atom_B"}
        ):
            pol = None
            for kw in n.keywords:
                if kw.arg == "cache_policy" and isinstance(kw.value, ast.Name):
                    pol = kw.value.id
            tma_copies.append((n.args[0].id, pol))
    assert tma_copies == [("tma_atom_A", None), ("tma_atom_B", "b_policy")]


def _dump_cubin_sass(cache_dir: Path, tmp_path: Path, cuobjdump: str) -> list[str]:
    obj_files = sorted(cache_dir.rglob("*.o"))
    assert obj_files, f"expected compiled .o artifacts in {cache_dir}"
    lines: list[str] = []
    for ob in obj_files:
        for idx, cubin in enumerate(_extract_em_cuda_cubins(ob)):
            cb = tmp_path / f"{ob.stem}_{idx}.cubin"
            cb.write_bytes(cubin)
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", str(cb)], text=True
            )
            lines.extend(ln.strip() for ln in sass.splitlines())
    return lines


def test_vocab_summary_sass_emits_evict_first_policies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Compiled sm_12x cubins must emit evict-first loads on weights and preserve normal caching on x."""
    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    from b12x._lib.compiler import clear_compile_cache
    from b12x.gemm.bf16_gemv._vocab_summary import (
        _compile_vocab_summary_stage1,
        _compile_vocab_summary_stage1_tma,
    )

    # 1. SmallM K=4096 aligned-32: 256-bit LDG.E.256 with .EF (L1::no_allocate.L2::evict_first)
    d1 = tmp_path / "c_sm_v8"
    (tmp_path / "c_sm_v8_cb").mkdir()
    d1.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d1))
    clear_compile_cache()
    try:
        _compile_vocab_summary_stage1(
            0, 8, 1024, 4096, False, False, False, False, False, False, "bfloat16", True
        )
        sass1 = _dump_cubin_sass(d1, tmp_path / "c_sm_v8_cb", cuobjdump)
        ldg256_ef = [
            ln for ln in sass1 if "LDG.E" in ln and "256" in ln and ".EF" in ln
        ]
        assert ldg256_ef, (
            "expected 256-bit evict-first LDG.E.256.*.EF weight loads in SmallM SASS"
        )
    finally:
        clear_compile_cache()

    # 2. SmallM K=3104 (chunk_k=32) + TcLargeM K=3104: LDG.E.128 with non-URZ desc[UR*]
    for tag, bucket in (("sm_k32", 8), ("lm_k32", 64)):
        d2 = tmp_path / f"c_{tag}"
        d2.mkdir()
        cb_dir = tmp_path / f"c_{tag}_cb"
        cb_dir.mkdir()
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d2))
        clear_compile_cache()
        try:
            _compile_vocab_summary_stage1(
                0,
                bucket,
                1024,
                3104,
                False,
                False,
                False,
                False,
                False,
                False,
                "bfloat16",
                False,
            )
            sass2 = _dump_cubin_sass(d2, cb_dir, cuobjdump)
            descs = {
                m.group(1)
                for ln in sass2
                if "LDG.E.128" in ln
                for m in [re.search(r"desc\[(UR\d+)\]", ln)]
                if m
            }
            assert len(descs) >= 2, (
                f"expected >= 2 distinct LDG.E.128 cache descriptors (cached x vs hinted weights) in {tag} SASS, got {sorted(descs)}"
            )
        finally:
            clear_compile_cache()

    # 3. TmaLargeM K=4096: UTMALDG for A stays desc[URZ], UTMALDG for B uses non-URZ desc[UR*]
    d3 = tmp_path / "c_tma"
    d3.mkdir()
    cb_dir3 = tmp_path / "c_tma_cb"
    cb_dir3.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(d3))
    clear_compile_cache()
    try:
        _compile_vocab_summary_stage1_tma(
            0, 64, 1024, 4096, False, False, False, False, False, False, "bfloat16"
        )
        sass3 = _dump_cubin_sass(d3, cb_dir3, cuobjdump)
        utmaldg = [ln for ln in sass3 if "UTMALDG" in ln]
        urz = [ln for ln in utmaldg if "desc[URZ]" in ln]
        non_urz = [ln for ln in utmaldg if re.search(r"desc\[UR\d+\]", ln)]
        assert urz, (
            f"expected unhinted desc[URZ] TMA load for activation A, got {utmaldg}"
        )
        assert non_urz, (
            f"expected hinted desc[UR*] TMA load for weight B, got {utmaldg}"
        )
    finally:
        clear_compile_cache()


def _ref_vocab_summary(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = x.to(torch.float64) @ w.to(torch.float64).T
    lse = torch.logsumexp(logits, dim=-1).to(torch.float32)
    argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    return lse, argmax


@pytest.mark.parametrize(
    ("name", "m", "n", "k", "align16_only", "sm_limit"),
    [
        ("smallm_m1_k4096_v8", 1, 2048, 4096, False, None),
        ("smallm_m1_k4096_40sm", 1, 2048, 4096, False, 40),
        ("smallm_m8_k4096_v8", 8, 2048, 4096, False, None),
        ("smallm_m32_k4096_v8", 32, 2048, 4096, False, None),
        ("smallm_m8_k4096_align16_fallback", 8, 2048, 4096, True, None),
        ("smallm_m8_k3104_chunk32", 8, 2048, 3104, False, None),
        ("tma_m64_gridm1", 64, 2048, 4096, False, None),
        ("tma_m128_gridm1", 128, 2048, 4096, False, None),
        ("tma_m256_gridm2", 256, 2048, 4096, False, None),
        ("tc_largem_m64_gridm1", 64, 2048, 3104, False, None),
        ("tc_largem_m256_gridm2", 256, 2048, 3104, False, None),
    ],
)
def test_vocab_summary_evict_first_gpu_parity_and_cudagraph(
    name: str,
    m: int,
    n: int,
    k: int,
    align16_only: bool,
    sm_limit: int | None,
):
    """Numerical parity vs FP64 reference, 16B-only alignment safety, 40-SM, and CUDAGraph replay."""
    require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.gemm.bf16_gemv import (
        allocate_vocab_summary_outputs,
        bf16_gemv_vocab_summary,
    )

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_limit is not None and sm_count < sm_limit:
        pytest.skip(f"device has fewer than {sm_limit} SMs")

    dev = torch.device("cuda:0")
    torch.manual_seed(77)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=dev) * 0.15
    if align16_only:
        raw = torch.randn(n * k + 8, dtype=torch.bfloat16, device=dev) * 0.15
        w = raw[8:].view(n, k)
        assert w.data_ptr() % 16 == 0 and w.data_ptr() % 32 == 16
    else:
        w = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.15
        assert w.data_ptr() % 32 == 0

    ref_lse, ref_arg = _ref_vocab_summary(x, w)

    ctx = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with ctx:
        buf_eager = allocate_vocab_summary_outputs(m, n, device=dev)
        buf_eager.global_lse.fill_(float("nan"))
        res_eager = bf16_gemv_vocab_summary(x, w, buffers=buf_eager)
        torch.cuda.synchronize()
        assert torch.isfinite(res_eager.global_lse).all()
        torch.testing.assert_close(res_eager.global_lse, ref_lse, rtol=1e-2, atol=1e-2)
        assert torch.equal(res_eager.argmax_id, ref_arg)

        # CUDAGraph capture + replay
        buf_graph = allocate_vocab_summary_outputs(m, n, device=dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res_graph = bf16_gemv_vocab_summary(x, w, buffers=buf_graph)
        buf_graph.global_lse.fill_(float("nan"))
        buf_graph.argmax_id.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(res_graph.global_lse, res_eager.global_lse)
        assert torch.equal(res_graph.argmax_id, res_eager.argmax_id)
