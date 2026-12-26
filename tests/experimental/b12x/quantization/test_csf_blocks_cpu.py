"""Host-only unit tests for CSF block L2 evict-first compressed scale loads."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from b12x._lib.compiler import _PACKAGE_ROOT
from b12x._lib.quant import csf_blocks
from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x._lib.quant.nvfp4_csf import _Pair
from b12x._lib.source_dependencies import callable_sources, source_dependencies

_CSF_BLOCKS_PATH = Path(csf_blocks.__file__).resolve()
_PTXAS_MIN_VERSION = (12, 9)
_PTXAS_RELEASE_RE = re.compile(r"release\s+(\d+)\.(\d+)")


def _parse_csf_blocks_ast() -> ast.Module:
    return ast.parse(_CSF_BLOCKS_PATH.read_text(), filename=str(_CSF_BLOCKS_PATH))


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name} not found in csf_blocks.py")


def _inline_asm_calls(fn: ast.FunctionDef) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "inline_asm"
    ]


def _kwarg_literal(call: ast.Call, name: str):
    for kw in call.keywords:
        if kw.arg == name:
            assert isinstance(kw.value, ast.Constant)
            return kw.value.value
    raise AssertionError(f"Missing keyword argument {name!r}")


def _ptxas_version(ptxas_path: str) -> tuple[int, int]:
    res = subprocess.run(
        [ptxas_path, "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    match = _PTXAS_RELEASE_RE.search(res.stdout + "\n" + res.stderr)
    if match is None:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _find_ptxas(min_version: tuple[int, int] = _PTXAS_MIN_VERSION) -> str | None:
    candidates: list[str | None] = []
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / "ptxas"))
    candidates.extend(
        [
            shutil.which("ptxas"),
            "/usr/local/cuda/bin/ptxas",
            "/usr/local/cuda-13.0/bin/ptxas",
            "/usr/local/cuda-13.2/bin/ptxas",
        ]
    )
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen or not os.access(candidate, os.X_OK):
            continue
        seen.add(candidate)
        try:
            version = _ptxas_version(candidate)
        except (OSError, subprocess.CalledProcessError):
            continue
        if version >= min_version:
            return candidate
    return None


def test_l2_evict_first_ptx_helpers_preserve_l1_and_guard_side_effects() -> None:
    tree = _parse_csf_blocks_ast()

    policy_fn = _find_function(tree, "_l2_evict_first_policy")
    policy_calls = _inline_asm_calls(policy_fn)
    assert len(policy_calls) == 1
    policy_asm = policy_calls[0].args[2]
    assert isinstance(policy_asm, ast.Constant)
    assert policy_asm.value == "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;"
    assert _kwarg_literal(policy_calls[0], "has_side_effects") is False

    expected_loads = {
        "_ld_global_nc_l2_evict_first_u8": (
            "ld.global.nc.L2::cache_hint.u8 $0, [$1], $2;",
            "=r,l,l",
        ),
        "_ld_global_nc_l2_evict_first_u16": (
            "ld.global.nc.L2::cache_hint.u16 $0, [$1], $2;",
            "=h,l,l",
        ),
        "_ld_global_nc_l2_evict_first_u32": (
            "ld.global.nc.L2::cache_hint.u32 $0, [$1], $2;",
            "=r,l,l",
        ),
        "_ld_global_nc_l2_evict_first_u64": (
            "ld.global.nc.L2::cache_hint.u64 $0, [$1], $2;",
            "=l,l,l",
        ),
    }
    for fn_name, (expected_asm, expected_constraints) in expected_loads.items():
        fn = _find_function(tree, fn_name)
        calls = _inline_asm_calls(fn)
        assert len(calls) == 1
        asm_node, constraint_node = calls[0].args[2], calls[0].args[3]
        assert isinstance(asm_node, ast.Constant)
        assert isinstance(constraint_node, ast.Constant)
        assert asm_node.value == expected_asm
        assert "L1::no_allocate" not in asm_node.value
        assert constraint_node.value == expected_constraints
        # Bounds- and alignment-guarded loads must keep has_side_effects=True so
        # MLIR/LLVM cannot hoist them past runtime guards.
        assert _kwarg_literal(calls[0], "has_side_effects") is True


def test_all_non_coherent_csf_loads_route_through_l2_evict_first_helpers() -> None:
    tree = _parse_csf_blocks_ast()
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for plain_nc in (
        "ld_global_nc_u8",
        "ld_global_nc_u16",
        "ld_global_nc_u32",
        "ld_global_nc_u64",
    ):
        assert plain_nc not in called_names
    for coherent_ld in (
        "ld_global_u8",
        "ld_global_u16",
        "ld_global_u32",
        "ld_global_u64",
    ):
        assert coherent_ld in called_names
    for hinted_ld in (
        "_ld_global_nc_l2_evict_first_u8",
        "_ld_global_nc_l2_evict_first_u16",
        "_ld_global_nc_l2_evict_first_u32",
        "_ld_global_nc_l2_evict_first_u64",
    ):
        assert hinted_ld in called_names


def test_compile_spec_version_and_consumer_source_closures() -> None:
    tree = _parse_csf_blocks_ast()
    prep_fn = _find_function(tree, "prepare_csf_block_metadata")
    versions = [
        node.args[1].value
        for node in ast.walk(prep_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_key"
        and len(node.args) >= 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "quant.csf_block_group_metadata"
        and isinstance(node.args[1], ast.Constant)
    ]
    assert versions == [5]

    deps = source_dependencies(_PACKAGE_ROOT)
    pair_geom = (256, 16, 4, 9, 256, 16, 8, 16, 1, 0, 1)
    pair_mod, pair_path = callable_sources(_Pair(pair_geom, pair_geom), _PACKAGE_ROOT)[
        0
    ]
    pair_closure = {m for m, _ in deps.closure(pair_mod, pair_path)}
    assert "b12x._lib.quant.csf_blocks" in pair_closure

    inline_geom = (256, 16, 4, 9, 256, 16, 8, 8, 1, 3, 1)
    inline_reader = CsfInlineReader(inline_geom)
    inline_mod, inline_path = callable_sources(
        inline_reader.stage_compressed, _PACKAGE_ROOT
    )[0]
    inline_closure = {m for m, _ in deps.closure(inline_mod, inline_path)}
    assert "b12x._lib.quant.csf_blocks" in inline_closure


def test_find_ptxas_requires_cuda_12_9_or_newer(monkeypatch, tmp_path: Path) -> None:
    old_bin = tmp_path / "cuda-12.8" / "bin" / "ptxas"
    new_bin = tmp_path / "cuda-12.9" / "bin" / "ptxas"
    for path in (old_bin, new_bin):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)

    versions = {
        str(old_bin): "Cuda compilation tools, release 12.8, V12.8.93\n",
        str(new_bin): "Cuda compilation tools, release 12.9, V12.9.41\n",
    }

    def fake_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=versions[cmd[0]], stderr="")

    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda-12.8"))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: str(new_bin))
    monkeypatch.setattr(os, "access", lambda p, _m: str(p) in versions)
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert _find_ptxas() == str(new_bin)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert _find_ptxas() is None


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_l2_evict_first_ptx_assembles_cleanly_for_sm12x(
    tmp_path: Path, arch: str
) -> None:
    ptxas = _find_ptxas()
    if ptxas is None:
        pytest.skip("ptxas >= 12.9 not available in CPU environment")
    ptx_file = tmp_path / f"csf_l2_evict_first_{arch}.ptx"
    ptx_file.write_text(
        f"""
.version 8.8
.target {arch}
.address_size 64
.visible .entry csf_l2_evict_first_smoke(.param .u64 src, .param .u64 dst) {{
    .reg .b64 %rd<5>;
    .reg .b32 %r<4>;
    .reg .b16 %rs<2>;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    createpolicy.fractional.L2::evict_first.b64 %rd4, 1.0;
    ld.global.nc.L2::cache_hint.u8 %r1, [%rd1], %rd4;
    ld.global.nc.L2::cache_hint.u16 %rs1, [%rd1+2], %rd4;
    ld.global.nc.L2::cache_hint.u32 %r2, [%rd1+4], %rd4;
    ld.global.nc.L2::cache_hint.u64 %rd3, [%rd1+8], %rd4;
    st.global.u32 [%rd2], %r1;
    st.global.u16 [%rd2+4], %rs1;
    st.global.u32 [%rd2+8], %r2;
    st.global.u64 [%rd2+16], %rd3;
    ret;
}}
"""
    )
    res = subprocess.run(
        [ptxas, f"-arch={arch}", str(ptx_file), "-o", str(tmp_path / f"{arch}.cubin")],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
