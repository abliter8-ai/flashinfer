# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for streaming L2 evict-first weight and scale loads in situ_moe."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import re
import shutil
import subprocess
import textwrap

import pytest

pytest.importorskip("cutlass")

from b12x._lib.source_dependencies import callable_sources, source_dependencies  # noqa: E402
from b12x.moe.situ_moe import _decode_mxfp8 as dm  # noqa: E402
from b12x.moe.situ_moe import _decode_nvfp4 as dn  # noqa: E402
from b12x.moe.situ_moe import _math as sm  # noqa: E402
from b12x.moe.situ_moe import _prefill as pf  # noqa: E402

_PACKAGE_ROOT = Path(sm.__file__).resolve().parents[2]
_PTXAS_MIN_VERSION = (12, 9)


def _parse_object_ast(obj) -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(obj)))


def _parse_module_ast(module) -> ast.Module:
    return ast.parse(Path(module.__file__).read_text())


def _inline_asm_calls(tree: ast.AST) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "inline_asm"
    ]


def _extract_ptx_template(obj) -> tuple[str, str, bool]:
    tree = _parse_object_ast(obj)
    calls = _inline_asm_calls(tree)
    assert len(calls) == 1
    call = calls[0]
    ptx = ast.literal_eval(call.args[2])
    constraints = ast.literal_eval(call.args[3])
    kw_nodes = {k.arg: k.value for k in call.keywords if k.arg is not None}
    has_side_effects = bool(ast.literal_eval(kw_nodes["has_side_effects"]))
    return ptx, constraints, has_side_effects


def _method_node(cls, name: str) -> ast.FunctionDef:
    tree = _parse_object_ast(cls)
    cls_node = tree.body[0]
    assert isinstance(cls_node, ast.ClassDef)
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
    raise AssertionError(f"{cls.__name__}.{name} not found")


def _calls_by_name(node: ast.AST, func_name: str) -> list[ast.Call]:
    found: list[ast.Call] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and (
            (isinstance(sub.func, ast.Name) and sub.func.id == func_name)
            or (isinstance(sub.func, ast.Attribute) and sub.func.attr == func_name)
        ):
            found.append(sub)
    return found


def _called_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


@pytest.mark.parametrize(
    ("helper", "expected_ptx"),
    [
        (
            sm.create_l2_evict_first_policy,
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        ),
        (
            sm.create_l2_evict_normal_policy,
            "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
        ),
    ],
)
def test_l2_policy_helpers_ptx_and_side_effects(helper, expected_ptx: str) -> None:
    ptx, constraints, has_side_effects = _extract_ptx_template(helper)
    assert ptx == expected_ptx
    assert constraints == "=l"
    assert has_side_effects is False


@pytest.mark.parametrize(
    ("helper", "expected_ptx", "expected_constraints"),
    [
        (
            sm.ld_global_nc_l2evict_u8,
            "ld.global.nc.L2::cache_hint.u8 $0, [$1], $2;",
            "=r,l,l",
        ),
        (
            sm.ld_global_nc_l2evict_u16_zext_u32,
            "ld.global.nc.L2::cache_hint.u16 $0, [$1], $2;",
            "=r,l,l",
        ),
        (
            sm.ld_global_nc_l2evict_u32,
            "ld.global.nc.L2::cache_hint.u32 $0, [$1], $2;",
            "=r,l,l",
        ),
        (
            sm.ld_global_nc_l2evict_v2_u32,
            "ld.global.nc.L2::cache_hint.v2.u32 {$0, $1}, [$2], $3;",
            "=r,=r,l,l",
        ),
        (
            sm.ld_global_nc_l2evict_v4_u32,
            "ld.global.nc.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
            "=r,=r,=r,=r,l,l",
        ),
        (
            sm.ld_global_nc_noalloc_l2evict_v4_u32,
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
            "=r,=r,=r,=r,l,l",
        ),
    ],
)
def test_streaming_load_helpers_have_exact_ptx_and_side_effects(
    helper, expected_ptx: str, expected_constraints: str
) -> None:
    ptx, constraints, has_side_effects = _extract_ptx_template(helper)
    assert ptx == expected_ptx
    assert constraints == expected_constraints
    # All bounds- and PDL-guarded global loads must keep has_side_effects=True so
    # MLIR/LLVM cannot hoist them past guards or griddepcontrol.wait.
    assert has_side_effects is True


def test_updated_situ_moe_kernels_hoist_policy_and_gate_multichunk_decode() -> None:
    decode_kernels = (
        dm.SituDecodeFC1MXFP8Kernel,
        dm.SituDecodeFC2MXFP8Kernel,
        dn.SituDecodeFC1NVFP4Kernel,
        dn.SituDecodeFC2NVFP4Kernel,
    )
    for cls, policy_fn_name in (
        *((k, "create_l2_evict_first_policy") for k in decode_kernels),
        (pf.SituPrefillNVFP4Kernel, "_create_pure_l2_evict_first_policy"),
    ):
        kernel_fn = _method_node(cls, "kernel")
        top_level_calls = [
            call
            for stmt in kernel_fn.body
            if not isinstance(stmt, (ast.For, ast.While, ast.If))
            for call in _calls_by_name(stmt, policy_fn_name)
        ]
        all_calls = _calls_by_name(kernel_fn, policy_fn_name)
        assert len(top_level_calls) == 1, (
            f"{cls.__name__} must hoist policy at CTA entry"
        )
        assert len(all_calls) == 1, (
            f"{cls.__name__} must synthesize policy once per CTA"
        )

    # All 4 decode kernels select evict_normal when count > token_chunk (outside loops).
    for cls in decode_kernels:
        kernel_fn = _method_node(cls, "kernel")
        normal_calls = _calls_by_name(kernel_fn, "create_l2_evict_normal_policy")
        assert len(normal_calls) == 1, (
            f"{cls.__name__} must gate multi-chunk decode with create_l2_evict_normal_policy"
        )
        for node in ast.walk(kernel_fn):
            if isinstance(node, (ast.For, ast.While)):
                assert _calls_by_name(node, "create_l2_evict_normal_policy") == []
                assert _calls_by_name(node, "create_l2_evict_first_policy") == []

    # Inner helpers consume the CTA-hoisted policy instead of synthesizing their own.
    for helper in (
        dm._accum_mxfp8_v4_chunk,
        sm.expand_csf_slab_to_smem,
        sm.load_dense_slab_to_smem,
    ):
        tree = _parse_object_ast(helper)
        assert _calls_by_name(tree, "create_l2_evict_first_policy") == []
        assert _calls_by_name(tree, "create_l2_evict_normal_policy") == []
        assert "l2_policy" in inspect.signature(helper).parameters


def test_decode_and_csf_loads_route_through_evict_first_while_reused_loads_stay_cached() -> (
    None
):
    plain_nc_names = {
        "ld_global_nc_u8",
        "ld_global_nc_u16_zext_u32",
        "ld_global_nc_u32",
        "ld_global_nc_v2_u32",
        "ld_global_nc_v4_u32",
    }
    for mod in (sm, dm, dn):
        called = _called_names(_parse_module_ast(mod))
        assert plain_nc_names.isdisjoint(called), (
            f"{mod.__name__} still calls unhinted read-only loads: "
            f"{sorted(plain_nc_names & called)}"
        )

    # Decode MXFP8: L1-cached L2::cache_hint on weights & UE8M0 scales; activations coherent.
    dm_called = _called_names(_parse_module_ast(dm))
    assert {
        "ld_global_nc_l2evict_v4_u32",
        "ld_global_nc_l2evict_u32",
        "ld_global_nc_l2evict_u16_zext_u32",
    } <= dm_called
    assert {"ld_global_v4_u32", "ld_global_u8"} <= dm_called

    # Decode NVFP4: L1-cached L2::cache_hint on weights & CSF/dense slab decode; activations coherent.
    dn_called = _called_names(_parse_module_ast(dn))
    assert {
        "ld_global_nc_l2evict_v2_u32",
        "expand_csf_slab_to_smem",
        "load_dense_slab_to_smem",
    } <= dn_called
    assert {"ld_global_v2_u32", "ld_global_u8"} <= dn_called

    # Prefill NVFP4: L2::evict_first on CSF prologue, L1::no_allocate.L2::evict_first on weights;
    # dense K-loop-reused sfb rows and coherent activation loads stay L2-cached.
    pf_nv_called = _called_names(_parse_object_ast(pf.SituPrefillNVFP4Kernel))
    assert {
        "ld_global_nc_l2evict_u8",
        "ld_global_nc_l2evict_u32",
        "ld_global_nc_noalloc_l2evict_v4_u32",
        "ld_global_nc_u32",
        "ld_global_v4_u32",
        "ld_global_u32",
    } <= pf_nv_called
    assert "ld_global_nc_u8" not in pf_nv_called

    # Prefill MXFP8 remains on L2-cached sfb rows and L2::evict_first weight loads.
    pf_mx_called = _called_names(_parse_object_ast(pf.SituPrefillMXFP8Kernel))
    assert {
        "ld_global_nc_l2evict_v4_u32",
        "ld_global_nc_u32",
        "ld_global_nc_u16_zext_u32",
        "ld_global_v4_u32",
    } <= pf_mx_called


def test_source_dependencies_closure_covers_all_situ_moe_kernels() -> None:
    deps = source_dependencies(_PACKAGE_ROOT)
    expected_modules = [
        (dm.SituDecodeFC1MXFP8Kernel, "b12x.moe.situ_moe._decode_mxfp8"),
        (dm.SituDecodeFC2MXFP8Kernel, "b12x.moe.situ_moe._decode_mxfp8"),
        (dn.SituDecodeFC1NVFP4Kernel, "b12x.moe.situ_moe._decode_nvfp4"),
        (dn.SituDecodeFC2NVFP4Kernel, "b12x.moe.situ_moe._decode_nvfp4"),
        (pf.SituPrefillNVFP4Kernel, "b12x.moe.situ_moe._prefill"),
        (pf.SituPrefillMXFP8Kernel, "b12x.moe.situ_moe._prefill"),
    ]
    for cls, own_mod in expected_modules:
        mod_name, mod_path = callable_sources(cls, _PACKAGE_ROOT)[0]
        closure = {m for m, _ in deps.closure(mod_name, mod_path)}
        assert own_mod in closure
        assert "b12x.moe.situ_moe._math" in closure

    # Pure-Python tuning contract must remain isolated from kernel implementation modules.
    tuning_closure = {
        m
        for m, _ in deps.closure(
            "b12x.moe.situ_moe._tuning",
            _PACKAGE_ROOT / "moe" / "situ_moe" / "_tuning.py",
        )
    }
    for kernel_mod in (
        "b12x.moe.situ_moe._math",
        "b12x.moe.situ_moe._decode_mxfp8",
        "b12x.moe.situ_moe._decode_nvfp4",
        "b12x.moe.situ_moe._prefill",
    ):
        assert kernel_mod not in tuning_closure


def _ptxas_version(path: str) -> tuple[int, int]:
    text = subprocess.run(
        [path, "--version"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"release (\d+)\.(\d+)", text)
    return (int(match[1]), int(match[2])) if match else (0, 0)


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
def test_streaming_ptx_templates_assemble_cleanly_for_sm12x(
    tmp_path: Path, arch: str
) -> None:
    ptxas = _find_ptxas()
    if ptxas is None:
        pytest.skip("ptxas >= 12.9 not available in CPU environment")

    ef_ptx, _, _ = _extract_ptx_template(sm.create_l2_evict_first_policy)
    en_ptx, _, _ = _extract_ptx_template(sm.create_l2_evict_normal_policy)
    u8_l2, _, _ = _extract_ptx_template(sm.ld_global_nc_l2evict_u8)
    u16_l2, _, _ = _extract_ptx_template(sm.ld_global_nc_l2evict_u16_zext_u32)
    u32_l2, _, _ = _extract_ptx_template(sm.ld_global_nc_l2evict_u32)
    v2_l2, _, _ = _extract_ptx_template(sm.ld_global_nc_l2evict_v2_u32)
    v4_l2, _, _ = _extract_ptx_template(sm.ld_global_nc_l2evict_v4_u32)
    v4_na, _, _ = _extract_ptx_template(sm.ld_global_nc_noalloc_l2evict_v4_u32)

    insns = [
        ef_ptx.replace("$0", "%rd2"),
        en_ptx.replace("$0", "%rd3"),
        u8_l2.replace("$0", "%r0").replace("$1", "%rd0").replace("$2", "%rd2"),
        u16_l2.replace("$0", "%r1").replace("$1", "%rd0+2").replace("$2", "%rd3"),
        u32_l2.replace("$0", "%r2").replace("$1", "%rd0+4").replace("$2", "%rd2"),
        v2_l2.replace("$0", "%r3")
        .replace("$1", "%r4")
        .replace("$2", "%rd0+8")
        .replace("$3", "%rd3"),
        v4_l2.replace("$0", "%r5")
        .replace("$1", "%r6")
        .replace("$2", "%r7")
        .replace("$3", "%r8")
        .replace("$4", "%rd0+16")
        .replace("$5", "%rd2"),
        v4_na.replace("$0", "%r9")
        .replace("$1", "%r10")
        .replace("$2", "%r11")
        .replace("$3", "%r12")
        .replace("$4", "%rd0+32")
        .replace("$5", "%rd2"),
    ]
    body = "\n    ".join(insns)
    ptx_file = tmp_path / f"situ_moe_evict_{arch}.ptx"
    cubin_file = tmp_path / f"situ_moe_evict_{arch}.cubin"
    ptx_file.write_text(
        f"""
.version 8.8
.target {arch}
.address_size 64
.visible .entry situ_moe_evict_smoke(.param .u64 src, .param .u64 dst) {{
    .reg .b64 %rd<4>;
    .reg .b32 %r<13>;
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst];
    {body}
    add.u32 %r0, %r0, %r1;
    add.u32 %r0, %r0, %r2;
    add.u32 %r0, %r0, %r3;
    add.u32 %r0, %r0, %r4;
    add.u32 %r0, %r0, %r5;
    add.u32 %r0, %r0, %r6;
    add.u32 %r0, %r0, %r7;
    add.u32 %r0, %r0, %r8;
    add.u32 %r0, %r0, %r9;
    add.u32 %r0, %r0, %r10;
    add.u32 %r0, %r0, %r11;
    add.u32 %r0, %r0, %r12;
    st.global.u32 [%rd1], %r0;
    ret;
}}
"""
    )
    res = subprocess.run(
        [ptxas, f"-arch={arch}", str(ptx_file), "-o", str(cubin_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"ptxas failed for {arch}: {res.stderr}"
