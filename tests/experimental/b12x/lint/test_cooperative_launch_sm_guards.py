# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static AST lint: enforce per-launcher SM co-residency guards on b12x cooperative launches.

Every ``cooperative=True`` kernel launch in ``flashinfer/experimental/b12x`` must
be guarded by an active SM co-residency check (and capture metadata scope where
applicable) inside each host launcher function that dispatches it—not merely
anywhere in the same file, and never satisfied by uncalled guard helper
definitions.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_helpers import call_attr_name

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "flashinfer/experimental/b12x"

_GUARD_NAMES = frozenset(
    {
        "require_min_compute_sms",
        "capture_kernel_sm_scope",
        "streamk_launch_sm_scope",
        "require_dynamic_min_compute_sms",
    }
)

# Maps each (module_relpath, enclosing_qualname) containing a cooperative=True
# launch to the host launcher function(s) (launcher_relpath, launcher_qualname)
# responsible for enforcing the SM guard before dispatch.
_COOPERATIVE_SITE_LAUNCHERS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("_lib/dense_gemm/_prefill_128x256.py", "Prefill128x256Mxfp8Kernel.__call__"): (
        ("_lib/dense_gemm/compile.py", "_get_compiled_dense_gemm"),
    ),
    (
        "_lib/dense_gemm/_prefill_128x256.py",
        "Prefill128x256SwiGLUQuantKernel.__call__",
    ): (("_lib/dense_gemm/compile.py", "_get_compiled_prefill_128x256_swiglu_quant"),),
    ("moe/_shared/kernels/dynamic/kernel.py", "MoEDynamicKernelBackend.__call__"): (
        ("moe/fused_moe/_impl.py", "_launch_dynamic_flat"),
    ),
    ("moe/_shared/kernels/w4a16/kernel/fused.py", "W4A16FusedMoeKernel.__call__"): (
        (
            "moe/_shared/kernels/w4a16/kernel/fused_launch.py",
            "_w4a16_fused_moe_launch_flat",
        ),
    ),
    (
        "moe/_shared/kernels/w4a16/mixed_trellis.py",
        "W4A16MixedTrellisKernel.__call__",
    ): (("moe/_shared/kernels/w4a16/mixed_trellis.py", "run_bound_mixed_trellis"),),
    (
        "moe/_shared/kernels/w4a16/mixed_trellis.py",
        "W4A16MixedTrellis3Kernel.__call__",
    ): (("moe/_shared/kernels/w4a16/mixed_trellis.py", "run_bound_mixed_trellis3"),),
    (
        "moe/_shared/kernels/w4a16/mixed_trellis.py",
        "W4A16MixedTrellis4Kernel.__call__",
    ): (("moe/_shared/kernels/w4a16/mixed_trellis.py", "run_bound_mixed_trellis4"),),
    ("moe/fused_moe/_impl.py", "_launch_compact_micro_flat"): (
        ("moe/_shared/kernels/micro/kernel.py", "MoEMicroKernelBackend.launch"),
    ),
}


def _top_level_and_class_functions(
    tree: ast.Module,
) -> dict[str, ast.FunctionDef]:
    funcs: dict[str, ast.FunctionDef] = {}
    for item in tree.body:
        if isinstance(item, ast.FunctionDef):
            funcs[item.name] = item
        elif isinstance(item, ast.ClassDef):
            for member in item.body:
                if isinstance(member, ast.FunctionDef):
                    funcs[f"{item.name}.{member.name}"] = member
    return funcs


def _imported_symbols(tree: ast.Module) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                mapping[local] = alias.name
    return mapping


def _called_names(node: ast.AST, import_map: dict[str, str]) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        cname = call_attr_name(sub)
        if cname is None:
            continue
        names.add(cname)
        orig = import_map.get(cname)
        if orig is not None:
            names.add(orig)
    return names


def _find_cooperative_true_sites(
    tree: ast.Module,
) -> list[tuple[str, list[int]]]:
    """Return ``(enclosing_qualname, sorted_linenos)`` for every ``cooperative=True`` call."""
    sites: list[tuple[str, list[int]]] = []
    for qualname, fn in _top_level_and_class_functions(tree).items():
        lines: list[int] = []
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Call):
                continue
            for kw in sub.keywords:
                if (
                    kw.arg == "cooperative"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    lines.append(sub.lineno)
        if lines:
            sites.append((qualname, sorted(lines)))
    return sites


def _function_calls_guard(
    tree: ast.Module,
    qualname: str,
    *,
    import_map: dict[str, str],
) -> bool:
    """Return True if ``qualname`` directly or transitively (via local helpers) calls a SM guard.

    Guard helper definitions themselves (functions whose bare name is in
    ``_GUARD_NAMES``) do not satisfy the check as callers.
    """
    funcs = _top_level_and_class_functions(tree)
    target = funcs.get(qualname)
    if target is None:
        return False
    bare_name = qualname.rsplit(".", 1)[-1]
    if bare_name in _GUARD_NAMES:
        return False

    # Build local call graph over top-level and class methods in the module.
    by_short_name: dict[str, list[str]] = {}
    for qname in funcs:
        short = qname.rsplit(".", 1)[-1]
        by_short_name.setdefault(short, []).append(qname)

    visited: set[str] = {qualname}
    stack: list[str] = [qualname]
    while stack:
        current = stack.pop()
        called = _called_names(funcs[current], import_map)
        if called & _GUARD_NAMES:
            return True
        for callee in called:
            for candidate_qname in by_short_name.get(callee, ()):
                if candidate_qname in visited:
                    continue
                visited.add(candidate_qname)
                stack.append(candidate_qname)
    return False


def scan_sources_for_cooperative_launch_sm_guard_violations(
    sources: dict[str, str],
    *,
    launcher_map: dict[tuple[str, str], tuple[tuple[str, str], ...]] | None = None,
) -> tuple[int, list[str]]:
    """Scan Python sources for ``cooperative=True`` launches missing per-launcher SM guards."""
    site_launchers = (
        _COOPERATIVE_SITE_LAUNCHERS if launcher_map is None else launcher_map
    )
    parsed: dict[str, ast.Module] = {
        rel: ast.parse(src, filename=rel) for rel, src in sources.items()
    }
    import_maps: dict[str, dict[str, str]] = {
        rel: _imported_symbols(tree) for rel, tree in parsed.items()
    }

    discovered = 0
    violations: list[str] = []
    for rel in sorted(parsed):
        tree = parsed[rel]
        for qualname, lines in _find_cooperative_true_sites(tree):
            discovered += len(lines)
            targets = site_launchers.get((rel, qualname), ((rel, qualname),))
            for launcher_rel, launcher_qualname in targets:
                launcher_tree = parsed.get(launcher_rel)
                if launcher_tree is None:
                    violations.append(
                        f"{rel}:{qualname}:{lines} -> missing launcher module {launcher_rel}"
                    )
                    continue
                if not _function_calls_guard(
                    launcher_tree,
                    launcher_qualname,
                    import_map=import_maps[launcher_rel],
                ):
                    violations.append(
                        f"{rel}:{qualname}:{lines} -> launcher "
                        f"{launcher_rel}:{launcher_qualname} does not call a SM guard"
                    )
    return discovered, violations


def test_b12x_all_cooperative_true_launches_have_sm_guards() -> None:
    """Every cooperative=True launch in b12x must be guarded in its host launcher function."""
    sources: dict[str, str] = {}
    for py_path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(EXP).as_posix()
        sources[rel] = py_path.read_text(encoding="utf-8")

    discovered, violations = scan_sources_for_cooperative_launch_sm_guard_violations(
        sources
    )
    assert discovered >= 7, (
        f"expected >= 7 cooperative=True sites in b12x, found {discovered}"
    )
    assert not violations, (
        "Unprotected cooperative=True launch site(s) in b12x:\n  "
        + "\n  ".join(violations)
    )


def test_cooperative_launch_sm_guard_scanner_catches_per_launcher_regressions() -> None:
    """Dropping a guard from one sibling launcher or defining an uncalled helper must fail."""
    # 1. Sibling launcher in the same file has a guard, but the second launcher omits it.
    _, violations = scan_sources_for_cooperative_launch_sm_guard_violations(
        {
            "trellis.py": (
                "class K1:\n"
                "    def __call__(self):\n"
                "        self.k().launch(cooperative=True)\n"
                "class K2:\n"
                "    def __call__(self):\n"
                "        self.k().launch(cooperative=True)\n"
                "def run_k1():\n"
                "    with capture_kernel_sm_scope(1):\n"
                "        pass\n"
                "def run_k2():\n"
                "    pass\n"
            )
        },
        launcher_map={
            ("trellis.py", "K1.__call__"): (("trellis.py", "run_k1"),),
            ("trellis.py", "K2.__call__"): (("trellis.py", "run_k2"),),
        },
    )
    assert len(violations) == 1
    assert "trellis.py:run_k2" in violations[0]

    # 2. A guard helper definition in the same file does not satisfy an unguarded launcher.
    _, violations = scan_sources_for_cooperative_launch_sm_guard_violations(
        {
            "kernel.py": (
                "def streamk_launch_sm_scope(n):\n"
                "    return capture_kernel_sm_scope(n)\n"
                "class Kernel:\n"
                "    def __call__(self):\n"
                "        self.k().launch(cooperative=True)\n"
            )
        },
        launcher_map={},
    )
    assert len(violations) == 1
    assert "kernel.py:Kernel.__call__" in violations[0]

    # 3. Calling a guard transitively through a local shared helper satisfies the check.
    discovered, violations = scan_sources_for_cooperative_launch_sm_guard_violations(
        {
            "trellis.py": (
                "def _shared_scope(n):\n"
                "    return capture_kernel_sm_scope(n)\n"
                "class K1:\n"
                "    def __call__(self):\n"
                "        self.k().launch(cooperative=True)\n"
                "class K2:\n"
                "    def __call__(self):\n"
                "        self.k().launch(cooperative=True)\n"
                "def run_k1():\n"
                "    with _shared_scope(1):\n"
                "        pass\n"
                "def run_k2():\n"
                "    with _shared_scope(1):\n"
                "        pass\n"
            )
        },
        launcher_map={
            ("trellis.py", "K1.__call__"): (("trellis.py", "run_k1"),),
            ("trellis.py", "K2.__call__"): (("trellis.py", "run_k2"),),
        },
    )
    assert discovered == 2
    assert violations == []
