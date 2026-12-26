"""Source closure tests that require neither CUDA nor the b12x runtime."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import weakref


SOURCE = (
    Path(__file__).resolve().parents[4]
    / "flashinfer/experimental/b12x/_lib/source_dependencies.py"
)
spec = importlib.util.spec_from_file_location("source_dependencies", SOURCE)
dependencies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dependencies)


class SourceDependencyTests(unittest.TestCase):
    def setUp(self):
        dependencies.source_dependencies.cache_clear()
        self.addCleanup(dependencies.source_dependencies.cache_clear)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("__init__.py", "")

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def key(self, module="b12x.kernel"):
        resolver = dependencies.SourceDependencies(self.root)
        return resolver.fingerprint(((module, resolver.module_path(module)),))

    def test_transitive_edits_and_unrelated_files(self):
        self.write("kernel.py", "from .helper import run\n")
        self.write("helper.py", "from .leaf import VALUE\ndef run(): return VALUE\n")
        self.write("leaf.py", "VALUE = 1\n")
        before = self.key()
        self.write("README.md", "documentation")
        self.write("unrelated.py", "VALUE = 3\n")
        self.assertEqual(before, self.key())
        self.write("leaf.py", "VALUE = 2\n")
        self.assertNotEqual(before, self.key())

    def test_reexports_aliases_cycles_and_nested_imports(self):
        self.write("kernel.py", "from .helpers import run as alias\n")
        self.write("helpers/__init__.py", "from .implementation import run\n")
        self.write(
            "helpers/implementation.py",
            "def run():\n from .. import kernel\n from ..leaf import VALUE\n return VALUE\n",
        )
        self.write("leaf.py", "VALUE=1\n")
        before = self.key()
        self.write("leaf.py", "VALUE=2\n")
        self.assertNotEqual(before, self.key())

    def test_type_checking_only_import_is_excluded(self):
        self.write(
            "kernel.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n from .absent import Thing\n",
        )
        self.key()

    def test_runtime_branches_both_participate(self):
        self.write(
            "kernel.py",
            "if CHOICE:\n from .a import value\nelse:\n from .b import value\n",
        )
        self.write("a.py", "value=1\n")
        self.write("b.py", "value=2\n")
        before = self.key()
        self.write("b.py", "value=3\n")
        self.assertNotEqual(before, self.key())

    def test_missing_import_fails(self):
        self.write("kernel.py", "from .missing import value\n")
        with self.assertRaisesRegex(ValueError, "Cannot resolve"):
            self.key()

    def test_dynamic_imports_require_declared_targets(self):
        self.write("helper.py", "value=1\n")
        self.write(
            "kernel.py", "import importlib\nvalue=importlib.import_module(NAME)\n"
        )
        with self.assertRaisesRegex(ValueError, "__b12x_source_dependencies__"):
            self.key()
        self.write(
            "kernel.py",
            "import importlib\n__b12x_source_dependencies__ = ('b12x.helper',)\nvalue=importlib.import_module(NAME)\n",
        )
        before = self.key()
        self.write("helper.py", "value=2\n")
        self.assertNotEqual(before, self.key())

    def test_literal_dynamic_import(self):
        self.write(
            "kernel.py",
            "import importlib\nvalue=importlib.import_module('b12x.helper')\n",
        )
        self.write("helper.py", "value=1\n")
        before = self.key()
        self.write("helper.py", "value=2\n")
        self.assertNotEqual(before, self.key())

    def test_aliased_dynamic_import(self):
        self.write(
            "kernel.py",
            "def run():\n return load('b12x.helper')\nfrom importlib import import_module as load\n",
        )
        self.write("helper.py", "VALUE=1\n")
        before = self.key()
        self.write("helper.py", "VALUE=2\n")
        self.assertNotEqual(before, self.key())

    def test_package_computed_import_requires_declaration(self):
        self.write(
            "__init__.py", "import importlib\nvalue=importlib.import_module(NAME)\n"
        )
        self.write("kernel.py", "VALUE=1\n")
        with self.assertRaisesRegex(ValueError, "__b12x_source_dependencies__"):
            self.key()

    def test_checkout_and_alias_independence(self):
        self.write("kernel.py", "from .leaf import VALUE\n")
        self.write("leaf.py", "VALUE=1\n")
        before = self.key()
        self.assertEqual(before, self.key("flashinfer.experimental.b12x.kernel"))
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory)
            for path in self.root.rglob("*.py"):
                target = other / path.relative_to(self.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
            resolver = dependencies.SourceDependencies(other)
            self.assertEqual(
                before, resolver.fingerprint((("b12x.kernel", other / "kernel.py"),))
            )

    def test_memo_does_not_reread_files(self):
        self.write("kernel.py", "VALUE=1\n")
        resolver = dependencies.SourceDependencies(self.root)
        roots = (("b12x.kernel", self.root / "kernel.py"),)
        before = resolver.fingerprint(roots)
        (self.root / "kernel.py").unlink()
        self.assertEqual(before, resolver.fingerprint(roots))

    def load(self, module, filename):
        spec = importlib.util.spec_from_file_location(module, self.root / filename)
        loaded = importlib.util.module_from_spec(spec)
        modules = patch.dict(sys.modules, {module: loaded})
        modules.start()
        self.addCleanup(modules.stop)
        spec.loader.exec_module(loaded)
        return loaded

    def test_inherited_callable_and_bound_method_sources(self):
        self.write("base.py", "class Base:\n def __call__(self): return 1\n")
        self.load("b12x.base", "base.py")
        self.write("kernel.py", "from .base import Base\nclass Kernel(Base):\n pass\n")
        target = self.load("b12x.kernel", "kernel.py").Kernel()
        for value in (target, target.__call__):
            roots = dependencies.callable_sources(value, self.root)
            self.assertEqual({name for name, _ in roots}, {"b12x.kernel", "b12x.base"})
        base = sys.modules["b12x.base"].Base()
        roots = dependencies.callable_sources(base.__call__, self.root)
        self.assertEqual({name for name, _ in roots}, {"b12x.base"})

    def test_callable_memo_shares_instances_without_retaining_them(self):
        self.write(
            "kernel.py",
            "class Kernel:\n __hash__ = None\n def __call__(self): return 1\n",
        )
        kernel = self.load("b12x.kernel", "kernel.py").Kernel
        for bound in (False, True):
            target = kernel()
            reference = weakref.ref(target)
            roots = dependencies.callable_sources(
                target.__call__ if bound else target, self.root
            )
            del target
            self.assertIsNone(reference())
            with (
                patch.object(dependencies.inspect, "getsourcefile") as inspect_source,
                patch.object(Path, "resolve") as resolve,
            ):
                target = kernel()
                self.assertEqual(
                    roots,
                    dependencies.callable_sources(
                        target.__call__ if bound else target, self.root
                    ),
                )
                inspect_source.assert_not_called()
                resolve.assert_not_called()

    def test_callable_memo_distinguishes_closures_with_the_same_name(self):
        self.write("first.py", "def helper(): return 1\n")
        self.write("second.py", "def helper(): return 2\n")
        self.write(
            "kernel.py",
            "def make(callback):\n def kernel(): return callback()\n return kernel\n",
        )
        make = self.load("b12x.kernel", "kernel.py").make
        for module in ("first", "second"):
            helper = self.load(f"b12x.{module}", f"{module}.py").helper
            target = make(helper)
            roots = dependencies.callable_sources(target, self.root)
            self.assertEqual(
                {name for name, _ in roots}, {"b12x.kernel", f"b12x.{module}"}
            )
            with patch.object(dependencies.inspect, "getsourcefile") as inspect_source:
                self.assertEqual(
                    roots, dependencies.callable_sources(target, self.root)
                )
                inspect_source.assert_not_called()

    def test_clearing_source_cache_rediscovers_callable_defaults(self):
        self.write("helper.py", "def helper(): return 1\n")
        helper = self.load("b12x.helper", "helper.py").helper
        self.write("kernel.py", "def kernel(callback=None): return callback()\n")
        kernel = self.load("b12x.kernel", "kernel.py").kernel
        roots = dependencies.callable_sources(kernel, self.root)
        self.assertEqual({name for name, _ in roots}, {"b12x.kernel"})
        kernel.__defaults__ = (helper,)
        dependencies.source_dependencies.cache_clear()
        roots = dependencies.callable_sources(kernel, self.root)
        self.assertEqual({name for name, _ in roots}, {"b12x.kernel", "b12x.helper"})

    def test_lazy_reexport_need_not_cache_its_attribute(self):
        self.write("helpers/leaf.py", "def run(): return 1\n")
        self.load("b12x.helpers.leaf", "helpers/leaf.py")
        self.write(
            "helpers/__init__.py",
            "from importlib import import_module\ndef __getattr__(name):\n return getattr(import_module('.leaf', __name__), name)\n",
        )
        self.load("b12x.helpers", "helpers/__init__.py")
        self.write("kernel.py", "from .helpers import run as execute\n")
        self.load("b12x.kernel", "kernel.py")
        before = self.key()
        self.write("helpers/leaf.py", "def run(): return 2\n")
        self.assertNotEqual(before, self.key())

    def test_install_lazy_api_closure_independent_of_sys_modules(self):
        self.write(
            "meta.py",
            (
                "__b12x_source_dependencies__ = ()\n"
                "from importlib import import_module\n"
                "class OpMeta:\n"
                " def __init__(self, *, entry_points): self.entry_points = entry_points\n"
                "def install_lazy_api(ns, meta):\n"
                " def __getattr__(name):\n"
                "  if name in meta.entry_points:\n"
                "   val = getattr(import_module('.api', ns['__name__']), name)\n"
                "   ns[name] = val\n"
                "   return val\n"
                "  raise AttributeError(name)\n"
                " ns['__getattr__'] = __getattr__\n"
            ),
        )
        self.write("op/api.py", "def helper(): return 1\n")
        self.write(
            "op/__init__.py",
            (
                "from typing import TYPE_CHECKING\n"
                "from ..meta import OpMeta, install_lazy_api\n"
                "META = OpMeta(entry_points=('helper',))\n"
                "if TYPE_CHECKING:\n"
                " from .api import helper\n"
                "install_lazy_api(globals(), META)\n"
            ),
        )
        self.write(
            "kernel.py", "def run():\n from .op import helper\n return helper()\n"
        )
        self.write("meta_only.py", "from .op import META\n")

        cold_key = self.key("b12x.kernel")
        cold_closure = dict(
            dependencies.SourceDependencies(self.root).closure(
                "b12x.kernel", self.root / "kernel.py"
            )
        )
        self.assertIn("b12x.op.api", cold_closure)

        meta_closure = dict(
            dependencies.SourceDependencies(self.root).closure(
                "b12x.meta_only", self.root / "meta_only.py"
            )
        )
        self.assertNotIn("b12x.op.api", meta_closure)

        # Materializing the lazy export into sys.modules must not alter closure identity.
        self.load("b12x.meta", "meta.py")
        self.load("b12x.op.api", "op/api.py")
        op_mod = self.load("b12x.op", "op/__init__.py")
        self.assertEqual(op_mod.helper(), 1)
        self.assertIn("helper", vars(op_mod))
        self.assertEqual(cold_key, self.key("b12x.kernel"))

        self.write("op/api.py", "def helper(): return 2\n")
        self.assertNotEqual(cold_key, self.key("b12x.kernel"))

    def test_chained_lazy_mapping_dict_resolved_statically(self):
        self.write("pkg/impl.py", "VALUE = 1\n")
        self.write(
            "pkg/__init__.py",
            (
                "from importlib import import_module\n"
                "_LAZY_EXPORTS: dict[str, tuple[str, str]] = {'VALUE': ('.impl', 'VALUE')}\n"
                "_EAGER = 0\n"
                "def __getattr__(name):\n"
                " mod, attr = _LAZY_EXPORTS[name]\n"
                " return getattr(import_module(mod, __name__), attr)\n"
            ),
        )
        self.write(
            "root_pkg/__init__.py",
            (
                "from importlib import import_module\n"
                "_EXPORTS = {'ALIAS': ('..pkg', 'VALUE')}\n"
                "def __getattr__(name):\n"
                " mod, attr = _EXPORTS[name]\n"
                " return getattr(import_module(mod, __name__), attr)\n"
            ),
        )
        self.write(
            "kernel.py", "def run():\n from .root_pkg import ALIAS\n return ALIAS\n"
        )
        self.write("eager.py", "from .pkg import _EAGER\n")

        resolver = dependencies.SourceDependencies(self.root)
        closure = dict(resolver.closure("b12x.kernel", self.root / "kernel.py"))
        self.assertIn("b12x.pkg.impl", closure)
        eager_closure = dict(resolver.closure("b12x.eager", self.root / "eager.py"))
        self.assertNotIn("b12x.pkg.impl", eager_closure)

        before = self.key("b12x.kernel")
        self.write("pkg/impl.py", "VALUE = 2\n")
        self.assertNotEqual(before, self.key("b12x.kernel"))

    def test_mla_norm_closure_matches_with_and_without_materialized_mxfp8_export(self):
        import types

        b12x_root = SOURCE.parents[1]
        roots = (
            (
                "b12x.quantization.mla_norm_mxfp8._reduce_norm",
                b12x_root / "quantization" / "mla_norm_mxfp8" / "_reduce_norm.py",
            ),
            ("b12x._lib.compiler", b12x_root / "_lib" / "compiler.py"),
            ("b12x._lib.runtime_patches", b12x_root / "_lib" / "runtime_patches.py"),
        )
        fake_pkg = types.ModuleType("b12x.quantization.mxfp8")
        with patch.dict(sys.modules, {"b12x.quantization.mxfp8": fake_pkg}):
            before = dependencies.SourceDependencies(b12x_root)
            before_fp = before.fingerprint(roots)
            before_closure = dict(
                item for root in roots for item in before.closure(*root)
            )

            def dense_scale_view_from_storage():
                return None

            dense_scale_view_from_storage.__module__ = "b12x.quantization.mxfp8.api"
            fake_pkg.dense_scale_view_from_storage = dense_scale_view_from_storage
            after = dependencies.SourceDependencies(b12x_root)
            after_fp = after.fingerprint(roots)
            after_closure = dict(
                item for root in roots for item in after.closure(*root)
            )
        self.assertEqual(before_fp, after_fp)
        self.assertEqual(before_closure, after_closure)
        self.assertIn("b12x.quantization.mxfp8.api", before_closure)

    def test_decorator_and_callable_default_sources(self):
        self.write("helper.py", "def helper(): return 1\n")
        helper = self.load("b12x.helper", "helper.py").helper
        self.write(
            "decorators.py",
            "from functools import wraps\ndef decorate(f):\n @wraps(f)\n def wrapper(*args): return f(*args)\n return wrapper\n",
        )
        decorate = self.load("b12x.decorators", "decorators.py").decorate
        self.write("kernel.py", "def kernel(callback): return callback()\n")
        kernel = self.load("b12x.kernel", "kernel.py").kernel
        kernel.__defaults__ = (helper,)
        roots = dependencies.callable_sources(decorate(kernel), self.root)
        self.assertEqual(
            {name for name, _ in roots},
            {"b12x.kernel", "b12x.helper", "b12x.decorators"},
        )

    def test_parent_initializer_dependencies(self):
        self.write("package/__init__.py", "from ..helper import VALUE\n")
        path = self.write("package/kernel.py", "VALUE=1\n")
        self.write("helper.py", "VALUE=1\n")
        roots = (("b12x.package.kernel", path),)
        before = dependencies.SourceDependencies(self.root).fingerprint(roots)
        self.write("helper.py", "VALUE=2\n")
        self.assertNotEqual(
            before, dependencies.SourceDependencies(self.root).fingerprint(roots)
        )

    def test_all_b12x_production_modules_resolve_source_dependency_closure(self):
        b12x_root = SOURCE.parents[1]
        resolver = dependencies.SourceDependencies(b12x_root)
        checked = 0
        failures = []
        for path in sorted(b12x_root.rglob("*.py")):
            rel = path.relative_to(b12x_root)
            if rel.parts[0] in ("_compat", "testing"):
                continue
            if rel.name == "__init__.py":
                module = (
                    "b12x"
                    if len(rel.parts) == 1
                    else "b12x." + ".".join(rel.parts[:-1])
                )
            else:
                module = "b12x." + ".".join(rel.with_suffix("").parts)
            checked += 1
            try:
                closure = resolver.closure(module, path)
            except Exception as error:
                failures.append(f"{rel}: {type(error).__name__}: {error}")
            else:
                self.assertTrue(closure)
        self.assertGreater(checked, 100)
        self.assertEqual(failures, [])

        catalog_path = b12x_root / "preparation" / "catalog.py"
        catalog_closure = dict(
            resolver.closure("b12x.preparation.catalog", catalog_path)
        )
        self.assertIn("b12x.preparation.catalog", catalog_closure)
        self.assertNotIn("b12x.moe.fused_moe._tuning", catalog_closure)

        pcie_prep_path = b12x_root / "comm" / "pcie" / "_preparation.py"
        pcie_closure = dict(
            resolver.closure("b12x.comm.pcie._preparation", pcie_prep_path)
        )
        for provider in (
            "b12x.comm.pcie._oneshot_preparation",
            "b12x.comm.pcie._dma_preparation",
            "b12x.comm.pcie._twoshot_preparation",
            "b12x.comm.pcie._dcp_preparation",
            "b12x.comm.pcie._owner_preparation",
        ):
            self.assertIn(provider, pcie_closure)

    def test_compressed_sparse_mla_and_pcie_exclude_dsa_indexer_from_closures(self):
        import ast

        b12x_root = SOURCE.parents[1]
        resolver = dependencies.SourceDependencies(b12x_root)

        csm_closure = dict(
            resolver.closure(
                "b12x.attention.compressed_sparse_mla._preparation",
                b12x_root / "attention" / "compressed_sparse_mla" / "_preparation.py",
            )
        )
        self.assertFalse(any("dsa_indexer" in mod for mod in csm_closure))

        pcie_closure = dict(
            resolver.closure(
                "b12x.comm.pcie._preparation",
                b12x_root / "comm" / "pcie" / "_preparation.py",
            )
        )
        self.assertFalse(any("dsa_indexer" in mod for mod in pcie_closure))
        self.assertFalse((b12x_root / "comm" / "pcie" / "overlap_probe.py").exists())
        self.assertTrue((b12x_root / "tools" / "pcie_overlap_probe.py").is_file())

        # Guard that fused_indexer.py continues to re-export all moved scratch symbols.
        scratch_tree = ast.parse(
            (
                b12x_root / "attention" / "_shared" / "fused_indexer_scratch.py"
            ).read_text(encoding="utf-8")
        )
        expected_symbols = set()
        for node in scratch_tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        expected_symbols.add(target.id)
            elif isinstance(node, ast.FunctionDef):
                expected_symbols.add(node.name)

        fused_tree = ast.parse(
            (b12x_root / "attention" / "dsa_indexer" / "fused_indexer.py").read_text(
                encoding="utf-8"
            )
        )
        reexported = set()
        for node in fused_tree.body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "b12x.attention._shared.fused_indexer_scratch"
            ):
                for alias in node.names:
                    reexported.add(alias.asname or alias.name)
        self.assertTrue(expected_symbols, "expected scratch symbols to be non-empty")
        self.assertEqual(reexported, expected_symbols)

    def test_pcie_oneshot_cute_keeps_narrow_compile_closure(self):
        b12x_root = SOURCE.parents[1]
        resolver = dependencies.SourceDependencies(b12x_root)
        oneshot_cute_closure = dict(
            resolver.closure(
                "b12x.comm.pcie._oneshot_cute",
                b12x_root / "comm" / "pcie" / "_oneshot_cute.py",
            )
        )
        self.assertIn("b12x.comm.pcie._oneshot_transports", oneshot_cute_closure)
        self.assertNotIn("b12x.comm.pcie._collective_tuning", oneshot_cute_closure)
        self.assertFalse(
            any(
                mod == "b12x.preparation" or mod.startswith("b12x.preparation.")
                for mod in oneshot_cute_closure
            )
        )


if __name__ == "__main__":
    unittest.main()
