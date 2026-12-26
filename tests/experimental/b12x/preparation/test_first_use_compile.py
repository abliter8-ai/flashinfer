"""An in-process compile never inherits the artifacts that compile planning left behind."""

import multiprocessing
import pickle
import sys
import types
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import DeferredCuTeKernel, DeferredTritonKernel, ProgramKey


def test_factory_cache_is_job_local_and_normalizes_mapping_order():
    from b12x.preparation import FrozenMapping

    built = []

    @program_cache.program_cache(scope="preparation")
    def factory(payload, ordinal):
        value = SimpleNamespace(payload=payload, ordinal=ordinal)
        built.append(value)
        return value

    first, second = (program_cache.PreparationProgramCache() for _ in range(2))
    with first.activate():
        value = factory({"shape": (3, 8), "mode": "a16"}, 0)
        assert factory(FrozenMapping({"mode": "a16", "shape": (3, 8)}), 0) is value
        with second.activate():
            assert factory({"shape": (3, 8), "mode": "a16"}, 0) is not value
        assert factory({"shape": (3, 8), "mode": "a16"}, 0) is value
        assert factory({"shape": (5, 8), "mode": "a16"}, 0) is not value
        assert factory({"shape": (3, 8), "mode": "a16"}, 1) is not value
    assert len(built) == 4
    first.clear()
    second.clear()
    assert factory({}, 0) is not factory({}, 0)
    assert factory.cache_info().currsize == 0


def test_factory_cache_rejects_tensor_keys_and_does_not_cache_errors():
    import torch

    attempts = []

    @program_cache.program_cache(scope="preparation")
    def factory(payload):
        attempts.append(payload)
        raise ValueError("invalid declaration")

    scope = program_cache.PreparationProgramCache()
    with scope.activate():
        with pytest.raises(TypeError, match="requires metadata"):
            factory(torch.empty(0))
        for _ in range(2):
            with pytest.raises(ValueError, match="invalid declaration"):
                factory({"rows": 3})
    assert len(attempts) == 2
    assert scope.clear() == 0


def test_factory_hit_loads_programs_into_each_owner_and_clear_releases_bundle():
    key = ProgramKey("cute", "9" * 64, "shared")

    @program_cache.program_cache(scope="preparation")
    def factory():
        return compile_plan.CompiledCuTeProgram(lambda: 17, key)

    scope = program_cache.PreparationProgramCache()
    with scope.activate():
        with compile_plan.retain_compiled_programs() as first:
            value = compile_plan.load_programs(factory())
        with compile_plan.retain_compiled_programs() as second:
            assert compile_plan.load_programs(factory()) is value
    reference = weakref.ref(value)
    del value
    scope.clear()
    first.owners.clear()
    assert reference()() == 17
    second.owners.clear()
    assert reference() is None


def test_factory_scope_does_not_leak_through_global_cache_registry():
    import gc

    @program_cache.program_cache(scope="preparation")
    def factory():
        return compile_plan.CompiledCuTeProgram(
            lambda: None, ProgramKey("cute", "8" * 64)
        )

    scope = program_cache.PreparationProgramCache()
    with scope.activate():
        reference = weakref.ref(factory())
    del scope
    gc.collect()
    assert reference() is None


def test_compile_factory_inventory_has_explicit_reuse_boundaries():
    import ast
    import re

    root = Path(__file__).resolve().parents[4]
    references = set()
    sources = {}
    for path in (root / "flashinfer/experimental/b12x").rglob("*.py"):
        tree = ast.parse(path.read_text())
        sources[path] = tree
        references.update(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.fullmatch(r"b12x\.[\w.]+:_?compile_\w+", node.value)
        )
    exceptions = {
        "b12x.norm.mhc._preparation:compile_mhc": "validates before scoped _compile_mhc",
        "b12x.gemm._shared.wo_mxfp8:compile_wo_quantizers": "registered executable bundle cache",
    }
    assert exceptions.keys() <= references
    assert len(references) >= 53
    for reference in references - exceptions.keys():
        module, name = reference.split(":")
        tree = sources[
            root / "flashinfer/experimental" / (module.replace(".", "/") + ".py")
        ]
        factory = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        assert any(
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Name)
            and decorator.func.id == "program_cache"
            and any(
                keyword.arg == "scope"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value == "preparation"
                for keyword in decorator.keywords
            )
            for decorator in factory.decorator_list
        ), reference


@pytest.mark.parametrize("rows", [1, 3, 32, 33])
@pytest.mark.parametrize("mode", ["decode", "extend"])
def test_compressed_mla_materialization_shares_launches_not_scratch_plans(
    monkeypatch, rows, mode
):
    from b12x.attention.compressed_sparse_mla import _preparation as mla
    from b12x.preparation import DetectedDevice, DeviceIdentity

    device = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 0), 188, "synthetic SM120")
    )
    caps = mla.B12XCompressedSparseMLAScratchCaps(
        device="cuda:0",
        num_q_heads=16,
        max_q_rows=rows,
        max_width=64,
        swa_width=64,
        indexed_width=0,
        mode=mode,
    )
    invocation = mla.invocation_from_descriptors(
        q=dict(
            shape=(rows, 16, 512), stride=(8192, 512, 1), alignment=16, dtype="bfloat16"
        ),
        swa_cache=dict(
            shape=(32, 40960), stride=(40960, 1), alignment=16, dtype="uint8"
        ),
        output_mode="provided",
    )
    plans = [mla.plan(caps, invocation=invocation) for _ in range(2)]
    config = mla.TUNING.configure(plans[0].query, device=device.identity).default
    built = []
    program = compile_plan.CompiledCuTeProgram(
        lambda: None, ProgramKey("cute", "5" * 64)
    )

    def lower(*_args, **_kwargs):
        built.append(1)
        return SimpleNamespace(
            grid_programs=(program,), merge_program=None, lse_program=None
        )

    monkeypatch.setattr(mla, "_lower_launch", lower)
    monkeypatch.setattr(mla, "_lower_indexed_mapper", lambda *_args: None)
    scope = program_cache.PreparationProgramCache()
    with scope.activate(), compile_plan.retain_compiled_programs():
        states = [
            plan._materialize(SimpleNamespace(config=config), device) for plan in plans
        ]
    scope.clear()
    assert built == [1]
    assert states[0] is not states[1]
    assert states[0].scratch_plan is not states[1].scratch_plan
    assert states[0].launch is states[1].launch
    assert compile_plan.program_keys(states[0]) == program.__b12x_programs__


def test_evict_planning_artifacts_drops_unresolved_deferred_programs_only(monkeypatch):
    """Planning eviction drops only unresolved deferred compiler artifacts."""
    planned = DeferredCuTeKernel(ProgramKey("cute", "a" * 64, "k"), memory_key=("m",))
    resolved = DeferredCuTeKernel(ProgramKey("cute", "b" * 64, "k"), memory_key=("n",))
    resolved._resolved = object()
    carrier = SimpleNamespace()
    object.__setattr__(carrier, "__b12x_programs__", (planned.__b12x_programs__[0],))
    object.__setattr__(carrier, "__b12x_dependencies__", (planned,))
    memo = {
        "planned": planned,
        "carrier": carrier,
        "resolved": resolved,
        "compiled": object(),
    }
    mirror = {"planned": 1, "carrier": 2, "resolved": 3}
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [(memo, (mirror,), None)])
    triton_planned = DeferredTritonKernel(
        ProgramKey("triton", "c" * 64, "t"), source=SimpleNamespace(name="t")
    )
    triton_resolved = DeferredTritonKernel(
        ProgramKey("triton", "d" * 64, "t"), source=SimpleNamespace(name="t")
    )
    triton_resolved._resolved = object()
    kernel_cache = {"k1": triton_planned, "k2": triton_resolved}
    key_cache = {"sig1": "k1", "sig2": "k2"}
    jit = type(
        "Jit", (), {"device_caches": {0: (kernel_cache, key_cache, None, None)}}
    )()
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", set())
    monkeypatch.setattr(compile_plan, "_PLANNED_TRITON_JITS", {jit}, raising=False)

    removed = compile_plan.evict_planning_artifacts([planned.__b12x_programs__[0]])

    assert removed == 2
    assert set(memo) == {"resolved", "compiled"}
    assert set(mirror) == {"resolved"}
    assert set(kernel_cache) == {"k1", "k2"} and set(key_cache) == {"sig1", "sig2"}

    assert compile_plan.evict_planning_artifacts() == 1
    assert set(kernel_cache) == {"k2"} and set(key_cache) == {"sig2"}


def test_program_keys_skip_torch_scalars_inside_launch_records():
    """Program discovery ignores Torch metadata alongside compiled kernels."""
    import torch
    from typing import NamedTuple

    class Launch(NamedTuple):
        compiled: object
        dtype: torch.dtype
        table: torch.Tensor

    kernel = DeferredTritonKernel(
        ProgramKey("triton", "e" * 64, "t"), source=SimpleNamespace(name="t")
    )
    assert (
        compile_plan.program_keys(Launch(kernel, torch.int32, torch.zeros(1)))
        == kernel.__b12x_programs__
    )


def test_program_keys_accept_plain_functions_without_triton(monkeypatch):
    """Host closures without retained programs do not import optional Triton."""
    import builtins

    original_import = builtins.__import__

    def reject_triton(name, *args, **kwargs):
        """Fail if program-key discovery imports the optional Triton package."""
        if name == "triton.compiler.compiler":
            raise AssertionError("program_keys imported Triton for a plain function")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_triton)
    assert compile_plan.program_keys(lambda: None) == ()


def test_first_use_evicts_deferred_launchers_from_decorated_kernel_memos(monkeypatch):
    """Deferred launchers are evicted while resolved launcher memo entries remain."""
    planned = DeferredCuTeKernel(
        ProgramKey("cute", "f" * 64, "planned"), memory_key=("p",)
    )
    resolved = DeferredCuTeKernel(
        ProgramKey("cute", "1" * 64, "resolved"), memory_key=("r",)
    )
    resolved._resolved = object()
    calls = []

    @program_cache.program_cache
    def factory(name):
        calls.append(name)
        kernel = planned if name == "planned" else resolved
        return compile_plan.attach_programs(lambda: None, kernel)

    monkeypatch.setattr(program_cache, "_CACHES", {factory})
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [])
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", set())
    deferred_launcher = factory("planned")
    resident_launcher = factory("resolved")

    assert compile_plan.evict_planning_artifacts(planned.__b12x_programs__) == 1
    assert factory("resolved") is resident_launcher
    assert factory("planned") is not deferred_launcher
    assert calls == ["planned", "resolved", "planned"]


def test_mhc_program_bundle_reuse_obeys_deferred_and_resident_reclamation(monkeypatch):
    """MHC program bundles preserve resolved entries across planning eviction."""
    from b12x.norm.mhc import _preparation as mhc
    from b12x.preparation import FrozenMapping

    key = ProgramKey("cute", "2" * 64, "mhc")
    built = []

    def build(*_args):
        program = DeferredCuTeKernel(key, memory_key=("mhc",))
        built.append(program)
        return {"partial": program}

    mhc._compile_mhc.cache_clear()
    monkeypatch.setattr(mhc._compile_mhc, "_function", build)
    monkeypatch.setattr(
        mhc, "_codegen_snapshot", lambda: FrozenMapping({"constant": 1})
    )
    monkeypatch.setattr(program_cache, "_CACHES", {mhc._compile_mhc})
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [])
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", set())
    payload = {"codegen": {"constant": 1}, "controls": {}}
    with program_cache.PreparationProgramCache().activate():
        planned = mhc.compile_mhc(payload, {}, {}, 0)
        assert mhc.compile_mhc(dict(payload), {}, {}, 0) is planned
        assert compile_plan.program_keys(planned) == (key,)
        assert compile_plan.evict_planning_artifacts((key,)) == 1
        resident = mhc.compile_mhc(payload, {}, {}, 0)
        assert resident is not planned
        resident["partial"]._resolved = object()
        assert compile_plan.evict_planning_artifacts((key,)) == 0
        assert mhc.compile_mhc(payload, {}, {}, 0) is resident
        assert program_cache.evict_unretained(frozenset({key})) == 0
        assert program_cache.evict_unretained(frozenset()) == 1
        assert len(built) == 2


def test_mxfp4_cache_releases_losing_programs_and_keeps_selected_program(monkeypatch):
    from b12x.attention.dsa_indexer import mxfp4

    winner = ProgramKey("cute", "3" * 64, "attention.indexer.mxfp4")
    loser = ProgramKey("cute", "4" * 64, "attention.indexer.mxfp4")
    keys = iter((winner, loser))
    monkeypatch.setattr(
        mxfp4,
        "b12x_compile",
        lambda *_a, **_k: compile_plan.CompiledCuTeProgram(lambda: None, next(keys)),
    )
    monkeypatch.setattr(mxfp4, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(mxfp4, "make_ptr", lambda *_a, **_k: None)
    monkeypatch.setattr(program_cache, "_CACHES", {mxfp4._compile})
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [])
    mxfp4._compile.cache_clear()
    try:
        selected = mxfp4._compile("quantize", (False, 64), 0)
        assert compile_plan.program_keys(selected) == (winner,)
        compile_plan.load_programs(selected)
        selected_ref = weakref.ref(selected.raw)
        del selected
        losing_ref = weakref.ref(mxfp4._compile("quantize", (True, 64), 0).raw)
        assert program_cache.evict_unretained({winner}) == 1
        assert losing_ref() is None
        assert mxfp4._compile("quantize", (False, 64), 0).raw is selected_ref()
        assert program_cache.evict_unretained(set()) == 1
        assert selected_ref() is None
    finally:
        mxfp4._compile.cache_clear()


def test_mhc_program_bundle_hit_still_validates_codegen_snapshot(monkeypatch):
    import pytest
    from b12x.norm.mhc import _preparation as mhc
    from b12x.preparation import FrozenMapping

    mhc._compile_mhc.cache_clear()
    monkeypatch.setattr(mhc._compile_mhc, "_function", lambda *_args: {})
    monkeypatch.setattr(
        mhc, "_codegen_snapshot", lambda: FrozenMapping({"constant": 1})
    )
    with program_cache.PreparationProgramCache().activate():
        payload = {"codegen": {"constant": 1}, "controls": {}}
        mhc.compile_mhc(payload, {}, {}, 0)
        monkeypatch.setattr(
            mhc, "_codegen_snapshot", lambda: FrozenMapping({"constant": 2})
        )
        with pytest.raises(ValueError, match="code-generation snapshot"):
            mhc.compile_mhc(payload, {}, {}, 0)


def _probe_planned_application_jit(connection):
    """Plan an application (non-b12x) Triton kernel inside a compiler worker."""
    import traceback

    try:
        import multiprocessing

        import torch
        import triton
        import triton.language as tl
        from b12x._lib.compile_pool import _initialize_worker

        _initialize_worker(
            0,
            (12, 0),
            "GPU-00000000-0000-0000-0000-000000000000",
            "NVIDIA test target",
            188,
            232448,
            233472,
            multiprocessing.get_context("spawn").Array("q", (0, 0)),
        )

        @triton.jit
        def _application_kernel(x_ptr, n: tl.constexpr):
            tl.store(x_ptr, 0.0)

        _application_kernel.fn.__module__ = "ignition.components.x"
        with compile_plan.plan_compilations() as planned:
            _application_kernel.warmup(torch.empty(1), n=4, grid=(1,))

        def cached():
            return [
                kernel
                for kernel_cache, *_ in _application_kernel.device_caches.values()
                for kernel in kernel_cache.values()
            ]

        before = cached()
        results = {
            "planned": len(planned),
            "in_planned_jits": _application_kernel in compile_plan._PLANNED_TRITON_JITS,
            "in_native_jits": _application_kernel in compile_plan._NATIVE_JITS,
            "deferred_before": [isinstance(k, DeferredTritonKernel) for k in before],
            "unretained_removed": compile_plan.evict_unretained_triton(frozenset()),
            "kept_by_unretained": len(cached()),
            "planning_removed": compile_plan.evict_planning_artifacts(),
            "left_after_planning": len(cached()),
        }
        connection.send((results, None))
    except Exception:
        connection.send((None, traceback.format_exc()))


def test_planning_evicts_deferred_kernels_of_application_jits():
    """A worker's planning stub is swept for every JIT module, not only b12x's."""
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_probe_planned_application_jit, args=(child,))
    process.start()
    child.close()
    try:
        results, failure = parent.recv()
    finally:
        parent.close()
        process.join(timeout=30)
    assert failure is None, failure
    assert results["planned"] == 1
    assert results["in_planned_jits"] and not results["in_native_jits"]
    assert results["deferred_before"] == [True]
    # Retention reclaim ignores application kernels; planning eviction does not.
    assert results["unretained_removed"] == 0 and results["kept_by_unretained"] == 1
    assert results["planning_removed"] == 1 and results["left_after_planning"] == 0


def test_run_job_rejects_unresolved_planning_stub(monkeypatch):
    """A worker that lowered nothing must not report its planned programs complete."""
    from b12x._lib import compile_pool

    stub = DeferredTritonKernel(
        ProgramKey("triton", "e" * 64, "stub"), source=SimpleNamespace(name="stub")
    )
    module = types.ModuleType("b12x_test_stub_factory")
    module.factory = lambda: compile_plan.attach_programs(lambda: None, stub)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    job = compile_pool.CompileJob.create(f"{module.__name__}:factory")

    with pytest.raises(RuntimeError, match="unresolved planning stub"):
        compile_pool._run_job(pickle.dumps(job), stub.__b12x_programs__)


def test_compile_compress_memo_is_a_program_cache():
    """The MLA compress compiler memo is visible to planning eviction."""
    from b12x.attention.mla_compress import _cute

    assert isinstance(_cute.compile_compress, program_cache.program_cache)


def test_factory_cache_normalizes_nested_mappings_kwargs_and_preserves_scalar_types():
    from collections import defaultdict, namedtuple
    from collections.abc import Mapping
    import gc
    from unittest.mock import Mock
    from contextlib import nullcontext
    from dataclasses import InitVar, dataclass, field, make_dataclass
    from types import MappingProxyType
    from enum import Enum, EnumMeta, Flag, IntFlag
    from pathlib import PurePosixPath
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.preparation import FrozenMapping

    class Mode(Enum):
        FAST = 1

    class Bits(IntFlag):
        A = 1

    Pair = namedtuple("Pair", "x y")

    class StatefulTuple(tuple):
        def __new__(cls, items, tag):
            obj = super().__new__(cls, items)
            obj.tag = tag
            return obj

    class StatefulNamedTuple(Pair):
        def __new__(cls, x, y, mode):
            obj = super().__new__(cls, x, y)
            obj.mode = mode
            return obj

    @dataclass(init=False)
    class DataclassTuple(tuple):
        pass

    @dataclass(init=False)
    class DataclassTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

    class TaggedPath(PurePosixPath):
        pass

    class IterSkippingPair(Pair):
        __slots__ = ()

        def __iter__(self):
            yield self[0]

    class TensorNameEnum(Enum):
        FIRST = 1
        SECOND = 2

        @property
        def name(self):
            return TensorStr("same", torch.empty(0))

    class TensorStr(str):
        def __new__(cls, text, tensor):
            obj = super().__new__(cls, text)
            obj.tensor = tensor
            return obj

    @dataclass(init=False)
    class DataclassPath(PurePosixPath):
        pass

    @dataclass(init=False)
    class DataclassList(list):
        pass

    @dataclass(init=False)
    class DataclassDict(dict):
        pass

    @dataclass(init=False)
    class DataclassInt(int):
        pass

    @dataclass(init=False)
    class Coefficient(complex):
        pass

    @dataclass
    class PostInitAttrSpec:
        name: str
        extra: InitVar[int]

        def __post_init__(self, extra):
            self.hidden = extra

    @dataclass(slots=True)
    class SlottedBase:
        x: int

    @dataclass
    class ShadowingChild(SlottedBase):
        pass

    @dataclass
    class HiddenSlotDefaultChild(SlottedBase):
        x: int = 1

    class MappingPair(Pair, Mapping):
        __slots__ = ()

        def __getitem__(self, key):
            return self[0] if key == "x" else self[1]

        def __iter__(self):
            return iter(("x", "y"))

        def __len__(self):
            return 2

    class PseudoMemberEnum(Enum):
        KNOWN = 1

        @classmethod
        def _missing_(cls, value):
            member = object.__new__(cls)
            member._name_ = None
            member._value_ = value
            return member

    class DictEnum(dict, Enum):
        SMALL = {"tile": 16}

    @dataclass
    class UninitializedFieldSpec:
        name: str
        computed: int = field(init=False)

    @dataclass(frozen=True)
    class Spec:
        dtype: torch.dtype
        device: torch.device
        tags: frozenset[str]
        options: object

    @dataclass(frozen=True)
    class BadSpec:
        tensor: object

    built = []

    @program_cache.program_cache(scope="preparation")
    def factory(*args, **kwargs):
        value = SimpleNamespace(args=args, kwargs=kwargs)
        built.append(value)
        return value

    context_calls = []

    @program_cache.program_cache(
        scope="preparation",
        context_key=lambda *args, **_kwargs: (context_calls.append(args), True)[1],
    )
    def tracked_context_factory(value):
        built.append(value)
        return value

    @program_cache.program_cache(
        scope="preparation", context_key=lambda *_args, **_kwargs: torch.empty(0)
    )
    def bad_context_factory(value):
        built.append(value)
        return value

    timing_events = []
    timing = SimpleNamespace(
        path="trace.json",
        span=lambda _label: nullcontext(),
        add=lambda label, _elapsed: timing_events.append(label),
        record=lambda *_args, **_kwargs: None,
    )

    # A rejected first call must leave no memo, call no context_key, and log no timing hit.
    fresh_scope = program_cache.PreparationProgramCache(timing=timing)
    try:
        with fresh_scope.activate():
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(torch.empty(0))
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(**{TensorStr("value", torch.empty(0)): 1})
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(MappingPair(1, 2))
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            tensor_enum = Enum("TensorValueEnum", {"ONLY": torch.empty(0)})
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(tensor_enum.ONLY)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            device_proxy = Mock(spec=torch.device)
            device_proxy.tensor = torch.empty(0)
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(device_proxy)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            flag_proxy = Mock(spec=Flag)
            flag_proxy._name_ = None
            flag_proxy._value_ = 1
            flag_proxy.tensor = torch.empty(0)
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(flag_proxy)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            tensor_field_dc = make_dataclass(
                "TensorFieldRecord", [(TensorStr("x", torch.empty(0)), int)]
            )
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(tensor_field_dc(1))
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            @dataclass
            class MaskedDictRecord:
                x: int

                @property
                def __dict__(self):
                    return {}

            masked_record = MaskedDictRecord(1)
            object.__setattr__(masked_record, "hidden", "secret")
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(masked_record)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            class MaskedNamedTuple(Pair):
                @property
                def __dict__(self):
                    raise AttributeError

            masked_nt = MaskedNamedTuple(1, 2)
            object.__setattr__(masked_nt, "mode", "fast")
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(masked_nt)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            class HidingDict(dict):
                def __iter__(self):
                    return iter(("x",))

            @dataclass
            class PlainRecord:
                x: int

            hiding_rec = PlainRecord(1)
            hiding_rec.__dict__ = HidingDict(x=1, hidden="secret")
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(hiding_rec)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            class MaskingDescriptor:
                def __get__(self, obj, objtype=None):
                    return 1

                def __set__(self, obj, val):
                    obj.__dict__["x"] = val

            class StealthDescriptor:
                def __getattribute__(self, name):
                    if name in ("__get__", "__set__", "__delete__"):
                        raise AttributeError(name)
                    return super().__getattribute__(name)

                def __get__(self, obj, objtype=None):
                    return torch.empty(0)

                def __set__(self, obj, val):
                    obj.__dict__["x"] = val

            @dataclass
            class DescriptorFieldRecord:
                x: int = MaskingDescriptor()

            @dataclass
            class StealthDescriptorRecord:
                x: int = StealthDescriptor()

            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(DescriptorFieldRecord(torch.empty(0)))
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(StealthDescriptorRecord(1))
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            tensor_key_rec = PlainRecord(1)
            tensor_key_rec.__dict__ = {TensorStr("x", torch.empty(0)): 1}
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(tensor_key_rec)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            class ZeroOffsetMeta(type):
                @property
                def __dictoffset__(cls):
                    return 0

            class MetaMaskedNamedTuple(Pair, metaclass=ZeroOffsetMeta):
                pass

            meta_masked = MetaMaskedNamedTuple(1, 2)
            meta_masked.mode = "fast"
            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(meta_masked)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            class RegisteredBase(Pair):
                __slots__ = ()

            Mapping.register(RegisteredBase)

            class UnhashableMetaLocal(type):
                def __eq__(cls, other):
                    return cls is other

                __hash__ = None

            class UnhashableVirtualMapping(
                RegisteredBase, metaclass=UnhashableMetaLocal
            ):
                __slots__ = ()

            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(UnhashableVirtualMapping(1, 2))
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            with pytest.raises(TypeError, match="requires metadata"):
                tracked_context_factory(DictEnum.SMALL)
            assert context_calls == []
            assert fresh_scope._caches == {}
            assert timing_events == []

            with pytest.raises(TypeError, match="requires metadata"):
                bad_context_factory(1)
            assert fresh_scope._caches == {}
            assert timing_events == []
    finally:
        fresh_scope.clear()

    scope = program_cache.PreparationProgramCache()
    try:
        with scope.activate():
            nested = factory({"outer": {"b": 2, "a": 1}}, flag=True, mode=Mode.FAST)
            assert (
                factory(
                    FrozenMapping({"outer": FrozenMapping({"a": 1, "b": 2})}),
                    mode=Mode.FAST,
                    flag=True,
                )
                is nested
            )
            assert len(built) == 1

            assert factory(True) is not factory(1)
            assert factory(1) is not factory(1.0)
            assert factory(-0.0) is not factory(0.0)
            nan_value = factory(float("nan"))
            assert factory(float("nan")) is nan_value
            assert factory([1, 2]) is not factory((1, 2))
            pair_value = factory(Pair(1, 2))
            assert factory(Pair(1, 2)) is pair_value
            assert pair_value is not factory((1, 2))
            size_value = factory(torch.Size((3, 8)))
            assert factory(torch.Size((3, 8))) is size_value
            assert size_value is not factory((3, 8))
            assert factory(Bits(2)) is not factory(Bits(4))
            assert factory(Bits(2)) is factory(Bits(2))
            # Stateless namedtuple with overridden __iter__ must still key all tuple fields.
            assert factory(IterSkippingPair(1, 2)) is not factory(
                IterSkippingPair(1, 3)
            )
            assert factory(IterSkippingPair(1, 2)) is factory(IterSkippingPair(1, 2))

            # Enum with overridden tensor-bearing .name must not collide or retain tensors.
            @program_cache.program_cache(scope="preparation")
            def sentinel_factory(_value):
                return object()

            first_enum = sentinel_factory(TensorNameEnum.FIRST)
            second_enum = sentinel_factory(TensorNameEnum.SECOND)
            assert first_enum is not second_enum
            assert sentinel_factory(TensorNameEnum.FIRST) is first_enum
            enum_memo = scope._caches[sentinel_factory]
            cached_enum_entries = [key[1][0] for key in enum_memo._values]
            assert all(
                tag is Enum and type(tok) is int and type(name) is str
                for tag, tok, name, _val in cached_enum_entries
            )
            assert {(name, val) for _tag, _tok, name, val in cached_enum_entries} == {
                ("FIRST", (int, 1)),
                ("SECOND", (int, 2)),
            }

            # Local Enum, dataclass, and namedtuple classes holding tensors must not be pinned.
            sibling_tensor = torch.empty(0)
            sibling_ref = weakref.ref(sibling_tensor)
            local_enum = Enum("LocalSiblingEnum", {"FAST": 1, "BUFFER": sibling_tensor})
            sentinel_factory(local_enum.FAST)
            del local_enum, sibling_tensor
            gc.collect()
            assert sibling_ref() is None

            dc_tensor = torch.empty(0)
            dc_ref = weakref.ref(dc_tensor)

            @dataclass(frozen=True)
            class LocalTensorAttrRecord:
                x: int
                buffer = dc_tensor

            sentinel_factory(LocalTensorAttrRecord(1))
            del LocalTensorAttrRecord, dc_tensor
            gc.collect()
            assert dc_ref() is None

            nt_tensor = torch.empty(0)
            nt_ref = weakref.ref(nt_tensor)
            LocalNT = namedtuple("LocalNT", "x")
            LocalNT.buffer = nt_tensor
            sentinel_factory(LocalNT(1))
            del LocalNT, nt_tensor
            gc.collect()
            assert nt_ref() is None

            # Equal-comparing distinct Enum metaclasses must receive distinct identity tokens.
            class EqualEnumMeta(EnumMeta):
                def __eq__(cls, other):
                    return isinstance(other, EqualEnumMeta)

                def __hash__(cls):
                    return 42

            class EqualEnumA(Enum, metaclass=EqualEnumMeta):
                FAST = 1

            class EqualEnumB(Enum, metaclass=EqualEnumMeta):
                FAST = 1

            assert EqualEnumA == EqualEnumB and EqualEnumA is not EqualEnumB
            assert sentinel_factory(EqualEnumA.FAST) is not sentinel_factory(
                EqualEnumB.FAST
            )

            # Stateless namedtuple with an unhashable metaclass must still cache cleanly.
            class UnhashableMeta(type):
                def __eq__(cls, other):
                    return cls is other

                __hash__ = None

            class UnhashableMetaPair(Pair, metaclass=UnhashableMeta):
                __slots__ = ()

            assert factory(UnhashableMetaPair(1, 2)) is factory(
                UnhashableMetaPair(1, 2)
            )
            assert factory(UnhashableMetaPair(1, 2)) is not factory(
                UnhashableMetaPair(1, 3)
            )

            # Clean slotted-base dataclass subclasses and init=False class-default fields must cache.
            clean_a = ShadowingChild(1)
            clean_b = ShadowingChild(1)
            assert factory(clean_a) is factory(clean_b)
            assert factory(ShadowingChild(2)) is not factory(clean_a)
            clean_default_a = HiddenSlotDefaultChild(1)
            clean_default_b = HiddenSlotDefaultChild(1)
            assert factory(clean_default_a) is factory(clean_default_b)
            assert factory(HiddenSlotDefaultChild(2)) is not factory(clean_default_a)

            @dataclass
            class DefaultInitFalseSpec:
                name: str
                width: int = field(init=False, default=128)

            assert factory(DefaultInitFalseSpec("a")) is factory(
                DefaultInitFalseSpec("a")
            )
            assert factory(DefaultInitFalseSpec("a")) is not factory(
                DefaultInitFalseSpec("b")
            )

            spec_a = Spec(
                dtype=torch.bfloat16,
                device=torch.device("cuda", 0),
                tags=frozenset(("x", "y")),
                options={"k": 1, "m": 2},
            )
            spec_b = Spec(
                dtype=torch.bfloat16,
                device=torch.device("cuda:0"),
                tags=frozenset(("y", "x")),
                options=FrozenMapping({"m": 2, "k": 1}),
            )
            assert factory(spec_a, Path("a/b")) is factory(spec_b, Path("a/b"))

            built_before_rejections = len(built)
            with FakeTensorMode():
                fake_tensor = torch.empty((2,))
            cyclic = []
            cyclic.append(cyclic)
            dag_bomb = []
            for _ in range(30):
                dag_bomb = [dag_bomb, dag_bomb]
            deep_chain = []
            tail = deep_chain
            for _ in range(1500):
                nxt = []
                tail.append(nxt)
                tail = nxt
            deep_cycle = []
            tail = deep_cycle
            for _ in range(1500):
                nxt = []
                tail.append(nxt)
                tail = nxt
            tail.append(deep_cycle)

            tagged_path = TaggedPath("a/b")
            tagged_path.tag = "meta"
            shadowed = ShadowingChild(1)
            vars(shadowed)["x"] = 99
            hidden_slot_initialized = HiddenSlotDefaultChild(1)
            SlottedBase.x.__set__(hidden_slot_initialized, 10)

            @dataclass
            class ExhaustedSlotsSpec:
                __slots__ = iter(("x", "hidden"))
                x: int

            @dataclass
            class GetAttributeSpec:
                x: int

                def __getattribute__(self, name):
                    return super().__getattribute__(name)

            exhausted = ExhaustedSlotsSpec(1)
            exhausted.hidden = "secret"
            bad_inputs = (
                torch.empty(0),
                fake_tensor,
                {"tensor": torch.empty(0)},
                (torch.empty(0),),
                BadSpec(tensor=torch.empty(0)),
                DataclassTensor(torch.zeros(1)),
                DataclassTuple((torch.empty(0),)),
                StatefulTuple((1, 2), tag="state"),
                StatefulNamedTuple(1, 2, mode="a"),
                tagged_path,
                DataclassPath("a"),
                DataclassPath("b"),
                DataclassList([1]),
                DataclassList([2]),
                DataclassDict({"a": 1}),
                DataclassInt(1),
                Coefficient(1j),
                Coefficient(2j),
                PostInitAttrSpec("a", 1),
                shadowed,
                hidden_slot_initialized,
                GetAttributeSpec(1),
                exhausted,
                MappingPair(1, 2),
                PseudoMemberEnum(2),
                defaultdict(int),
                defaultdict(list),
                MappingProxyType(defaultdict(int)),
                MappingProxyType(defaultdict(list)),
                UninitializedFieldSpec("x"),
                frozenset((float("nan"), float("nan"))),
                {float("nan"): 1, float("nan"): 1},
                cyclic,
                dag_bomb,
                deep_chain,
                deep_cycle,
                SimpleNamespace(x=1),
            )
            for bad in bad_inputs:
                with pytest.raises(TypeError, match="requires .*metadata"):
                    factory(bad)
            with pytest.raises(TypeError, match="requires .*metadata"):
                factory(payload=torch.empty(0))
            assert len(built) == built_before_rejections
    finally:
        scope.clear()


def test_wo_a16_preparation_factories_separate_planning_from_live_cache(monkeypatch):
    import torch

    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig
    from b12x.preparation import DetectedDevice, DeviceIdentity

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    monkeypatch.setenv("B12X_WO_TC_GEMV_PDL", "0")
    monkeypatch.setenv("B12X_MXFP8_TC_GEMV_PDL", "0")
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _dev: True)
    monkeypatch.setattr(
        dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: None
    )
    monkeypatch.setattr(
        dsmem.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=110),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    woa_calls = []
    wob_calls = []
    loaded = []

    def fake_woa(*args):
        key = ProgramKey("cute", f"{len(woa_calls):064x}", "woa")
        program = compile_plan.CompiledCuTeProgram(lambda: None, key)
        fn = compile_plan.attach_programs(lambda *_a: None, program)
        fn.use_dsmem = True
        woa_calls.append((args, fn, key))
        return fn

    def fake_wob(*args, **kwargs):
        key = ProgramKey("cute", f"{100 + len(wob_calls):064x}", "wob")
        program = compile_plan.CompiledCuTeProgram(lambda: None, key)
        fn = compile_plan.attach_programs(lambda *_a: None, program)
        fn.use_dsmem = False
        wob_calls.append((args, kwargs, fn, key))
        return fn

    real_load = compile_plan.load_programs

    def spy_load(value):
        loaded.append(value)
        return real_load(value)

    monkeypatch.setattr(_tc_gemv, "compile_grouped_woa_tc_gemv", fake_woa)
    monkeypatch.setattr(_mxfp8_tc_gemv, "compile_mxfp8_tc_gemv", fake_wob)
    monkeypatch.setattr(wo_prep, "load_programs", spy_load)

    caps = wo_prep.WOProjectionScratchCaps(
        device="cpu",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=512,
        hidden=5120,
    )
    cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        wo_a_split_k=4,
        wo_a_warps=4,
        wo_b_warps=4,
        decode_tile_n=16,
    )
    device = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 0), 110, "synthetic SM120")
    )
    plan = wo_prep.plan(caps, override=cfg)
    jobs = plan._compile_jobs(cfg, device)
    assert [job.factory for job in jobs] == [
        "b12x.gemm.wo_projection._preparation:compile_a16_wo_a",
        "b12x.gemm.wo_projection._preparation:compile_a16_wo_b",
    ]

    scope = program_cache.PreparationProgramCache()
    try:
        with scope.activate():
            # Planning entries share within plan_compilations() but carry the DSMEM
            # planning discriminator so they cannot satisfy post-planning live calls.
            with compile_plan.plan_compilations():
                planned_a = jobs[0].invoke()
                planned_b = jobs[1].invoke()
                assert jobs[0].invoke() is planned_a
                assert jobs[1].invoke() is planned_b
            assert len(woa_calls) == 1
            assert len(wob_calls) == 1

            # Live job execution and subsequent materializations share the same live entry.
            live_a = jobs[0].invoke()
            live_b = jobs[1].invoke()
            assert live_a is not planned_a
            assert live_b is not planned_b
            assert len(woa_calls) == 2
            assert len(wob_calls) == 2

            with compile_plan.retain_compiled_programs() as first_owner:
                first_state = plan._materialize(SimpleNamespace(config=cfg), device)
            with compile_plan.retain_compiled_programs() as second_owner:
                second_state = plan._materialize(SimpleNamespace(config=cfg), device)

            assert first_state.a16_wo_a is live_a
            assert first_state.a16_wo_b is live_b
            assert second_state.a16_wo_a is live_a
            assert second_state.a16_wo_b is live_b
            assert len(woa_calls) == 2
            assert len(wob_calls) == 2
            assert woa_calls[1][0] == woa_calls[0][0]
            assert wob_calls[1][0] == wob_calls[0][0]
            assert wob_calls[0][1] == {"rhs_prefetch_ready": False}
            assert wob_calls[1][1] == {"rhs_prefetch_ready": False}
            assert loaded == [live_a, live_b, live_a, live_b]

            live_woa_key = woa_calls[1][2]
            live_wob_key = wob_calls[1][3]
            first_retained = set(
                compile_plan.program_keys(tuple(first_owner.owners.values()))
            )
            second_retained = set(
                compile_plan.program_keys(tuple(second_owner.owners.values()))
            )
            assert {live_woa_key, live_wob_key} <= first_retained
            assert {live_woa_key, live_wob_key} <= second_retained

            # Flip each PDL env var independently to verify non-crossed context keys.
            monkeypatch.setenv("B12X_WO_TC_GEMV_PDL", "1")
            with compile_plan.retain_compiled_programs():
                woa_pdl_state = plan._materialize(SimpleNamespace(config=cfg), device)
            assert woa_pdl_state.a16_wo_a is not live_a
            assert woa_pdl_state.a16_wo_b is live_b
            assert len(woa_calls) == 3
            assert len(wob_calls) == 2

            monkeypatch.setenv("B12X_MXFP8_TC_GEMV_PDL", "1")
            with compile_plan.retain_compiled_programs():
                wob_pdl_state = plan._materialize(SimpleNamespace(config=cfg), device)
            assert wob_pdl_state.a16_wo_a is woa_pdl_state.a16_wo_a
            assert wob_pdl_state.a16_wo_b is not live_b
            assert len(woa_calls) == 3
            assert len(wob_calls) == 3

            # Flip DSMEM toggle with PDL fixed: both wrappers must miss, and planning
            # entries with DSMEM disabled still stay isolated from live materialization.
            monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
            with compile_plan.plan_compilations():
                planned_no_dsmem_a = jobs[0].invoke()
                planned_no_dsmem_b = jobs[1].invoke()
            assert len(woa_calls) == 4
            assert len(wob_calls) == 4
            with compile_plan.retain_compiled_programs():
                no_dsmem_state = plan._materialize(SimpleNamespace(config=cfg), device)
            assert no_dsmem_state.a16_wo_a is not planned_no_dsmem_a
            assert no_dsmem_state.a16_wo_b is not planned_no_dsmem_b
            assert no_dsmem_state.a16_wo_a is not woa_pdl_state.a16_wo_a
            assert no_dsmem_state.a16_wo_b is not wob_pdl_state.a16_wo_b
            assert len(woa_calls) == 5
            assert len(wob_calls) == 5
    finally:
        scope.clear()


def test_wo_a16_dsmem_selection_reevaluates_occupancy_in_no_compilation_phase(
    monkeypatch,
):
    import torch

    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv
    from b12x.preparation._measurement import no_compilation

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    monkeypatch.setenv("B12X_WO_TC_GEMV_PDL", "0")
    monkeypatch.setenv("B12X_MXFP8_TC_GEMV_PDL", "0")
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _dev: True)
    monkeypatch.setattr(
        dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: None
    )
    monkeypatch.setattr(
        dsmem.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=188),
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})
    # 64-block grid with split_k=4 and 32 active clusters fails single-wave
    # occupancy outside no_compilation() and passes inside no_compilation().
    monkeypatch.setattr(dsmem, "query_cluster_occupancy", lambda *_a, **_kw: (4, 32))

    woa_inner_calls = []
    wob_inner_calls = []
    woa_launchers = {}
    wob_launchers = {}

    def fake_woa_cached(*args):
        use_dsmem = bool(args[-1])
        woa_inner_calls.append(use_dsmem)
        launcher = woa_launchers.get(use_dsmem)
        if launcher is None:
            raw = object()
            launcher = SimpleNamespace(
                __b12x_dependencies__=(raw,), use_dsmem=use_dsmem
            )
            woa_launchers[use_dsmem] = launcher
        return launcher

    def fake_wob_cached(*args):
        use_dsmem = bool(args[-1])
        wob_inner_calls.append(use_dsmem)
        launcher = wob_launchers.get(use_dsmem)
        if launcher is None:
            raw = object()
            launcher = SimpleNamespace(
                __b12x_dependencies__=(raw,), use_dsmem=use_dsmem
            )
            wob_launchers[use_dsmem] = launcher
        return launcher

    monkeypatch.setattr(
        _tc_gemv, "_compile_grouped_woa_tc_gemv_cached", fake_woa_cached
    )
    monkeypatch.setattr(
        _mxfp8_tc_gemv, "_compile_mxfp8_tc_gemv_cached", fake_wob_cached
    )

    # groups=1, rank=1024 -> 64 N-blocks; n=1024, n_per_cta=16 -> 64 N-blocks.
    woa_args = (0, 1, 1024, 4096, 8, 4, 4, False, 512, 448, 64, "int64")
    wob_args = (0, 1024, 512, 512, 8, 4, 4, 16)

    scope = program_cache.PreparationProgramCache()
    try:
        with scope.activate():
            # Phase 1: in-process compilation (outside no_compilation()).
            # Single-wave check (64 > 32) rejects DSMEM -> returns fallback (use_dsmem=False).
            compile_woa = wo_prep.compile_a16_wo_a(*woa_args)
            compile_wob = wo_prep.compile_a16_wo_b(*wob_args)
            assert compile_woa.use_dsmem is False
            assert compile_wob.use_dsmem is False
            assert woa_inner_calls == [True, False]
            assert wob_inner_calls == [True, False]

            # Phase 2: cache-only materialization inside no_compilation() in the SAME scope.
            # Must re-evaluate occupancy under _is_no_compile_phase() == True and return
            # the declared DSMEM launchers rather than reusing the cached fallback.
            with no_compilation():
                mat_woa = wo_prep.compile_a16_wo_a(*woa_args)
                mat_wob = wo_prep.compile_a16_wo_b(*wob_args)
                assert mat_woa.use_dsmem is True
                assert mat_wob.use_dsmem is True
                assert mat_woa is not compile_woa
                assert mat_wob is not compile_wob
                assert woa_inner_calls == [True, False, True]
                assert wob_inner_calls == [True, False, True]

                # Repeat call inside no_compilation() hits the preparation cache cleanly.
                assert wo_prep.compile_a16_wo_a(*woa_args) is mat_woa
                assert wo_prep.compile_a16_wo_b(*wob_args) is mat_wob
                assert len(woa_inner_calls) == 3
                assert len(wob_inner_calls) == 3

            # When DSMEM is disabled, compile-phase and no_compilation() share one entry.
            monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
            no_dsmem_woa = wo_prep.compile_a16_wo_a(*woa_args)
            no_dsmem_wob = wo_prep.compile_a16_wo_b(*wob_args)
            assert len(woa_inner_calls) == 4
            assert len(wob_inner_calls) == 4
            with no_compilation():
                assert wo_prep.compile_a16_wo_a(*woa_args) is no_dsmem_woa
                assert wo_prep.compile_a16_wo_b(*wob_args) is no_dsmem_wob
                assert len(woa_inner_calls) == 4
                assert len(wob_inner_calls) == 4
    finally:
        scope.clear()


def test_fused_verify_compile_job_and_materialize_share_preparation_cache(monkeypatch):
    from contextlib import nullcontext
    import torch

    from b12x.preparation import DetectedDevice, DeviceIdentity
    from b12x.sequence import short_conv
    from b12x.sequence.gdn_decode import _fused_verify
    from b12x.sequence.gdn_decode._tuning import GdnQuery

    device = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 0), 110, "synthetic SM120")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())

    fv_compiles = []

    def fake_fv_compile(*_args, **_kwargs):
        program = compile_plan.CompiledCuTeProgram(
            lambda: None,
            ProgramKey("cute", f"{200 + len(fv_compiles):064x}", "fused_verify"),
        )
        fv_compiles.append(program)
        return program

    monkeypatch.setattr(_fused_verify, "b12x_compile", fake_fv_compile)
    monkeypatch.setattr(_fused_verify, "get_active_sm_count", lambda _ord: 4)
    monkeypatch.setattr(_fused_verify, "get_sm_version", lambda _ord: 120)
    monkeypatch.setattr(
        _fused_verify, "device_cluster_launch_supported", lambda _ord: True
    )
    monkeypatch.setattr(_fused_verify, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(
        _fused_verify, "_fake_pointer", lambda *_args, **_kwargs: object()
    )

    kh, vh, seqs, spec = 2, 4, 1, 2
    window = spec + 1
    tokens = seqs * window
    slots = seqs + 2
    channels = (2 * kh + vh) * 128
    conv_caps = short_conv.Caps(
        device=torch.device("cpu"),
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        max_speculative_tokens=spec,
    )
    conv_state = torch.empty((slots, channels, 3 + spec), dtype=torch.bfloat16)
    conv_weight = torch.empty((channels, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty((128,), dtype=torch.bfloat16)
    conv_plan = short_conv.plan(
        conv_caps,
        invocation=short_conv.invocation_from_tensors(
            x=torch.empty((tokens, channels), dtype=torch.bfloat16),
            conv_weight=conv_weight,
            query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
            state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
            state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
            num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
            num_seqs=torch.zeros((1,), dtype=torch.int32),
            num_tokens=torch.zeros((1,), dtype=torch.int32),
            conv_state=conv_state,
            out=torch.empty((tokens, channels), dtype=torch.bfloat16),
        ),
    )
    gdn_query = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )
    fv_plan = _fused_verify.plan_kda_fused_verify(
        gdn_query,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=window,
    )
    (fv_job,) = fv_plan._compile_jobs(None, device)
    assert fv_job.factory == (
        "b12x.sequence.gdn_decode._fused_verify:_compile_fused_verify"
    )

    first_scope, second_scope = (
        program_cache.PreparationProgramCache() for _ in range(2)
    )
    try:
        with first_scope.activate():
            with compile_plan.plan_compilations():
                planned_launch = fv_job.invoke()
                assert fv_job.invoke() is planned_launch
            compiles_after_plan = len(fv_compiles)
            assert compiles_after_plan >= 1
            with compile_plan.retain_compiled_programs():
                job_launch = fv_job.invoke()
                assert job_launch is not planned_launch
                compiles_after_job = len(fv_compiles)
                assert compiles_after_job == 2 * compiles_after_plan
                assert job_launch.block_v == 32
                fv_state = fv_plan._materialize(SimpleNamespace(config=None), device)
                assert len(fv_compiles) == compiles_after_job
                assert fv_state.launch is job_launch
                assert fv_state.launch.block_v == 32
                # Active SM count crossing 4 -> 3 with max_seqs=1 must miss and switch block_v 32 -> 128.
                monkeypatch.setattr(
                    _fused_verify, "get_active_sm_count", lambda _ord: 3
                )
                sm3_state = fv_plan._materialize(SimpleNamespace(config=None), device)
                assert sm3_state.launch is not job_launch
                assert sm3_state.launch.block_v == 128
                assert len(fv_compiles) == 3 * compiles_after_plan
                # Disabling hardware cluster launch must miss the cache and switch block_v 32 -> 128.
                monkeypatch.setattr(
                    _fused_verify, "get_active_sm_count", lambda _ord: 4
                )
                monkeypatch.setattr(
                    _fused_verify,
                    "device_cluster_launch_supported",
                    lambda _ord: False,
                )
                nocluster_state = fv_plan._materialize(
                    SimpleNamespace(config=None), device
                )
                assert nocluster_state.launch is not job_launch
                assert nocluster_state.launch.block_v == 128
                assert len(fv_compiles) == 4 * compiles_after_plan
                monkeypatch.setattr(
                    _fused_verify,
                    "device_cluster_launch_supported",
                    lambda _ord: True,
                )
                with second_scope.activate():
                    second_launch = fv_job.invoke()
                    assert second_launch is not job_launch
                    assert second_launch.block_v == 32
                    assert len(fv_compiles) == 5 * compiles_after_plan
    finally:
        first_scope.clear()
        second_scope.clear()


def test_fused_verify_compile_job_preserves_host_cluster_fallback_in_offline_worker(
    monkeypatch,
):
    from contextlib import nullcontext
    import torch

    from b12x.preparation import DetectedDevice, DeviceIdentity
    from b12x.sequence import short_conv
    from b12x.sequence.gdn_decode import _fused_verify
    from b12x.sequence.gdn_decode._tuning import GdnQuery

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(_fused_verify, "get_active_sm_count", lambda _ord: 4)
    monkeypatch.setattr(_fused_verify, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(
        _fused_verify, "_fake_pointer", lambda *_args, **_kwargs: object()
    )

    def fake_fv_compile(*_args, compile_spec, **_kwargs):
        return compile_plan.CompiledCuTeProgram(
            lambda: None,
            ProgramKey("cute", compile_spec.hash_key, compile_spec.kernel_id),
        )

    monkeypatch.setattr(_fused_verify, "b12x_compile", fake_fv_compile)

    kh, vh, seqs, spec = 2, 4, 1, 2
    window = spec + 1
    tokens = seqs * window
    slots = seqs + 2
    channels = (2 * kh + vh) * 128
    conv_caps = short_conv.Caps(
        device=torch.device("cpu"),
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        max_speculative_tokens=spec,
    )
    conv_state = torch.empty((slots, channels, 3 + spec), dtype=torch.bfloat16)
    conv_weight = torch.empty((channels, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty((128,), dtype=torch.bfloat16)
    conv_plan = short_conv.plan(
        conv_caps,
        invocation=short_conv.invocation_from_tensors(
            x=torch.empty((tokens, channels), dtype=torch.bfloat16),
            conv_weight=conv_weight,
            query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
            state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
            state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
            num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
            num_seqs=torch.zeros((1,), dtype=torch.int32),
            num_tokens=torch.zeros((1,), dtype=torch.int32),
            conv_state=conv_state,
            out=torch.empty((tokens, channels), dtype=torch.bfloat16),
        ),
    )
    gdn_query = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )
    fv_plan = _fused_verify.plan_kda_fused_verify(
        gdn_query,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=window,
    )

    # Host SM120 with device_cluster_launch_supported=False must keep block_v=128
    # and identical ProgramKeys inside CompilePool offline workers.
    sm120_dev = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 0), 110, "synthetic SM120")
    )
    monkeypatch.setattr(_fused_verify, "_is_offline_compile_worker", lambda: False)
    monkeypatch.setattr(_fused_verify, "get_sm_version", lambda _ord: 120)
    monkeypatch.setattr(
        _fused_verify, "device_cluster_launch_supported", lambda _ord: False
    )
    (nocluster_job,) = fv_plan._compile_jobs(None, sm120_dev)
    assert dict(nocluster_job.kwargs)["cluster_supported"] is False

    host_scope, worker_scope = (
        program_cache.PreparationProgramCache() for _ in range(2)
    )
    try:
        with host_scope.activate(), compile_plan.plan_compilations():
            planned_launch = nocluster_job.invoke()
        assert planned_launch.block_v == 128
        planned_keys = compile_plan.program_keys(planned_launch)

        # Simulate CompilePool offline worker where _is_offline_compile_worker() is True.
        monkeypatch.setattr(_fused_verify, "_is_offline_compile_worker", lambda: True)
        monkeypatch.setattr(
            _fused_verify,
            "device_cluster_launch_supported",
            lambda _ord: pytest.fail("offline worker must not query CUDA driver"),
        )
        with worker_scope.activate(), compile_plan.retain_compiled_programs():
            worker_launch = nocluster_job.invoke()
        assert worker_launch.block_v == 128
        assert compile_plan.program_keys(worker_launch) == planned_keys
    finally:
        host_scope.clear()
        worker_scope.clear()

    # Cluster-capable SM90 and SM103 hosts keep block_v=32 in CompilePool workers.
    for sm, cc in ((90, (9, 0)), (103, (10, 3))):
        dev = DetectedDevice(0, DeviceIdentity("nvidia", cc, 132, f"synthetic SM{sm}"))
        monkeypatch.setattr(_fused_verify, "_is_offline_compile_worker", lambda: False)
        monkeypatch.setattr(_fused_verify, "get_sm_version", lambda _ord, _sm=sm: _sm)
        monkeypatch.setattr(
            _fused_verify, "device_cluster_launch_supported", lambda _ord: True
        )
        (sm_job,) = fv_plan._compile_jobs(None, dev)
        assert dict(sm_job.kwargs)["cluster_supported"] is True

        scope = program_cache.PreparationProgramCache()
        try:
            monkeypatch.setattr(
                _fused_verify, "_is_offline_compile_worker", lambda: True
            )
            monkeypatch.setattr(
                _fused_verify,
                "device_cluster_launch_supported",
                lambda _ord: pytest.fail("offline worker must not query CUDA driver"),
            )
            with scope.activate(), compile_plan.retain_compiled_programs():
                sm_launch = sm_job.invoke()
            assert sm_launch.block_v == 32
        finally:
            scope.clear()


def test_swiglu_down_compile_job_and_materialize_share_immutable_bundle(monkeypatch):
    from contextlib import nullcontext
    import torch

    from b12x.gemm.blockscaled import _epilogues
    from b12x.preparation import DetectedDevice, DeviceIdentity

    device = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 0), 110, "synthetic SM120")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())

    swiglu_quant_calls = []
    swiglu_dense_calls = []

    def fake_swiglu_quant(*args, **kwargs):
        program = compile_plan.CompiledCuTeProgram(
            lambda: None,
            ProgramKey(
                "cute", f"{300 + int(args[0]) + int(kwargs['sm_count']):064x}", "sq"
            ),
        )
        swiglu_quant_calls.append(program)
        return program

    def fake_swiglu_dense(*_args, **kwargs):
        program = compile_plan.CompiledCuTeProgram(
            lambda: None,
            ProgramKey("cute", f"{400 + int(kwargs['device_ordinal']):064x}", "sd"),
        )
        swiglu_dense_calls.append(program)
        return program

    monkeypatch.setattr(
        _epilogues, "_get_compiled_swiglu_mxfp8_rows_quant", fake_swiglu_quant
    )
    monkeypatch.setattr(_epilogues, "_get_compiled_dense_gemm", fake_swiglu_dense)
    monkeypatch.setattr(_epilogues, "_cached_alpha_one", lambda _dev: torch.ones(1))

    swiglu_query = _epilogues.SwiGLUDownQuery(
        rows=4,
        width=256,
        padded_k=256,
        out_features=256,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
    )
    swiglu_plan = _epilogues.plan_swiglu_down(swiglu_query, device=torch.device("cpu"))
    (swiglu_job,) = swiglu_plan._compile_jobs(None, device)
    assert swiglu_job.factory == "b12x.gemm.blockscaled._epilogues:compile_swiglu_down"

    from b12x._lib import compile_pool

    described = compile_pool.describe_compilation(swiglu_job)
    assert set(described.programs) == {
        swiglu_quant_calls[0].__b12x_programs__[0],
        swiglu_dense_calls[0].__b12x_programs__[0],
    }

    scope = program_cache.PreparationProgramCache()
    try:
        with scope.activate():
            with compile_plan.plan_compilations():
                planned_programs = swiglu_job.invoke()
                assert swiglu_job.invoke() is planned_programs
            assert len(swiglu_quant_calls) == 2
            assert len(swiglu_dense_calls) == 2
            with compile_plan.retain_compiled_programs() as owner:
                job_programs = swiglu_job.invoke()
                assert job_programs is not planned_programs
                assert len(swiglu_quant_calls) == 3
                assert len(swiglu_dense_calls) == 3
                with pytest.raises(TypeError):
                    job_programs["dense"] = None
                with pytest.raises(TypeError):
                    del job_programs["dense"]
                swiglu_state = swiglu_plan._materialize(
                    SimpleNamespace(config=None), device
                )
                assert len(swiglu_quant_calls) == 3
                assert len(swiglu_dense_calls) == 3
                assert swiglu_state.swiglu_quant is job_programs["swiglu_quant"]
                assert swiglu_state.dense is job_programs["dense"]
                expected_live_keys = set(described.programs)
                assert len(expected_live_keys) == 2
                assert (
                    set(compile_plan.program_keys(job_programs)) == expected_live_keys
                )
                retained = set(compile_plan.program_keys(tuple(owner.owners.values())))
                assert expected_live_keys <= retained
            with compile_plan.retain_compiled_programs() as bundle_owner:
                compile_plan.load_programs(job_programs)
                bundle_retained = set(
                    compile_plan.program_keys(tuple(bundle_owner.owners.values()))
                )
                assert bundle_retained == expected_live_keys
    finally:
        scope.clear()


def test_selected_gather_compile_job_reuses_and_retains_across_owners(monkeypatch):
    from b12x._lib.compile_pool import CompileJob
    from b12x.comm.pcie import _runtime_gather_cute

    gather_compiles = []

    def fake_gather_compile(*_args, **_kwargs):
        key = ProgramKey("cute", f"{500 + len(gather_compiles):064x}", "gather")
        program = compile_plan.CompiledCuTeProgram(lambda: None, key)
        gather_compiles.append((program, key))
        return program

    monkeypatch.setattr(_runtime_gather_cute, "compile_kernel", fake_gather_compile)
    monkeypatch.setattr(_runtime_gather_cute, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(
        _runtime_gather_cute, "make_ptr", lambda *_args, **_kwargs: object()
    )

    job = CompileJob.create(
        "b12x.comm.pcie._runtime_gather_cute:compile_selected_gather",
        4,
        0,
        8,
        128,
        8,
        64,
        "ring",
    )
    first_gather, second_gather = (
        program_cache.PreparationProgramCache() for _ in range(2)
    )
    try:
        with first_gather.activate():
            with compile_plan.plan_compilations():
                planned_run = job.invoke()
                assert job.invoke() is planned_run
            assert len(gather_compiles) == 1
            with compile_plan.retain_compiled_programs() as first_owner:
                run_a = compile_plan.load_programs(job.invoke())
            assert run_a is not planned_run
            with compile_plan.retain_compiled_programs() as second_owner:
                run_a_hit = compile_plan.load_programs(
                    _runtime_gather_cute.compile_selected_gather(
                        4, 0, 8, 128, 8, 64, "ring"
                    )
                )
            assert run_a_hit is run_a
            assert len(gather_compiles) == 2
            expected_key = gather_compiles[1][1]
            assert expected_key in compile_plan.program_keys(
                tuple(first_owner.owners.values())
            )
            assert expected_key in compile_plan.program_keys(
                tuple(second_owner.owners.values())
            )
            with second_gather.activate():
                run_b = job.invoke()
                assert run_b is not run_a
                assert len(gather_compiles) == 3
    finally:
        first_gather.clear()
        second_gather.clear()

    assert (
        _runtime_gather_cute.compile_selected_gather(4, 0, 8, 128, 8, 64, "ring")
        is not run_a
    )
    assert len(gather_compiles) == 4
