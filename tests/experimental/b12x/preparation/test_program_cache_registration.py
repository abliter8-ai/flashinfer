"""CPU regression tests proving b12x compiler memos are reachable by program_cache eviction."""

from __future__ import annotations

import weakref
from contextlib import contextmanager, nullcontext
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from b12x._lib import program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    attach_programs,
    evict_planning_artifacts,
    program_keys,
)


def _compiled_stub(program: ProgramKey) -> Mock:
    return Mock(__b12x_programs__=(program,), __b12x_dependencies__=())


@contextmanager
def _isolated_program_cache(monkeypatch, cache_obj: program_cache.program_cache):
    """Snapshot a program_cache and scope registry evictions solely to it."""
    assert any(existing is cache_obj for existing in tuple(program_cache._CACHES))
    with cache_obj._lock:
        saved_values = dict(cache_obj._values)
        saved_hits, saved_misses = cache_obj._hits, cache_obj._misses
        cache_obj._values.clear()
        cache_obj._hits = cache_obj._misses = 0
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet([cache_obj]))
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [])
    try:
        yield
    finally:
        with cache_obj._lock:
            cache_obj._values.clear()
            cache_obj._values.update(saved_values)
            cache_obj._hits, cache_obj._misses = saved_hits, saved_misses


@contextmanager
def _isolated_mapping_cache(monkeypatch, cache: dict):
    """Snapshot a registered mapping cache (plus mirrors) and scope evictions solely to it."""
    entries = [entry for entry in program_cache._MAPPING_CACHES if entry[0] is cache]
    assert len(entries) == 1, "mapping cache must be registered once"
    _, mirrors, lock = entries[0]
    guard = lock if lock is not None else nullcontext()
    with guard:
        saved_cache = dict(cache)
        saved_mirrors = [dict(mirror) for mirror in mirrors]
        cache.clear()
        for mirror in mirrors:
            mirror.clear()
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", entries)
    try:
        yield mirrors, lock
    finally:
        with guard:
            cache.clear()
            cache.update(saved_cache)
            for mirror, saved in zip(mirrors, saved_mirrors, strict=True):
                mirror.clear()
                mirror.update(saved)


@pytest.mark.parametrize(
    "module_name,factory_name,compile_attr,args,extra_patches",
    [
        (
            "b12x.attention.mla_compress._cute",
            "compile_compress",
            "compile_cute",
            (1, 256, 1, 1, 0),
            ("make_ptr", "current_cuda_stream", "torch_device"),
        ),
        (
            "b12x.norm.vision",
            "_compile",
            "compile_cute",
            ("gelu", 128, 1, 1, 0),
            ("make_ptr", "current_cuda_stream", "torch_device"),
        ),
        (
            "b12x.comm.pcie._dma_kernels",
            "_compiled_flag",
            "b12x_compile",
            (False,),
            ("_fake_ptr", "current_cuda_stream"),
        ),
        (
            "b12x.comm.pcie._dma_kernels",
            "_compiled_add",
            "b12x_compile",
            ("bf16", False),
            ("_fake_ptr", "current_cuda_stream"),
        ),
        (
            "b12x.comm.pcie._dma_kernels",
            "_compiled_quant",
            "b12x_compile",
            ("mx",),
            ("_fake_ptr", "current_cuda_stream"),
        ),
        (
            "b12x.comm.pcie._dma_kernels",
            "_compiled_dequant_store",
            "b12x_compile",
            ("mx",),
            ("_fake_ptr", "current_cuda_stream"),
        ),
        (
            "b12x.comm.pcie._dma_kernels",
            "_compiled_dequant_accum",
            "b12x_compile",
            ("mx", 2),
            ("_fake_ptr", "current_cuda_stream"),
        ),
        (
            "b12x.comm.pcie._dma_kernels",
            "_compiled_dequant_add_quant",
            "b12x_compile",
            ("mx", True),
            ("_fake_ptr", "current_cuda_stream"),
        ),
        (
            "b12x._lib.quant.x4t_packed_scales",
            "_compiled_packed_scale",
            "b12x_compile",
            (128, 256, 32, 0, False, False),
            ("make_ptr", "current_cuda_stream"),
        ),
        (
            "b12x._lib.quant.x4t_scales",
            "_compiled_x4t_base",
            "b12x_compile",
            (128, 256, False, 0, False, 128),
            ("make_ptr", "current_cuda_stream"),
        ),
        (
            "b12x._lib.quant.x4t_scales",
            "_compiled_x4t_scatter",
            "b12x_compile",
            (128, 256, False, 0, False, 128),
            ("make_ptr", "current_cuda_stream"),
        ),
        (
            "b12x.gemm.wo_projection._quant_cute",
            "_get_compiled_wo_quant",
            "b12x_compile",
            (
                "grouped",
                128,
                128,
                torch.bfloat16,
                False,
                128,
                64,
                64,
                torch.int32,
                torch.bfloat16,
            ),
            ("make_ptr", "current_cuda_stream"),
        ),
    ],
)
def test_program_cache_factory_evicts_planning_and_unretained_entries(
    monkeypatch, module_name, factory_name, compile_attr, args, extra_patches
):
    mod = import_module(module_name)
    factory = getattr(mod, factory_name)
    assert isinstance(factory, program_cache.program_cache)

    program = ProgramKey("cute", f"test-{module_name}-{factory_name}")
    unrelated = ProgramKey("cute", f"unrelated-{factory_name}")
    deferred = DeferredCuTeKernel(program, ("test", factory_name))
    compiled_1 = _compiled_stub(program)
    compiled_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    monkeypatch.setattr(mod, compile_attr, compile_mock)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    if "make_ptr" in extra_patches:
        monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    if "_fake_ptr" in extra_patches:
        monkeypatch.setattr(mod, "_fake_ptr", lambda *a, **kw: 0)
    if "current_cuda_stream" in extra_patches:
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    if "torch_device" in extra_patches:
        monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

    with _isolated_program_cache(monkeypatch, factory):
        planned = factory(*args)
        assert factory(*args) is planned
        assert compile_mock.call_count == 1
        assert program_keys(planned) == (program,)

        assert evict_planning_artifacts((unrelated,)) == 0
        assert factory(*args) is planned

        assert evict_planning_artifacts((program,)) == 1
        ready = factory(*args)
        assert ready is not planned
        assert compile_mock.call_count == 2
        assert program_keys(ready) == (program,)

        # Compiled entries survive planning eviction and targeted retention,
        # and are reclaimed cleanly by evict_unretained without TypeError.
        assert evict_planning_artifacts((program,)) == 0
        assert factory(*args) is ready
        program_cache.evict_unretained((program,))
        assert factory(*args) is ready
        assert program_cache.evict_unretained(()) >= 1
        rebuilt = factory(*args)
        assert rebuilt is not ready
        assert compile_mock.call_count == 3


def test_vision_preparation_uses_registered_compile_memo(monkeypatch):
    from b12x.norm import _vision_preparation as vp
    from b12x.norm import vision

    program = ProgramKey("cute", "test-vision-prep")
    deferred = DeferredCuTeKernel(program, ("test", "vision"))
    compiled = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled))

    monkeypatch.setattr(vision, "compile_cute", compile_mock)
    monkeypatch.setattr(vision, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(vision, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        vision, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

    with _isolated_program_cache(monkeypatch, vision._compile):
        query = vp.VisionQuery(operation="gelu", channels=128, heads=1, ratio=1)
        payload = vp.TUNING.encode_query(query)
        planned = vp.compile_vision(payload, 0)
        assert planned is deferred
        assert compile_mock.call_count == 1

        assert evict_planning_artifacts((program,)) == 1
        plan = vp.plan(query, device="cuda:0")
        state = plan._materialize(None, None)
        assert state.compiled is compiled
        assert state.types == vision._POINTER_TYPES
        assert compile_mock.call_count == 2


def test_paged_index_remap_factory_evicts_planning_and_unretained(monkeypatch):
    from b12x.attention.sparse_mla import _paged_index_remap as mod

    program = ProgramKey("cute", "test-paged-index-remap")
    deferred = DeferredCuTeKernel(program, ("test", "remap"))
    compiled_1 = _compiled_stub(program)
    compiled_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    monkeypatch.setattr(mod, "compile_cute", compile_mock)
    monkeypatch.setattr(mod, "_signature", lambda _binding: (8, 64, False))
    monkeypatch.setattr(mod, "_launch", lambda _binding: ("entry", (), "spec"))

    with _isolated_mapping_cache(monkeypatch, mod._CACHE) as (_, lock):
        assert lock is mod._LOCK
        planned = mod._compile(binding=object())
        assert planned is deferred
        assert mod._compile(binding=object()) is planned
        assert compile_mock.call_count == 1
        assert program_keys(planned) == (program,)

        assert evict_planning_artifacts((program,)) == 1
        assert not mod._CACHE
        ready = mod._compile(binding=object())
        assert ready is compiled_1
        assert compile_mock.call_count == 2

        program_cache.evict_unretained((program,))
        assert mod._compile(binding=object()) is compiled_1
        assert program_cache.evict_unretained(()) >= 1
        assert not mod._CACHE
        assert mod._compile(binding=object()) is compiled_2
        assert compile_mock.call_count == 3


def test_mtp_cute_norm_factory_evicts_cache_and_warmed_mirror(monkeypatch):
    from b12x.sequence.mtp_feedback import _cute_norm as mod

    program = ProgramKey("cute", "test-mtp-cute-norm")
    deferred = DeferredCuTeKernel(program, ("test", "mtp"))
    compiled_1 = _compiled_stub(program)
    compiled_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    monkeypatch.setattr(mod, "compile_cute", compile_mock)
    monkeypatch.setattr(mod, "run_compiled", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod, "_pointer", lambda _t: 0)
    monkeypatch.setattr(mod, "_fake_pointer", lambda: 0)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    dummy = torch.empty((1, 128), dtype=torch.bfloat16)
    call_args = ("token", object(), dummy, dummy, dummy, 1e-6)
    call_kwargs = {"tokens": 1, "streams": 1, "hidden_size": 128}
    expected_key = (0, ("token", 1, 128))

    with _isolated_mapping_cache(monkeypatch, mod._CACHE) as (mirrors, lock):
        assert mirrors == (mod._WARMED,)
        assert lock is mod._LOCK

        mod._launch(*call_args, **call_kwargs)
        assert compile_mock.call_count == 1
        assert mod._CACHE[expected_key] is deferred
        assert mod._WARMED[expected_key] is deferred

        assert evict_planning_artifacts((program,)) == 1
        assert expected_key not in mod._CACHE
        assert expected_key not in mod._WARMED

        mod._launch(*call_args, **call_kwargs)
        assert compile_mock.call_count == 2
        assert mod._CACHE[expected_key] is compiled_1
        assert mod._WARMED[expected_key] is compiled_1

        program_cache.evict_unretained((program,))
        assert expected_key in mod._CACHE
        assert expected_key in mod._WARMED

        assert program_cache.evict_unretained(()) >= 1
        assert expected_key not in mod._CACHE
        assert expected_key not in mod._WARMED

        mod._launch(*call_args, **call_kwargs)
        assert compile_mock.call_count == 3
        assert mod._CACHE[expected_key] is compiled_2


@pytest.mark.parametrize(
    "module_name,factory_name,cache_attr,args,patch_make_ptr",
    [
        (
            "b12x.quantization.mxfp6",
            "compile_bf16_to_fp6_tma",
            "_KERNEL_CACHE_FP6",
            (128, 128, "e3m2", "packed", False),
            True,
        ),
        (
            "b12x.quantization.mxfp6.bf16_to_fp6_small_m",
            "compile_bf16_to_fp6_small_m",
            "_KERNEL_CACHE",
            (1, 128, "e3m2", False),
            True,
        ),
        (
            "b12x.quantization.mxfp6.fp6_row_gs",
            "compile_fp6_row_gs",
            "_KERNEL_CACHE",
            (128, 128, "e4m3"),
            False,
        ),
    ],
)
def test_mxfp6_factories_evict_planning_and_unretained_entries(
    monkeypatch, module_name, factory_name, cache_attr, args, patch_make_ptr
):
    mod = import_module(module_name)
    factory = getattr(mod, factory_name)
    cache = getattr(mod, cache_attr)

    program = ProgramKey("cute", f"test-{factory_name}")
    deferred = DeferredCuTeKernel(program, ("test", factory_name))
    compiled_1 = _compiled_stub(program)
    compiled_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    if patch_make_ptr:
        monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    if hasattr(mod, "get_active_sm_count"):
        monkeypatch.setattr(mod, "get_active_sm_count", lambda *_a, **_kw: 8)

    with _isolated_mapping_cache(monkeypatch, cache):
        planned = factory(*args)
        assert factory(*args) is planned
        assert compile_mock.call_count == 1
        assert program_keys(planned) == (program,)

        assert evict_planning_artifacts((program,)) == 1
        assert not cache

        ready = factory(*args)
        assert ready is not planned
        assert compile_mock.call_count == 2
        assert program_keys(ready) == (program,)

        program_cache.evict_unretained((program,))
        assert factory(*args) is ready
        assert program_cache.evict_unretained(()) >= 1
        assert not cache

        rebuilt = factory(*args)
        assert rebuilt is not ready
        assert compile_mock.call_count == 3


@pytest.mark.parametrize("three_tier", [False, True])
def test_mixed_trellis_caches_attach_programs_and_evict_cleanly(
    monkeypatch, three_tier
):
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis

    tag = "3" if three_tier else "2"
    p_main_1 = ProgramKey("cute", f"test-mixed-trellis-{tag}-main-1")
    p_topk_1 = ProgramKey("cute", f"test-mixed-trellis-{tag}-topk-1")
    p_main_2 = ProgramKey("cute", f"test-mixed-trellis-{tag}-main-2")
    p_topk_a = ProgramKey("cute", f"test-mixed-trellis-{tag}-topk-a")
    p_topk_b = ProgramKey("cute", f"test-mixed-trellis-{tag}-topk-b")

    deferred_main = DeferredCuTeKernel(p_main_1, ("test", f"mt-{tag}-main"))
    deferred_topk = DeferredCuTeKernel(p_topk_1, ("test", f"mt-{tag}-topk"))
    compiled_main = _compiled_stub(p_main_2)
    compiled_topk_a = _compiled_stub(p_topk_a)
    compiled_topk_b = _compiled_stub(p_topk_b)

    topk_plan = attach_programs(SimpleNamespace(tag="topk-plan"), deferred_topk)
    topk_comp_a = attach_programs(SimpleNamespace(tag="topk-comp-a"), compiled_topk_a)
    topk_comp_b = attach_programs(SimpleNamespace(tag="topk-comp-b"), compiled_topk_b)

    compile_mock = Mock(side_effect=(deferred_main, compiled_main))
    topk_mock = Mock(side_effect=(topk_plan, topk_comp_a, topk_comp_b))

    monkeypatch.setattr(mixed_trellis, "b12x_compile", compile_mock)
    monkeypatch.setattr(mixed_trellis, "compile_w4a16_topk_sum", topk_mock)
    monkeypatch.setattr(
        mixed_trellis,
        "_trellis256_execution_lut",
        lambda *_a, **_kw: torch.empty(1, dtype=torch.uint8),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mixed_trellis, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mixed_trellis, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        mixed_trellis, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
    )

    kwargs = dict(
        size_m=1,
        hidden_size=256,
        intermediate_size=256,
        top_k=2,
        max_m_blocks=4,
        sms=80,
        max_shared_mem=100 * 1024,
        force_tile_config=(128, 128, 128, 128),
        tier0_num_experts=2,
        tier1_num_experts=2,
        tier0_bits=3,
        tier1_bits=4,
        trellis_codebook="mcg",
    )
    if three_tier:
        kwargs["tier2_num_experts"] = 2
        kwargs["tier2_bits"] = 5
        fn = mixed_trellis.compile_mixed_trellis3
        cache = mixed_trellis._CACHE3
    else:
        fn = mixed_trellis.compile_mixed_trellis
        cache = mixed_trellis._CACHE

    with _isolated_mapping_cache(monkeypatch, cache):
        planned = fn(**kwargs)
        assert compile_mock.call_count == 1
        assert program_keys(planned) == (p_main_1, p_topk_1)

        assert evict_planning_artifacts((p_main_1,)) == 1
        assert not cache

        ready = fn(**kwargs)
        assert compile_mock.call_count == 2
        assert program_keys(ready) == (p_main_2, p_topk_a)

        # Cache hit goes through replace(...) and must attach the caller's new top-k key.
        hit = fn(**{**kwargs, "tier0_num_experts": 3})
        assert compile_mock.call_count == 2
        assert hit.tier0_num_experts == 3
        assert hit.topk_sum is topk_comp_b
        assert program_keys(hit) == (p_main_2, p_topk_b)

        program_cache.evict_unretained((p_main_2, p_topk_a))
        assert len(cache) == 1
        assert program_cache.evict_unretained(()) >= 1
        assert not cache
