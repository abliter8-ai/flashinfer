"""Validation, numerical parity, and replay tests for the fused MoE exit."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from b12x.moe import _fused_moe_combine_norm as moe_exit


@pytest.mark.parametrize("hidden_size", [0, -1, 16385])
def test_rejects_invalid_hidden_size(hidden_size):
    with pytest.raises(ValueError, match="hidden_size"):
        moe_exit.FusedMoeCombineResidualNormKernel(hidden_size, 2)


@pytest.mark.parametrize("top_k", [0, 1, 17, -2])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        moe_exit.FusedMoeCombineResidualNormKernel(128, top_k)


@pytest.mark.parametrize("norm_dtype", ["fp16", "float32", "none", 32])
def test_rejects_unknown_norm_dtype(norm_dtype):
    with pytest.raises(ValueError, match="norm_dtype"):
        moe_exit.FusedMoeCombineResidualNormKernel(128, 2, norm_dtype=norm_dtype)


def test_support_gate_combines_device_and_toolchain(monkeypatch):
    from b12x._lib import gating

    monkeypatch.setattr(gating, "is_b12x", lambda device: device == "target")
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: True)
    assert moe_exit.is_supported("target")
    assert not moe_exit.is_supported("other")
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: False)
    assert not moe_exit.is_supported("target")


def test_cpu_inputs_are_rejected_before_device_compilation():
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
    expert_outputs = torch.zeros((4, 8), dtype=torch.bfloat16)
    indices = torch.arange(4, dtype=torch.int32).reshape(2, 2)
    weights = torch.full((2, 2), 0.5)
    output = torch.empty((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="contiguous CUDA"):
        kernel.run(expert_outputs, indices, weights, output)


def test_benchmark_dry_run_needs_no_cuda_and_defaults_to_exact_math():
    repo = Path(__file__).resolve().parents[4]
    completed = subprocess.run(
        [
            sys.executable,
            "benchmarks/experimental/b12x/bench_fused_moe_combine_norm.py",
            "--dry-run",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    assert report["dry_run"] is True
    assert report["fast_math"] is False
    assert report["cold_l2"] is True
    assert report["cuda_graph"] is True
    assert report["has_b12x_unfused_baseline"] is True


@pytest.mark.parametrize("bad_hidden", [True, False, 128.0, "128"])
def test_rejects_non_int_hidden_size(bad_hidden):
    with pytest.raises(ValueError, match="hidden_size"):
        moe_exit.FusedMoeCombineResidualNormKernel(bad_hidden, 4)


@pytest.mark.parametrize("bad_top_k", [True, False, 4.0, "4"])
def test_rejects_non_int_top_k(bad_top_k):
    with pytest.raises(ValueError, match="top_k"):
        moe_exit.FusedMoeCombineResidualNormKernel(128, bad_top_k)


def test_pdl_epilogue_sync_before_launch_dependents_cpu():
    import inspect

    src = inspect.getsource(moe_exit._FusedMoeExit.kernel)
    wait_pos = src.index("griddepcontrol_wait()")
    sync_pos = src.rindex("sync_threads()")
    launch_pos = src.rindex("griddepcontrol_launch_dependents()")
    assert wait_pos < sync_pos < launch_pos


def test_program_cache_registration_and_eviction_cpu():
    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot

    class _DummyCarrier:
        def __init__(self, key: ProgramKey) -> None:
            self.__b12x_programs__ = (key,)

    sentinel_key = (
        "cpu_eviction_test",
        (False, False, None, True, False, torch.float32),
    )
    prog_key = ProgramKey("cute", "0" * 64, "moe.fused_combine_residual_norm")
    carrier = _DummyCarrier(prog_key)
    try:
        with moe_exit._LOCK:
            moe_exit._CACHE[sentinel_key] = carrier
            moe_exit._WARMED[sentinel_key] = True
        snap = program_cache_snapshot()
        assert id(moe_exit._CACHE) in snap
        assert snap[id(moe_exit._CACHE)][0] is moe_exit._CACHE
        assert sentinel_key in snap[id(moe_exit._CACHE)][1]

        evict_unretained(frozenset((prog_key,)))
        with moe_exit._LOCK:
            assert sentinel_key in moe_exit._CACHE
            assert sentinel_key in moe_exit._WARMED

        evict_unretained(frozenset())
        with moe_exit._LOCK:
            assert sentinel_key not in moe_exit._CACHE
            assert sentinel_key not in moe_exit._WARMED
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(sentinel_key, None)
            moe_exit._WARMED.pop(sentinel_key, None)


def _require_device():
    if not moe_exit.is_supported():
        pytest.skip("SM120/SM121 and CuTe DSL required")
    return torch.device("cuda")


def _make_case(
    rows: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    *,
    shared: bool,
    residual: bool,
    norm_weight_dtype: torch.dtype,
):
    generator = torch.Generator(device="cpu").manual_seed(1729 + rows + hidden + top_k)
    expert_outputs = (
        (torch.randn((rows * top_k, hidden), generator=generator) * 0.25)
        .bfloat16()
        .to(device)
    )
    permutation = torch.randperm(rows * top_k, generator=generator, dtype=torch.int32)
    indices = permutation.reshape(rows, top_k).to(device)
    weights = torch.softmax(torch.randn((rows, top_k), generator=generator), dim=-1).to(
        device
    )
    shared_expert = (
        (torch.randn((rows, hidden), generator=generator) * 0.2).bfloat16().to(device)
        if shared
        else None
    )
    residual = (
        (torch.randn((rows, hidden), generator=generator) * 0.2).bfloat16().to(device)
        if residual
        else None
    )
    norm_weight = (
        (0.5 + torch.rand((hidden,), generator=generator))
        .to(norm_weight_dtype)
        .to(device)
    )
    return expert_outputs, indices, weights, shared_expert, residual, norm_weight


def _reference(
    expert_outputs,
    indices,
    weights,
    shared_expert,
    residual,
    norm_weight,
    norm_dtype,
    eps=1.0e-6,
):
    gathered = expert_outputs[indices.long()].float()
    combined = (gathered * weights.unsqueeze(-1)).sum(dim=1)
    if shared_expert is not None:
        combined = combined + shared_expert.float()
    if residual is not None:
        combined = combined + residual.float()
    if norm_dtype is None:
        return combined.bfloat16()
    dtype = torch.float64 if norm_dtype == "fp64" else torch.float32
    values = combined.to(dtype)
    inverse = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (values * inverse * norm_weight.to(dtype)).bfloat16()


@pytest.mark.parametrize(
    "rows,hidden,top_k,norm_dtype,shared,residual,weight_dtype",
    [
        (1, 128, 2, None, False, False, torch.float32),
        (3, 258, 3, None, True, True, torch.float32),
        (2, 512, 4, "fp32", False, False, torch.float32),
        (5, 1024, 8, "fp32", True, False, torch.bfloat16),
        (4, 2048, 16, "fp32", True, True, torch.float32),
        (2, 512, 2, "fp64", False, True, torch.float32),
        (3, 4096, 8, "fp64", True, True, torch.bfloat16),
    ],
)
def test_sm120_reference_parity(
    rows, hidden, top_k, norm_dtype, shared, residual, weight_dtype
):
    device = _require_device()
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=shared,
        residual=residual,
        norm_weight_dtype=weight_dtype,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    output = torch.full(
        (rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(
        hidden, top_k, norm_dtype=norm_dtype
    )
    kernel.run(
        expert_outputs,
        indices,
        weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight if norm_dtype is not None else None,
    )
    expected = _reference(*case, norm_dtype)
    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)


def test_sm120_cuda_graph_replay_uses_updated_inputs_without_allocation():
    device = _require_device()
    rows, hidden, top_k = 3, 512, 4
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=True,
        residual=True,
        norm_weight_dtype=torch.float32,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(hidden, top_k)
    kernel.run(
        expert_outputs,
        indices,
        weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
    )
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            kernel.run(
                expert_outputs,
                indices,
                weights,
                output,
                shared_expert=shared_expert,
                residual=residual,
                norm_weight=norm_weight,
            )
        expert_outputs.mul_(0.5)
        weights.copy_(torch.softmax(weights + 0.25, dim=-1))
        residual.mul_(-0.25)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()["allocation.all.allocated"]
        assert after == before
        expected = _reference(*case, "fp32")
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)
    finally:
        graph.reset()


def test_sm120_graph_replay_masks_inactive_routes_and_rejects_overlap():
    device = _require_device()
    experts = torch.arange(32, device=device, dtype=torch.bfloat16).view(4, 8)
    output = torch.empty_like(experts[:2])
    ids = torch.arange(4, dtype=torch.int32, device=device).view(2, 2)
    weights = torch.ones((2, 2), device=device)
    op = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
    with pytest.raises(ValueError, match="overlap"):
        op.run(experts, ids, weights, experts[1:3])
    op.run(experts, ids, weights, output)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            op.run(experts, ids, weights, output)
        ids.copy_(
            torch.tensor([[-1, 3], [4, 2**31 - 1]], dtype=torch.int32, device=device)
        )
        graph.replay()
        torch.testing.assert_close(output[0], experts[3])
        assert torch.count_nonzero(output[1]) == 0
    finally:
        graph.reset()


def test_sm120_graph_capture_rejects_cold_program():
    device = _require_device()
    rows, hidden, top_k = 1, 256, 2
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=False,
        residual=False,
        norm_weight_dtype=torch.float32,
    )
    expert_outputs, indices, weights, _, _, norm_weight = case
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(hidden, top_k, use_pdl=False)
    graph = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(RuntimeError, match="warm-run"):
            with torch.cuda.graph(graph):
                kernel.run(
                    expert_outputs,
                    indices,
                    weights,
                    output,
                    norm_weight=norm_weight,
                )
    finally:
        graph.reset()


def test_functional_wrapper_rejects_1d_inputs_with_value_error_cpu():
    bad_1d = torch.zeros((8,), dtype=torch.bfloat16)
    good_2d = torch.zeros((2, 8), dtype=torch.bfloat16)
    indices = torch.zeros((2, 2), dtype=torch.int32)
    weights = torch.ones((2, 2), dtype=torch.float32)
    out = torch.empty((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="expert_outputs must be 2D"):
        moe_exit.fused_moe_combine_residual_norm(bad_1d, indices, weights, out)
    with pytest.raises(ValueError, match="unpermute_indices must be 2D"):
        moe_exit.fused_moe_combine_residual_norm(
            good_2d, torch.zeros((4,), dtype=torch.int32), weights, out
        )


def test_warm_hit_skips_is_supported_cpu(monkeypatch):
    from unittest.mock import Mock

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        @property
        def is_cuda(self) -> bool:
            return True

    def _as_cuda(t: torch.Tensor) -> torch.Tensor:
        return torch.Tensor._make_subclass(_FakeCudaTensor, t)

    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)
    sentinel = object()
    support_calls = 0

    def _spy_supported(_dev=None):
        nonlocal support_calls
        support_calls += 1
        return True

    monkeypatch.setattr(moe_exit, "is_supported", _spy_supported)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(moe_exit, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(moe_exit, "run_compiled", Mock())

    try:
        with moe_exit._LOCK:
            moe_exit._CACHE[cache_key] = sentinel
            moe_exit._WARMED[cache_key] = sentinel
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        kernel.run(
            _as_cuda(torch.zeros((4, 8), dtype=torch.bfloat16)),
            _as_cuda(torch.zeros((2, 2), dtype=torch.int32)),
            _as_cuda(torch.ones((2, 2), dtype=torch.float32)),
            _as_cuda(torch.empty((2, 8), dtype=torch.bfloat16)),
        )
        assert support_calls == 0
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)


def test_compile_only_launches_under_fake_tensor_mode_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x._lib.compile_plan import (
        ProgramKey,
        compile_only_launches,
        observe_programs,
    )

    class _DummyCarrier:
        def __init__(self, key: ProgramKey) -> None:
            self.__b12x_programs__ = (key,)

    prog_key = ProgramKey("cute", "1" * 64, "moe.fused_combine_residual_norm")
    carrier = _DummyCarrier(prog_key)
    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)

    monkeypatch.setattr(moe_exit, "is_supported", lambda _dev=None: True)
    monkeypatch.setattr(
        moe_exit.FusedMoeCombineResidualNormKernel,
        "_compile",
        lambda self, device, norm_weight_dtype, k: carrier,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        with FakeTensorMode():
            experts = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:0")
            indices = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
            weights = torch.empty((2, 2), dtype=torch.float32, device="cuda:0")
            output = torch.empty((2, 8), dtype=torch.bfloat16, device="cuda:0")
            # Distinct FakeTensors must NOT false-trigger overlap check!
            with compile_only_launches(), observe_programs() as observed:
                res = kernel.run(experts, indices, weights, output)
            assert res is output
            assert prog_key in set(observed)
            # Overlapping FakeTensor view MUST still raise ValueError!
            with pytest.raises(ValueError, match="overlap"):
                with compile_only_launches():
                    kernel.run(experts, indices, weights, experts.narrow(0, 0, 2))
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)


def test_cold_plan_compilations_does_not_poison_cache_cpu(monkeypatch):
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, plan_compilations

    prog_key = ProgramKey("cute", "2" * 64, "moe.fused_combine_residual_norm")
    deferred = DeferredCuTeKernel(prog_key, ("cold-plan-test",))
    materialized = object()
    calls = {"n": 0}

    def _fake_compile_cute(*_args, **_kwargs):
        calls["n"] += 1
        return deferred if calls["n"] == 1 else materialized

    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)
    monkeypatch.setattr(moe_exit, "compile_cute", _fake_compile_cute)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        with plan_compilations():
            planned = kernel._compile(torch.device("cuda:0"), torch.bfloat16, key)
        assert planned is deferred
        with moe_exit._LOCK:
            assert cache_key not in moe_exit._CACHE
        live = kernel._compile(torch.device("cuda:0"), torch.bfloat16, key)
        assert live is materialized
        assert not isinstance(live, DeferredCuTeKernel)
        with moe_exit._LOCK:
            assert moe_exit._CACHE[cache_key] is materialized
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)


def test_offline_sm120_compile_cpu(monkeypatch):
    from cutlass.cutlass_dsl import CuTeDSL
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compile_plan import program_keys

    dsl_envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(dsl_envar, "arch", "sm_120a")
    monkeypatch.setattr(b12x_compiler, "_OFFLINE_CUTE_NO_JIT", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    b12x_compiler.clear_options_cache()

    with moe_exit._LOCK:
        saved_cache = dict(moe_exit._CACHE)
        saved_warmed = dict(moe_exit._WARMED)
        moe_exit._CACHE.clear()
        moe_exit._WARMED.clear()
    try:
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(
            256, 4, norm_dtype="fp32", use_pdl=True
        )
        key = (True, True, 256, 4, "fp32", str(torch.bfloat16), True, False)
        compiled = kernel._compile(torch.device("cuda", 0), torch.bfloat16, key)
        assert len(program_keys(compiled)) == 1
        # Also exercise norm_dtype=None path (Sub #2 zero values rmem allocation).
        kernel_none = moe_exit.FusedMoeCombineResidualNormKernel(
            256, 4, norm_dtype=None, use_pdl=False
        )
        key_none = (False, False, 256, 4, None, str(torch.float32), False, False)
        compiled_none = kernel_none._compile(
            torch.device("cuda", 0), torch.float32, key_none
        )
        assert len(program_keys(compiled_none)) == 1
    finally:
        b12x_compiler.clear_options_cache()
        with moe_exit._LOCK:
            moe_exit._CACHE.clear()
            moe_exit._CACHE.update(saved_cache)
            moe_exit._WARMED.clear()
            moe_exit._WARMED.update(saved_warmed)


def test_sm120_use_pdl_false_matches_reference():
    device = _require_device()
    rows, hidden, top_k = 4, 512, 4
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=True,
        residual=True,
        norm_weight_dtype=torch.bfloat16,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    out_pdl = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    out_no_pdl = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    moe_exit.fused_moe_combine_residual_norm(
        expert_outputs,
        indices,
        weights,
        out_pdl,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        norm_dtype="fp32",
        use_pdl=True,
    )
    moe_exit.fused_moe_combine_residual_norm(
        expert_outputs,
        indices,
        weights,
        out_no_pdl,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        norm_dtype="fp32",
        use_pdl=False,
    )
    expected = _reference(*case, "fp32")
    torch.testing.assert_close(out_pdl, expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(out_no_pdl, expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(out_pdl, out_no_pdl, rtol=0.0, atol=0.0)


def _make_fake_cuda_wrapper(t: torch.Tensor) -> torch.Tensor:
    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        @property
        def is_cuda(self) -> bool:
            return True

    return torch.Tensor._make_subclass(_FakeCudaTensor, t)


def test_caps_query_and_make_plan_contract_guards_cpu():
    from types import SimpleNamespace
    from b12x.moe import combine_norm

    with pytest.raises(TypeError, match="Caps"):
        combine_norm.plan(object())

    caps = combine_norm.Caps(device="cuda:0", hidden_size=128, top_k=2)
    with pytest.raises(ValueError, match="invocation"):
        combine_norm.plan(caps, invocation={"extra": 1})

    with pytest.raises(ValueError, match="CUDA device"):
        combine_norm.plan(combine_norm.Caps(device="cpu", hidden_size=128, top_k=2))

    for flag in ("has_shared_expert", "has_residual", "use_pdl", "fast_math"):
        with pytest.raises(TypeError, match=flag):
            combine_norm.plan(
                combine_norm.Caps(
                    device="cuda:0",
                    hidden_size=128,
                    top_k=2,
                    **{flag: 1},
                )
            )

    for bad_w_dtype in (torch.float16, "fp32", "float16", 123):
        with pytest.raises(ValueError, match="norm_weight_dtype"):
            combine_norm.plan(
                combine_norm.Caps(
                    device="cuda:0",
                    hidden_size=128,
                    top_k=2,
                    norm_dtype="fp32",
                    norm_weight_dtype=bad_w_dtype,
                )
            )
        with pytest.raises(ValueError, match="norm_weight_dtype"):
            combine_norm.plan(
                combine_norm.Caps(
                    device="cuda:0",
                    hidden_size=128,
                    top_k=2,
                    norm_dtype=None,
                    norm_weight_dtype=bad_w_dtype,
                )
            )

    with pytest.raises(ValueError, match="norm_weight_dtype"):
        combine_norm.FusedMoeCombineNormQuery(
            hidden_size=128,
            top_k=2,
            norm_dtype=None,
            norm_weight_dtype="float32",
        )

    valid_plan = combine_norm.plan(caps)
    with pytest.raises(RuntimeError, match="ordinal"):
        valid_plan._materialize(None, SimpleNamespace(ordinal=None))
    with pytest.raises(ValueError, match="ordinal"):
        valid_plan._materialize(None, SimpleNamespace(ordinal=1))
    with pytest.raises(ValueError, match="ordinal"):
        valid_plan._materialize(None, SimpleNamespace(ordinal=True))

    from fractions import Fraction
    import numpy as np

    dummy = torch.empty((2, 8), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="Plan"):
        combine_norm.run(object(), dummy, dummy, dummy, dummy)
    with pytest.raises(TypeError, match="expert_weights"):
        combine_norm.run(valid_plan, dummy, dummy, "bad", dummy)
    with pytest.raises(TypeError, match="residual"):
        combine_norm.run(valid_plan, dummy, dummy, dummy, dummy, residual="bad")
    with pytest.raises(TypeError, match="eps"):
        combine_norm.run(valid_plan, dummy, dummy, dummy, dummy, eps=True)
    with pytest.raises(TypeError, match="eps"):
        combine_norm.run(valid_plan, dummy, dummy, dummy, dummy, eps=np.bool_(True))
    with pytest.raises(ValueError, match="eps"):
        combine_norm.run(valid_plan, dummy, dummy, dummy, dummy, eps=10**400)
    with pytest.raises(ValueError, match="eps"):
        combine_norm.run(valid_plan, dummy, dummy, dummy, dummy, eps=np.float32(-1e-6))
    with pytest.raises(ValueError, match="eps"):
        combine_norm.run(
            valid_plan, dummy, dummy, dummy, dummy, eps=Fraction(-1, 10**400)
        )
    with pytest.raises(ValueError, match="eps"):
        combine_norm.run(
            valid_plan, dummy, dummy, dummy, dummy, eps=np.float32(float("nan"))
        )
    with pytest.raises(ValueError, match="eps"):
        combine_norm.run(
            valid_plan, dummy, dummy, dummy, dummy, eps=np.float32(float("inf"))
        )
    with pytest.raises(TypeError, match="expert_outputs"):
        moe_exit.fused_moe_combine_residual_norm("bad", dummy, dummy, dummy)
    with pytest.raises(TypeError, match="unpermute_indices"):
        moe_exit.fused_moe_combine_residual_norm(dummy, "bad", dummy, dummy)


def test_direct_run_rejects_fake_and_meta_outside_compile_only_cpu():
    from torch._subclasses.fake_tensor import FakeTensorMode

    kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
    with FakeTensorMode():
        experts = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:0")
        indices = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
        weights = torch.empty((2, 2), dtype=torch.float32, device="cuda:0")
        output = torch.empty((2, 8), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises(ValueError, match="FakeTensor"):
            kernel.run(experts, indices, weights, output)

    experts_m = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    indices_m = torch.empty((2, 2), dtype=torch.int32, device="meta")
    weights_m = torch.empty((2, 2), dtype=torch.float32, device="meta")
    output_m = torch.empty((2, 8), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="contiguous CUDA"):
        kernel.run(experts_m, indices_m, weights_m, output_m)


def test_lazy_negative_views_rejected_cpu():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.moe import combine_norm

    neg_w_1 = torch.tensor([1j], dtype=torch.complex64).conj().imag
    assert neg_w_1.is_contiguous() and neg_w_1.is_neg()
    neg_w_8 = torch.ops.aten._neg_view(torch.ones((8,), dtype=torch.float32))
    assert neg_w_8.is_contiguous() and neg_w_8.is_neg()

    kernel_1 = moe_exit.FusedMoeCombineResidualNormKernel(1, 2, norm_dtype="fp32")
    with pytest.raises(ValueError, match="lazy negative"):
        kernel_1.run(
            _make_fake_cuda_wrapper(torch.zeros((4, 1), dtype=torch.bfloat16)),
            _make_fake_cuda_wrapper(torch.zeros((2, 2), dtype=torch.int32)),
            _make_fake_cuda_wrapper(torch.ones((2, 2), dtype=torch.float32)),
            _make_fake_cuda_wrapper(torch.empty((2, 1), dtype=torch.bfloat16)),
            norm_weight=_make_fake_cuda_wrapper(neg_w_1),
        )

    kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype="fp32")
    with pytest.raises(ValueError, match="lazy negative"):
        kernel.run(
            _make_fake_cuda_wrapper(torch.zeros((4, 8), dtype=torch.bfloat16)),
            _make_fake_cuda_wrapper(torch.zeros((2, 2), dtype=torch.int32)),
            _make_fake_cuda_wrapper(torch.ones((2, 2), dtype=torch.float32)),
            _make_fake_cuda_wrapper(torch.empty((2, 8), dtype=torch.bfloat16)),
            norm_weight=_make_fake_cuda_wrapper(neg_w_8),
        )

    plan = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0",
            hidden_size=8,
            top_k=2,
            norm_dtype="fp32",
            norm_weight_dtype=torch.float32,
        )
    )
    with FakeTensorMode():
        experts = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:0")
        indices = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
        weights = torch.empty((2, 2), dtype=torch.float32, device="cuda:0")
        output = torch.empty((2, 8), dtype=torch.bfloat16, device="cuda:0")
        neg_w_fake = torch.ops.aten._neg_view(
            torch.empty((8,), dtype=torch.float32, device="cuda:0")
        )
        conj_w_fake = torch.empty((8,), dtype=torch.complex64, device="cuda:0").conj()
        assert neg_w_fake.is_contiguous() and neg_w_fake.is_neg()
        assert conj_w_fake.is_contiguous() and conj_w_fake.is_conj()
        v_fake = output._version
        with pytest.raises(ValueError, match="lazy negative or conjugate"):
            combine_norm.run(
                plan, experts, indices, weights, output, norm_weight=neg_w_fake
            )
        assert output._version == v_fake
        with pytest.raises(ValueError, match="lazy negative or conjugate"):
            combine_norm.run(
                plan, experts, indices, weights, output, norm_weight=conj_w_fake
            )
        assert output._version == v_fake
        # Exercise Negative and Conjugate dispatch keys directly under inference_mode,
        # where Autograd is bypassed and default PyTorch fallbacks would otherwise
        # silently materialize/copy the operand.
        with torch.inference_mode():
            with pytest.raises(ValueError, match="lazy negative or conjugate"):
                torch.ops.b12x.fused_moe_combine_residual_norm(
                    plan.handle,
                    experts,
                    indices,
                    weights,
                    output,
                    None,
                    None,
                    neg_w_fake,
                    1e-6,
                )
            assert output._version == v_fake
            with pytest.raises(ValueError, match="lazy negative or conjugate"):
                torch.ops.b12x.fused_moe_combine_residual_norm(
                    plan.handle,
                    experts,
                    indices,
                    weights,
                    output,
                    None,
                    None,
                    conj_w_fake,
                    1e-6,
                )
            assert output._version == v_fake

    # Also verify Negative/Conjugate dispatch directly on Meta tensors under inference_mode.
    out_meta = torch.empty((2, 8), dtype=torch.bfloat16, device="meta")
    v_meta = out_meta._version
    with torch.inference_mode():
        experts_m = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
        indices_m = torch.empty((2, 2), dtype=torch.int32, device="meta")
        weights_m = torch.empty((2, 2), dtype=torch.float32, device="meta")
        neg_w_meta = torch.ops.aten._neg_view(
            torch.empty((8,), dtype=torch.float32, device="meta")
        )
        conj_w_meta = torch.empty((8,), dtype=torch.complex64, device="meta").conj()
        assert neg_w_meta.is_neg() and conj_w_meta.is_conj()
        with pytest.raises(ValueError, match="lazy negative or conjugate"):
            torch.ops.b12x.fused_moe_combine_residual_norm(
                plan.handle,
                experts_m,
                indices_m,
                weights_m,
                out_meta,
                None,
                None,
                neg_w_meta,
                1e-6,
            )
        assert out_meta._version == v_meta
        with pytest.raises(ValueError, match="lazy negative or conjugate"):
            torch.ops.b12x.fused_moe_combine_residual_norm(
                plan.handle,
                experts_m,
                indices_m,
                weights_m,
                out_meta,
                None,
                None,
                conj_w_meta,
                1e-6,
            )
        assert out_meta._version == v_meta


def test_autograd_contract_and_version_bump_cpu(monkeypatch):
    from unittest.mock import Mock
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.moe import combine_norm

    plan = combine_norm.plan(
        combine_norm.Caps(device="cuda:0", hidden_size=8, top_k=2, norm_dtype=None)
    )
    with FakeTensorMode():
        experts = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:0")
        indices = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
        weights = torch.empty((2, 2), dtype=torch.float32, device="cuda:0")
        output_grad = torch.empty(
            (2, 8), dtype=torch.bfloat16, device="cuda:0", requires_grad=True
        )
        experts_grad = torch.empty(
            (4, 8), dtype=torch.bfloat16, device="cuda:0", requires_grad=True
        )
        output = torch.empty((2, 8), dtype=torch.bfloat16, device="cuda:0")

        # Grad-requiring output is rejected unconditionally (including under no_grad and direct op).
        with pytest.raises(RuntimeError, match="output must not require grad"):
            combine_norm.run(plan, experts, indices, weights, output_grad)
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="output must not require grad"):
                combine_norm.run(plan, experts, indices, weights, output_grad)
            with pytest.raises(RuntimeError, match="output must not require grad"):
                torch.ops.b12x.fused_moe_combine_residual_norm(
                    plan.handle,
                    experts,
                    indices,
                    weights,
                    output_grad,
                    None,
                    None,
                    None,
                    1e-6,
                )

        # Grad-requiring input is rejected under grad enabled, allowed under no_grad / inference_mode.
        with pytest.raises(RuntimeError, match="does not support autograd"):
            combine_norm.run(plan, experts_grad, indices, weights, output)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            torch.ops.b12x.fused_moe_combine_residual_norm(
                plan.handle,
                experts_grad,
                indices,
                weights,
                output,
                None,
                None,
                None,
                1e-6,
            )
        with torch.no_grad():
            res = combine_norm.run(plan, experts_grad, indices, weights, output)
            assert res is output

        # Forward-mode AD dual tensors are rejected even under torch.no_grad().
        with torch.autograd.forward_ad.dual_level():
            dual_experts = torch.autograd.forward_ad.make_dual(
                experts, torch.empty_like(experts)
            )
            dual_output = torch.autograd.forward_ad.make_dual(
                output, torch.empty_like(output)
            )
            with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                combine_norm.run(plan, dual_experts, indices, weights, output)
            with torch.no_grad():
                with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                    combine_norm.run(plan, dual_experts, indices, weights, output)
                with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                    combine_norm.run(plan, experts, indices, weights, dual_output)

        # Inference-mode output cannot be mutated outside torch.inference_mode().
        with torch.inference_mode():
            inf_output = torch.empty((2, 8), dtype=torch.bfloat16, device="cuda:0")
            assert inf_output.is_inference()
            assert (
                combine_norm.run(plan, experts, indices, weights, inf_output)
                is inf_output
            )
        with pytest.raises(
            RuntimeError, match="inference tensor outside InferenceMode"
        ):
            combine_norm.run(plan, experts, indices, weights, inf_output)

    # Direct kernel launch must bump output._version once so saved-for-backward mutation is caught,
    # while preserving any pre-existing cache entries.
    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)
    sentinel = object()
    monkeypatch.setattr(moe_exit, "is_supported", lambda _dev=None: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(moe_exit, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(moe_exit, "run_compiled", Mock())

    _MISSING = object()
    with moe_exit._LOCK:
        prev_cache = moe_exit._CACHE.get(cache_key, _MISSING)
        prev_warmed = moe_exit._WARMED.get(cache_key, _MISSING)
        moe_exit._CACHE[cache_key] = sentinel
        moe_exit._WARMED[cache_key] = sentinel
    try:
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        x = torch.ones((2, 8), dtype=torch.bfloat16, requires_grad=True)
        out_raw = torch.ones((2, 8), dtype=torch.bfloat16)
        loss = (x * out_raw).sum()
        v_before = out_raw._version
        out_wrapped = _make_fake_cuda_wrapper(out_raw)
        v_wrap_before = out_wrapped._version
        kernel.run(
            _make_fake_cuda_wrapper(torch.zeros((4, 8), dtype=torch.bfloat16)),
            _make_fake_cuda_wrapper(torch.zeros((2, 2), dtype=torch.int32)),
            _make_fake_cuda_wrapper(torch.ones((2, 2), dtype=torch.float32)),
            out_wrapped,
        )
        assert out_wrapped._version == v_wrap_before + 1
        assert out_raw._version == v_before + 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()
    finally:
        with moe_exit._LOCK:
            if prev_cache is _MISSING:
                moe_exit._CACHE.pop(cache_key, None)
            else:
                moe_exit._CACHE[cache_key] = prev_cache
            if prev_warmed is _MISSING:
                moe_exit._WARMED.pop(cache_key, None)
            else:
                moe_exit._WARMED[cache_key] = prev_warmed


def test_fake_custom_op_contract_and_symint_tracing_cpu():
    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.moe import combine_norm

    plan = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0",
            hidden_size=16,
            top_k=2,
            has_shared_expert=True,
            has_residual=False,
            norm_dtype="fp32",
            norm_weight_dtype=torch.float32,
        )
    )

    with FakeTensorMode():
        experts = torch.empty((6, 16), dtype=torch.bfloat16, device="cuda:0")
        indices = torch.empty((3, 2), dtype=torch.int32, device="cuda:0")
        weights = torch.empty((3, 2), dtype=torch.float32, device="cuda:0")
        shared = torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0")
        norm_w = torch.empty((16,), dtype=torch.float32, device="cuda:0")
        output = torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0")

        # Valid call succeeds without triggering lazy preparation and increments output._version by +1.
        assert plan._prepared is None
        v_ok_fake = output._version
        res = combine_norm.run(
            plan,
            experts,
            indices,
            weights,
            output,
            shared_expert=shared,
            norm_weight=norm_w,
        )
        assert res is output
        assert output._version == v_ok_fake + 1
        assert plan._prepared is None

        # Disjoint slices of the same storage are permitted; overlapping slices are rejected.
        buf = torch.empty((9, 16), dtype=torch.bfloat16, device="cuda:0")
        combine_norm.run(
            plan,
            buf.narrow(0, 0, 6),
            indices,
            weights,
            buf.narrow(0, 6, 3),
            shared_expert=shared,
            norm_weight=norm_w,
        )
        with pytest.raises(ValueError, match="overlap"):
            combine_norm.run(
                plan,
                buf.narrow(0, 0, 6),
                indices,
                weights,
                buf.narrow(0, 3, 3),
                shared_expert=shared,
                norm_weight=norm_w,
            )

        # Missing required optional tensors / unexpected optional tensors / wrong norm_weight dtype
        # must also preserve output._version on FakeTensors.
        v_fake = output._version
        with pytest.raises(ValueError, match="has_shared_expert"):
            combine_norm.run(
                plan, experts, indices, weights, output, norm_weight=norm_w
            )
        assert output._version == v_fake
        with pytest.raises(ValueError, match="has_residual"):
            combine_norm.run(
                plan,
                experts,
                indices,
                weights,
                output,
                shared_expert=shared,
                residual=shared,
                norm_weight=norm_w,
            )
        assert output._version == v_fake
        with pytest.raises(ValueError, match="norm_weight is required"):
            combine_norm.run(
                plan, experts, indices, weights, output, shared_expert=shared
            )
        assert output._version == v_fake
        with pytest.raises(ValueError, match="norm_weight"):
            combine_norm.run(
                plan,
                experts,
                indices,
                weights,
                output,
                shared_expert=shared,
                norm_weight=torch.empty((16,), dtype=torch.bfloat16, device="cuda:0"),
            )
        assert output._version == v_fake

        # Device mismatch, rank/contiguity/shape mismatch, zero rows, and invalid eps.
        with pytest.raises(ValueError, match="contiguous CUDA"):
            combine_norm.run(
                plan,
                torch.empty((6, 16), dtype=torch.bfloat16, device="cuda:1"),
                indices,
                weights,
                output,
                shared_expert=shared,
                norm_weight=norm_w,
            )
        assert output._version == v_fake
        # Same-shape (3, 2) non-contiguous view tests contiguity check specifically.
        non_contig_indices = torch.empty(
            (3, 4), dtype=torch.int32, device="cuda:0"
        ).narrow(1, 0, 2)
        assert tuple(non_contig_indices.shape) == (3, 2)
        assert not non_contig_indices.is_contiguous()
        with pytest.raises(ValueError, match="contiguous CUDA"):
            combine_norm.run(
                plan,
                experts,
                non_contig_indices,
                weights,
                output,
                shared_expert=shared,
                norm_weight=norm_w,
            )
        assert output._version == v_fake
        with pytest.raises(ValueError, match="positive signed int32"):
            combine_norm.run(
                plan,
                torch.empty((0, 16), dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((0, 2), dtype=torch.int32, device="cuda:0"),
                torch.empty((0, 2), dtype=torch.float32, device="cuda:0"),
                torch.empty((0, 16), dtype=torch.bfloat16, device="cuda:0"),
                shared_expert=torch.empty(
                    (0, 16), dtype=torch.bfloat16, device="cuda:0"
                ),
                norm_weight=norm_w,
            )
        with pytest.raises(ValueError, match="eps"):
            combine_norm.run(
                plan,
                experts,
                indices,
                weights,
                output,
                shared_expert=shared,
                norm_weight=norm_w,
                eps=-1.0,
            )
        assert output._version == v_fake
        with pytest.raises(ValueError, match="eps"):
            combine_norm.run(
                plan,
                experts,
                indices,
                weights,
                output,
                shared_expert=shared,
                norm_weight=norm_w,
                eps=float("nan"),
            )
        assert output._version == v_fake
        with pytest.raises(RuntimeError, match="live plan"):
            torch.ops.b12x.fused_moe_combine_residual_norm(
                999_999_999,
                experts,
                indices,
                weights,
                output,
                shared,
                None,
                norm_w,
                1e-6,
            )
        assert output._version == v_fake

        # Released/closed plan is rejected even under FakeTensorMode.
        object.__setattr__(plan, "_prepared", SimpleNamespace(closed=True))
        try:
            with pytest.raises(RuntimeError, match="released"):
                combine_norm.run(
                    plan,
                    experts,
                    indices,
                    weights,
                    output,
                    shared_expert=shared,
                    norm_weight=norm_w,
                )
        finally:
            object.__setattr__(plan, "_prepared", None)

        # Unprepared plan is rejected during fake tracing once kernel resolution is frozen,
        # whereas an already-prepared plan continues to trace under freeze.
        from b12x._lib.runtime_control import kernel_resolution_guard

        v_frozen_fake = output._version
        with kernel_resolution_guard("freeze"):
            with pytest.raises(
                RuntimeError, match="not prepared and kernel resolution is frozen"
            ):
                combine_norm.run(
                    plan,
                    experts,
                    indices,
                    weights,
                    output,
                    shared_expert=shared,
                    norm_weight=norm_w,
                )
        assert output._version == v_frozen_fake

        object.__setattr__(
            plan,
            "_prepared",
            SimpleNamespace(
                closed=False, state=SimpleNamespace(device=torch.device("cuda", 0))
            ),
        )
        try:
            with kernel_resolution_guard("freeze"):
                assert (
                    combine_norm.run(
                        plan,
                        experts,
                        indices,
                        weights,
                        output,
                        shared_expert=shared,
                        norm_weight=norm_w,
                    )
                    is output
                )
        finally:
            object.__setattr__(plan, "_prepared", None)

        # Finite real NumPy scalar eps values are accepted through the public wrapper.
        import numpy as np

        for real_eps in (np.float32(1e-6), np.float64(1e-5), np.int32(0)):
            assert (
                combine_norm.run(
                    plan,
                    experts,
                    indices,
                    weights,
                    output,
                    shared_expert=shared,
                    norm_weight=norm_w,
                    eps=real_eps,
                )
                is output
            )

    # Meta tensors are accepted uniformly, while mixed meta + cuda tensors are rejected.
    experts_m = torch.empty((6, 16), dtype=torch.bfloat16, device="meta")
    indices_m = torch.empty((3, 2), dtype=torch.int32, device="meta")
    weights_m = torch.empty((3, 2), dtype=torch.float32, device="meta")
    shared_m = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    norm_w_m = torch.empty((16,), dtype=torch.float32, device="meta")
    output_m = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    v_ok_meta = output_m._version
    assert (
        combine_norm.run(
            plan,
            experts_m,
            indices_m,
            weights_m,
            output_m,
            shared_expert=shared_m,
            norm_weight=norm_w_m,
            eps=np.float32(1e-6),
        )
        is output_m
    )
    assert output_m._version == v_ok_meta + 1
    with kernel_resolution_guard("freeze"):
        v_frozen_meta = output_m._version
        with pytest.raises(
            RuntimeError, match="not prepared and kernel resolution is frozen"
        ):
            combine_norm.run(
                plan,
                experts_m,
                indices_m,
                weights_m,
                output_m,
                shared_expert=shared_m,
                norm_weight=norm_w_m,
            )
        assert output_m._version == v_frozen_meta
    from b12x._lib.compile_plan import compile_only_launches

    v_co_meta = output_m._version
    with compile_only_launches():
        combine_norm.run(
            plan,
            experts_m,
            indices_m,
            weights_m,
            output_m,
            shared_expert=shared_m,
            norm_weight=norm_w_m,
        )
    assert output_m._version == v_co_meta
    with FakeTensorMode():
        experts_fm = torch.empty((6, 16), dtype=torch.bfloat16, device="meta")
        indices_fm = torch.empty((3, 2), dtype=torch.int32, device="meta")
        weights_fm = torch.empty((3, 2), dtype=torch.float32, device="meta")
        shared_fm = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
        norm_w_fm = torch.empty((16,), dtype=torch.float32, device="meta")
        with pytest.raises(ValueError, match="contiguous CUDA"):
            combine_norm.run(
                plan,
                experts_fm,
                indices_fm,
                weights_fm,
                torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0"),
                shared_expert=shared_fm,
                norm_weight=norm_w_fm,
            )

    # Meta tensors under inference_mode preserve output._version on failed validation.
    v_meta = output_m._version
    with torch.inference_mode():
        with pytest.raises(ValueError, match="norm_weight"):
            combine_norm.run(
                plan,
                experts_m,
                indices_m,
                weights_m,
                output_m,
                shared_expert=shared_m,
                norm_weight=torch.empty((16,), dtype=torch.bfloat16, device="meta"),
            )
    assert output_m._version == v_meta

    # Mixed FakeTensorMode instances preserve output._version on failure.
    with FakeTensorMode():
        out_m1 = torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0")
        v_m1 = out_m1._version
    with FakeTensorMode():
        with pytest.raises(AssertionError, match="Mixing fake modes"):
            combine_norm.run(
                plan,
                torch.empty((6, 16), dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((3, 2), dtype=torch.int32, device="cuda:0"),
                torch.empty((3, 2), dtype=torch.float32, device="cuda:0"),
                out_m1,
                shared_expert=torch.empty(
                    (3, 16), dtype=torch.bfloat16, device="cuda:0"
                ),
                norm_weight=torch.empty((16,), dtype=torch.float32, device="cuda:0"),
            )
    assert out_m1._version == v_m1

    # Dynamic Dynamo tracing compiles ONCE across distinct row counts (rows=3 and rows=5),
    # proving rows is not specialized by equality guards.
    compile_count = 0

    def _counting_backend(gm, _example_inputs):
        nonlocal compile_count
        compile_count += 1
        return gm

    compiled_meta = torch.compile(
        lambda eo, idx, wt, sh, nw, dst: combine_norm.run(
            plan, eo, idx, wt, dst, shared_expert=sh, norm_weight=nw
        ),
        backend=_counting_backend,
        dynamic=True,
        fullgraph=True,
    )
    assert (
        compiled_meta(experts_m, indices_m, weights_m, shared_m, norm_w_m, output_m)
        is output_m
    )
    out_m5 = torch.empty((5, 16), dtype=torch.bfloat16, device="meta")
    assert (
        compiled_meta(
            torch.empty((10, 16), dtype=torch.bfloat16, device="meta"),
            torch.empty((5, 2), dtype=torch.int32, device="meta"),
            torch.empty((5, 2), dtype=torch.float32, device="meta"),
            torch.empty((5, 16), dtype=torch.bfloat16, device="meta"),
            norm_w_m,
            out_m5,
        )
        is out_m5
    )
    assert compile_count == 1

    # Concrete invalid eps values (including overflowing int 10**400) raise ValueError
    # even when torch.compiler.is_compiling() is True.
    from b12x.moe import _fused_moe_combine_norm as raw_mod

    orig_is_compiling = torch.compiler.is_compiling
    try:
        torch.compiler.is_compiling = lambda: True  # type: ignore[assignment]
        for bad_eps in (10**400, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite and nonnegative"):
                raw_mod._check_eps(bad_eps)
        assert raw_mod._check_eps(1e-6) == 1e-6
    finally:
        torch.compiler.is_compiling = orig_is_compiling  # type: ignore[assignment]

    # Hot-path deduplication: combine_norm.run invokes _check_autograd_contract once
    # and unpack_dual once per non-None operand in both normal and inference_mode.
    from b12x.moe.combine_norm import _ops as ops_mod
    from b12x.moe.combine_norm import _preparation as prep_mod

    unpack_calls = 0
    contract_calls = 0
    orig_unpack = torch.autograd.forward_ad.unpack_dual
    orig_ops_contract = ops_mod._check_autograd_contract
    orig_prep_contract = prep_mod._check_autograd_contract

    def _counting_unpack(t):
        nonlocal unpack_calls
        unpack_calls += 1
        return orig_unpack(t)

    def _counting_ops_contract(*args, **kwargs):
        nonlocal contract_calls
        contract_calls += 1
        return orig_ops_contract(*args, **kwargs)

    def _counting_prep_contract(*args, **kwargs):
        nonlocal contract_calls
        contract_calls += 1
        return orig_prep_contract(*args, **kwargs)

    torch.autograd.forward_ad.unpack_dual = _counting_unpack  # type: ignore[assignment]
    ops_mod._check_autograd_contract = _counting_ops_contract  # type: ignore[assignment]
    prep_mod._check_autograd_contract = _counting_prep_contract  # type: ignore[assignment]
    try:
        with FakeTensorMode():
            combine_norm.run(
                plan,
                torch.empty((6, 16), dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((3, 2), dtype=torch.int32, device="cuda:0"),
                torch.empty((3, 2), dtype=torch.float32, device="cuda:0"),
                torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0"),
                shared_expert=torch.empty(
                    (3, 16), dtype=torch.bfloat16, device="cuda:0"
                ),
                norm_weight=torch.empty((16,), dtype=torch.float32, device="cuda:0"),
            )
        assert contract_calls == 1
        assert unpack_calls == 6  # 6 non-None operands (residual=None)

        unpack_calls = 0
        contract_calls = 0
        with torch.inference_mode(), FakeTensorMode():
            combine_norm.run(
                plan,
                torch.empty((6, 16), dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((3, 2), dtype=torch.int32, device="cuda:0"),
                torch.empty((3, 2), dtype=torch.float32, device="cuda:0"),
                torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0"),
                shared_expert=torch.empty(
                    (3, 16), dtype=torch.bfloat16, device="cuda:0"
                ),
                norm_weight=torch.empty((16,), dtype=torch.float32, device="cuda:0"),
            )
        assert contract_calls == 1
        assert unpack_calls == 6
    finally:
        torch.autograd.forward_ad.unpack_dual = orig_unpack  # type: ignore[assignment]
        ops_mod._check_autograd_contract = orig_ops_contract  # type: ignore[assignment]
        prep_mod._check_autograd_contract = orig_prep_contract  # type: ignore[assignment]

    # All-inference-operands call outside torch.inference_mode() omits the Autograd
    # dispatch key; ADInplaceOrView must still reject mutating the inference output.
    with torch.inference_mode(), FakeTensorMode():
        inf_eo = torch.empty((6, 16), dtype=torch.bfloat16, device="cuda:0")
        inf_idx = torch.empty((3, 2), dtype=torch.int32, device="cuda:0")
        inf_wt = torch.empty((3, 2), dtype=torch.float32, device="cuda:0")
        inf_sh = torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0")
        inf_nw = torch.empty((16,), dtype=torch.float32, device="cuda:0")
        inf_out = torch.empty((3, 16), dtype=torch.bfloat16, device="cuda:0")
    assert all(
        t.is_inference() for t in (inf_eo, inf_idx, inf_wt, inf_sh, inf_nw, inf_out)
    )
    with pytest.raises(RuntimeError, match="outside torch.inference_mode"):
        combine_norm.run(
            plan,
            inf_eo,
            inf_idx,
            inf_wt,
            inf_out,
            shared_expert=inf_sh,
            norm_weight=inf_nw,
        )


@pytest.mark.parametrize("norm_dtype", [None, "fp32", "fp64"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm120_prepared_plan_run_parity(tmp_path, norm_dtype, weight_dtype):
    from b12x.moe import combine_norm
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_device()
    rows, hidden, top_k = 4, 512, 4
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=True,
        residual=True,
        norm_weight_dtype=weight_dtype,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    plan = combine_norm.plan(
        combine_norm.Caps(
            device=device,
            hidden_size=hidden,
            top_k=top_k,
            has_shared_expert=True,
            has_residual=True,
            norm_dtype=norm_dtype,
            norm_weight_dtype=weight_dtype,
        )
    )
    nw = norm_weight if norm_dtype is not None else None
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        with session.prepare(
            (
                plan.request(
                    name="moe_combine_norm",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            expert_outputs,
                            indices,
                            weights,
                            output,
                            shared_expert=shared_expert,
                            residual=residual,
                            norm_weight=nw,
                        )
                    ),
                ),
            )
        ):
            session.freeze()
            combine_norm.run(
                plan,
                expert_outputs,
                indices,
                weights,
                output,
                shared_expert=shared_expert,
                residual=residual,
                norm_weight=nw,
            )
            expected = _reference(*case, norm_dtype)
            torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)


def test_sm120_autograd_version_bump_and_neg_view_rejection_cuda(tmp_path):
    from b12x.moe import combine_norm
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_device()
    rows, hidden, top_k = 2, 128, 2
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=False,
        residual=False,
        norm_weight_dtype=torch.float32,
    )
    expert_outputs, indices, weights, _, _, norm_weight = case

    # Direct kernel: mutating a non-grad tensor saved for backward bumps version by exactly +1.
    x = torch.ones(
        (rows, hidden), dtype=torch.bfloat16, device=device, requires_grad=True
    )
    saved_out = torch.ones((rows, hidden), dtype=torch.bfloat16, device=device)
    loss = (x * saved_out).sum()
    v0 = saved_out._version
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(
        hidden, top_k, norm_dtype="fp32"
    )
    kernel.run(expert_outputs, indices, weights, saved_out, norm_weight=norm_weight)
    assert saved_out._version == v0 + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # Direct kernel: inference tensor cannot be mutated outside inference_mode.
    with torch.inference_mode():
        inf_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        kernel.run(expert_outputs, indices, weights, inf_out, norm_weight=norm_weight)
    with pytest.raises(RuntimeError, match="inference tensor outside InferenceMode"):
        kernel.run(expert_outputs, indices, weights, inf_out, norm_weight=norm_weight)

    # Contiguous lazy negative view is rejected on live CUDA on both direct and prepared paths.
    neg_w_1 = torch.tensor([1j], dtype=torch.complex64, device=device).conj().imag
    assert neg_w_1.is_contiguous() and neg_w_1.is_neg()
    kernel_1 = moe_exit.FusedMoeCombineResidualNormKernel(1, 2, norm_dtype="fp32")
    with pytest.raises(ValueError, match="lazy negative"):
        kernel_1.run(
            torch.zeros((rows * top_k, 1), dtype=torch.bfloat16, device=device),
            indices,
            weights,
            torch.empty((rows, 1), dtype=torch.bfloat16, device=device),
            norm_weight=neg_w_1,
        )
    neg_w = torch.ops.aten._neg_view(norm_weight)
    assert neg_w.is_contiguous() and neg_w.is_neg()
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="lazy negative"):
        kernel.run(expert_outputs, indices, weights, out, norm_weight=neg_w)

    plan = combine_norm.plan(
        combine_norm.Caps(
            device=device,
            hidden_size=hidden,
            top_k=top_k,
            norm_dtype="fp32",
            norm_weight_dtype=torch.float32,
        )
    )
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        with session.prepare(
            (
                plan.request(
                    name="moe_combine_norm_guards",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            expert_outputs,
                            indices,
                            weights,
                            out,
                            norm_weight=norm_weight,
                        )
                    ),
                ),
            )
        ):
            session.freeze()
            # Failed validation must NOT mutate output._version (including under inference_mode).
            v_fail = out._version
            with pytest.raises(ValueError, match="lazy negative"):
                combine_norm.run(
                    plan, expert_outputs, indices, weights, out, norm_weight=neg_w
                )
            with pytest.raises(ValueError, match="norm_weight"):
                torch.ops.b12x.fused_moe_combine_residual_norm(
                    plan.handle,
                    expert_outputs,
                    indices,
                    weights,
                    out,
                    None,
                    None,
                    norm_weight.bfloat16(),
                    1e-6,
                )
            with torch.inference_mode():
                with pytest.raises(ValueError, match="norm_weight"):
                    combine_norm.run(
                        plan,
                        expert_outputs,
                        indices,
                        weights,
                        out,
                        norm_weight=norm_weight.bfloat16(),
                    )
                with pytest.raises(ValueError, match="norm_weight"):
                    torch.ops.b12x.fused_moe_combine_residual_norm(
                        plan.handle,
                        expert_outputs,
                        indices,
                        weights,
                        out,
                        None,
                        None,
                        norm_weight.bfloat16(),
                        1e-6,
                    )
            assert out._version == v_fail

            # Valid custom-op call bumps version by exactly +1 (no double bump) and catches backward.
            x2 = torch.ones(
                (rows, hidden), dtype=torch.bfloat16, device=device, requires_grad=True
            )
            saved_out2 = torch.ones((rows, hidden), dtype=torch.bfloat16, device=device)
            loss2 = (x2 * saved_out2).sum()
            v2 = saved_out2._version
            combine_norm.run(
                plan,
                expert_outputs,
                indices,
                weights,
                saved_out2,
                norm_weight=norm_weight,
            )
            assert saved_out2._version == v2 + 1
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss2.backward()

            # Verify torch.compile(fullgraph=True) traces and executes the prepared custom op cleanly.
            compiled = torch.compile(
                lambda eo, idx, wt, dst, nw: combine_norm.run(
                    plan, eo, idx, wt, dst, norm_weight=nw
                ),
                fullgraph=True,
            )
            compiled_out = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
            compiled(expert_outputs, indices, weights, compiled_out, norm_weight)
            expected = _reference(*case, "fp32")
            torch.testing.assert_close(compiled_out, expected, rtol=0.02, atol=0.02)

            # Hot-path deduplication on live SM120 eager execution: exactly 1
            # unpack_dual call per non-None operand in both normal and inference_mode.
            unpack_calls = 0
            orig_unpack = torch.autograd.forward_ad.unpack_dual

            def _counting_unpack(t):
                nonlocal unpack_calls
                unpack_calls += 1
                return orig_unpack(t)

            torch.autograd.forward_ad.unpack_dual = _counting_unpack  # type: ignore[assignment]
            try:
                combine_norm.run(
                    plan,
                    expert_outputs,
                    indices,
                    weights,
                    out,
                    norm_weight=norm_weight,
                )
                assert unpack_calls == 5
                unpack_calls = 0
                with torch.inference_mode():
                    combine_norm.run(
                        plan,
                        expert_outputs,
                        indices,
                        weights,
                        out,
                        norm_weight=norm_weight,
                    )
                assert unpack_calls == 5
            finally:
                torch.autograd.forward_ad.unpack_dual = orig_unpack  # type: ignore[assignment]

            # All-inference-operands call outside torch.inference_mode() is rejected on live GPU.
            with torch.inference_mode():
                inf_eo = expert_outputs.clone()
                inf_idx = indices.clone()
                inf_wt = weights.clone()
                inf_nw = norm_weight.clone()
                inf_out = torch.empty_like(out)
            with pytest.raises(RuntimeError, match="outside torch.inference_mode"):
                combine_norm.run(
                    plan, inf_eo, inf_idx, inf_wt, inf_out, norm_weight=inf_nw
                )

            # Finite real NumPy scalar eps works through both public wrappers on live GPU.
            import numpy as np

            eps_np = np.float32(1e-6)
            out_np = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
            combine_norm.run(
                plan,
                expert_outputs,
                indices,
                weights,
                out_np,
                norm_weight=norm_weight,
                eps=eps_np,
            )
            torch.testing.assert_close(
                out_np,
                _reference(*case, "fp32", eps=float(eps_np)),
                rtol=0.02,
                atol=0.02,
            )
            out_np_direct = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
            moe_exit.fused_moe_combine_residual_norm(
                expert_outputs,
                indices,
                weights,
                out_np_direct,
                norm_weight=norm_weight,
                norm_dtype="fp32",
                eps=eps_np,
            )
            torch.testing.assert_close(
                out_np_direct,
                _reference(*case, "fp32", eps=float(eps_np)),
                rtol=0.02,
                atol=0.02,
            )

            # Under compile_only_launches(), both PreparedMoeCombineNorm.run and
            # combine_norm.run record the program without bumping output._version,
            # so backward through a saved materialized output still succeeds.
            from b12x._lib.compile_plan import compile_only_launches, program_keys

            prepared_state = plan._prepared.state
            expected_programs = set(program_keys(prepared_state.program))
            assert expected_programs
            for entry_name, runner in (
                (
                    "PreparedMoeCombineNorm.run",
                    lambda dst: prepared_state.run(
                        expert_outputs,
                        indices,
                        weights,
                        dst,
                        norm_weight=norm_weight,
                    ),
                ),
                (
                    "combine_norm.run",
                    lambda dst: combine_norm.run(
                        plan,
                        expert_outputs,
                        indices,
                        weights,
                        dst,
                        norm_weight=norm_weight,
                    ),
                ),
            ):
                x_co = torch.randn(
                    (rows, hidden),
                    dtype=torch.bfloat16,
                    device=device,
                    requires_grad=True,
                )
                saved_co = torch.randn(
                    (rows, hidden), dtype=torch.bfloat16, device=device
                )
                loss_co = (x_co * saved_co).sum()
                v_co = saved_co._version
                with compile_only_launches() as recorded:
                    runner(saved_co)
                assert expected_programs <= set(recorded), (
                    f"{entry_name} did not record expected program keys"
                )
                assert saved_co._version == v_co, (
                    f"{entry_name} bumped output._version under compile_only_launches"
                )
                loss_co.backward()
                assert x_co.grad is not None

            # Releasing a prepared plan through a real frozen PreparationSession rejects
            # subsequent CUDA, Meta, and FakeTensor combine_norm.run calls without
            # mutating output._version.
            from torch._subclasses.fake_tensor import FakeTensorMode

            v_rel = out._version
            session.release(plan)
            with pytest.raises(
                RuntimeError, match="not prepared and kernel resolution is frozen"
            ):
                combine_norm.run(
                    plan,
                    expert_outputs,
                    indices,
                    weights,
                    out,
                    norm_weight=norm_weight,
                )
            assert out._version == v_rel

            meta_eo = torch.empty(
                (rows * top_k, hidden), dtype=torch.bfloat16, device="meta"
            )
            meta_idx = torch.empty((rows, top_k), dtype=torch.int32, device="meta")
            meta_wt = torch.empty((rows, top_k), dtype=torch.float32, device="meta")
            meta_nw = torch.empty((hidden,), dtype=torch.float32, device="meta")
            meta_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta")
            v_rel_meta = meta_out._version
            with pytest.raises(
                RuntimeError, match="not prepared and kernel resolution is frozen"
            ):
                combine_norm.run(
                    plan,
                    meta_eo,
                    meta_idx,
                    meta_wt,
                    meta_out,
                    norm_weight=meta_nw,
                )
            assert meta_out._version == v_rel_meta

            with FakeTensorMode():
                fake_eo = torch.empty(
                    (rows * top_k, hidden), dtype=torch.bfloat16, device=device
                )
                fake_idx = torch.empty((rows, top_k), dtype=torch.int32, device=device)
                fake_wt = torch.empty((rows, top_k), dtype=torch.float32, device=device)
                fake_nw = torch.empty((hidden,), dtype=torch.float32, device=device)
                fake_out = torch.empty(
                    (rows, hidden), dtype=torch.bfloat16, device=device
                )
                v_rel_fake = fake_out._version
                with pytest.raises(
                    RuntimeError, match="not prepared and kernel resolution is frozen"
                ):
                    combine_norm.run(
                        plan,
                        fake_eo,
                        fake_idx,
                        fake_wt,
                        fake_out,
                        norm_weight=fake_nw,
                    )
                assert fake_out._version == v_rel_fake
