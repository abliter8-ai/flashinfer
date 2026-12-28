# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side tests for the SM120 PRIMS FMHA API and JIT specialization."""

import inspect
import pytest
import torch

from flashinfer.attention.cute_dsl.sm120_fmha import (
    _prepare_skip_softmax_threshold,
    sm120_fmha_fp8_paged_prefill,
    sm120_fmha_fp8_ragged_prefill,
)


def test_skip_softmax_threshold_float_expansion_and_validation():
    q = torch.empty(1)
    assert _prepare_skip_softmax_threshold(None, q, 3) is None
    zero = _prepare_skip_softmax_threshold(0.0, q, 3)
    assert zero is not None
    assert zero.shape == (3,)
    assert zero.dtype == torch.float32
    assert torch.equal(zero, torch.zeros(3))
    threshold = _prepare_skip_softmax_threshold(2.0, q, 3)
    assert torch.equal(threshold, torch.full((3,), 2.0))
    with pytest.raises(ValueError, match="finite and >= 0"):
        _prepare_skip_softmax_threshold(-1.0, q, 3)
    with pytest.raises(ValueError, match="finite and >= 0"):
        _prepare_skip_softmax_threshold(float("nan"), q, 3)
    with pytest.raises(TypeError, match="None, a Python float, or a torch.Tensor"):
        _prepare_skip_softmax_threshold(object(), q, 3)


def test_skip_softmax_threshold_rejects_cpu_tensor():
    q = torch.empty(1)
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        _prepare_skip_softmax_threshold(torch.zeros(2), q, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_skip_softmax_threshold_tensor_metadata_validation():
    q = torch.empty(1, device="cuda")
    threshold = torch.zeros(2, device="cuda", dtype=torch.float32)
    assert _prepare_skip_softmax_threshold(threshold, q, 2) is threshold
    with pytest.raises(ValueError, match="dtype torch.float32"):
        _prepare_skip_softmax_threshold(threshold.half(), q, 2)
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        _prepare_skip_softmax_threshold(threshold[:1], q, 2)
    noncontiguous = torch.zeros(4, device="cuda", dtype=torch.float32)[::2]
    with pytest.raises(ValueError, match="must be contiguous"):
        _prepare_skip_softmax_threshold(noncontiguous, q, 2)


def test_skip_softmax_is_exposed_only_by_direct_sm120_apis():
    from flashinfer.prefill import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )

    ragged = inspect.signature(sm120_fmha_fp8_ragged_prefill).parameters
    paged = inspect.signature(sm120_fmha_fp8_paged_prefill).parameters
    assert "skip_softmax_threshold" in ragged
    assert "skip_softmax_threshold" in paged
    assert "max_seqlen_k" not in ragged
    assert "max_seqlen_kv" not in paged
    assert "skip_softmax_threshold_scale_factor" not in ragged
    assert "skip_softmax_threshold_scale_factor" not in paged

    ragged_wrapper = inspect.signature(
        BatchPrefillWithRaggedKVCacheWrapper.run
    ).parameters
    paged_wrapper = inspect.signature(
        BatchPrefillWithPagedKVCacheWrapper.run
    ).parameters
    assert "skip_softmax_threshold_scale_factor" not in ragged_wrapper
    assert "skip_softmax_threshold_scale_factor" in paged_wrapper


def test_skip_softmax_has_a_distinct_jit_specialization(monkeypatch):
    pytest.importorskip("cutlass.experimental")

    from flashinfer.cute_dsl.attention.fmha.sm120.compile import (
        compile_sm120_fmha_fp8_ragged_kernel,
    )
    from flashinfer.jit import cute_dsl_core

    observed_names = []

    def fake_build_and_load(module_name, kernel_name, compile_fn, **kwargs):
        observed_names.append((module_name, kernel_name))
        return kernel_name

    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (12, 0)
    )
    monkeypatch.setattr(
        cute_dsl_core, "build_and_load_cute_dsl_kernel", fake_build_and_load
    )

    common = dict(
        in_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=128,
        is_causal=False,
        kv_tile=128,
        q_tile=128,
        device=torch.device("cuda"),
    )
    dense = compile_sm120_fmha_fp8_ragged_kernel(**common)
    sparse = compile_sm120_fmha_fp8_ragged_kernel(**common, enable_skip_softmax=True)

    assert dense != sparse
    assert observed_names[0][1].endswith("_skip0")
    assert observed_names[1][1].endswith("_skip1")
    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()


def test_skip_softmax_threshold_load_follows_pdl_dependency_wait():
    from flashinfer.cute_dsl.attention.fmha.sm120 import (
        SM120FusedMultiHeadAttentionFP8ForwardTMA,
    )

    kernel_source = inspect.getsource(SM120FusedMultiHeadAttentionFP8ForwardTMA.kernel)
    wait = kernel_source.index("cute.arch.griddepcontrol_wait()")
    threshold_load = kernel_source.index("skip_softmax_threshold[request_idx]")
    assert wait < threshold_load


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_paged_layout_and_output_gate_have_distinct_specializations(
    monkeypatch, capability
):
    pytest.importorskip("cutlass.experimental")
    from flashinfer.cute_dsl.attention.fmha.sm120.compile import (
        compile_sm120_fmha_fp8_paged_kernel,
    )
    from flashinfer.jit import cute_dsl_core

    observed = []

    def build(module_name, kernel_name, compile_fn, **kwargs):
        observed.append(kernel_name)
        return kernel_name

    compile_sm120_fmha_fp8_paged_kernel.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    monkeypatch.setattr(cute_dsl_core, "build_and_load_cute_dsl_kernel", build)
    common = dict(
        in_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        num_qo_heads=24,
        num_kv_heads=4,
        head_dim=256,
        is_causal=True,
        kv_tile=128,
        q_tile=128,
        num_tokens_per_page=128,
        device=torch.device("cuda"),
    )
    try:
        for layout in ("HND", "NHD"):
            for gated in (False, True):
                result = compile_sm120_fmha_fp8_paged_kernel(
                    **common, kv_layout=layout, with_output_gate=gated
                )
                assert result.startswith(f"paged_{layout.lower()}_")
                assert result.endswith(f"_gate{int(gated)}")
                assert (
                    compile_sm120_fmha_fp8_paged_kernel(
                        **common, kv_layout=layout, with_output_gate=gated
                    )
                    == result
                )
        assert len(observed) == len(set(observed)) == 4
    finally:
        compile_sm120_fmha_fp8_paged_kernel.cache_clear()


def test_valid_head_dim_validation_and_derived_fragments(monkeypatch):
    pytest.importorskip("cutlass.experimental")
    import cutlass
    from flashinfer.cute_dsl.attention.fmha.sm120 import (
        SM120FusedMultiHeadAttentionFP8ForwardTMA,
        compile_sm120_fmha_fp8_ragged_kernel,
    )
    from flashinfer.jit import cute_dsl_core

    for valid_head_dim, exp_valid, exp_qk, exp_pv in [
        (None, 128, 4, 16),
        (128, 128, 4, 16),
        (96, 96, 3, 12),
        (72, 72, 3, 10),
        (8, 8, 1, 2),
    ]:
        fmha = SM120FusedMultiHeadAttentionFP8ForwardTMA(
            in_dtype=cutlass.Float8E4M3FN,
            out_dtype=cutlass.BFloat16,
            is_causal=False,
            head_tile=128,
            kv_tile=128,
            q_tile=128,
            use_paged_kv=False,
            valid_head_dim=valid_head_dim,
        )
        assert fmha.valid_head_dim == exp_valid
        assert fmha.qk_d_frags == exp_qk
        assert fmha.pv_d_frags == exp_pv

    for bad in (0, -8, 70, 73, 136, True, False, 72.0):
        with pytest.raises(ValueError, match="valid_head_dim"):
            SM120FusedMultiHeadAttentionFP8ForwardTMA(
                in_dtype=cutlass.Float8E4M3FN,
                out_dtype=cutlass.BFloat16,
                is_causal=False,
                head_tile=128,
                kv_tile=128,
                q_tile=128,
                use_paged_kv=False,
                valid_head_dim=bad,
            )

    with pytest.raises(ValueError, match="use_paged_kv=False"):
        SM120FusedMultiHeadAttentionFP8ForwardTMA(
            in_dtype=cutlass.Float8E4M3FN,
            out_dtype=cutlass.BFloat16,
            is_causal=False,
            head_tile=128,
            kv_tile=128,
            q_tile=128,
            use_paged_kv=True,
            num_tokens_per_page=64,
            valid_head_dim=72,
        )

    build_calls = []

    def fail_if_called(*args, **kwargs):
        build_calls.append((args, kwargs))
        return "unexpected"

    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (12, 0)
    )
    monkeypatch.setattr(cute_dsl_core, "build_and_load_cute_dsl_kernel", fail_if_called)
    try:
        for bad in (0, -8, 70, 136, True, False):
            with pytest.raises(ValueError, match="valid_head_dim"):
                compile_sm120_fmha_fp8_ragged_kernel(
                    in_dtype=torch.float8_e4m3fn,
                    out_dtype=torch.bfloat16,
                    num_qo_heads=16,
                    num_kv_heads=16,
                    head_dim=128,
                    is_causal=False,
                    kv_tile=128,
                    q_tile=128,
                    device=torch.device("cuda"),
                    valid_head_dim=bad,
                )
        assert build_calls == []
    finally:
        compile_sm120_fmha_fp8_ragged_kernel.cache_clear()


def test_valid_head_dim_has_distinct_and_canonical_jit_names(monkeypatch):
    pytest.importorskip("cutlass.experimental")
    from flashinfer.cute_dsl.attention.fmha.sm120.compile import (
        compile_sm120_fmha_fp8_ragged_kernel,
    )
    from flashinfer.jit import cute_dsl_core

    observed = []

    def fake_build(module_name, kernel_name, compile_fn, **kwargs):
        observed.append(kernel_name)
        return kernel_name

    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (12, 0)
    )
    monkeypatch.setattr(cute_dsl_core, "build_and_load_cute_dsl_kernel", fake_build)
    common = dict(
        in_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        num_qo_heads=16,
        num_kv_heads=16,
        head_dim=128,
        is_causal=False,
        kv_tile=128,
        q_tile=128,
        device=torch.device("cuda"),
    )
    try:
        default_name = compile_sm120_fmha_fp8_ragged_kernel(**common)
        full_name = compile_sm120_fmha_fp8_ragged_kernel(**common, valid_head_dim=128)
        vd72_name = compile_sm120_fmha_fp8_ragged_kernel(**common, valid_head_dim=72)
        vd96_name = compile_sm120_fmha_fp8_ragged_kernel(**common, valid_head_dim=96)
        assert default_name == full_name
        assert "_vd" not in default_name
        assert "_d128_vd72_" in vd72_name
        assert "_d128_vd96_" in vd96_name
        assert len({default_name, vd72_name, vd96_name}) == 3
        # valid_head_dim=None and valid_head_dim=head_dim share one in-memory cache entry.
        assert len(observed) == 3
        cache_info = compile_sm120_fmha_fp8_ragged_kernel.cache_info()
        assert cache_info.misses == 3
        assert cache_info.hits == 1
    finally:
        compile_sm120_fmha_fp8_ragged_kernel.cache_clear()


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_ragged_compiler_accepts_sm120_and_sm121(monkeypatch, capability):
    pytest.importorskip("cutlass.experimental")
    from flashinfer.cute_dsl.attention.fmha.sm120.compile import (
        compile_sm120_fmha_fp8_ragged_kernel,
    )
    from flashinfer.jit import cute_dsl_core

    observed = []

    def fake_build(module_name, kernel_name, compile_fn, **kwargs):
        observed.append((module_name, kernel_name))
        return kernel_name

    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    monkeypatch.setattr(cute_dsl_core, "build_and_load_cute_dsl_kernel", fake_build)
    try:
        result = compile_sm120_fmha_fp8_ragged_kernel(
            in_dtype=torch.float8_e4m3fn,
            out_dtype=torch.bfloat16,
            num_qo_heads=16,
            num_kv_heads=16,
            head_dim=64,
            is_causal=False,
            kv_tile=64,
            q_tile=64,
            device=torch.device("cuda"),
        )
        assert result.startswith("ragged_float8_e4m3fn_bfloat16_hq16_hkv16_d64_")
        assert len(observed) == 1
    finally:
        compile_sm120_fmha_fp8_ragged_kernel.cache_clear()


@pytest.mark.parametrize("capability", [(9, 0), (10, 3), (12, 2)])
def test_ragged_compiler_rejects_unsupported_capabilities(monkeypatch, capability):
    pytest.importorskip("cutlass.experimental")
    from flashinfer.cute_dsl.attention.fmha.sm120.compile import (
        compile_sm120_fmha_fp8_ragged_kernel,
    )
    from flashinfer.jit import cute_dsl_core

    called = []
    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    monkeypatch.setattr(
        cute_dsl_core,
        "build_and_load_cute_dsl_kernel",
        lambda *args, **kwargs: called.append(args),
    )
    try:
        with pytest.raises(RuntimeError, match="SM120 or SM121"):
            compile_sm120_fmha_fp8_ragged_kernel(
                in_dtype=torch.float8_e4m3fn,
                out_dtype=torch.bfloat16,
                num_qo_heads=16,
                num_kv_heads=16,
                head_dim=64,
                is_causal=False,
                kv_tile=64,
                q_tile=64,
                device=torch.device("cuda"),
            )
        assert called == []
    finally:
        compile_sm120_fmha_fp8_ragged_kernel.cache_clear()


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_check_sm120_accepts_sm120_and_sm121(monkeypatch, capability):
    from flashinfer.attention.cute_dsl.sm120_fmha import _check_sm120

    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    _check_sm120(torch.device("cuda"))


@pytest.mark.parametrize("capability", [(9, 0), (10, 3), (12, 2)])
def test_check_sm120_rejects_unsupported_capabilities(monkeypatch, capability):
    from flashinfer.attention.cute_dsl.sm120_fmha import _check_sm120

    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    with pytest.raises(RuntimeError, match="SM120 or SM121"):
        _check_sm120(torch.device("cuda"))
