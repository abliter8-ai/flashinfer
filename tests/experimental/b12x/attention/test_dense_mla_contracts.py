"""Contract, aliasing, device-guard, autograd, and numerical boundary tests for dense MLA."""

from __future__ import annotations

import ast
import inspect
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import dense_mla
from b12x.attention.dense_mla import _kernel, _layout, _math, _merge, _preparation
from b12x.attention.dense_mla._forward import DenseMlaForwardKernel
from b12x.attention.dense_mla._scratch import (
    Caps,
    _check_no_internal_overlap,
    _check_writable_disjoint,
    plan_dense_mla_scratch,
    revalidate_binding,
)
from b12x.attention.dense_mla._tuning import DenseMlaConfig, TUNING
from b12x.attention.dense_mla.planner import Budget, choose_num_splits

from .test_dense_mla import _bind, _prepare, _prepared_scope, _scratch
from ..conftest import require_b12x

FP8 = torch.float8_e4m3fn


def _cpu_caps(**kwargs) -> Caps:
    defaults = dict(
        device="cpu",
        mode="decode",
        kv_dtype=torch.bfloat16,
        num_q_heads=8,
        page_size=64,
        max_total_q=4,
        max_batch=4,
        max_cache_tokens=256,
        max_page_table_width=4,
        num_cache_pages=16,
    )
    defaults.update(kwargs)
    return Caps(**defaults)


def _gpu_case(
    device: torch.device,
    *,
    batch: int = 2,
    q_per_req: int = 1,
    heads: int = 8,
    page_size: int = 64,
    pages_per_req: int = 2,
    num_pages: int | None = None,
    max_cache_tokens: int | None = None,
    mode: str = "decode",
    window_size: int | None = None,
    causal: bool = True,
    splits: int = 1,
    kv_dtype: torch.dtype = torch.bfloat16,
    q_dtype: torch.dtype | None = None,
    head_dim: int = 576,
    v_head_dim: int = 512,
):
    total_q = batch * q_per_req
    if num_pages is None:
        num_pages = batch * pages_per_req
    effective_q_dtype = kv_dtype if q_dtype is None else q_dtype
    if max_cache_tokens is None:
        max_cache_tokens = pages_per_req * page_size
    caps = Caps(
        device=device,
        mode=mode,
        q_dtype=effective_q_dtype,
        kv_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=total_q,
        max_batch=batch,
        max_cache_tokens=max_cache_tokens,
        max_page_table_width=pages_per_req,
        num_cache_pages=num_pages,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        physical_record_width=head_dim,
        window_size=window_size,
        causal=causal,
    )
    plan = dense_mla.plan(caps, override=DenseMlaConfig(max_splits=splits))
    torch.manual_seed(17)
    q = (torch.randn(total_q, heads, head_dim, device=device) * 0.1).to(
        effective_q_dtype
    )
    kv_cache = (torch.randn(num_pages, page_size, head_dim, device=device) * 0.1).to(
        kv_dtype
    )
    output = torch.empty(
        (total_q, heads, v_head_dim), device=device, dtype=torch.bfloat16
    )
    page_table = (
        torch.arange(batch * pages_per_req, device=device, dtype=torch.int32)
        % num_pages
    ).view(batch, pages_per_req)
    cache_seqlens = torch.full(
        (batch,), max_cache_tokens, device=device, dtype=torch.int32
    )
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, device=device, dtype=torch.int32
    )
    extra = {}
    if kv_dtype == FP8:
        extra["kv_scale"] = torch.ones(1, device=device, dtype=torch.float32)
        extra["q_scale"] = torch.ones(1, device=device, dtype=torch.float32)
    return (
        plan,
        dict(
            q=q,
            kv_cache=kv_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            sm_scale=192**-0.5,
            **extra,
        ),
    )


# ---------------------------------------------------------------------------
# CPU contract, planner, tuning, layout, reference, and device-context tests
# ---------------------------------------------------------------------------


def test_budget_and_planner_reject_booleans_floats_and_out_of_range():
    with pytest.raises(TypeError):
        Budget(max_splits=True)
    with pytest.raises(TypeError):
        Budget(max_partial_rows=False)
    with pytest.raises(ValueError):
        Budget(max_splits=0)
    with pytest.raises(ValueError):
        Budget(max_splits=65_536)
    with pytest.raises(ValueError):
        Budget(max_partial_rows=-1)

    with pytest.raises(TypeError, match="max_cache_tokens"):
        choose_num_splits(
            max_cache_tokens=True,
            max_total_q=1,
            num_q_heads=8,
            query_tile=1,
            sm_count=1,
            budget=None,
        )
    with pytest.raises(ValueError, match="num_q_heads"):
        choose_num_splits(
            max_cache_tokens=256,
            max_total_q=1,
            num_q_heads=65_536,
            query_tile=1,
            sm_count=1,
            budget=None,
        )


def test_caps_and_tuning_reject_invalid_dimensions_booleans_and_overflows():
    # num_q_heads > 65535 exceeds CUDA grid Y limit.
    with pytest.raises(ValueError, match="num_q_heads"):
        _cpu_caps(num_q_heads=65_536)

    # Full 65536-row decode with max_batch == max_total_q == 65536 is valid
    # (batch does not occupy CUDA grid Y/Z).
    large_batch_caps = _cpu_caps(
        num_q_heads=1,
        max_total_q=65_536,
        max_batch=65_536,
        max_cache_tokens=64,
        max_page_table_width=1,
        num_cache_pages=1,
    )
    assert large_batch_caps.max_batch == 65_536
    TUNING.validate_query(dense_mla.plan(large_batch_caps).query, None)

    # BF16 (1088, 1024) exceeds SM120 shared memory.
    with pytest.raises(ValueError, match="shared memory"):
        _cpu_caps(
            kv_dtype=torch.bfloat16,
            q_dtype=torch.bfloat16,
            head_dim=1088,
            v_head_dim=1024,
            physical_record_width=1088,
        )

    # Mixed BF16/E4M3 query element count exceeding Int32 quantizer capacity.
    with pytest.raises(ValueError, match="Int32 quantizer"):
        _cpu_caps(
            q_dtype=torch.bfloat16,
            kv_dtype=FP8,
            max_total_q=65_536,
            max_batch=64,
            num_q_heads=64,
            head_dim=576,
            v_head_dim=512,
            physical_record_width=576,
        )

    # Bool arguments must not silently coerce to ints.
    with pytest.raises(TypeError):
        _cpu_caps(num_q_heads=True)
    with pytest.raises(TypeError):
        _cpu_caps(causal=1)
    with pytest.raises(TypeError):
        _cpu_caps(use_cuda_graph=1)

    # Invalid device strings / booleans.
    for bad_device in ("cuda:abc", "cuda:01", "cuda:-1", "cuda:128", "meta"):
        with pytest.raises(ValueError):
            _cpu_caps(device=bad_device)
    with pytest.raises(TypeError):
        _cpu_caps(device=True)

    # Direct DenseMlaConfig and DenseMlaQuery validation.
    with pytest.raises(TypeError, match="max_splits"):
        DenseMlaConfig(max_splits=True)
    with pytest.raises(ValueError, match="max_splits"):
        DenseMlaConfig(max_splits=65_536)
    with pytest.raises(ValueError):
        TUNING.validate_query(
            replace(
                dense_mla.plan(_cpu_caps()).query,
                num_q_heads=65_536,
            ),
            None,
        )
    with pytest.raises(ValueError, match="shared memory"):
        TUNING.validate_query(
            replace(
                dense_mla.plan(_cpu_caps()).query,
                q_dtype="bfloat16",
                kv_dtype="bfloat16",
                qk_head_dim=1088,
                v_head_dim=1024,
                physical_record_width=1088,
            ),
            None,
        )
    with pytest.raises(ValueError, match="Int32 quantizer"):
        TUNING.validate_query(
            replace(
                dense_mla.plan(_cpu_caps()).query,
                q_dtype="bfloat16",
                kv_dtype="float8_e4m3fn",
                query_rows=65_536,
                num_q_heads=64,
                qk_head_dim=576,
                v_head_dim=512,
                physical_record_width=576,
            ),
            None,
        )


def test_fp8_1088_query_tile_downgrades_to_one_to_fit_smem():
    caps = _cpu_caps(
        mode="extend",
        q_dtype=FP8,
        kv_dtype=FP8,
        head_dim=1088,
        v_head_dim=1024,
        physical_record_width=1088,
        max_batch=1,
        max_total_q=4,
        window_size=None,
    )
    layout = plan_dense_mla_scratch(caps)
    assert layout.query_tile == 1
    smem = _layout.make_smem_layout(query_tile=layout.query_tile, fp8=True, qk_dim=1088)
    assert smem.total_bytes <= 101_376


def test_scratch_spec_advertises_16_byte_alignment():
    layout = plan_dense_mla_scratch(_cpu_caps())
    (spec,) = layout.scratch_specs()
    assert spec.alignment == 16


def test_misaligned_kv_cache_token_stride_rejected_at_abi_and_plan():
    caps = _cpu_caps(
        kv_dtype=torch.bfloat16,
        q_dtype=torch.bfloat16,
        page_size=64,
        max_total_q=2,
        max_batch=2,
        max_cache_tokens=128,
        max_page_table_width=2,
        num_cache_pages=4,
    )
    inv = _preparation.invocation_from_descriptors(
        caps,
        operands={
            "q": {
                "shape": (2, 8, 576),
                "strides": (8 * 576, 576, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "kv_cache": {
                "shape": (4, 64, 576),
                "strides": (64 * 578, 577, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "output": {
                "shape": (2, 8, 512),
                "strides": (8 * 512, 512, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "page_table": {
                "shape": (2, 2),
                "strides": (2, 1),
                "dtype": "int32",
                "alignment": 16,
            },
            "cache_seqlens": {
                "shape": (2,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "cu_seqlens_q": {
                "shape": (3,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "kv_scale": None,
            "q_scale": None,
        },
    )
    with pytest.raises(ValueError, match="cache ABI"):
        dense_mla.plan(caps, invocation=inv)


def test_padded_query_row_stride_rejected_for_multirow_and_allowed_for_single_row():
    # Multi-row padded BF16 query for mixed BF16/E4M3 must be rejected.
    caps_multi = _cpu_caps(
        q_dtype=torch.bfloat16,
        kv_dtype=FP8,
        page_size=64,
        max_total_q=2,
        max_batch=2,
        max_cache_tokens=128,
        max_page_table_width=2,
        num_cache_pages=4,
    )
    padded_row_stride = 8 * 576 + 16
    inv_multi = _preparation.invocation_from_descriptors(
        caps_multi,
        operands={
            "q": {
                "shape": (2, 8, 576),
                "strides": (padded_row_stride, 576, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "kv_cache": {
                "shape": (4, 64, 576),
                "strides": (64 * 576, 576, 1),
                "dtype": "float8_e4m3fn",
                "alignment": 16,
            },
            "output": {
                "shape": (2, 8, 512),
                "strides": (8 * 512, 512, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "page_table": {
                "shape": (2, 2),
                "strides": (2, 1),
                "dtype": "int32",
                "alignment": 16,
            },
            "cache_seqlens": {
                "shape": (2,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "cu_seqlens_q": {
                "shape": (3,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "kv_scale": {
                "shape": (1,),
                "strides": (1,),
                "dtype": "float32",
                "alignment": 4,
            },
            "q_scale": {
                "shape": (1,),
                "strides": (1,),
                "dtype": "float32",
                "alignment": 4,
            },
        },
    )
    with pytest.raises(ValueError, match="q ABI"):
        dense_mla.plan(caps_multi, invocation=inv_multi)

    # Single-row slice (1, 9, 576)[:, :8, :] is contiguous and must be accepted.
    caps_single = _cpu_caps(
        q_dtype=torch.bfloat16,
        kv_dtype=FP8,
        page_size=64,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=64,
        max_page_table_width=1,
        num_cache_pages=1,
    )
    inv_single = _preparation.invocation_from_descriptors(
        caps_single,
        operands={
            "q": {
                "shape": (1, 8, 576),
                "strides": (9 * 576, 576, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "kv_cache": {
                "shape": (1, 64, 576),
                "strides": (64 * 576, 576, 1),
                "dtype": "float8_e4m3fn",
                "alignment": 16,
            },
            "output": {
                "shape": (1, 8, 512),
                "strides": (8 * 512, 512, 1),
                "dtype": "bfloat16",
                "alignment": 16,
            },
            "page_table": {
                "shape": (1, 1),
                "strides": (1, 1),
                "dtype": "int32",
                "alignment": 16,
            },
            "cache_seqlens": {
                "shape": (1,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "cu_seqlens_q": {
                "shape": (2,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            },
            "kv_scale": {
                "shape": (1,),
                "strides": (1,),
                "dtype": "float32",
                "alignment": 4,
            },
            "q_scale": {
                "shape": (1,),
                "strides": (1,),
                "dtype": "float32",
                "alignment": 4,
            },
        },
    )
    plan_single = dense_mla.plan(caps_single, invocation=inv_single)
    assert plan_single.query.query_rows == 1


def test_disjoint_non_periodic_strided_views_and_internal_overlap_checks():
    # Two non-periodic disjoint views sharing one pool must be accepted:
    # Query:  shape (2, 1, 576), stride (2048, 576, 1), offset 0   -> [0,576), [2048,2624)
    # Output: shape (2, 1, 512), stride (2112, 512, 1), offset 640 -> [640,1152), [2752,3264)
    pool = torch.empty(4096, dtype=torch.bfloat16)
    q_view = torch.as_strided(
        pool, size=(2, 1, 576), stride=(2048, 576, 1), storage_offset=0
    )
    o_view = torch.as_strided(
        pool, size=(2, 1, 512), stride=(2112, 512, 1), storage_offset=640
    )
    _check_writable_disjoint((("output", o_view),), (("q", q_view), ("output", o_view)))

    # Truly overlapping strided views must still be rejected.
    o_overlap = torch.as_strided(
        pool, size=(2, 1, 512), stride=(2048, 512, 1), storage_offset=512
    )
    with pytest.raises(ValueError, match="overlap"):
        _check_writable_disjoint(
            (("output", o_overlap),), (("q", q_view), ("output", o_overlap))
        )

    # Large (>4096 rows) disjoint views whose strides share a common divisor (GCD=1536).
    big_pool = torch.empty(4097 * 4608 + 1024, dtype=torch.bfloat16)
    big_q = torch.as_strided(
        big_pool, size=(4097, 1, 576), stride=(3072, 576, 1), storage_offset=0
    )
    big_o = torch.as_strided(
        big_pool, size=(4097, 1, 512), stride=(4608, 512, 1), storage_offset=640
    )
    _check_writable_disjoint((("output", big_o),), (("q", big_q), ("output", big_o)))

    # Large (>4096 rows) disjoint views with small GCD (8 elements) proved by streaming sweep.
    stream_pool = torch.empty(4097 * 40968 + 1024, dtype=torch.bfloat16)
    stream_q = torch.as_strided(
        stream_pool, size=(4097, 1, 576), stride=(40960, 576, 1), storage_offset=0
    )
    stream_o = torch.as_strided(
        stream_pool, size=(4097, 1, 512), stride=(40968, 512, 1), storage_offset=640
    )
    _check_writable_disjoint(
        (("output", stream_o),), (("q", stream_q), ("output", stream_o))
    )

    # Internal overlap check rejects stride-0 broadcast and overlapping strides.
    row0 = torch.empty((1, 8, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="strictly positive strides"):
        _check_no_internal_overlap("output", row0.expand(2, 8, 512))


def test_is_supported_and_public_run_type_guards():
    assert dense_mla.is_supported("cpu") is False
    assert dense_mla.is_supported("cuda:abc") is False
    assert dense_mla.is_supported("cuda:01") is False
    assert dense_mla.is_supported("cuda:999") is False
    assert dense_mla.is_supported("meta") is False
    assert dense_mla.is_supported(True) is False
    assert dense_mla.is_supported(128) is False

    with pytest.raises(TypeError):
        dense_mla.plan("not-a-caps")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dense_mla.plan(_cpu_caps(), override="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dense_mla.run(binding="not-a-binding")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        revalidate_binding("not-a-binding")  # type: ignore[arg-type]


def test_kernel_constructors_and_layout_validate_arguments():
    with pytest.raises(TypeError):
        _layout.make_smem_layout(query_tile=True, fp8=False, qk_dim=576)
    with pytest.raises(TypeError):
        _layout.make_smem_layout(query_tile=1, fp8=1, qk_dim=576)
    with pytest.raises(ValueError, match="shared memory"):
        _layout.make_smem_layout(query_tile=1, fp8=False, qk_dim=1088)

    layout_q1 = _layout.make_smem_layout(query_tile=1, fp8=False, qk_dim=576)
    with pytest.raises(TypeError, match="num_heads"):
        DenseMlaForwardKernel(
            layout=layout_q1,
            page_size=64,
            num_heads=True,
            num_splits=1,
            chunks_per_split=1,
            query_tile=1,
            fp8=False,
            qk_dim=576,
            value_dim=512,
            window_size=None,
        )
    with pytest.raises(ValueError, match="num_heads"):
        DenseMlaForwardKernel(
            layout=layout_q1,
            page_size=64,
            num_heads=65_536,
            num_splits=1,
            chunks_per_split=1,
            query_tile=1,
            fp8=False,
            qk_dim=576,
            value_dim=512,
            window_size=None,
        )
    # Mismatched SmemLayout (query_tile=1 layout passed to query_tile=4 kernel) must be rejected.
    with pytest.raises(ValueError, match="layout does not match"):
        DenseMlaForwardKernel(
            layout=layout_q1,
            page_size=64,
            num_heads=8,
            num_splits=1,
            chunks_per_split=1,
            query_tile=4,
            fp8=True,
            qk_dim=576,
            value_dim=512,
            window_size=None,
        )
    with pytest.raises(TypeError, match="num_splits"):
        _merge.DenseMlaMergeKernel(num_splits=True, value_dim=512)
    with pytest.raises(ValueError, match="num_splits"):
        _merge.DenseMlaMergeKernel(num_splits=65_536, value_dim=512)
    with pytest.raises(ValueError, match="value_dim"):
        _merge.DenseMlaMergeKernel(num_splits=4, value_dim=256)


def test_load_shared_u16_has_side_effects_true():
    source = inspect.getsource(_math._load_shared_u16)
    tree = ast.parse(source)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "has_side_effects"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    found = True
    assert found, "_load_shared_u16 must set has_side_effects=True"


def test_reference_saturation_empty_causal_and_validation():
    q = torch.full((1, 4, 576), 512.0, dtype=torch.bfloat16)
    kv = torch.full((1, 16, 576), 0.25, dtype=FP8)
    page_table = torch.zeros((1, 1), dtype=torch.int32)
    cache_seqlens = torch.tensor([8], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    unit = torch.ones(1, dtype=torch.float32)

    out, lse = dense_mla.reference(
        q,
        kv,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sm_scale=192**-0.5,
        kv_scale=unit,
        q_scale=unit,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), 0.25), atol=1e-3, rtol=1e-2
    )

    # Empty causal context (cache_seqlens == 0) produces 0 output and -inf LSE.
    out_empty, lse_empty = dense_mla.reference(
        q,
        kv,
        page_table,
        torch.tensor([0], dtype=torch.int32),
        cu_seqlens_q,
        sm_scale=192**-0.5,
        kv_scale=unit,
        q_scale=unit,
    )
    assert not out_empty.count_nonzero()
    assert torch.isneginf(lse_empty).all()

    # Zero/non-finite quantization scales raise ValueError (not ZeroDivisionError).
    for bad_qscale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="q_scale"):
            dense_mla.reference(
                q,
                kv,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                sm_scale=192**-0.5,
                kv_scale=unit,
                q_scale=bad_qscale,
            )

    # Invalid sm_scale values must raise (including values overflowing FP32).
    for bad_scale in (
        float("inf"),
        float("-inf"),
        float("nan"),
        0.0,
        -1.0,
        1e-45,
        1e39,
    ):
        with pytest.raises(ValueError, match="sm_scale"):
            dense_mla.reference(
                q,
                kv,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                sm_scale=bad_scale,
                kv_scale=unit,
                q_scale=unit,
            )
    with pytest.raises(TypeError):
        dense_mla.reference(
            q,
            kv,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            sm_scale=True,  # type: ignore[arg-type]
            kv_scale=unit,
            q_scale=unit,
        )

    # OOB physical page ID rejected by reference.
    with pytest.raises(ValueError, match="page_table"):
        dense_mla.reference(
            q,
            kv,
            torch.tensor([[1]], dtype=torch.int32),
            cache_seqlens,
            cu_seqlens_q,
            sm_scale=192**-0.5,
            kv_scale=unit,
            q_scale=unit,
        )

    # Cancelling FP8 scales in reference (q_scale=kv_scale=2**64, sm_scale=2**-126 -> 4.0)
    # must not overflow intermediate FP32 scaling before cancellation.
    q_cancel = torch.zeros((1, 4, 576), dtype=FP8)
    kv_cancel = torch.zeros((1, 16, 576), dtype=FP8)
    q_cancel[:, :, 512] = 1.0
    kv_cancel[0, 0, :512] = 1.0
    kv_cancel[0, 0, 512] = 1.0
    out_cancel, lse_cancel = dense_mla.reference(
        q_cancel,
        kv_cancel,
        torch.zeros((1, 1), dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        sm_scale=float(2**-126),
        kv_scale=torch.tensor([float(2**64)], dtype=torch.float32),
        q_scale=torch.tensor([float(2**64)], dtype=torch.float32),
    )
    assert torch.isfinite(out_cancel).all()
    assert torch.isfinite(lse_cancel).all()
    torch.testing.assert_close(
        out_cancel.float(),
        torch.full_like(out_cancel.float(), float(2**64)),
        atol=0.0,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        lse_cancel, torch.full_like(lse_cancel, 4.0), atol=1e-3, rtol=1e-3
    )

    # Subnormal q_scale=2**-128 with zero BF16 query must not produce 0 * inf = NaN.
    q_zero_bf16 = torch.zeros((1, 4, 576), dtype=torch.bfloat16)
    kv_sub = torch.full((1, 16, 576), 0.25, dtype=FP8)
    out_sub, lse_sub = dense_mla.reference(
        q_zero_bf16,
        kv_sub,
        torch.zeros((1, 1), dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        sm_scale=192**-0.5,
        kv_scale=unit,
        q_scale=torch.tensor([float(2**-128)], dtype=torch.float32),
    )
    assert torch.isfinite(out_sub).all()
    assert torch.isfinite(lse_sub).all()
    torch.testing.assert_close(
        out_sub.float(), torch.full_like(out_sub.float(), 0.25), atol=1e-3, rtol=1e-2
    )


def test_compile_and_materialize_enter_target_cuda_device(monkeypatch):
    entered: list[object] = []

    @contextmanager
    def _fake_cuda_device(dev):
        entered.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(
        _preparation,
        "_validate_cuda_ordinal",
        lambda ordinal, name="ordinal": int(ordinal),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    monkeypatch.setattr(
        "b12x.attention.dense_mla._scratch.get_active_sm_count",
        lambda dev: 170,
    )

    seen_compile = []

    def _fake_compile_dense_mla(query_payload, config_payload, ordinal):
        seen_compile.append((ordinal, list(entered)))
        return {"forward": object()}

    monkeypatch.setattr(_preparation, "compile_dense_mla", _fake_compile_dense_mla)
    monkeypatch.setattr(_preparation, "load_programs", lambda compiled: None)

    decl = dense_mla.plan(_cpu_caps())
    state = decl._materialize(
        SimpleNamespace(config=DenseMlaConfig(max_splits=1)),
        SimpleNamespace(ordinal=2),
    )
    assert state.layout.num_splits == 1
    assert state.caps.device == torch.device("cuda", 2)
    assert state.scratch_specs()[0].device == torch.device("cuda", 2)
    assert entered == [2]
    assert seen_compile == [(2, [2])]

    # Mismatched CUDA declaration ordinal vs materialization ordinal must raise.
    decl_cuda0 = dense_mla.plan(_cpu_caps(device="cuda:0"))
    with pytest.raises(ValueError, match="target ordinal"):
        decl_cuda0._materialize(
            SimpleNamespace(config=DenseMlaConfig(max_splits=1)),
            SimpleNamespace(ordinal=2),
        )


# ---------------------------------------------------------------------------
# Live SM120 GPU tests: aliasing, scratch alignment, autograd, scale-independent
# masking, FP8 (1088, 1024), and strided preflight validation
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_gpu_aliasing_and_scratch_alignment():
    device = require_b12x()
    plan, operands = _gpu_case(device, batch=2, pages_per_req=2, splits=2)
    with _prepared_scope():
        prepared, scratch_spec = _prepare(plan, name="dmla-alias", **operands)
        scratch = _scratch(scratch_spec)

        # Misaligned uint8 scratch slice must be rejected.
        oversized = torch.empty(
            scratch_spec.nbytes + 32, dtype=torch.uint8, device=device
        )
        base_rem = oversized.data_ptr() % 16
        misalign_off = (4 - base_rem) % 16
        misaligned = oversized[misalign_off : misalign_off + scratch_spec.nbytes]
        assert misaligned.data_ptr() % 16 == 4
        with pytest.raises(ValueError, match="16-byte aligned"):
            dense_mla.bind(prepared, scratch=misaligned, **operands)

        # 16-byte aligned sub-slice of a larger pool must succeed.
        align_off = (16 - base_rem) % 16
        aligned_slice = oversized[align_off : align_off + scratch_spec.nbytes]
        assert aligned_slice.data_ptr() % 16 == 0
        ok_binding = dense_mla.bind(prepared, scratch=aligned_slice, **operands)
        out, lse = dense_mla.run(binding=ok_binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()

        # Writable output overlapping q (matching exact output ABI!).
        q_alias_out = (
            operands["q"]
            .reshape(-1)[: operands["output"].numel()]
            .view_as(operands["output"])
        )
        with pytest.raises(ValueError, match="overlap"):
            dense_mla.bind(
                prepared, scratch=scratch, **{**operands, "output": q_alias_out}
            )

        # Writable output overlapping scratch.
        out_nbytes = operands["output"].numel() * operands["output"].element_size()
        pool = torch.empty(
            max(out_nbytes, scratch_spec.nbytes) + 64, dtype=torch.uint8, device=device
        )
        shared_scratch = pool[: scratch_spec.nbytes]
        shared_out = pool[:out_nbytes].view(torch.bfloat16).view_as(operands["output"])
        with pytest.raises(ValueError, match="overlap"):
            dense_mla.bind(
                prepared,
                scratch=shared_scratch,
                **{**operands, "output": shared_out},
            )

        # Broadcast output (zero stride) rejected on public bind.
        row0 = operands["output"][:1]
        overlapping_out = row0.expand_as(operands["output"])
        with pytest.raises(ValueError):
            dense_mla.bind(
                prepared,
                scratch=scratch,
                **{**operands, "output": overlapping_out},
            )

        # External lse_output aliasing scratch (e.g. partial_output at offset 0) MUST raise!
        ext_lse_from_scratch = scratch[: 2 * 8 * 4].view(torch.float32).view(2, 8)
        with pytest.raises(ValueError, match="overlap"):
            dense_mla.bind(
                prepared,
                scratch=scratch,
                lse_output=ext_lse_from_scratch,
                **operands,
            )

        # Disjoint slices from a single shared pool must succeed.
        disjoint_pool = torch.empty(
            scratch_spec.nbytes + out_nbytes + 256, dtype=torch.uint8, device=device
        )
        s_off = 0
        o_off = ((scratch_spec.nbytes + 15) // 16) * 16
        l_off = o_off + ((out_nbytes + 15) // 16) * 16
        disjoint_scratch = disjoint_pool[s_off : s_off + scratch_spec.nbytes]
        disjoint_out = (
            disjoint_pool[o_off : o_off + out_nbytes]
            .view(torch.bfloat16)
            .view_as(operands["output"])
        )
        disjoint_lse = (
            disjoint_pool[l_off : l_off + 2 * 8 * 4].view(torch.float32).view(2, 8)
        )
        disjoint_binding = dense_mla.bind(
            prepared,
            scratch=disjoint_scratch,
            lse_output=disjoint_lse,
            **{**operands, "output": disjoint_out},
        )
        d_out, d_lse = dense_mla.run(binding=disjoint_binding)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(d_out, out)
        torch.testing.assert_close(d_lse, lse)

        # Forging scratch.partial_lse, layout, or max_cache_tokens must be caught.
        tampered_binding = dense_mla.bind(prepared, scratch=scratch, **operands)
        with pytest.raises(AttributeError):
            tampered_binding.runtime.scratch.partial_lse = torch.empty_like(  # type: ignore[misc]
                tampered_binding.runtime.scratch.partial_lse
            )
        forged_plse = replace(
            tampered_binding,
            runtime=replace(
                tampered_binding.runtime,
                scratch=replace(
                    tampered_binding.runtime.scratch,
                    partial_lse=torch.empty_like(
                        tampered_binding.runtime.scratch.partial_lse
                    ),
                ),
            ),
        )
        with pytest.raises(ValueError, match="partial_lse"):
            dense_mla.run(binding=forged_plse)

        forged_caps = replace(
            tampered_binding,
            runtime=replace(
                tampered_binding.runtime,
                scratch=replace(
                    tampered_binding.runtime.scratch,
                    max_cache_tokens=999,
                ),
            ),
        )
        with pytest.raises(ValueError, match="prepared plan"):
            dense_mla.run(binding=forged_caps)

        forged_layout = replace(
            tampered_binding,
            runtime=replace(
                tampered_binding.runtime,
                scratch=replace(
                    tampered_binding.runtime.scratch,
                    layout=replace(
                        tampered_binding.runtime.scratch.layout,
                        partial_lse_offset_bytes=0,
                    ),
                ),
            ),
        )
        with pytest.raises(ValueError, match="planned layout"):
            dense_mla.run(binding=forged_layout)


@torch.no_grad()
def test_gpu_kv_stride_padded_query_and_stale_quant_scale_checks():
    device = require_b12x()
    # Runtime bind: odd BF16 token stride on kv_cache with page_size=64.
    plan, operands = _gpu_case(device, batch=1, pages_per_req=1, splits=1)
    with _prepared_scope():
        prepared, scratch_spec = _prepare(plan, name="dmla-kv-stride", **operands)
        scratch = _scratch(scratch_spec)
        padded_cache = torch.empty((1, 64, 577), device=device, dtype=torch.bfloat16)
        bad_cache = padded_cache[:, :, :576]
        assert bad_cache.stride(1) == 577
        with pytest.raises(ValueError, match="cache ABI|16-byte aligned"):
            dense_mla.bind(
                prepared, scratch=scratch, **{**operands, "kv_cache": bad_cache}
            )

    # Runtime bind: padded multi-row q on mixed BF16/E4M3 rejected.
    mixed_plan, mixed_ops = _gpu_case(
        device,
        batch=2,
        pages_per_req=1,
        splits=1,
        q_dtype=torch.bfloat16,
        kv_dtype=FP8,
    )
    with _prepared_scope():
        prepared_m, scratch_spec_m = _prepare(
            mixed_plan, name="dmla-q-stride", **mixed_ops
        )
        scratch_m = _scratch(scratch_spec_m)
        raw_q = torch.empty((2, 9, 576), device=device, dtype=torch.bfloat16)
        padded_q = raw_q[:, :8, :]
        with pytest.raises(ValueError, match="q ABI|contiguous"):
            dense_mla.bind(
                prepared_m, scratch=scratch_m, **{**mixed_ops, "q": padded_q}
            )

        # Stale/mismatched q_scale between runtime binding and query_quant rejected on run().
        b_mixed = dense_mla.bind(prepared_m, scratch=scratch_m, **mixed_ops)
        bad_rt = replace(
            b_mixed.runtime, q_scale=torch.ones(1, device=device, dtype=torch.float32)
        )
        with pytest.raises(ValueError, match="query_quant.scale"):
            revalidate_binding(bad_rt)

        # Shrinking mixed BF16 source_q underlying storage after bind must be caught on run().
        shrink_q = mixed_ops["q"].clone()
        b_shrink = dense_mla.bind(
            prepared_m, scratch=scratch_m, **{**mixed_ops, "q": shrink_q}
        )
        shrink_q.untyped_storage().resize_(0)
        with pytest.raises(ValueError, match="storage bounds"):
            dense_mla.run(binding=b_shrink)


def test_gpu_autograd_version_bump_and_post_bind_revalidation():
    device = require_b12x()
    plan, operands = _gpu_case(device, batch=1, pages_per_req=1, splits=1)
    with _prepared_scope():
        with torch.no_grad():
            prepared, scratch_spec = _prepare(plan, name="dmla-autograd", **operands)
            scratch = _scratch(scratch_spec)

        # Writable output with requires_grad=True rejected even under no_grad().
        out_rg = operands["output"].clone().requires_grad_(True)
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="autograd"):
                dense_mla.bind(
                    prepared, scratch=scratch, **{**operands, "output": out_rg}
                )

        # Read-only q with requires_grad=True rejected under enable_grad(), allowed under no_grad().
        q_rg = operands["q"].clone().requires_grad_(True)
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="autograd"):
                dense_mla.bind(prepared, scratch=scratch, **{**operands, "q": q_rg})
        with torch.no_grad():
            binding_rg = dense_mla.bind(
                prepared, scratch=scratch, **{**operands, "q": q_rg}
            )
            out, lse = dense_mla.run(binding=binding_rg)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            assert torch.isfinite(lse).all()

        # Re-running the bound requires_grad input under enable_grad() is caught by revalidate_binding.
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="autograd"):
                dense_mla.run(binding=binding_rg)

        # Forward-AD dual tensor rejected.
        with torch.autograd.forward_ad.dual_level():
            dual_q = torch.autograd.forward_ad.make_dual(
                operands["q"], torch.zeros_like(operands["q"])
            )
            with torch.no_grad():
                with pytest.raises(RuntimeError, match="forward-mode"):
                    dense_mla.bind(
                        prepared, scratch=scratch, **{**operands, "q": dual_q}
                    )

        # Inference tensor mutation outside torch.inference_mode() rejected at run() time.
        with torch.inference_mode():
            inf_out = torch.empty_like(operands["output"])
        with torch.no_grad():
            b_inf = dense_mla.bind(
                prepared, scratch=scratch, **{**operands, "output": inf_out}
            )
            with pytest.raises(RuntimeError, match="inference tensor"):
                dense_mla.run(binding=b_inf)

        # Lazy negative view rejected.
        with torch.no_grad():
            with pytest.raises(ValueError, match="negative view"):
                dense_mla.bind(
                    prepared,
                    scratch=scratch,
                    **{**operands, "q": operands["q"]._neg_view()},
                )

        # Post-launch version bump on output, scratch, and external lse_output
        # (and internal final_lse does not double-bump scratch._version).
        with torch.no_grad():
            b_int = dense_mla.bind(prepared, scratch=scratch, **operands)
        scr_int_v0 = scratch._version
        with torch.no_grad():
            dense_mla.run(binding=b_int)
            torch.cuda.synchronize(device)
        assert scratch._version == scr_int_v0 + 1

        ext_lse = torch.empty((1, 8), dtype=torch.float32, device=device)
        with torch.no_grad():
            b_ver = dense_mla.bind(
                prepared, scratch=scratch, lse_output=ext_lse, **operands
            )
        out_v0 = operands["output"]._version
        scr_v0 = scratch._version
        lse_v0 = ext_lse._version
        with torch.no_grad():
            dense_mla.run(binding=b_ver)
            torch.cuda.synchronize(device)
        assert operands["output"]._version == out_v0 + 1
        assert scratch._version == scr_v0 + 1
        assert ext_lse._version == lse_v0 + 1

        # Post-bind resize_() mutation caught on run().
        mut_out = operands["output"].clone()
        with torch.no_grad():
            b_mut = dense_mla.bind(
                prepared, scratch=scratch, **{**operands, "output": mut_out}
            )
            mut_out.resize_(0)
            with pytest.raises(ValueError):
                dense_mla.run(binding=b_mut)

        # Setting requires_grad_(True) on internal scratch.final_lse after bind must be rejected.
        with torch.no_grad():
            b_lse_rg = dense_mla.bind(prepared, scratch=scratch, **operands)
            b_lse_rg.runtime.scratch.final_lse.requires_grad_(True)
            with pytest.raises(RuntimeError, match="autograd"):
                dense_mla.run(binding=b_lse_rg)
            b_lse_rg.runtime.scratch.final_lse.requires_grad_(False)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, FP8])
@pytest.mark.parametrize("sm_scale", [1e-32, 1e12])
@torch.no_grad()
def test_gpu_scale_independent_masking_and_extreme_scales(kv_dtype, sm_scale):
    device = require_b12x()
    plan, operands = _gpu_case(
        device,
        batch=1,
        q_per_req=1,
        heads=8,
        page_size=64,
        pages_per_req=1,
        num_pages=1,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        splits=1,
    )
    operands["q"].fill_(1.0)
    operands["kv_cache"].fill_(0.0)
    operands["kv_cache"][0, 0, :].fill_(1.0)
    operands["cache_seqlens"].fill_(1)
    operands["sm_scale"] = sm_scale

    with _prepared_scope():
        binding = _bind(plan, **operands)
        out, lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all(), f"non-finite output at sm_scale={sm_scale}"
        torch.testing.assert_close(
            out.float(), torch.ones_like(out.float()), atol=1e-2, rtol=1e-2
        )
        assert not torch.isnan(lse).any()


@torch.no_grad()
def test_gpu_fp8_1088_nonwindowed_extend_matches_reference():
    device = require_b12x()
    plan, operands = _gpu_case(
        device,
        mode="extend",
        batch=1,
        q_per_req=4,
        heads=8,
        page_size=64,
        pages_per_req=2,
        num_pages=2,
        kv_dtype=FP8,
        q_dtype=FP8,
        head_dim=1088,
        v_head_dim=1024,
        window_size=None,
        splits=1,
    )
    with _prepared_scope():
        binding = _bind(plan, **operands)
        assert binding.runtime.scratch.query_tile == 1
        actual, actual_lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        expected, expected_lse = dense_mla.reference(
            operands["q"],
            operands["kv_cache"],
            operands["page_table"],
            operands["cache_seqlens"],
            operands["cu_seqlens_q"],
            sm_scale=operands["sm_scale"],
            kv_scale=operands["kv_scale"],
            q_scale=operands["q_scale"],
            v_head_dim=1024,
        )
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=1e-2, rtol=2e-2
        )
        torch.testing.assert_close(actual_lse, expected_lse, atol=1e-3, rtol=1e-3)


def test_pooled_arena_disjoint_tail_binding_and_prefix_overlap_rejection():
    caps = _cpu_caps(
        max_total_q=2, max_batch=2, max_cache_tokens=64, max_page_table_width=1
    )
    plan = plan_dense_mla_scratch(caps)
    prefix_nbytes = plan.layout.nbytes
    q_elems = 2 * caps.num_q_heads * caps.head_dim
    q_nbytes = q_elems * torch.bfloat16.itemsize
    arena = torch.empty(prefix_nbytes + q_nbytes + 1024, dtype=torch.uint8)
    q_tail = (
        arena[prefix_nbytes : prefix_nbytes + q_nbytes]
        .view(torch.bfloat16)
        .view(2, caps.num_q_heads, caps.head_dim)
    )
    kv_cache = torch.empty(
        caps.num_cache_pages,
        caps.page_size,
        caps.physical_record_width,
        dtype=torch.bfloat16,
    )
    output = torch.empty(2, caps.num_q_heads, caps.v_head_dim, dtype=torch.bfloat16)
    page_table = torch.zeros(2, 1, dtype=torch.int32)
    cache_seqlens = torch.tensor([1, 1], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)

    binding = plan.bind(
        scratch=arena,
        q=q_tail,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    revalidate_binding(binding)

    q_overlapping = (
        arena[:q_nbytes].view(torch.bfloat16).view(2, caps.num_q_heads, caps.head_dim)
    )
    with pytest.raises(ValueError, match="overlap"):
        plan.bind(
            scratch=arena,
            q=q_overlapping,
            kv_cache=kv_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )


def test_strided_compile_factory_binds_fake_tensors_without_data_ptr(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from b12x.attention.dense_mla import _scratch as scratch_mod
    from b12x.attention.sparse_mla import strided as sparse_mla_strided

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    monkeypatch.setattr(scratch_mod, "get_active_sm_count", lambda _dev: 128)
    caps = sparse_mla_strided.Caps(
        device="cuda:0",
        num_q_heads=16,
        tp_size=8,
        max_q_rows=2,
        num_cache_blocks=8,
    )
    layout = sparse_mla_strided._materialize_layout(caps)

    def _forbid_data_ptr(self):
        raise AssertionError("FakeTensor.data_ptr must not be called")

    monkeypatch.setattr(FakeTensor, "data_ptr", _forbid_data_ptr)
    with FakeTensorMode():
        device = torch.device("cuda", 0)
        (spec,) = layout.scratch_specs()
        storage = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        rows = caps.max_q_rows
        q = torch.empty(
            (rows, caps.num_q_heads, 576), dtype=torch.bfloat16, device=device
        )
        cache = torch.empty((caps.num_cache_blocks, 64, 1088), dtype=FP8, device=device)
        output = torch.empty(
            (rows, caps.num_q_heads, 512), dtype=torch.bfloat16, device=device
        )
        indices = torch.empty((rows, 2048), dtype=torch.int32, device=device)
        counts = torch.empty((rows,), dtype=torch.int32, device=device)
        cu = torch.empty((rows + 1,), dtype=torch.int32, device=device)
        scale = torch.empty((1,), dtype=torch.float32, device=device)
        flat_cache, _, _ = sparse_mla_strided._physical_record_view(layout, cache)

        binding = sparse_mla_strided._bind_native(
            layout,
            scratch_storage=storage,
            q=q,
            flat_cache=flat_cache,
            original_cache=cache,
            output=output,
            record_indices=indices,
            selected_counts=counts,
            cu_seqlens_q=cu,
            kv_scale=scale,
            q_scale=scale,
        )
        revalidate_binding(binding.native)

        # Direct native binding with the full fake arena must also succeed without data_ptr.
        q_tail = (
            storage.narrow(
                0,
                layout.query_offset_bytes,
                rows * caps.num_q_heads * 576,
            )
            .view(FP8)
            .view(rows, caps.num_q_heads, 576)
        )
        direct_binding = layout.native.bind(
            scratch=storage,
            q=q_tail,
            kv_cache=flat_cache,
            output=output,
            page_table=indices,
            cache_seqlens=counts,
            cu_seqlens_q=cu,
            kv_scale=scale,
            q_scale=scale,
        )
        revalidate_binding(direct_binding)

        # Overlapping views within the same fake scratch prefix are still rejected.
        q_bad = (
            storage.narrow(0, 0, rows * caps.num_q_heads * 576)
            .view(FP8)
            .view(rows, caps.num_q_heads, 576)
        )
        with pytest.raises(ValueError, match="overlap"):
            layout.native.bind(
                scratch=storage,
                q=q_bad,
                kv_cache=flat_cache,
                output=output,
                page_table=indices,
                cache_seqlens=counts,
                cu_seqlens_q=cu,
                kv_scale=scale,
                q_scale=scale,
            )


def test_gpu_strided_compile_factory_succeeds_without_fake_data_ptr(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor
    from b12x.attention.sparse_mla import strided as sparse_mla_strided

    device = require_b12x()
    caps = sparse_mla_strided.Caps(
        device=device,
        num_q_heads=16,
        tp_size=8,
        max_q_rows=2,
        num_cache_blocks=8,
    )

    def _forbid_data_ptr(self):
        raise AssertionError("FakeTensor.data_ptr must not be called")

    monkeypatch.setattr(FakeTensor, "data_ptr", _forbid_data_ptr)
    ordinal = (
        int(device.index) if device.index is not None else torch.cuda.current_device()
    )
    programs = sparse_mla_strided.compile_strided_sparse_mla(caps, ordinal)
    assert "decode" in programs
    assert "quantizer" in programs


def test_revalidate_binding_caches_disjoint_proof_and_invalidates_on_mutation(
    monkeypatch,
):
    from b12x.attention.dense_mla import _scratch as scratch_mod

    rows = 4097
    caps = _cpu_caps(
        num_q_heads=1,
        max_total_q=rows,
        max_batch=1,
        max_cache_tokens=64,
        max_page_table_width=1,
        num_cache_pages=1,
    )
    plan = plan_dense_mla_scratch(caps)
    scratch_buf = torch.empty(plan.layout.nbytes, dtype=torch.uint8)
    # Large (>4096 rows) non-periodic disjoint views that require the streaming sweep.
    backing = torch.empty(rows * 40968 + 1024, dtype=torch.bfloat16)
    q = torch.as_strided(
        backing,
        size=(rows, 1, caps.head_dim),
        stride=(40960, caps.head_dim, 1),
        storage_offset=0,
    )
    output = torch.as_strided(
        backing,
        size=(rows, 1, caps.v_head_dim),
        stride=(40968, caps.v_head_dim, 1),
        storage_offset=640,
    )
    kv_cache = torch.empty(
        1, caps.page_size, caps.physical_record_width, dtype=torch.bfloat16
    )
    page_table = torch.zeros(1, 1, dtype=torch.int32)
    cache_seqlens = torch.tensor([1], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32)

    orig_streaming = scratch_mod._tensors_provably_disjoint_streaming
    calls = {"count": 0}

    def _counting_streaming(*args, **kwargs):
        calls["count"] += 1
        return orig_streaming(*args, **kwargs)

    monkeypatch.setattr(
        scratch_mod, "_tensors_provably_disjoint_streaming", _counting_streaming
    )
    binding = plan.bind(
        scratch=scratch_buf,
        q=q,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    assert calls["count"] == 1

    # Unchanged revalidation reuses the cached disjointness proof without re-sweeping.
    revalidate_binding(binding)
    revalidate_binding(binding)
    assert calls["count"] == 1

    # Live autograd checks remain active on cached revalidation hits.
    q.requires_grad_(True)
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="autograd"):
            revalidate_binding(binding)
    q.requires_grad_(False)
    assert calls["count"] == 1

    # Mutating output storage to alias q invalidates the cache and rejects.
    output.set_(
        backing.untyped_storage(),
        0,
        (rows, 1, caps.v_head_dim),
        (40968, caps.v_head_dim, 1),
    )
    with pytest.raises(ValueError, match="overlap"):
        revalidate_binding(binding)
    assert calls["count"] == 2


def test_choose_num_splits_rejects_out_of_range_capacities():
    with pytest.raises(ValueError, match="max_cache_tokens"):
        choose_num_splits(
            max_cache_tokens=2**31,
            max_total_q=1,
            num_q_heads=8,
            query_tile=1,
            sm_count=1,
            budget=None,
        )
    with pytest.raises(ValueError, match="max_total_q"):
        choose_num_splits(
            max_cache_tokens=64,
            max_total_q=65_537,
            num_q_heads=8,
            query_tile=1,
            sm_count=1,
            budget=None,
        )
    with pytest.raises(ValueError, match="query_tile"):
        choose_num_splits(
            max_cache_tokens=64,
            max_total_q=1,
            num_q_heads=8,
            query_tile=65_537,
            sm_count=1,
            budget=None,
        )
    assert (
        choose_num_splits(
            max_cache_tokens=1_048_576,
            max_total_q=1,
            num_q_heads=8,
            query_tile=1,
            sm_count=1,
            budget=None,
        )
        >= 1
    )


def test_mixed_bf16_fp8_reference_midpoint_rounding_matches_quantizer():
    q = torch.zeros(1, 8, 576, dtype=torch.bfloat16)
    q[:, :, 0] = 10.9375
    kv_cache = torch.zeros(1, 64, 576, dtype=FP8)
    kv_cache[0, 0, 0] = 1.0
    page_table = torch.zeros(1, 1, dtype=torch.int32)
    cache_seqlens = torch.tensor([1], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    q_scale = torch.tensor(7.0, dtype=torch.float32)
    kv_scale = torch.tensor(1.0, dtype=torch.float32)
    _, ref_lse = dense_mla.reference(
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sm_scale=1.0,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )
    torch.testing.assert_close(
        ref_lse, torch.full_like(ref_lse, 11.375), atol=1e-5, rtol=1e-5
    )


@torch.no_grad()
def test_gpu_mixed_bf16_fp8_midpoint_rounding_parity():
    device = require_b12x()
    plan, ops = _gpu_case(
        device,
        batch=1,
        q_per_req=1,
        heads=8,
        page_size=64,
        pages_per_req=1,
        num_pages=1,
        kv_dtype=FP8,
        q_dtype=torch.bfloat16,
        splits=1,
    )
    ops["q"].zero_()
    ops["q"][:, :, 0].fill_(10.9375)
    ops["kv_cache"].zero_()
    ops["kv_cache"][0, 0, 0] = 1.0
    ops["cache_seqlens"].fill_(1)
    ops["sm_scale"] = 1.0
    ops["q_scale"].fill_(7.0)
    ops["kv_scale"].fill_(1.0)
    with _prepared_scope():
        binding = _bind(plan, **ops)
        actual, actual_lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        expected, expected_lse = dense_mla.reference(
            ops["q"],
            ops["kv_cache"],
            ops["page_table"],
            ops["cache_seqlens"],
            ops["cu_seqlens_q"],
            sm_scale=1.0,
            kv_scale=ops["kv_scale"],
            q_scale=ops["q_scale"],
        )
        torch.testing.assert_close(
            expected_lse, torch.full_like(expected_lse, 11.375), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(actual_lse, expected_lse, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=1e-2, rtol=1e-2
        )


@torch.no_grad()
def test_gpu_mixed_preflight_rejects_mutated_stride_before_quantizer_write():
    device = require_b12x()
    plan, ops = _gpu_case(
        device,
        batch=1,
        q_per_req=1,
        heads=8,
        page_size=64,
        pages_per_req=1,
        num_pages=1,
        kv_dtype=FP8,
        q_dtype=torch.bfloat16,
        splits=1,
    )
    with _prepared_scope():
        binding = _bind(plan, **ops)
        quant_buf = binding.runtime.scratch.quantized_q
        assert quant_buf is not None
        sentinel_u8 = quant_buf.view(torch.uint8)
        sentinel_u8.fill_(0x5A)
        before_bytes = sentinel_u8.clone()
        before_ver = int(binding.runtime.scratch.shared_scratch._version)

        larger_out = torch.empty(4112, dtype=torch.bfloat16, device=device)
        ops["output"].set_(larger_out.untyped_storage(), 0, (1, 8, 512), (4112, 512, 1))
        with pytest.raises(ValueError, match="prepared launcher"):
            dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        assert torch.equal(sentinel_u8, before_bytes)
        assert int(binding.runtime.scratch.shared_scratch._version) == before_ver


def test_strided_and_quantizer_reject_misaligned_bf16_source():
    from b12x.attention._shared import static_fp8_quant

    backing = torch.empty(1 * 16 * 576 + 16, dtype=torch.bfloat16)
    base_off = (16 - (backing.data_ptr() % 16)) % 16 // 2
    q_misaligned = backing[base_off + 1 : base_off + 1 + 16 * 576].view(1, 16, 576)
    assert q_misaligned.is_contiguous()
    assert q_misaligned.data_ptr() % 16 == 2
    out_fp8 = torch.empty((1, 16, 576), dtype=FP8)
    scale = torch.tensor(1.0, dtype=torch.float32)
    with pytest.raises(ValueError, match="16-byte aligned"):
        static_fp8_quant.bind(
            source=q_misaligned,
            output=out_fp8,
            scale=scale,
            max_numel=16 * 576,
        )


@torch.no_grad()
def test_gpu_strided_run_revalidates_and_preflights_before_writing_scratch():
    from dataclasses import replace as dc_replace
    from b12x.attention.sparse_mla import strided as sparse_mla_strided
    from b12x.preparation import PreparationSession, PreparedCall

    device = require_b12x()
    rows = 1
    blocks = 8
    plan = sparse_mla_strided.plan(
        sparse_mla_strided.Caps(
            device=device,
            num_q_heads=16,
            tp_size=8,
            max_q_rows=rows,
            num_cache_blocks=blocks,
        )
    )
    q_scale = torch.tensor(0.01, dtype=torch.float32, device=device)
    kv_scale = torch.tensor(0.01, dtype=torch.float32, device=device)
    q = torch.randn(rows, 16, 576, device=device, dtype=torch.bfloat16)
    cache = torch.zeros(blocks, 64, 1088, dtype=FP8, device=device)
    selected = torch.full((rows, 2048), -1, dtype=torch.int32, device=device)
    selected[0, 0] = 0
    counts = torch.tensor([1], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    output = torch.empty(rows, 16, 512, dtype=torch.bfloat16, device=device)

    prepared_binding = None

    def prepare_call(state):
        nonlocal prepared_binding
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        prepared_binding = state.bind(
            scratch=scratch,
            q=q,
            kv_cache=cache,
            output=output,
            selected_indices=selected,
            selected_counts=counts,
            cu_seqlens_q=cu,
            kv_scale=kv_scale,
            q_scale=q_scale,
        )
        state.prime(prepared_binding)
        return PreparedCall(
            run=lambda: state.run(prepared_binding),
            output=output,
            owners=(scratch, prepared_binding),
        )

    session = PreparationSession(device=device, autotune=False)
    session.prepare(
        (plan.request(name="strided-preflight", prepare_call=prepare_call),)
    )
    binding = dc_replace(prepared_binding, plan=plan)

    # Fill quantized query buffer in scratch with sentinel bytes and mutate output stride.
    q_fp8_u8 = binding.query_quant.output.view(torch.uint8)
    q_fp8_u8.fill_(0x3C)
    before = q_fp8_u8.clone()
    larger_out = torch.empty(16 * 512 + 16, dtype=torch.bfloat16, device=device)
    output.set_(larger_out.untyped_storage(), 0, (1, 16, 512), (16 * 512 + 16, 512, 1))
    with pytest.raises(ValueError, match="prepared launcher"):
        sparse_mla_strided.run_decode(binding=binding)
    torch.cuda.synchronize(device)
    assert torch.equal(q_fp8_u8, before)

    # Restore output and shrink cu_seqlens_q storage to verify revalidation rejects before launch.
    output.set_(
        torch.empty(
            (1, 16, 512), dtype=torch.bfloat16, device=device
        ).untyped_storage(),
        0,
        (1, 16, 512),
        (16 * 512, 512, 1),
    )
    small_cu = torch.empty((1,), dtype=torch.int32, device=device)
    cu.set_(small_cu.untyped_storage(), 0, (1,), (1,))
    with pytest.raises((TypeError, ValueError)):
        sparse_mla_strided.run_decode(binding=binding)
    torch.cuda.synchronize(device)
    assert torch.equal(q_fp8_u8, before)

    # Restore cu_seqlens_q and shrink detached query_quant.output to verify preflight catches it.
    valid_cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    cu.set_(valid_cu.untyped_storage(), 0, (2,), (1,))
    tiny_q_out = torch.empty((16,), dtype=FP8, device=device)
    saved_q_out_storage = binding.query_quant.output.untyped_storage()
    saved_q_out_offset = int(binding.query_quant.output.storage_offset())
    saved_q_out_shape = tuple(binding.query_quant.output.shape)
    saved_q_out_stride = tuple(binding.query_quant.output.stride())
    binding.query_quant.output.set_(tiny_q_out.untyped_storage(), 0, (16,), (1,))
    with pytest.raises(ValueError, match="query_quant.output"):
        sparse_mla_strided.run_decode(binding=binding)
    torch.cuda.synchronize(device)
    binding.query_quant.output.set_(
        saved_q_out_storage,
        saved_q_out_offset,
        saved_q_out_shape,
        saved_q_out_stride,
    )
    assert torch.equal(q_fp8_u8, before)

    # Rebinding both query_quant.output and native.q to an external matching-shape
    # buffer must still be rejected as outside the planned quantization scratch.
    ext_q_out = torch.empty(saved_q_out_shape, dtype=FP8, device=device)
    saved_nq_storage = binding.native.q.untyped_storage()
    saved_nq_offset = int(binding.native.q.storage_offset())
    saved_nq_shape = tuple(binding.native.q.shape)
    saved_nq_stride = tuple(binding.native.q.stride())
    binding.query_quant.output.set_(
        ext_q_out.untyped_storage(), 0, saved_q_out_shape, saved_q_out_stride
    )
    binding.native.q.set_(
        ext_q_out.untyped_storage(), 0, saved_nq_shape, saved_nq_stride
    )
    with pytest.raises(ValueError, match="query_quant.output"):
        sparse_mla_strided.run_decode(binding=binding)
    torch.cuda.synchronize(device)
    binding.query_quant.output.set_(
        saved_q_out_storage,
        saved_q_out_offset,
        saved_q_out_shape,
        saved_q_out_stride,
    )
    binding.native.q.set_(
        saved_nq_storage,
        saved_nq_offset,
        saved_nq_shape,
        saved_nq_stride,
    )
    assert torch.equal(q_fp8_u8, before)

    # Shrink detached index_remap.logical_indices to verify preflight rejects before remap launch.
    assert binding.index_remap is not None
    saved_idx_storage = binding.index_remap.logical_indices.untyped_storage()
    saved_idx_offset = int(binding.index_remap.logical_indices.storage_offset())
    saved_idx_shape = tuple(binding.index_remap.logical_indices.shape)
    saved_idx_stride = tuple(binding.index_remap.logical_indices.stride())
    tiny_idx = torch.empty((1, 8), dtype=torch.int32, device=device)
    binding.index_remap.logical_indices.set_(
        tiny_idx.untyped_storage(), 0, (1, 8), (8, 1)
    )
    with pytest.raises(ValueError, match="logical_indices"):
        sparse_mla_strided.run_decode(binding=binding)
    torch.cuda.synchronize(device)
    binding.index_remap.logical_indices.set_(
        saved_idx_storage, saved_idx_offset, saved_idx_shape, saved_idx_stride
    )
    assert torch.equal(q_fp8_u8, before)

    # Alias cu_seqlens_q into strided workspace tail q_fp8 and verify workspace disjointness rejects.
    cu.set_(
        binding.query_quant.output.untyped_storage(),
        int(binding.query_quant.output.storage_offset()) // 4,
        (2,),
        (1,),
    )
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_strided.run_decode(binding=binding)
    torch.cuda.synchronize(device)
    assert torch.equal(q_fp8_u8, before)


@torch.no_grad()
def test_strided_and_dense_reference_saturate_overflowing_scaled_queries():
    from b12x.attention.sparse_mla import strided as sparse_mla_strided

    # Nonzero finite BF16 queries whose FP32 scaled value overflows to +/-inf must
    # saturate to +/-448.0 before E4M3 conversion instead of becoming NaN.
    for q_val, scale_val, expected_q_fp8 in (
        (1.0, float(2**-128), 448.0),
        (-1.0, float(2**-128), -448.0),
        (100.0, float(2**-125), 448.0),
    ):
        q = torch.zeros(1, 16, 576, dtype=torch.bfloat16)
        q[:, :, 0] = q_val
        kv_cache = torch.zeros(1, 64, 1088, dtype=FP8)
        kv_cache[0, 0, 0] = 1.0
        selected = torch.full((1, 2048), -1, dtype=torch.int32)
        selected[0, 0] = 0
        counts = torch.tensor([1], dtype=torch.int32)
        q_scale = torch.tensor(scale_val, dtype=torch.float32)
        kv_scale = torch.tensor(1.0, dtype=torch.float32)

        strided_out, strided_lse = sparse_mla_strided.reference(
            q,
            kv_cache,
            selected,
            counts,
            kv_scale=kv_scale,
            q_scale=q_scale,
        )
        assert torch.isfinite(strided_out).all()
        assert torch.isfinite(strided_lse).all()
        expected_lse_val = expected_q_fp8 * scale_val * sparse_mla_strided.SM_SCALE
        torch.testing.assert_close(
            strided_lse,
            torch.full_like(strided_lse, expected_lse_val),
            atol=0.0,
            rtol=1e-5,
        )

        dense_out, dense_lse = dense_mla.reference(
            q,
            kv_cache[:, :, :576],
            torch.zeros(1, 1, dtype=torch.int32),
            counts,
            torch.tensor([0, 1], dtype=torch.int32),
            sm_scale=sparse_mla_strided.SM_SCALE,
            kv_scale=kv_scale,
            q_scale=q_scale,
        )
        torch.testing.assert_close(strided_out, dense_out)
        torch.testing.assert_close(strided_lse, dense_lse, atol=0.0, rtol=1e-5)


def test_validate_launch_rejects_out_of_range_active_splits(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    caps = _cpu_caps(
        num_q_heads=8,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=128,
        max_page_table_width=2,
        num_cache_pages=2,
    )
    plan = plan_dense_mla_scratch(caps, num_splits=2)
    scratch_buf = torch.empty(plan.layout.nbytes, dtype=torch.uint8)
    binding = plan.bind(
        scratch=scratch_buf,
        q=torch.empty(1, 8, caps.head_dim, dtype=torch.bfloat16),
        kv_cache=torch.empty(
            2, caps.page_size, caps.physical_record_width, dtype=torch.bfloat16
        ),
        output=torch.empty(1, 8, caps.v_head_dim, dtype=torch.bfloat16),
        page_table=torch.zeros(1, 2, dtype=torch.int32),
        cache_seqlens=torch.tensor([1], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        active_splits=2,
    )
    launchers = _kernel.DenseMlaLaunchers(
        signature=_kernel._signature(binding),
        forward=object(),
        merge=object(),
    )
    launchers.validate_launch(binding)
    for bad_splits in (0, -1, 3):
        bad_binding = replace(binding, active_splits=bad_splits)
        with pytest.raises(ValueError, match="active_splits"):
            launchers.validate_launch(bad_binding)
    with pytest.raises(TypeError, match="active_splits"):
        launchers.validate_launch(replace(binding, active_splits=True))


def test_revalidate_binding_fast_path_and_mutation_fallback(monkeypatch):
    from b12x.attention.dense_mla import _layout as layout_mod
    from b12x.attention.dense_mla import _scratch as scratch_mod

    caps = _cpu_caps(
        num_q_heads=8,
        max_total_q=2,
        max_batch=1,
        max_cache_tokens=128,
        max_page_table_width=2,
        num_cache_pages=2,
    )
    plan = plan_dense_mla_scratch(caps, num_splits=2)
    scratch_buf = torch.empty(plan.layout.nbytes, dtype=torch.uint8)
    q = torch.empty(2, 8, caps.head_dim, dtype=torch.bfloat16)
    kv_cache = torch.empty(
        2, caps.page_size, caps.physical_record_width, dtype=torch.bfloat16
    )
    output = torch.empty(2, 8, caps.v_head_dim, dtype=torch.bfloat16)
    page_table = torch.zeros(1, 2, dtype=torch.int32)
    cache_seqlens = torch.tensor([1], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 2], dtype=torch.int32)
    binding = plan.bind(
        scratch=scratch_buf,
        q=q,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            scratch_mod,
            "_validate_binding",
            lambda **_kw: (_ for _ in ()).throw(
                AssertionError("_validate_binding should not run on fast path")
            ),
        )
        revalidate_binding(binding, expected_caps=caps, expected_layout=plan.layout)

    # make_smem_layout is cached across repeated calls with identical args.
    layout_a = layout_mod.make_smem_layout(query_tile=1, fp8=True, qk_dim=576)
    layout_b = layout_mod.make_smem_layout(query_tile=1, fp8=True, qk_dim=576)
    assert layout_a is layout_b

    # dataclasses.replace resets init=False fast-path cache and revalidates without allocating a Binding.
    replaced = replace(binding, active_splits=1)
    assert replaced._validated_snapshot is None
    assert (
        scratch_mod._validate_binding(
            scratch=replaced.scratch,
            q=replaced.q,
            kv_cache=replaced.kv_cache,
            output=replaced.output,
            page_table=replaced.page_table,
            cache_seqlens=replaced.cache_seqlens,
            cu_seqlens_q=replaced.cu_seqlens_q,
            kv_scale=replaced.kv_scale,
            q_scale=replaced.q_scale,
            sm_scale=replaced.sm_scale,
            active_splits=replaced.active_splits,
            revalidating=True,
            disjoint_cache=replaced._disjoint_cache,
        )
        is None
    )

    # Post-bind .data dtype mutation with identical ptr/shape/stride falls back and rejects.
    cache_seqlens.data = cache_seqlens.view(torch.float32)
    with pytest.raises(TypeError, match="cache_seqlens"):
        revalidate_binding(binding)

    # StaticFp8QuantLauncher.run validates runtime tensor shape/storage, max_numel,
    # and undetached autograd/forward-AD dual contracts before launch.
    from b12x.attention._shared import static_fp8_quant

    q_src = torch.empty((1, 8, 16), dtype=torch.bfloat16)
    q_dst = torch.empty((1, 8, 16), dtype=FP8)
    q_sc = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="max_numel"):
        static_fp8_quant.bind(source=q_src, output=q_dst, scale=q_sc, max_numel=2**31)
    q_bd = static_fp8_quant.bind(
        source=q_src, output=q_dst, scale=q_sc, max_numel=q_src.numel()
    )
    q_bd.output.data = torch.empty((1, 4, 16), dtype=FP8)
    with pytest.raises(TypeError, match="source shape"):
        static_fp8_quant._validate_runtime_binding(q_bd)

    q_grad = torch.empty((1, 8, 16), dtype=torch.bfloat16, requires_grad=True)
    q_dst2 = torch.empty((1, 8, 16), dtype=FP8)
    q_grad_bd = static_fp8_quant.bind(
        source=q_grad, output=q_dst2, scale=q_sc, max_numel=q_grad.numel()
    )
    assert q_grad_bd.source.requires_grad
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="autograd"):
            static_fp8_quant._validate_runtime_binding(q_grad_bd)
    with torch.autograd.forward_ad.dual_level():
        dual_q = torch.autograd.forward_ad.make_dual(
            torch.ones((1, 8, 16), dtype=torch.bfloat16),
            torch.ones((1, 8, 16), dtype=torch.bfloat16),
        )
        dual_bd = static_fp8_quant.bind(
            source=dual_q, output=q_dst2, scale=q_sc, max_numel=dual_q.numel()
        )
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                static_fp8_quant._validate_runtime_binding(dual_bd)

    # Strided autograd contract also sees undetached query_quant.source, and
    # _validate_strided_remap rejects misaligned/undersized remap inputs before fast path.
    from b12x.attention.sparse_mla import strided as sparse_mla_strided

    fake_strided_bd = SimpleNamespace(
        native=SimpleNamespace(q=q_dst2), query_quant=q_grad_bd, index_remap=None
    )
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="autograd"):
            sparse_mla_strided._check_strided_autograd_contract(fake_strided_bd)
    native_q_grad = torch.empty((1, 8, 16), dtype=FP8, requires_grad=True)
    fake_strided_native_grad = SimpleNamespace(
        native=SimpleNamespace(q=native_q_grad),
        query_quant=static_fp8_quant.bind(
            source=q_src, output=q_dst2, scale=q_sc, max_numel=q_src.numel()
        ),
        index_remap=None,
    )
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="autograd"):
            sparse_mla_strided._check_strided_autograd_contract(
                fake_strided_native_grad
            )
    with torch.autograd.forward_ad.dual_level():
        dual_q2 = torch.autograd.forward_ad.make_dual(
            torch.ones((1, 8, 16), dtype=torch.bfloat16),
            torch.ones((1, 8, 16), dtype=torch.bfloat16),
        )
        dual_strided_bd = SimpleNamespace(
            native=SimpleNamespace(q=q_dst2),
            query_quant=static_fp8_quant.bind(
                source=dual_q2, output=q_dst2, scale=q_sc, max_numel=dual_q2.numel()
            ),
            index_remap=None,
        )
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="dual"):
                sparse_mla_strided._check_strided_autograd_contract(dual_strided_bd)

    bad_logical = torch.empty((1, 2048), dtype=torch.int32)
    bad_logical.untyped_storage().resize_(16)
    phys = torch.empty((1, 2048), dtype=torch.int32)
    cnts = torch.empty((1,), dtype=torch.int32)
    fake_remap_bd = SimpleNamespace(
        native=SimpleNamespace(
            q=torch.empty((1, 16, 576), dtype=FP8),
            page_table=phys,
            cache_seqlens=cnts,
        ),
        index_remap=SimpleNamespace(
            max_q_rows=1,
            request_relative=False,
            logical_indices=bad_logical,
            physical_indices=phys,
            selected_counts=cnts,
            input_counts=cnts,
        ),
    )
    with pytest.raises(ValueError, match="out of storage bounds"):
        sparse_mla_strided._validate_strided_remap(
            fake_remap_bd, device=torch.device("cpu")
        )

    # _increment_unique_versions must be a no-op during compile_only_launches().
    from b12x._lib.compile_plan import compile_only_launches
    from b12x.attention.dense_mla import _kernel as dense_kernel

    v_tensor = torch.zeros((4,), dtype=torch.bfloat16)
    v0 = int(v_tensor._version)
    with compile_only_launches():
        dense_kernel._increment_unique_versions([v_tensor])
    assert int(v_tensor._version) == v0

    # revalidate_binding must reject a mixed binding whose query_quant.max_numel is too small.
    mixed_caps = _cpu_caps(
        q_dtype=torch.bfloat16,
        kv_dtype=FP8,
        num_q_heads=16,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=64,
        max_page_table_width=1,
        num_cache_pages=1,
    )
    mixed_plan = plan_dense_mla_scratch(mixed_caps, num_splits=1)
    m_scratch = torch.empty(mixed_plan.layout.nbytes, dtype=torch.uint8)
    m_q = torch.empty((1, 16, 576), dtype=torch.bfloat16)
    m_kv = torch.empty((1, 64, 576), dtype=FP8)
    m_out = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    m_pt = torch.zeros((1, 1), dtype=torch.int32)
    m_cl = torch.tensor([1], dtype=torch.int32)
    m_cu = torch.tensor([0, 1], dtype=torch.int32)
    m_sc = torch.ones((1,), dtype=torch.float32)
    m_bd = mixed_plan.bind(
        scratch=m_scratch,
        q=m_q,
        kv_cache=m_kv,
        output=m_out,
        page_table=m_pt,
        cache_seqlens=m_cl,
        cu_seqlens_q=m_cu,
        kv_scale=m_sc,
        q_scale=m_sc,
    )
    assert m_bd.query_quant is not None
    shrunk_qq = replace(m_bd.query_quant, max_numel=4)
    bad_m_bd = replace(m_bd, query_quant=shrunk_qq)
    with pytest.raises(ValueError, match="max_numel"):
        revalidate_binding(bad_m_bd)


def test_strided_disjoint_cache_and_compile_device_scoping_cpu(monkeypatch):
    from contextlib import contextmanager
    from b12x.attention.dense_mla import _scratch as scratch_mod
    from b12x.attention.sparse_mla import strided as sparse_mla_strided

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    monkeypatch.setattr(scratch_mod, "get_active_sm_count", lambda _dev: 128)

    # 1. Verify compile_strided_sparse_mla enters torch.cuda.device(target_device).
    entered_devices: list[torch.device] = []

    @contextmanager
    def _track_device(dev):
        entered_devices.append(torch.device(dev))
        yield

    monkeypatch.setattr(torch.cuda, "device", _track_device)
    monkeypatch.setattr(
        sparse_mla_strided,
        "compile_strided_sparse_mla",
        sparse_mla_strided.compile_strided_sparse_mla,
    )
    from b12x.attention._shared import static_fp8_quant
    from b12x.attention.dense_mla import _kernel as dense_kernel
    from b12x.attention.sparse_mla import _paged_index_remap

    monkeypatch.setattr(
        dense_kernel,
        "_compile_entries",
        lambda _binding: ("fwd", "mrg"),
    )
    monkeypatch.setattr(
        static_fp8_quant,
        "compile",
        lambda **_kw: None,
    )
    monkeypatch.setattr(
        static_fp8_quant,
        "resolve_static_fp8_quant_launcher",
        lambda **_kw: SimpleNamespace(compiled="qnt"),
    )
    monkeypatch.setattr(
        _paged_index_remap,
        "_compile",
        lambda **_kw: "rmp",
    )
    monkeypatch.setattr(
        _paged_index_remap,
        "_resolve_launcher",
        lambda **_kw: SimpleNamespace(compiled="rmp"),
    )
    caps = sparse_mla_strided.Caps(
        device="cuda:0",
        num_q_heads=16,
        tp_size=8,
        max_q_rows=2,
        num_cache_blocks=8,
    )
    programs = sparse_mla_strided.compile_strided_sparse_mla(caps, 0)
    assert "decode" in programs and "quantizer" in programs
    assert torch.device("cuda", 0) in entered_devices

    # 2. Verify _check_strided_workspace_disjoint caches on hit and invalidates on mutation.
    orig_check = sparse_mla_strided._check_writable_disjoint
    calls = {"count": 0}

    def _counting_check(*args, **kwargs):
        calls["count"] += 1
        return orig_check(*args, **kwargs)

    monkeypatch.setattr(sparse_mla_strided, "_check_writable_disjoint", _counting_check)
    from torch._subclasses.fake_tensor import FakeTensorMode

    layout = sparse_mla_strided._materialize_layout(caps)
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        (spec,) = layout.scratch_specs()
        storage = torch.empty(spec.shape, dtype=spec.dtype, device=dev)
        rows = caps.max_q_rows
        q = torch.empty((rows, caps.num_q_heads, 576), dtype=torch.bfloat16, device=dev)
        cache = torch.empty((caps.num_cache_blocks, 64, 1088), dtype=FP8, device=dev)
        output = torch.empty(
            (rows, caps.num_q_heads, 512), dtype=torch.bfloat16, device=dev
        )
        indices = torch.empty((rows, 2048), dtype=torch.int32, device=dev)
        counts = torch.empty((rows,), dtype=torch.int32, device=dev)
        cu = torch.empty((rows + 1,), dtype=torch.int32, device=dev)
        scale = torch.empty((1,), dtype=torch.float32, device=dev)
        flat_cache, _, _ = sparse_mla_strided._physical_record_view(layout, cache)
        binding = sparse_mla_strided._bind_native(
            layout,
            scratch_storage=storage,
            q=q,
            flat_cache=flat_cache,
            original_cache=cache,
            output=output,
            record_indices=indices,
            selected_counts=counts,
            cu_seqlens_q=cu,
            kv_scale=scale,
            q_scale=scale,
        )
        assert calls["count"] == 1
        sparse_mla_strided._check_strided_workspace_disjoint(binding)
        assert calls["count"] == 1
        # Mutate cu_seqlens_q to alias the strided query_quant tail and verify invalidation.
        cu_bad = storage.narrow(0, layout.query_offset_bytes, (rows + 1) * 4).view(
            torch.int32
        )
        mutated = replace(binding, native=replace(binding.native, cu_seqlens_q=cu_bad))
        mutated._disjoint_cache[:] = binding._disjoint_cache
        with pytest.raises(ValueError, match="overlap"):
            sparse_mla_strided._check_strided_workspace_disjoint(mutated)
        assert calls["count"] == 2
        assert mutated._disjoint_cache == []


@torch.no_grad()
def test_gpu_subnormal_q_scale_quantizer_and_mla_parity():
    from b12x.attention._shared import static_fp8_quant
    from b12x.attention.sparse_mla import strided as sparse_mla_strided

    device = require_b12x()
    # Direct _StaticFp8QuantKernel parity on subnormal q_scale (0 < scale < 2^-126)
    # with zero and nonzero elements must return finite 0.0 / +/-448.0 (never NaN).
    for scale_val in (float(2**-128), float(2**-125)):
        q_src = torch.zeros((1, 16, 576), dtype=torch.bfloat16, device=device)
        q_src[:, :, 0] = 1.0
        q_src[:, :, 1] = -1.0
        q_out = torch.empty_like(q_src, dtype=FP8)
        q_scale = torch.tensor([scale_val], dtype=torch.float32, device=device)
        q_binding = static_fp8_quant.bind(
            source=q_src,
            output=q_out,
            scale=q_scale,
            max_numel=q_src.numel(),
        )
        launcher = static_fp8_quant.resolve_static_fp8_quant_launcher(binding=q_binding)
        launcher.run(q_binding)
        torch.cuda.synchronize(device)
        out_f32 = q_out.float()
        assert torch.isfinite(out_f32).all()
        assert torch.equal(out_f32[:, :, 0], torch.full((1, 16), 448.0, device=device))
        assert torch.equal(out_f32[:, :, 1], torch.full((1, 16), -448.0, device=device))
        assert torch.equal(out_f32[:, :, 2:], torch.zeros((1, 16, 574), device=device))

    # End-to-end mixed BF16/E4M3 dense MLA GPU parity with subnormal q_scale = 2^-128.
    plan, ops = _gpu_case(
        device,
        batch=1,
        q_per_req=1,
        heads=8,
        page_size=64,
        pages_per_req=1,
        num_pages=1,
        kv_dtype=FP8,
        q_dtype=torch.bfloat16,
        splits=1,
    )
    ops["q"].zero_()
    ops["q"][:, :, 0] = 1.0
    ops["q"][:, :, 1] = -1.0
    ops["kv_cache"].zero_()
    ops["kv_cache"][0, 0, 0] = 1.0
    ops["cache_seqlens"].fill_(1)
    ops["q_scale"].fill_(float(2**-128))
    ops["kv_scale"].fill_(1.0)
    with _prepared_scope():
        binding = _bind(plan, **ops)
        out, lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
    ref_out, ref_lse = dense_mla.reference(
        ops["q"],
        ops["kv_cache"],
        ops["page_table"],
        ops["cache_seqlens"],
        ops["cu_seqlens_q"],
        sm_scale=ops["sm_scale"],
        kv_scale=ops["kv_scale"],
        q_scale=ops["q_scale"],
    )
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, ref_lse, atol=0.0, rtol=1e-5)

    # End-to-end strided sparse MLA GPU parity with subnormal q_scale = 2^-128.
    caps = sparse_mla_strided.Caps(
        device=device,
        num_q_heads=16,
        tp_size=8,
        max_q_rows=1,
        num_cache_blocks=1,
    )
    s_plan = sparse_mla_strided.plan(caps)
    s_q = torch.zeros((1, 16, 576), dtype=torch.bfloat16, device=device)
    s_q[:, :, 0] = 1.0
    s_kv = torch.zeros((1, 64, 1088), dtype=FP8, device=device)
    s_kv[0, 0, 0] = 1.0
    s_out = torch.empty((1, 16, 512), dtype=torch.bfloat16, device=device)
    s_indices = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
    s_indices[0, 0] = 0
    s_counts = torch.tensor([1], dtype=torch.int32, device=device)
    s_cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    s_kv_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    s_q_scale = torch.tensor([float(2**-128)], dtype=torch.float32, device=device)
    with _prepared_scope():
        s_state = sparse_mla_strided._state_for(s_plan, s_kv.device)
        s_scratch = [
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in s_state.scratch_specs()
        ]
        s_binding = sparse_mla_strided.bind(
            s_plan,
            scratch=s_scratch,
            q=s_q,
            kv_cache=s_kv,
            output=s_out,
            selected_indices=s_indices,
            selected_counts=s_counts,
            cu_seqlens_q=s_cu,
            kv_scale=s_kv_scale,
            q_scale=s_q_scale,
        )
        s_gpu_out, s_gpu_lse = sparse_mla_strided.run_decode(binding=s_binding)
        torch.cuda.synchronize(device)
    s_ref_out, s_ref_lse = sparse_mla_strided.reference(
        s_q,
        s_kv,
        s_indices,
        s_counts,
        kv_scale=s_kv_scale,
        q_scale=s_q_scale,
    )
    assert torch.isfinite(s_gpu_out).all() and torch.isfinite(s_gpu_lse).all()
    torch.testing.assert_close(s_gpu_out, s_ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(s_gpu_lse, s_ref_lse, atol=0.0, rtol=1e-5)


@torch.no_grad()
def test_gpu_matching_precision_failure_after_forward_bumps_scratch_version(
    monkeypatch,
):
    device = require_b12x()
    plan, ops = _gpu_case(
        device,
        batch=1,
        q_per_req=1,
        heads=8,
        page_size=64,
        pages_per_req=2,
        num_pages=2,
        kv_dtype=torch.bfloat16,
        q_dtype=torch.bfloat16,
        splits=2,
    )
    with _prepared_scope():
        binding = _bind(plan, **ops)
        ver_before = int(binding.runtime.scratch.shared_scratch._version)

        def _boom(_binding):
            raise RuntimeError("injected merge launch failure")

        monkeypatch.setattr(_kernel, "_merge_launch_args", _boom)
        with pytest.raises(RuntimeError, match="injected merge launch failure"):
            dense_mla.run(binding=binding)
        assert int(binding.runtime.scratch.shared_scratch._version) > ver_before
