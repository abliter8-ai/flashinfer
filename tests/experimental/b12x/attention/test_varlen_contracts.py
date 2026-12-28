"""CPU and CUDA contract tests for b12x.attention.varlen."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import varlen
from b12x.attention.varlen import _contracts, _eager_bf16, _preparation
from b12x.attention.varlen._tuning import (
    TUNING,
    VarlenAttentionConfig,
    VarlenAttentionQuery,
)

from ..conftest import require_b12x as require_sm120


def _require_cuda_backend() -> torch.device:
    device = require_sm120()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    return torch.device("cuda", torch.cuda.current_device())


def _base_query(**overrides) -> VarlenAttentionQuery:
    fields = dict(
        variant="varlen",
        dtype="bfloat16",
        causal=False,
        batch_size=2,
        q_heads=8,
        kv_heads=4,
        q_head_dim=128,
        v_head_dim=128,
        query_rows=128,
        kv_rows=128,
        max_seqlen_q=64,
        max_seqlen_k=64,
        math_mode="flash",
        q_row_stride=1024,
        k_row_stride=512,
        v_row_stride=512,
        block_sparse=False,
        per_segment_tiles=False,
        block_tile_m=0,
        block_tile_n=0,
        window_size_left=-1,
        window_size_right=-1,
        autotune_effort="default",
    )
    fields.update(overrides)
    return VarlenAttentionQuery(**fields)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change",
    [
        {"causal": 1},
        {"block_sparse": 0},
        {"per_segment_tiles": 1},
        {"variant": "paged"},
        {"dtype": "float32"},
        {"math_mode": "invalid"},
        {"autotune_effort": "exhaustive"},
        {"batch_size": True},
        {"q_heads": True},
        {"kv_heads": False},
        {"q_head_dim": 64.0},
        {"q_head_dim": 70},
        {"v_head_dim": 68},
        {"query_rows": -1},
        {"kv_rows": _contracts.INT32_MAX + 1},
        {"window_size_left": True},
        {"window_size_right": -2},
        {"window_size_left": _contracts.INT32_MAX + 1},
        {"variant": "batched", "block_sparse": True},
        {"variant": "batched", "per_segment_tiles": True},
        {"block_sparse": False, "per_segment_tiles": True},
        {"block_sparse": False, "block_tile_m": 64, "block_tile_n": 64},
        {"block_sparse": True, "block_tile_m": 64, "block_tile_n": 0},
        {"block_sparse": True, "block_tile_m": 32, "block_tile_n": 64},
        {"block_sparse": True, "block_tile_m": 64, "block_tile_n": 24},
        {
            "math_mode": "eager_bf16",
            "kv_heads": 8,
            "window_size_left": 16,
        },
    ],
)
def test_tuning_query_validation_rejects_invalid_types_and_bounds(change):
    TUNING.validate_query(_base_query(), None)
    with pytest.raises(ValueError):
        TUNING.validate_query(_base_query(**change), None)


@pytest.mark.cpu_only
def test_tuning_config_from_config_and_validation_reject_invalid_values():
    query = _base_query()
    valid = VarlenAttentionConfig.from_config({"tile_m": 128, "tile_n": 64})
    assert valid == VarlenAttentionConfig(tile_m=128, tile_n=64)
    TUNING.validate_config(query, valid, None)

    for payload in (
        {"tile_m": True, "tile_n": 64},
        {"tile_m": 128, "tile_n": 64.0},
        {"tile_m": 128},
        {"tile_m": 128, "tile_n": 64, "extra": 1},
        [("tile_m", 128), ("tile_n", 64)],
    ):
        with pytest.raises(ValueError):
            VarlenAttentionConfig.from_config(payload)

    with pytest.raises(TypeError):
        TUNING.validate_config(query, {"tile_m": 128, "tile_n": 64}, None)

    for bad_cfg in (
        VarlenAttentionConfig(tile_m=True, tile_n=64),
        VarlenAttentionConfig(tile_m=0, tile_n=64),
        VarlenAttentionConfig(tile_m=128, tile_n=0),
        VarlenAttentionConfig(tile_m=32, tile_n=64),
        VarlenAttentionConfig(tile_m=128, tile_n=24),
        VarlenAttentionConfig(tile_m=1 << 31, tile_n=64),
        VarlenAttentionConfig(tile_m=128, tile_n=1 << 31),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_config(query, bad_cfg, None)

    sparse_unset = _base_query(block_sparse=True, block_tile_m=0, block_tile_n=0)
    with pytest.raises(ValueError, match="Sparse attention"):
        TUNING.parameter_space(sparse_unset, None)


@pytest.mark.cpu_only
def test_scalar_and_device_validation_helpers():
    assert _contracts.validate_window_size(None) == (-1, -1)
    assert _contracts.validate_window_size(-1) == (-1, -1)
    assert _contracts.validate_window_size(8) == (8, 8)
    assert _contracts.validate_window_size((-1, 0)) == (-1, 0)
    assert _contracts.validate_window_size([4, 2]) == (4, 2)

    for bad_win in (
        True,
        False,
        (True, 0),
        (0, False),
        (1.5, 2),
        "12",
        (1,),
        (1, 2, 3),
        (-2, 0),
        (0, -2),
        (_contracts.INT32_MAX + 1, 0),
    ):
        with pytest.raises((TypeError, ValueError)):
            _contracts.validate_window_size(bad_win)

    assert _contracts.validate_softmax_scale(None, head_dim=64) == pytest.approx(0.125)
    assert _contracts.validate_softmax_scale(0.25, head_dim=64) == 0.25
    assert _contracts.validate_softmax_scale(1, head_dim=64) == 1.0

    for bad_scale in (True, False, "0.25", 1 + 2j):
        with pytest.raises(TypeError):
            _contracts.validate_softmax_scale(bad_scale, head_dim=64)
    for bad_scale in (
        0.0,
        -0.5,
        -1e-6,
        1e-50,
        1e-40,
        float("nan"),
        float("inf"),
        float("-inf"),
        3e38,
        1e300,
        -1e300,
    ):
        with pytest.raises(ValueError):
            _contracts.validate_softmax_scale(bad_scale, head_dim=64)

    for bad_ord in (True, False, "0", 1.0):
        with pytest.raises(TypeError):
            _contracts.validate_cuda_ordinal(bad_ord)
    with pytest.raises(ValueError):
        _contracts.validate_cuda_ordinal(-1)

    with pytest.raises(ValueError):
        _preparation._explicit_max_seqlen(None, name="max_seqlen_q")
    with pytest.raises(TypeError):
        _preparation._explicit_max_seqlen(True, name="max_seqlen_q")
    for bad_len in (1.0, -1, _contracts.INT32_MAX + 1, "4"):
        with pytest.raises(ValueError):
            _preparation._explicit_max_seqlen(bad_len, name="max_seqlen_q")


@pytest.mark.cpu_only
def test_internal_overlap_storage_bounds_disjoint_and_version_bumps_on_cpu():
    from b12x._lib.compile_plan import compile_only_launches

    base = torch.arange(32, dtype=torch.float32)
    expanded = base[:4].expand(4, 4)
    assert _contracts.has_internal_overlap(expanded)
    overlapping = base.as_strided((4, 4), (2, 1))
    assert _contracts.has_internal_overlap(overlapping)
    row_padded = base.as_strided((3, 4), (8, 1))
    assert not _contracts.has_internal_overlap(row_padded)

    pool = torch.zeros(256, dtype=torch.uint8)
    left = pool[:64]
    right = pool[64:128]
    _contracts.require_writable_disjoint((("out", left),), (("q", right),))
    with pytest.raises(ValueError, match="overlap"):
        _contracts.require_writable_disjoint((("out", pool[:80]),), (("q", right),))
    with pytest.raises(ValueError, match="overlap"):
        _contracts.require_writable_disjoint(
            (("out", pool[:80]), ("lse", pool[40:120])),
            (),
        )
    with pytest.raises(ValueError, match="internal storage overlap"):
        _contracts.require_writable_disjoint((("out", expanded),), ())

    shrunk = torch.zeros(16, dtype=torch.float32)
    shrunk.untyped_storage().resize_(0)
    with pytest.raises(ValueError, match="backing storage"):
        _contracts.check_storage_bounds(shrunk, name="out")

    x = torch.zeros(8, dtype=torch.float32)
    view_x = x[:4]
    v0 = x._version
    _contracts.bump_versions(x, view_x)
    assert x._version == v0 + 1

    # Independently constructed set_() tensors on one storage have independent version counters.
    shared_storage = torch.zeros(16, dtype=torch.float32).untyped_storage()
    t_a = torch.empty(0, dtype=torch.float32).set_(shared_storage, 0, (4,), (1,))
    t_b = torch.empty(0, dtype=torch.float32).set_(shared_storage, 8, (4,), (1,))
    va0, vb0 = t_a._version, t_b._version
    _contracts.bump_versions(t_a, t_b)
    assert t_a._version == va0 + 1
    assert t_b._version == vb0 + 1

    with compile_only_launches():
        _contracts.bump_versions(x)
    assert x._version == v0 + 1

    with torch.inference_mode():
        inf_t = torch.zeros(4, dtype=torch.float32)
    _contracts.bump_versions(inf_t)

    # Lazy negative view check on CPU.
    neg_view = torch._neg_view(x)
    assert neg_view.is_neg()
    with pytest.raises(ValueError, match="lazy negative"):
        _contracts.check_autograd_and_views(
            (("q", neg_view),),
            writable_names=frozenset(),
            check_inference_mutation=False,
        )


@pytest.mark.cpu_only
def test_is_supported_handles_invalid_devices_safely():
    for bad in (
        True,
        False,
        -1,
        9999,
        "cpu",
        "meta",
        "cuda:abc",
        "cuda:01",
        "cuda:-1",
        "cuda:256",
        "cuda:9999",
        "cuda:" + "9" * 5000,
        "cuda:",
        torch.device("cpu"),
        torch.device("meta"),
        torch.device("cuda", 9999),
        object(),
    ):
        assert varlen.is_supported(bad) is False


@pytest.mark.cpu_only
def test_eager_bf16_scratch_spec_and_extent_contracts():
    inv = {"q_shape": (64, 8, 128), "v_shape": (64, 8, 128)}
    spec = _eager_bf16.scratch_spec(inv, 0)
    assert spec.alignment == 16
    assert spec.device == torch.device("cuda", 0)
    with pytest.raises(ValueError):
        _eager_bf16.scratch_spec(inv, -1)
    with pytest.raises(TypeError):
        _eager_bf16.scratch_spec(inv, True)

    with pytest.raises(ValueError):
        _eager_bf16.validate_extents(
            (True, 8, 128), (8, 8, 128), (8, 8, 128), (2,), (2,)
        )
    with pytest.raises(ValueError):
        _eager_bf16.validate_extents(
            (_contracts.INT32_MAX + 1, 8, 128), (8, 8, 128), (8, 8, 128), (2,), (2,)
        )


@pytest.mark.cpu_only
def test_public_entrypoints_validate_plan_and_binding_types():
    dummy = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="Plan"):
        varlen.bind(object(), q=dummy)
    with pytest.raises(TypeError, match="Plan"):
        varlen.bind_batched(object(), q=dummy)
    with pytest.raises(TypeError, match="VarlenBinding"):
        varlen.run(object())
    with pytest.raises(TypeError, match="BatchedBinding"):
        varlen.run_batched(object())
    with pytest.raises(TypeError, match="Plan"):
        varlen.run_out(
            dummy,
            dummy,
            dummy,
            torch.zeros(2, dtype=torch.int32),
            out=dummy,
            scratch=torch.zeros(16, dtype=torch.uint8),
            plan=object(),
        )


@pytest.mark.cpu_only
def test_device_context_scoping_in_eager_bf16_materialize(monkeypatch):
    seen_ordinals: list[int] = []

    @contextmanager
    def _record_device(idx):
        seen_ordinals.append(idx)
        yield

    monkeypatch.setattr(torch.cuda, "device", _record_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        _eager_bf16,
        "compile_programs",
        lambda inv, cfg, ordinal: (object(), object()),
    )
    monkeypatch.setattr(_eager_bf16, "attach_programs", lambda plan, *progs: plan)
    monkeypatch.setattr(_eager_bf16, "load_programs", lambda plan: plan)

    inv = {"q_shape": (32, 4, 64), "v_shape": (32, 4, 64)}
    cfg = VarlenAttentionConfig(tile_m=64, tile_n=64)
    state = _eager_bf16.materialize(inv, cfg, 2)
    assert seen_ordinals == [2]
    assert state.plan.device == torch.device("cuda", 2)
    with pytest.raises(ValueError, match="out of range"):
        _eager_bf16.materialize(inv, cfg, 4)


@pytest.mark.cpu_only
def test_run_out_fake_enforces_contracts_and_supports_symint(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from b12x._lib.scratch import scratch_buffer_spec
    from b12x.attention.varlen import api as varlen_api
    from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

    def _make_stub_plan(
        *,
        variant="varlen",
        math_mode="flash",
        has_sink=False,
        sink_requires_copy=False,
        block_sparse=False,
        num_q_tiles=0,
        total_blocks_cap=0,
    ):
        q_shape = (64, 4, 128)
        k_shape = (64, 4, 128)
        v_shape = (64, 4, 128)
        query = _base_query(
            variant=variant,
            q_heads=4,
            kv_heads=4,
            q_head_dim=128,
            v_head_dim=128,
            query_rows=64,
            kv_rows=64,
            max_seqlen_q=64,
            max_seqlen_k=64,
            math_mode=math_mode,
            block_sparse=block_sparse,
            block_tile_m=64 if block_sparse else 0,
            block_tile_n=64 if block_sparse else 0,
        )
        inv = FrozenMapping(
            {
                "q_shape": q_shape,
                "k_shape": k_shape,
                "v_shape": v_shape,
                "q_stride": (512, 128, 1),
                "k_stride": (512, 128, 1),
                "v_stride": (512, 128, 1),
                "cu_seqlens_q_shape": (3,),
                "cu_seqlens_k_shape": (3,),
                "dtype": "bfloat16",
                "causal": False,
                "window_size_left": -1,
                "window_size_right": -1,
                "has_attention_sink_bias": has_sink,
                "sink_requires_copy": sink_requires_copy,
                "max_seqlen_q": 64,
                "max_seqlen_k": 64,
                "block_sparse": block_sparse,
                "per_segment_tiles": False,
                "num_q_tiles": num_q_tiles,
                "total_blocks_cap": total_blocks_cap,
                "math_mode": math_mode,
            }
        )
        return Plan(
            contract=TUNING,
            query=query,
            invocation=inv,
            _compile_jobs=lambda c, d: (),
            _memory_requirements=lambda c, d: MemoryRequirements(),
            _materialize=lambda s, d: None,
            _device=torch.device("cuda", 0),
        )

    plan_obj = _make_stub_plan()
    batched_plan = _make_stub_plan(variant="batched")
    sparse_plan = _make_stub_plan(block_sparse=True, num_q_tiles=1, total_blocks_cap=2)
    sink_copy_plan = _make_stub_plan(has_sink=True, sink_requires_copy=True)

    spec = scratch_buffer_spec(
        "varlen_contiguous_attention.scratch",
        nbytes=4 * 64 * 4,
        device=torch.device("cuda", 0),
    )
    fake_state = SimpleNamespace(
        scratch_plan=SimpleNamespace(scratch_specs=lambda: (spec,))
    )
    monkeypatch.setattr(
        varlen_api,
        "require_prepared",
        lambda p, comp, dev: fake_state,
    )

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        q = torch.empty((32, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        k = torch.empty((32, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        v = torch.empty((32, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        cu_q = torch.empty((3,), dtype=torch.int32, device="cuda:0")
        cu_k = torch.empty((3,), dtype=torch.int32, device="cuda:0")
        out = torch.empty((64, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        lse = torch.empty((4, 64), dtype=torch.float32, device="cuda:0")
        scratch = torch.empty((spec.shape[0],), dtype=torch.uint8, device="cuda:0")

        # Valid fake call succeeds.
        varlen_api._run_out_fake(
            q,
            k,
            v,
            cu_q,
            cu_k,
            out,
            lse,
            scratch,
            None,
            None,
            None,
            None,
            32,
            32,
            128**-0.5,
            plan_obj.handle,
        )

        # Symbolic plan handle (lifted by ignition AOT forward compilation) succeeds
        # through both _run_out_fake and the registered custom-op dispatcher while
        # still enforcing plan-independent tensor/scalar/disjointness contracts.
        sym_handle = shape_env.create_unbacked_symint()
        varlen_api._run_out_fake(
            q,
            k,
            v,
            cu_q,
            cu_k,
            out,
            lse,
            scratch,
            None,
            None,
            None,
            None,
            32,
            32,
            128**-0.5,
            sym_handle,
        )
        torch.ops.b12x.varlen_attention_out(
            q,
            k,
            v,
            cu_q,
            cu_k,
            out,
            lse,
            scratch,
            None,
            None,
            None,
            None,
            32,
            32,
            128**-0.5,
            sym_handle,
        )
        with pytest.raises(TypeError, match="dtype"):
            varlen_api._run_out_fake(
                q.to(torch.float32),
                k.to(torch.float32),
                v.to(torch.float32),
                cu_q,
                cu_k,
                out.to(torch.float32),
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(TypeError, match="dtype"):
            varlen_api._run_out_fake(
                q,
                k.to(torch.float16),
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="KV rows"):
            varlen_api._run_out_fake(
                q,
                k.narrow(0, 0, 16),
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="k heads"):
            varlen_api._run_out_fake(
                q,
                torch.empty((32, 1, 128), dtype=torch.bfloat16, device="cuda:0"),
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="divisible"):
            varlen_api._run_out_fake(
                q,
                torch.empty((32, 3, 128), dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((32, 3, 128), dtype=torch.bfloat16, device="cuda:0"),
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="positive dimensions"):
            varlen_api._run_out_fake(
                torch.empty((32, 4, 0), dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((32, 4, 0), dtype=torch.bfloat16, device="cuda:0"),
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                None,
                sym_handle,
            )
        with pytest.raises(ValueError, match="out leading dimension"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                torch.empty((16, 4, 128), dtype=torch.bfloat16, device="cuda:0"),
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="lse columns"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                torch.empty((4, 16), dtype=torch.float32, device="cuda:0"),
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="sink_storage"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                torch.empty((4,), dtype=torch.float32, device="cuda:0"),
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="conversion storage"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                torch.empty((4,), dtype=torch.bfloat16, device="cuda:0"),
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="softmax_scale"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.0,
                sym_handle,
            )
        with pytest.raises(TypeError, match="softmax_scale"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                True,
                sym_handle,
            )
        with pytest.raises(ValueError, match="block_indices"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                torch.empty((4,), dtype=torch.int32, device="cuda:0"),
                None,
                32,
                32,
                0.1,
                sym_handle,
            )
        with pytest.raises(ValueError, match="overlap"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                q,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sym_handle,
            )

        # FunctionalTensor wrapping FakeTensor (as produced during aot_compile)
        # preserves disjointness checks without touching data_ptr().
        from torch._subclasses.functional_tensor import (
            FunctionalTensor,
            FunctionalTensorMode,
        )

        pool = torch.empty((128, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            fq = FunctionalTensor.to_functional(pool.narrow(0, 0, 64))
            fout_ok = FunctionalTensor.to_functional(pool.narrow(0, 64, 64))
            fout_bad = FunctionalTensor.to_functional(pool.narrow(0, 32, 64))
            fk = FunctionalTensor.to_functional(k)
            fv = FunctionalTensor.to_functional(v)
            fcu_q = FunctionalTensor.to_functional(cu_q)
            fcu_k = FunctionalTensor.to_functional(cu_k)
            flse = FunctionalTensor.to_functional(lse)
            fscratch = FunctionalTensor.to_functional(scratch)
            assert _contracts.is_fake_tensor(fq)
            assert not _contracts.spans_overlap(fq, fout_ok)
            assert _contracts.spans_overlap(fq, fout_bad)
            varlen_api._run_out_fake(
                fq,
                fk,
                fv,
                fcu_q,
                fcu_k,
                fout_ok,
                flse,
                fscratch,
                None,
                None,
                None,
                None,
                32,
                32,
                128**-0.5,
                plan_obj.handle,
            )
            varlen_api._run_out_fake(
                fq,
                fk,
                fv,
                fcu_q,
                fcu_k,
                fout_ok,
                flse,
                fscratch,
                None,
                None,
                None,
                None,
                32,
                32,
                128**-0.5,
                sym_handle,
            )
            with pytest.raises(ValueError, match="overlap"):
                varlen_api._run_out_fake(
                    fq,
                    fk,
                    fv,
                    fcu_q,
                    fcu_k,
                    fout_bad,
                    flse,
                    fscratch,
                    None,
                    None,
                    None,
                    None,
                    32,
                    32,
                    128**-0.5,
                    sym_handle,
                )

        # Unknown or non-int handle fails.
        with pytest.raises(TypeError, match="handle"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                True,
            )
        with pytest.raises(RuntimeError, match="does not name a live plan"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                99999999,
            )
        # Batched plan rejected.
        with pytest.raises(ValueError, match="plan_batched"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                batched_plan.handle,
            )
        # K/V row mismatch rejected.
        with pytest.raises(ValueError, match="KV rows"):
            varlen_api._run_out_fake(
                q,
                k,
                torch.empty((16, 4, 128), dtype=torch.bfloat16, device="cuda:0"),
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                plan_obj.handle,
            )
        # Undersized scratch rejected.
        with pytest.raises(ValueError, match="bytes"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                torch.empty((16,), dtype=torch.uint8, device="cuda:0"),
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                plan_obj.handle,
            )
        # Aliased output and input rejected.
        with pytest.raises(ValueError, match="overlap"):
            varlen_api._run_out_fake(
                out,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                plan_obj.handle,
            )
        # Unexpected sparse CSR on dense plan rejected.
        csr = torch.empty((4,), dtype=torch.int32, device="cuda:0")
        with pytest.raises(ValueError, match="block_sparse"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                csr,
                csr,
                32,
                32,
                0.1,
                plan_obj.handle,
            )
        # Missing sparse CSR on sparse plan rejected.
        with pytest.raises(ValueError, match="block_indices"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sparse_plan.handle,
            )
        # Missing sink_storage on sink_requires_copy plan rejected.
        sink_bf16 = torch.empty((4,), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises(ValueError, match="sink_storage"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                sink_bf16,
                None,
                None,
                None,
                32,
                32,
                0.1,
                sink_copy_plan.handle,
            )
        # Non-finite and nonpositive softmax_scale rejected.
        for bad_scale in (0.0, -0.25, float("inf")):
            with pytest.raises(ValueError):
                varlen_api._run_out_fake(
                    q,
                    k,
                    v,
                    cu_q,
                    cu_k,
                    out,
                    lse,
                    scratch,
                    None,
                    None,
                    None,
                    None,
                    32,
                    32,
                    bad_scale,
                    plan_obj.handle,
                )
        # Autograd input rejected when grad is enabled.
        q_grad = torch.empty(
            (32, 4, 128), dtype=torch.bfloat16, device="cuda:0", requires_grad=True
        )
        with torch.enable_grad(), pytest.raises(RuntimeError, match="autograd"):
            varlen_api._run_out_fake(
                q_grad,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                plan_obj.handle,
            )
        # Adjacent disjoint output and scratch slices from one pooled FakeTensor allocation succeed.
        scratch_bytes = ((int(spec.shape[0]) + 255) // 256) * 256
        out_bytes = out.numel() * out.element_size()
        pool = torch.empty(
            scratch_bytes + out_bytes, dtype=torch.uint8, device="cuda:0"
        )
        pool_scratch = pool.narrow(0, 0, scratch_bytes)
        pool_out = (
            pool.narrow(0, scratch_bytes, out_bytes).view(torch.bfloat16).view_as(out)
        )
        varlen_api._run_out_fake(
            q,
            k,
            v,
            cu_q,
            cu_k,
            pool_out,
            None,
            pool_scratch,
            None,
            None,
            None,
            None,
            32,
            32,
            128**-0.5,
            plan_obj.handle,
        )
        # Overlapping slices from one pooled FakeTensor allocation fail.
        overlap_out = pool.narrow(0, 0, out_bytes).view(torch.bfloat16).view_as(out)
        with pytest.raises(ValueError, match="overlap"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                overlap_out,
                None,
                pool_scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                128**-0.5,
                plan_obj.handle,
            )

        # SymInt dynamic leading dimension succeeds without crashing on concrete checks.
        sym_q = shape_env.create_unbacked_symint()
        q_sym = torch.empty((sym_q, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        varlen_api._run_out_fake(
            q_sym,
            k,
            v,
            cu_q,
            cu_k,
            out,
            lse,
            scratch,
            None,
            None,
            None,
            None,
            32,
            32,
            0.1,
            plan_obj.handle,
        )
        # Concrete inner stride mismatch is still rejected even when leading stride is symbolic.
        q_sym_bad_stride = q_sym.as_strided((sym_q, 4, 128), (sym_q * 512, 128, 2))
        with pytest.raises(ValueError, match="strides"):
            varlen_api._run_out_fake(
                q_sym_bad_stride,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                32,
                0.1,
                plan_obj.handle,
            )

        # Public varlen.run_out forwards unbacked SymInt max_seqlen_* AND unbacked
        # SymFloat softmax_scale directly through the registered custom_op dispatcher
        # into _run_out_fake without concretization or monkeypatching.
        sym_k = shape_env.create_unbacked_symint()
        sym_scale = shape_env.create_unbacked_symfloat()
        varlen.run_out(
            q_sym,
            k,
            v,
            cu_q,
            cu_seqlens_k=cu_k,
            out=out,
            lse=lse,
            scratch=scratch,
            plan=plan_obj,
            max_seqlen_q=sym_q,
            max_seqlen_k=sym_k,
            softmax_scale=sym_scale,
        )

        # Direct _run_out_fake rejects bool max_q/max_k and bool/non-numeric softmax_scale.
        with pytest.raises(TypeError, match="max_seqlen_q"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                True,
                32,
                0.1,
                plan_obj.handle,
            )
        with pytest.raises(TypeError, match="max_seqlen_k"):
            varlen_api._run_out_fake(
                q,
                k,
                v,
                cu_q,
                cu_k,
                out,
                lse,
                scratch,
                None,
                None,
                None,
                None,
                32,
                True,
                0.1,
                plan_obj.handle,
            )
        for bad_scale in (True, "bad"):
            with pytest.raises(TypeError, match="softmax_scale"):
                varlen_api._run_out_fake(
                    q,
                    k,
                    v,
                    cu_q,
                    cu_k,
                    out,
                    lse,
                    scratch,
                    None,
                    None,
                    None,
                    None,
                    32,
                    32,
                    bad_scale,
                    plan_obj.handle,
                )


@pytest.mark.cpu_only
def test_run_out_single_validation_precomputed_spans_and_0d_q_cpu(monkeypatch):
    from dataclasses import dataclass

    from b12x._lib.scratch import scratch_buffer_spec
    from b12x.attention.varlen import _contracts as contracts_mod
    from b12x.attention.varlen import _eager_bf16 as eager_mod
    from b12x.attention.varlen import _preparation as prep_mod
    from b12x.attention.varlen import api as varlen_api
    from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

    assert not hasattr(contracts_mod, "require_exact_int")

    # require_writable_disjoint computes tensor_byte_span once per active tensor, not per pair.
    writable = [
        ("out", torch.empty((4, 4), dtype=torch.bfloat16)),
        ("lse", torch.empty((4, 4), dtype=torch.float32)),
        ("scratch", torch.empty((64,), dtype=torch.uint8)),
    ]
    readonly = [
        ("q", torch.empty((4, 4), dtype=torch.bfloat16)),
        ("k", torch.empty((4, 4), dtype=torch.bfloat16)),
        ("v", torch.empty((4, 4), dtype=torch.bfloat16)),
        ("cu_q", torch.empty((2,), dtype=torch.int32)),
        ("cu_k", torch.empty((2,), dtype=torch.int32)),
    ]
    span_calls = 0
    orig_span = contracts_mod.tensor_byte_span

    def _counting_span(tensor):
        nonlocal span_calls
        span_calls += 1
        return orig_span(tensor)

    monkeypatch.setattr(contracts_mod, "tensor_byte_span", _counting_span)
    contracts_mod.require_writable_disjoint(writable, readonly)
    assert span_calls == len(writable) + len(readonly)

    # Real _VarlenState._bind_for_run_out + run invokes _validate_live_binding once,
    # public bind rejects _validate=False, and 0-D q raises ValueError (not IndexError).
    query = _base_query(variant="varlen")
    invocation = FrozenMapping(
        {
            "variant": "varlen",
            "math_mode": "flash",
            "dtype": "bfloat16",
            "q_shape": (32, 4, 128),
            "k_shape": (32, 4, 128),
            "v_shape": (32, 4, 128),
            "cu_seqlens_q_shape": (3,),
            "cu_seqlens_k_shape": (3,),
            "q_stride": (512, 128, 1),
            "k_stride": (512, 128, 1),
            "v_stride": (512, 128, 1),
            "causal": False,
            "window_size_left": -1,
            "window_size_right": -1,
            "has_attention_sink_bias": False,
            "sink_requires_copy": False,
            "max_seqlen_q": 32,
            "max_seqlen_k": 32,
            "block_sparse": False,
            "num_q_tiles": 0,
            "total_blocks_cap": 0,
            "per_segment_tiles": False,
        }
    )
    plan_obj = Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        _compile_jobs=lambda _c, _d: (),
        _memory_requirements=lambda _c, _d: MemoryRequirements(),
        _materialize=lambda _s, _d: None,
        _device=torch.device("cpu"),
    )
    spec = scratch_buffer_spec(
        "varlen_contiguous_attention.scratch",
        nbytes=4 * 32 * 4,
        device=torch.device("cpu"),
    )
    native_plan = SimpleNamespace(
        device=torch.device("cpu"),
        has_attention_sink_bias=False,
        block_sparse=False,
        q_shape=(32, 4, 128),
    )

    @dataclass(frozen=True)
    class _FakeNativeBinding:
        q: torch.Tensor
        output: torch.Tensor
        lse: torch.Tensor | None
        attention_sink_bias: torch.Tensor | None = None

    class _NoopScratchPlan:
        def scratch_specs(self):
            return (spec,)

        def bind(self, **kwargs):
            return _FakeNativeBinding(
                q=kwargs["q"],
                output=kwargs["out"],
                lse=kwargs["lse"],
                attention_sink_bias=kwargs["attention_sink_bias"],
            )

    real_state = prep_mod._VarlenState(native_plan, _NoopScratchPlan(), None)
    monkeypatch.setattr(varlen_api, "require_prepared", lambda *_a, **_kw: real_state)
    monkeypatch.setattr(prep_mod, "require_prepared", lambda *_a, **_kw: real_state)

    class _NoopDeviceCtx:
        def __enter__(self):
            return None

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda _d: _NoopDeviceCtx())
    validate_calls: list[bool] = []

    def _spy_validate(self, binding, *, check_inference_mutation):
        validate_calls.append(check_inference_mutation)

    monkeypatch.setattr(prep_mod._VarlenState, "_validate_live_binding", _spy_validate)
    from b12x.attention._shared.contiguous import api as contiguous_api

    monkeypatch.setattr(
        contiguous_api,
        "b12x_varlen_attention_forward",
        lambda *, binding, **_kw: (binding.output, binding.lse),
    )

    q = torch.empty((32, 4, 128), dtype=torch.bfloat16)
    k = torch.empty((32, 4, 128), dtype=torch.bfloat16)
    v = torch.empty((32, 4, 128), dtype=torch.bfloat16)
    cu = torch.tensor([0, 16, 32], dtype=torch.int32)
    out = torch.empty_like(q)
    lse = torch.empty((4, 32), dtype=torch.float32)
    scratch = torch.empty((spec.shape[0],), dtype=torch.uint8)

    varlen_api._run_out(
        q,
        k,
        v,
        cu,
        cu,
        out,
        lse,
        scratch,
        None,
        None,
        None,
        None,
        32,
        32,
        128**-0.5,
        plan_obj.handle,
    )
    assert validate_calls == [True]

    # Public varlen.bind rejects _validate=False (cannot bypass bind-time validation).
    with pytest.raises(TypeError, match="_validate"):
        varlen.bind(
            plan_obj,
            scratch=scratch,
            out=out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            _validate=False,
        )

    # Direct _run_out with 0-D q against real _VarlenState raises ValueError (not IndexError).
    q_0d = torch.tensor(0.0, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="rank-3"):
        varlen_api._run_out(
            q_0d,
            k,
            v,
            cu,
            cu,
            out,
            lse,
            scratch,
            None,
            None,
            None,
            None,
            32,
            32,
            128**-0.5,
            plan_obj.handle,
        )

    # eager_bf16 rejects huge expanded V shape before allocating out, rejects FP32 with
    # TypeError consistently when out is omitted, and rejects _validate=False on public bind.
    eager_inv = {
        "q_shape": (32, 4, 128),
        "k_shape": (32, 4, 128),
        "v_shape": (32, 4, 128),
        "cu_seqlens_q_shape": (3,),
        "cu_seqlens_k_shape": (3,),
        "max_seqlen_q": 32,
        "max_seqlen_k": 32,
    }
    eager_plan = eager_mod._Plan(eager_inv, (), torch.device("cpu"))
    _, eager_nbytes = eager_mod._layout(eager_inv)
    eager_spec = scratch_buffer_spec(
        "eager_bf16_attention.scratch",
        nbytes=eager_nbytes,
        device=torch.device("cpu"),
        alignment=16,
    )
    eager_state = eager_mod._State(
        eager_plan, SimpleNamespace(scratch_specs=lambda: (eager_spec,))
    )
    eager_scratch = torch.empty(eager_spec.shape, dtype=eager_spec.dtype)

    huge_v = torch.empty((1, 1, 1), dtype=torch.bfloat16).expand(32, 4, 1 << 33)
    with pytest.raises(ValueError, match="capacity"):
        eager_state.bind(
            scratch=eager_scratch,
            out=None,
            q=q,
            k=k,
            v=huge_v,
            cu_seqlens_q=cu,
        )
    q_f32 = torch.empty((32, 4, 128), dtype=torch.float32)
    with pytest.raises(TypeError, match="bfloat16"):
        eager_state.bind(
            scratch=eager_scratch,
            out=None,
            q=q_f32,
            k=q_f32,
            v=q_f32,
            cu_seqlens_q=cu,
        )
    with pytest.raises(TypeError, match="_validate"):
        eager_state.bind(
            scratch=eager_scratch,
            out=out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            _validate=False,
        )

    # Real eager_bf16._State._bind_for_run_out + run invokes _validate_live_tensors once.
    eager_validate_calls: list[bool] = []

    def _spy_eager_validate(self, **kwargs):
        eager_validate_calls.append(kwargs["check_inference_mutation"])
        return kwargs["scale"]

    monkeypatch.setattr(eager_mod._State, "_validate_live_tensors", _spy_eager_validate)
    monkeypatch.setattr(eager_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(varlen_api, "require_prepared", lambda *_a, **_kw: eager_state)
    varlen_api._run_out(
        q,
        k,
        v,
        cu,
        cu,
        out,
        lse,
        eager_scratch,
        None,
        None,
        None,
        None,
        32,
        32,
        128**-0.5,
        plan_obj.handle,
    )
    assert eager_validate_calls == [True]


def _make_varlen_tensors(device: torch.device, *, rows=64, heads=4, dim=128):
    torch.manual_seed(1234)
    q = torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    cu = torch.tensor([0, rows // 2, rows], device=device, dtype=torch.int32)
    return q, k, v, cu


def test_plan_and_plan_batched_reject_invalid_arguments_on_cuda():
    device = _require_cuda_backend()
    q, k, v, cu = _make_varlen_tensors(device, rows=32, heads=4, dim=128)

    with pytest.raises(ValueError, match="KV rows"):
        varlen.plan(q, k, v[:16], cu, max_seqlen_q=32, max_seqlen_k=32)
    with pytest.raises(ValueError, match="at least one segment"):
        varlen.plan(q, k, v, cu[:1], max_seqlen_q=32, max_seqlen_k=32)
    with pytest.raises(TypeError, match="bool"):
        varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, causal=1)
    with pytest.raises(TypeError, match="bool"):
        varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, block_sparse=0)
    with pytest.raises(ValueError, match="window_size"):
        varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, window_size=True)
    with pytest.raises(ValueError, match="per_segment_tiles"):
        varlen.plan(
            q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, per_segment_tiles=True
        )
    with pytest.raises(ValueError, match="num_q_tiles"):
        varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, num_q_tiles=4)
    with pytest.raises(ValueError, match="total_blocks_cap"):
        varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, total_blocks_cap=4)
    with pytest.raises(ValueError, match="tile_m"):
        varlen.plan(
            q,
            k,
            v,
            cu,
            max_seqlen_q=32,
            max_seqlen_k=32,
            override=VarlenAttentionConfig(tile_m=32, tile_n=64),
        )
    with pytest.raises(TypeError, match="override"):
        varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, override=123)
    with pytest.raises(TypeError, match="attention_sink_bias"):
        varlen.plan(
            q,
            k,
            v,
            cu,
            max_seqlen_q=32,
            max_seqlen_k=32,
            attention_sink_bias=torch.zeros(4, device=device, dtype=torch.int32),
        )
    raw = torch.randn(32 * 4 * 128 + 1, device=device, dtype=torch.bfloat16)
    misaligned_q = raw[1:].view(32, 4, 128)
    with pytest.raises(ValueError, match="16-byte aligned"):
        varlen.plan(misaligned_q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32)
    neg_q = torch._neg_view(q)
    assert neg_q.is_neg()
    with pytest.raises(ValueError, match="lazy negative"):
        varlen.plan(neg_q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32)
    zero_kv = torch.empty((32, 0, 128), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="positive"):
        varlen.plan(q, zero_kv, zero_kv, cu, max_seqlen_q=32, max_seqlen_k=32)

    qb = q.unsqueeze(0)
    kb = k.unsqueeze(0)
    vb = v.unsqueeze(0)
    with pytest.raises(ValueError, match="sequence length"):
        varlen.plan_batched(qb, kb, vb[:, :16])
    with pytest.raises(ValueError, match="positive"):
        varlen.plan_batched(qb, zero_kv.unsqueeze(0), zero_kv.unsqueeze(0))
    with pytest.raises(TypeError, match="bool"):
        varlen.plan_batched(qb, kb, vb, causal=1)
    with pytest.raises(ValueError, match="window_size"):
        varlen.plan_batched(qb, kb, vb, window_size=True)
    with pytest.raises(ValueError, match="tile_m"):
        varlen.plan_batched(
            qb, kb, vb, override=VarlenAttentionConfig(tile_m=32, tile_n=64)
        )


def test_varlen_aliasing_alignment_pool_and_cross_variant_guards_on_cuda():
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_cuda_backend()
    q, k, v, cu = _make_varlen_tensors(device, rows=32, heads=4, dim=128)
    v_plan = varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, causal=True)
    b_plan = varlen.plan_batched(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), causal=True
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        session.prepare(
            (
                v_plan.request(name="varlen-alias", prepare_call=noop),
                b_plan.request(name="batched-alias", prepare_call=noop),
            )
        )
        (v_spec,) = v_plan.scratch_specs()
        (b_spec,) = b_plan.scratch_specs()
        v_scratch = torch.empty(v_spec.shape, dtype=v_spec.dtype, device=device)
        b_scratch = torch.empty(b_spec.shape, dtype=b_spec.dtype, device=device)
        out = torch.empty_like(q)
        lse = torch.empty((4, 32), device=device, dtype=torch.float32)

        # Cross-variant binding and run_out rejection.
        with pytest.raises(ValueError, match="plan_batched"):
            varlen.bind_batched(v_plan, scratch=v_scratch, q=q, k=k, v=v)
        with pytest.raises(ValueError, match="plan_batched"):
            varlen.bind(
                b_plan,
                scratch=b_scratch,
                q=q.unsqueeze(0),
                k=k.unsqueeze(0),
                v=v.unsqueeze(0),
                cu_seqlens_q=cu,
            )
        with pytest.raises(ValueError, match="plan_batched"):
            varlen.run_out(q, k, v, cu, out=out, scratch=v_scratch, plan=b_plan)

        # Dense plan rejects unexpected sparse CSR tensors.
        csr = torch.zeros(4, device=device, dtype=torch.int32)
        with pytest.raises(ValueError, match="block_sparse"):
            varlen.bind(
                v_plan,
                scratch=v_scratch,
                out=out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                block_indices=csr,
                block_offsets=csr,
            )

        # Aliasing out with q, k, v, or scratch is rejected in bind and run_out.
        for bad_out in (q, k, v):
            with pytest.raises(ValueError, match="overlap"):
                varlen.bind(
                    v_plan,
                    scratch=v_scratch,
                    out=bad_out,
                    q=q,
                    k=k,
                    v=v,
                    cu_seqlens_q=cu,
                )
            with pytest.raises(ValueError, match="overlap"):
                varlen.run_out(q, k, v, cu, out=bad_out, scratch=v_scratch, plan=v_plan)

        # Scratch aliasing q is rejected in bind and run_out.
        q_bytes = q.view(torch.uint8).reshape(-1)
        with pytest.raises(ValueError, match="overlap"):
            varlen.bind(
                v_plan, scratch=q_bytes, out=out, q=q, k=k, v=v, cu_seqlens_q=cu
            )
        with pytest.raises(ValueError, match="overlap"):
            varlen.run_out(q, k, v, cu, out=out, scratch=q_bytes, plan=v_plan)

        # LSE aliasing q or out is rejected.
        lse_from_q = q.view(torch.float32).reshape(-1)[: 4 * 32].view(4, 32)
        with pytest.raises(ValueError, match="overlap"):
            varlen.bind(
                v_plan,
                scratch=v_scratch,
                out=out,
                lse=lse_from_q,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )

        # Misaligned output and misaligned scratch (when lse is carved from scratch).
        out_raw = torch.empty(out.numel() + 1, device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="16-byte aligned"):
            varlen.bind(
                v_plan,
                scratch=v_scratch,
                out=out_raw[1:].view_as(out),
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )
        scratch_raw = torch.empty(v_spec.shape[0] + 1, device=device, dtype=torch.uint8)
        with pytest.raises(ValueError, match="4-byte aligned"):
            varlen.bind(
                v_plan,
                scratch=scratch_raw[1:],
                out=out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )

        # Batched aliasing rejected.
        qb, kb, vb = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        with pytest.raises(ValueError, match="overlap"):
            varlen.bind_batched(b_plan, scratch=b_scratch, out=qb, q=qb, k=kb, v=vb)

        # Zero-KV-head bind raises ValueError (not ZeroDivisionError) in varlen and batched.
        zero_kv = torch.empty((32, 0, 128), device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="positive"):
            varlen.bind(
                v_plan,
                scratch=v_scratch,
                out=out,
                q=q,
                k=zero_kv,
                v=zero_kv,
                cu_seqlens_q=cu,
            )
        with pytest.raises(ValueError, match="positive"):
            varlen.bind_batched(
                b_plan,
                scratch=b_scratch,
                q=qb,
                k=zero_kv.unsqueeze(0),
                v=zero_kv.unsqueeze(0),
            )

        # Nonpositive and FP32-underflowing softmax_scale rejected on causal flash attention;
        # custom positive scale matches FP32 reference.
        for bad_scale in (0.0, -0.125, 1e-50, 1e-40):
            with pytest.raises(ValueError):
                varlen.bind(
                    v_plan,
                    scratch=v_scratch,
                    out=out,
                    q=q,
                    k=k,
                    v=v,
                    cu_seqlens_q=cu,
                    softmax_scale=bad_scale,
                )
            with pytest.raises(ValueError):
                varlen.run_out(
                    q,
                    k,
                    v,
                    cu,
                    out=out,
                    scratch=v_scratch,
                    plan=v_plan,
                    softmax_scale=bad_scale,
                )
            with pytest.raises(ValueError):
                varlen.bind_batched(
                    b_plan,
                    scratch=b_scratch,
                    q=qb,
                    k=kb,
                    v=vb,
                    softmax_scale=bad_scale,
                )
        custom_scale = 0.25
        scaled_out = torch.full_like(out, float("nan"))
        varlen.run_out(
            q,
            k,
            v,
            cu,
            out=scaled_out,
            scratch=v_scratch,
            plan=v_plan,
            softmax_scale=custom_scale,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(scaled_out).all()
        for start, stop in ((0, 16), (16, 32)):
            ref_seg = (
                torch.nn.functional.scaled_dot_product_attention(
                    q[start:stop].transpose(0, 1).unsqueeze(0).float(),
                    k[start:stop].transpose(0, 1).unsqueeze(0).float(),
                    v[start:stop].transpose(0, 1).unsqueeze(0).float(),
                    is_causal=True,
                    scale=custom_scale,
                )
                .squeeze(0)
                .transpose(0, 1)
                .to(torch.bfloat16)
            )
            torch.testing.assert_close(
                scaled_out[start:stop], ref_seg, rtol=2e-2, atol=2e-2
            )

        # Disjoint views of one shared CUDA pool are accepted and numerically accurate.
        scratch_bytes = ((int(v_spec.shape[0]) + 255) // 256) * 256
        out_bytes = out.numel() * out.element_size()
        pool = torch.empty(scratch_bytes + out_bytes, device=device, dtype=torch.uint8)
        pool_scratch = pool.narrow(0, 0, scratch_bytes)
        pool_out = (
            pool.narrow(0, scratch_bytes, out_bytes).view(torch.bfloat16).view_as(out)
        )
        pool_out.fill_(float("nan"))
        varlen.run_out(q, k, v, cu, out=pool_out, scratch=pool_scratch, plan=v_plan)
        torch.cuda.synchronize(device)
        assert torch.isfinite(pool_out).all()

        ref_binding = varlen.bind(
            v_plan, scratch=v_scratch, out=out, lse=lse, q=q, k=k, v=v, cu_seqlens_q=cu
        )
        varlen.run(ref_binding)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(pool_out, out, rtol=0.0, atol=0.0)


def test_autograd_dual_lazy_view_inference_mode_and_version_bumps_on_cuda():
    from b12x._lib.compile_plan import compile_only_launches
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_cuda_backend()
    q, k, v, cu = _make_varlen_tensors(device, rows=32, heads=4, dim=128)
    v_plan = varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, causal=True)
    b_plan = varlen.plan_batched(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), causal=True
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        session.prepare(
            (
                v_plan.request(name="varlen-ag", prepare_call=noop),
                b_plan.request(name="batched-ag", prepare_call=noop),
            )
        )
        (v_spec,) = v_plan.scratch_specs()
        (b_spec,) = b_plan.scratch_specs()
        v_scratch = torch.empty(v_spec.shape, dtype=v_spec.dtype, device=device)
        b_scratch = torch.empty(b_spec.shape, dtype=b_spec.dtype, device=device)
        out = torch.empty_like(q)
        lse = torch.empty((4, 32), device=device, dtype=torch.float32)

        # Autograd input rejected under grad mode, accepted under no_grad.
        q_grad = q.clone().requires_grad_(True)
        with torch.enable_grad(), pytest.raises(RuntimeError, match="autograd"):
            varlen.bind(
                v_plan,
                scratch=v_scratch,
                out=out,
                lse=lse,
                q=q_grad,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )
        with torch.no_grad():
            grad_binding = varlen.bind(
                v_plan,
                scratch=v_scratch,
                out=out,
                lse=lse,
                q=q_grad,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )
            varlen.run(grad_binding)
        # Re-enabling grad mode rejects running the previously bound requires_grad input.
        with torch.enable_grad(), pytest.raises(RuntimeError, match="autograd"):
            varlen.run(grad_binding)

        # Writable output with requires_grad=True is always rejected.
        out_grad = torch.empty_like(q).requires_grad_(True)
        with torch.no_grad(), pytest.raises(RuntimeError, match="requires_grad"):
            varlen.bind(
                v_plan, scratch=v_scratch, out=out_grad, q=q, k=k, v=v, cu_seqlens_q=cu
            )

        # Forward-mode AD dual tensor rejected.
        with torch.autograd.forward_ad.dual_level():
            q_dual = torch.autograd.forward_ad.make_dual(q, torch.ones_like(q))
            with pytest.raises(RuntimeError, match="forward-mode AD"):
                varlen.bind(
                    v_plan,
                    scratch=v_scratch,
                    out=out,
                    q=q_dual,
                    k=k,
                    v=v,
                    cu_seqlens_q=cu,
                )

        # Lazy negative view rejected.
        neg_q = torch._neg_view(q)
        assert neg_q.is_neg()
        with pytest.raises(ValueError, match="lazy negative"):
            varlen.bind(
                v_plan, scratch=v_scratch, out=out, q=neg_q, k=k, v=v, cu_seqlens_q=cu
            )

        # Inference-mode output rejected outside inference_mode, accepted inside it.
        with torch.inference_mode():
            inf_out = torch.empty_like(q)
            inf_lse = torch.empty_like(lse)
        inf_binding = varlen.bind(
            v_plan,
            scratch=v_scratch,
            out=inf_out,
            lse=inf_lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
        )
        with pytest.raises(RuntimeError, match="inference tensor"):
            varlen.run(inf_binding)
        with torch.inference_mode():
            varlen.run(inf_binding)
            torch.cuda.synchronize(device)
            assert torch.isfinite(inf_out).all()

        # Version counters increment on varlen.run, varlen.run_batched, and varlen.run_out.
        binding = varlen.bind(
            v_plan, scratch=v_scratch, out=out, lse=lse, q=q, k=k, v=v, cu_seqlens_q=cu
        )
        v_out_0, v_lse_0 = out._version, lse._version
        varlen.run(binding)
        assert out._version > v_out_0
        assert lse._version > v_lse_0

        v_out_1, v_lse_1 = out._version, lse._version
        varlen.run_out(q, k, v, cu, out=out, lse=lse, scratch=v_scratch, plan=v_plan)
        assert out._version > v_out_1
        assert lse._version > v_lse_1

        b_out = torch.empty_like(q.unsqueeze(0))
        b_lse = torch.empty((1, 4, 32), device=device, dtype=torch.float32)
        b_binding = varlen.bind_batched(
            b_plan,
            scratch=b_scratch,
            out=b_out,
            lse=b_lse,
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
        )
        vb_out_0, vb_lse_0 = b_out._version, b_lse._version
        varlen.run_batched(b_binding)
        assert b_out._version > vb_out_0
        assert b_lse._version > vb_lse_0

        # compile_only_launches skips version bumps.
        v_out_2 = out._version
        with compile_only_launches():
            _contracts.bump_versions(out)
        assert out._version == v_out_2

        # Cumulative allocation counter stays zero during preallocated bind and run.
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        zero_alloc_binding = varlen.bind(
            v_plan,
            scratch=v_scratch,
            out=out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
        )
        varlen.run(zero_alloc_binding)
        torch.cuda.synchronize(device)
        assert (
            torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
        )

        # Public torch.compile tracing through varlen.run_out exercises _run_out_fake end-to-end.
        out_compiled = torch.full_like(out, float("nan"))

        @torch.compile(fullgraph=True)
        def _compiled_run_out(q_in, k_in, v_in, cu_in, out_in, sc_in):
            varlen.run_out(
                q_in, k_in, v_in, cu_in, out=out_in, scratch=sc_in, plan=v_plan
            )
            return out_in

        _compiled_run_out(q, k, v, cu, out_compiled, v_scratch)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_compiled, out, rtol=0.0, atol=0.0)


def test_post_bind_mutations_forged_bindings_and_plan_release_on_cuda():
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_cuda_backend()
    q, k, v, cu = _make_varlen_tensors(device, rows=32, heads=4, dim=128)
    plan_a = varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, causal=True)
    plan_b = varlen.plan(q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, causal=False)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        session.prepare(
            (
                plan_a.request(name="varlen-a", prepare_call=noop),
                plan_b.request(name="varlen-b", prepare_call=noop),
            )
        )
        (spec,) = plan_a.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        out = torch.empty_like(q)
        lse = torch.empty((4, 32), device=device, dtype=torch.float32)

        binding_a = varlen.bind(
            plan_a, scratch=scratch, out=out, lse=lse, q=q, k=k, v=v, cu_seqlens_q=cu
        )
        binding_b = varlen.bind(
            plan_b, scratch=scratch, out=out, lse=lse, q=q, k=k, v=v, cu_seqlens_q=cu
        )

        # Forged cross-plan binding rejected.
        forged = replace(binding_a, plan=plan_b)
        with pytest.raises(ValueError, match="another prepared plan"):
            varlen.run(forged)

        # Post-bind output resize rejected.
        bad_out = torch.empty_like(q)
        b_resize = varlen.bind(
            plan_a,
            scratch=scratch,
            out=bad_out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
        )
        bad_out.resize_(16, 4, 128)
        with pytest.raises(ValueError, match="shape"):
            varlen.run(b_resize)

        # Post-bind storage shrink rejected.
        shrunk_q = q.clone()
        b_shrink = varlen.bind(
            plan_a,
            scratch=scratch,
            out=out,
            lse=lse,
            q=shrunk_q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
        )
        shrunk_q.untyped_storage().resize_(0)
        with pytest.raises(ValueError, match="backing storage"):
            varlen.run(b_shrink)

        # Post-bind set_ creating alias with q rejected.
        rebound_out = torch.empty_like(q)
        b_alias = varlen.bind(
            plan_a,
            scratch=scratch,
            out=rebound_out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
        )
        rebound_out.set_(q.untyped_storage(), q.storage_offset(), q.shape, q.stride())
        with pytest.raises(ValueError, match="overlap"):
            varlen.run(b_alias)

        # Forged non-finite softmax_scale via replace rejected.
        forged_scale = replace(
            binding_b, binding=replace(binding_b.binding, softmax_scale=float("nan"))
        )
        with pytest.raises(ValueError, match="finite"):
            varlen.run(forged_scale)

    # After session closes, frozen resolution rejects run/run_out and stale bindings fail closed.
    from b12x._lib.runtime_control import kernel_resolution_guard

    with kernel_resolution_guard("closed-plan-check"):
        with pytest.raises(RuntimeError):
            varlen.run(binding_a)
        with pytest.raises(RuntimeError):
            varlen.run_out(q, k, v, cu, out=out, lse=lse, scratch=scratch, plan=plan_a)
    # Even if plan_a is lazily re-prepared outside a guard, the stale binding is rejected.
    with pytest.raises(ValueError, match="another prepared plan"):
        varlen.run(binding_a)


def test_eager_bf16_contracts_aliasing_post_bind_and_run_out_on_cuda():
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_cuda_backend()
    q, k, v, cu = _make_varlen_tensors(device, rows=32, heads=4, dim=128)
    plan = varlen.plan(
        q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, math_mode="eager_bf16"
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        session.prepare((plan.request(name="eager-contracts", prepare_call=noop),))
        (spec,) = plan.scratch_specs()
        assert spec.alignment == 16
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        out = torch.empty_like(q)
        lse = torch.empty((4, 32), device=device, dtype=torch.float32)

        # Reject out overlapping q/k/v/lse/scratch.
        with pytest.raises(ValueError, match="overlap"):
            varlen.bind(plan, scratch=scratch, out=q, q=q, k=k, v=v, cu_seqlens_q=cu)
        with pytest.raises(ValueError, match="overlap"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=out,
                lse=scratch[: 4 * 32 * 4].view(torch.float32).view(4, 32),
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )

        # Reject misaligned out and misaligned scratch.
        raw_out = torch.empty(out.numel() + 1, device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="16-byte aligned"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=raw_out[1:].view_as(out),
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
            )
        raw_scratch = torch.empty(spec.shape[0] + 1, device=device, dtype=torch.uint8)
        with pytest.raises(ValueError, match="16-byte aligned"):
            varlen.bind(
                plan, scratch=raw_scratch[1:], out=out, q=q, k=k, v=v, cu_seqlens_q=cu
            )

        # Reject bool/overflow/nonpositive softmax_scale, zero-KV heads, and non-bool causal=0.
        zero_kv = torch.empty((32, 0, 128), device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="positive"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=out,
                q=q,
                k=zero_kv,
                v=zero_kv,
                cu_seqlens_q=cu,
            )
        with pytest.raises(ValueError, match="positive"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                softmax_scale=0.0,
            )
        with pytest.raises(TypeError, match="softmax_scale"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                softmax_scale=True,
            )
        with pytest.raises(ValueError, match="float32"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                softmax_scale=1e300,
            )
        with pytest.raises(ValueError, match="eager_bf16"):
            varlen.bind(
                plan,
                scratch=scratch,
                out=out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                causal=0,
            )

        # Version counters increment on eager_bf16 run and run_out works end-to-end.
        binding = varlen.bind(
            plan, scratch=scratch, out=out, lse=lse, q=q, k=k, v=v, cu_seqlens_q=cu
        )
        v_out_0, v_lse_0, v_sc_0 = out._version, lse._version, scratch._version
        varlen.run(binding)
        torch.cuda.synchronize(device)
        assert out._version > v_out_0
        assert lse._version > v_lse_0
        assert scratch._version > v_sc_0
        assert torch.isfinite(out).all()

        out_op = torch.full_like(out, float("nan"))
        varlen.run_out(q, k, v, cu, out=out_op, scratch=scratch, plan=plan)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_op, out, rtol=0.0, atol=0.0)

        # Post-bind output resize and inference mutation outside inference_mode rejected.
        mut_out = torch.empty_like(q)
        b_mut = varlen.bind(
            plan, scratch=scratch, out=mut_out, lse=lse, q=q, k=k, v=v, cu_seqlens_q=cu
        )
        mut_out.resize_(16, 4, 128)
        with pytest.raises(ValueError, match="geometry"):
            varlen.run(b_mut)

        with torch.inference_mode():
            inf_out = torch.empty_like(q)
            inf_lse = torch.empty_like(lse)
        b_inf = varlen.bind(
            plan,
            scratch=scratch,
            out=inf_out,
            lse=inf_lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
        )
        with pytest.raises(RuntimeError, match="inference tensor"):
            varlen.run(b_inf)
        with torch.inference_mode():
            varlen.run(b_inf)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(inf_out, out, rtol=0.0, atol=0.0)


def test_sink_storage_and_forged_sink_contracts_on_cuda():
    from b12x.attention.varlen import api as varlen_api
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_cuda_backend()
    q, k, v, cu = _make_varlen_tensors(device, rows=32, heads=4, dim=128)
    sink_bf16 = torch.linspace(-0.5, 0.5, 8, device=device, dtype=torch.bfloat16)[::2]
    sink_f32 = torch.linspace(-0.5, 0.5, 4, device=device, dtype=torch.float32)

    copy_plan = varlen.plan(
        q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, attention_sink_bias=sink_bf16
    )
    direct_plan = varlen.plan(
        q, k, v, cu, max_seqlen_q=32, max_seqlen_k=32, attention_sink_bias=sink_f32
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        session.prepare(
            (
                copy_plan.request(name="varlen-sink-copy", prepare_call=noop),
                direct_plan.request(name="varlen-sink-direct", prepare_call=noop),
            )
        )
        (spec,) = copy_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        out = torch.empty_like(q)

        # Valid run_out with non-contiguous BF16 sink succeeds.
        varlen.run_out(
            q,
            k,
            v,
            cu,
            out=out,
            scratch=scratch,
            plan=copy_plan,
            attention_sink_bias=sink_bf16,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()

        # Forged binding dropping sink_source is rejected at run.
        b_copy = varlen.bind(
            copy_plan,
            scratch=scratch,
            out=out,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            attention_sink_bias=sink_bf16,
        )
        with pytest.raises(ValueError, match="attention_sink_bias"):
            varlen.run(replace(b_copy, sink_source=None))

        # Direct custom-op call rejecting unexpected sink_storage on direct plan.
        bogus_sink_storage = torch.empty(4, device=device, dtype=torch.float32)
        with pytest.raises(ValueError, match="sink_storage"):
            varlen_api._run_out(
                q,
                k,
                v,
                cu,
                cu,
                out,
                None,
                scratch,
                sink_f32,
                bogus_sink_storage,
                None,
                None,
                32,
                32,
                128**-0.5,
                direct_plan.handle,
            )

        # Direct custom-op call rejecting sink_storage aliasing out on copy plan.
        aliased_sink_storage = out.view(torch.float32).reshape(-1)[:4]
        with pytest.raises(ValueError, match="overlap"):
            varlen_api._run_out(
                q,
                k,
                v,
                cu,
                cu,
                out,
                None,
                scratch,
                sink_bf16,
                aliased_sink_storage,
                None,
                None,
                32,
                32,
                128**-0.5,
                copy_plan.handle,
            )


@pytest.mark.cpu_only
def test_functional_tensor_wrapping_real_tensor_enforces_contracts():
    real_pool = torch.zeros(128, dtype=torch.uint8)
    rf_a = torch._to_functional_tensor(real_pool[:64])
    rf_b = torch._to_functional_tensor(real_pool[32:96])
    rf_c = torch._to_functional_tensor(real_pool[64:])
    assert not _contracts.is_fake_tensor(rf_a)
    assert _contracts.spans_overlap(rf_a, rf_b)
    assert not _contracts.spans_overlap(rf_a, rf_c)
    _contracts.check_storage_bounds(rf_a, name="rf_a")
    with pytest.raises(ValueError, match="overlap"):
        _contracts.require_writable_disjoint([("a", rf_a)], [("b", rf_b)])
    _contracts.require_writable_disjoint([("a", rf_a)], [("c", rf_c)])
    v_before = real_pool._version
    _contracts.bump_versions(rf_a)
    assert real_pool._version > v_before
