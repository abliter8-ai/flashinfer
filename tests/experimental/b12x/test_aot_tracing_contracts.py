# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Repo-wide b12x AOT unbacked_sources + FunctionalTensorMode tracing contract tests."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.attention import fused_rope_nvfp4_kv, paged_kv_write, row_topk
from b12x.attention.fused_rope_nvfp4_kv import _ops as frk_ops
from b12x.attention.paged_kv_write import api as pkv_api
from b12x.attention.row_topk import api as rtk_api
from b12x.comm import peer_record_gather
from b12x.comm.peer_record_gather import api as pg_api
from b12x.moe import combine_norm
from b12x.moe.combine_norm import _ops as cn_ops
from b12x.preparation import _tracing
from b12x.sequence import mtp_feedback, short_conv
from b12x.sequence.mtp_feedback import _kernels as mtp_kernels
from b12x.sequence.short_conv import _tuning as sc_tuning

# Matches flare ignition/preparation/aot.py unbacked_sources lifting Plan.handle.
_IGNITION_UNBACKED_SOURCES = (
    r".*\.(?:[A-Za-z0-9_]*handle|launch_order|"
    r"(?:[A-Za-z0-9_]*handles|plans|quantizers)\[\d+\])$"
)


class _PlanHolder:
    def __init__(self, plan):
        self.plan = plan
        self.handle = plan.handle


def _compile_with_unbacked_sources(expected_op: str, fn, *args) -> str:
    torch._dynamo.reset()
    captured: list[str] = []

    def fw_compiler(gm, example_inputs):
        del example_inputs
        captured.append(gm.code)
        return gm

    backend = aot_autograd(fw_compiler=fw_compiler)
    with torch.compiler.config.patch(unbacked_sources=_IGNITION_UNBACKED_SOURCES):
        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        compiled(*args)
    assert captured, f"{expected_op}: fw_compiler did not capture an FX graph"
    code = captured[0]
    assert expected_op in code, f"expected {expected_op} in captured graph:\n{code}"
    assert "u0" in code, (
        f"expected unbacked handle symbol u0 in captured graph:\n{code}"
    )
    return code


def test_tracing_helper_handles_concrete_hinted_unbacked_and_functional_tensors():
    # Allocate a throwaway plan first so plan.handle >= 2 (avoiding ShapeEnv 0/1 specialization).
    _ = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    plan = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    assert plan.handle >= 2
    assert (
        _tracing.resolve_fake_plan_handle(
            plan.handle, component_id="attention.paged_kv_write"
        )
        is plan
    )

    for bad_handle in (True, False, "123", None, 1.5):
        with pytest.raises(TypeError, match="handle"):
            _tracing.resolve_fake_plan_handle(
                bad_handle, component_id="attention.paged_kv_write"
            )

    with pytest.raises(ValueError, match="not attention.row_topk"):
        _tracing.resolve_fake_plan_handle(
            plan.handle, component_id="attention.row_topk"
        )

    with pytest.raises(RuntimeError, match="not prepared"):
        _tracing.resolve_fake_plan_handle(
            plan.handle,
            component_id="attention.paged_kv_write",
            require_prepared=True,
        )

    env = ShapeEnv()
    const_sym = env.create_symintnode(plan.handle, hint=plan.handle)
    assert (
        _tracing.resolve_fake_plan_handle(
            const_sym, component_id="attention.paged_kv_write"
        )
        is plan
    )
    hinted_sym = env.create_symintnode(
        env.create_symbol(plan.handle, source=ConstantSource("h")),
        hint=plan.handle,
    )
    assert isinstance(hinted_sym, torch.SymInt)
    assert (
        _tracing.resolve_fake_plan_handle(
            hinted_sym, component_id="attention.paged_kv_write"
        )
        is None
    )
    unbacked_sym = env.create_unbacked_symint()
    assert (
        _tracing.resolve_fake_plan_handle(
            unbacked_sym, component_id="attention.paged_kv_write"
        )
        is None
    )

    # FunctionalTensor wrapping FakeTensor unwraps to underlying FakeTensor storage.
    with FakeTensorMode():
        pool = torch.empty((128,), dtype=torch.uint8, device="cuda:0")
        a = pool.narrow(0, 0, 64)
        b = pool.narrow(0, 64, 64)
        with FunctionalTensorMode():
            fa = FunctionalTensor.to_functional(a)
            fb = FunctionalTensor.to_functional(b)
            assert _tracing.unwrap_tracing_tensor(fa) is a
            assert _tracing.is_fake_or_meta_tensor(fa)
            assert _tracing.safe_data_ptr(fa) is None
            assert _tracing.safe_data_ptr(a, unwrapped=True) is None
            assert _tracing.safe_storage_offset(fa) == 0
            assert _tracing.safe_storage_offset(fb) == 64
            assert _tracing.is_alias_of(fa, fb)

    # FunctionalTensor wrapping concrete real CPU tensor preserves real pointers/offsets.
    real_pool = torch.zeros((128,), dtype=torch.uint8)
    rfa = torch._to_functional_tensor(real_pool[:64])
    rfb = torch._to_functional_tensor(real_pool[64:])
    assert not _tracing.is_fake_or_meta_tensor(rfa)
    assert _tracing.safe_data_ptr(rfa) == real_pool.data_ptr()
    assert _tracing.safe_data_ptr(rfb) == real_pool.data_ptr() + 64
    assert _tracing.safe_data_ptr(real_pool, unwrapped=True) == real_pool.data_ptr()
    assert _tracing.safe_storage_offset(rfb) == 64
    assert _tracing.is_alias_of(rfa, rfb)

    # Meta tensor reports symbolic storage and safe_data_ptr() -> None.
    meta_t = torch.empty((16,), dtype=torch.uint8, device="meta")
    assert _tracing.is_fake_or_meta_tensor(meta_t)
    assert _tracing.safe_data_ptr(meta_t) is None

    # Concrete FunctionalTensor unwrapping on fused_rope_nvfp4_kv aliasing helpers.
    from b12x.attention.fused_rope_nvfp4_kv import _impl as frk_impl

    qkv_slab = torch.zeros((4, 12, 128), dtype=torch.bfloat16)
    q_real = qkv_slab[:, :8, :]
    k_real = qkv_slab[:, 8:10, :]
    v_real = qkv_slab[:, 10:12, :]
    fq_real = torch._to_functional_tensor(q_real)
    fk_real = torch._to_functional_tensor(k_real)
    fv_real = torch._to_functional_tensor(v_real)
    assert not frk_impl._tensors_overlap(fq_real, fk_real)
    assert not frk_impl._tensors_overlap(fk_real, fv_real)
    assert frk_impl._tensors_overlap(fq_real, torch._to_functional_tensor(q_real))
    kc_real = torch.zeros((2, 16, 2, 64), dtype=torch.uint8)
    ks_real = torch.zeros((2, 16, 2, 8), dtype=torch.uint8)
    vc_real = torch.zeros((2, 16, 2, 64), dtype=torch.uint8)
    vs_real = torch.zeros((2, 16, 2, 8), dtype=torch.uint8)
    # Exact in-place q_out == query with C++ FunctionalTensor wrappers passes.
    frk_impl._check_no_illegal_aliasing(
        query=fq_real,
        key=fk_real,
        value=fv_real,
        q_out=torch._to_functional_tensor(q_real),
        k_cache=torch._to_functional_tensor(kc_real),
        k_scales=torch._to_functional_tensor(ks_real),
        v_cache=torch._to_functional_tensor(vc_real),
        v_scales=torch._to_functional_tensor(vs_real),
    )
    # Partial overlap between query and q_out with FunctionalTensor wrappers fails.
    with pytest.raises(ValueError, match="alias query"):
        frk_impl._check_no_illegal_aliasing(
            query=fq_real,
            key=fk_real,
            value=fv_real,
            q_out=torch._to_functional_tensor(qkv_slab[:, :4, :]),
            k_cache=torch._to_functional_tensor(kc_real),
            k_scales=torch._to_functional_tensor(ks_real),
            v_cache=torch._to_functional_tensor(vc_real),
            v_scales=torch._to_functional_tensor(vs_real),
        )

    # Pointerless (FakeTensorMode, FunctionalTensor-wrapped FakeTensor, and meta)
    # aliasing checks in fused_rope_nvfp4_kv must enforce identical contracts.
    def _assert_pointerless_frk_aliasing(
        qkv_buf: torch.Tensor,
        qkv_inner_buf: torch.Tensor,
        kc: torch.Tensor,
        ks: torch.Tensor,
        vc: torch.Tensor,
        vs: torch.Tensor,
        *,
        wrap_fn=lambda t: t,
    ) -> None:
        q_view = wrap_fn(qkv_buf.narrow(1, 0, 8))
        k_view = wrap_fn(qkv_buf.narrow(1, 8, 2))
        v_view = wrap_fn(qkv_buf.narrow(1, 10, 2))
        q_partial = wrap_fn(qkv_buf.narrow(1, 0, 4))
        q_shifted = wrap_fn(qkv_buf.narrow(1, 2, 8))
        kc_w = wrap_fn(kc)
        ks_w = wrap_fn(ks)
        vc_w = wrap_fn(vc)
        vs_w = wrap_fn(vs)

        # Disjoint QKV slices along head dim and inner dim do not overlap.
        assert not frk_impl._tensors_overlap(q_view, k_view)
        assert not frk_impl._tensors_overlap(k_view, v_view)
        assert not frk_impl._tensors_overlap(
            wrap_fn(qkv_inner_buf.narrow(2, 0, 128)),
            wrap_fn(qkv_inner_buf.narrow(2, 128, 128)),
        )
        assert frk_impl._tensors_overlap(
            wrap_fn(qkv_inner_buf.narrow(2, 0, 128)),
            wrap_fn(qkv_inner_buf.narrow(2, 64, 128)),
        )
        assert frk_impl._tensors_overlap(q_view, q_view)
        assert frk_impl._tensors_overlap(q_view, q_partial)
        assert frk_impl._tensors_overlap(q_view, q_shifted)
        assert frk_impl._tensors_overlap(kc_w, kc_w)
        assert not frk_impl._tensors_overlap(kc_w, vc_w)
        assert not frk_impl._tensors_overlap(wrap_fn(qkv_buf.narrow(0, 0, 0)), q_view)

        # Disjoint separate q_out and exact in-place q_out == query both pass.
        frk_impl._check_no_illegal_aliasing(
            query=q_view,
            key=k_view,
            value=v_view,
            q_out=wrap_fn(torch.empty_like(qkv_buf.narrow(1, 0, 8))),
            k_cache=kc_w,
            k_scales=ks_w,
            v_cache=vc_w,
            v_scales=vs_w,
        )
        frk_impl._check_no_illegal_aliasing(
            query=q_view,
            key=k_view,
            value=v_view,
            q_out=wrap_fn(qkv_buf.narrow(1, 0, 8)),
            k_cache=kc_w,
            k_scales=ks_w,
            v_cache=vc_w,
            v_scales=vs_w,
        )

        # Partial and shifted q_out overlaps against query fail closed.
        for bad_q_out in (q_partial, q_shifted):
            with pytest.raises(ValueError, match="alias query"):
                frk_impl._check_no_illegal_aliasing(
                    query=q_view,
                    key=k_view,
                    value=v_view,
                    q_out=bad_q_out,
                    k_cache=kc_w,
                    k_scales=ks_w,
                    v_cache=vc_w,
                    v_scales=vs_w,
                )

        # Output aliasing a distinct input or another output fails closed.
        with pytest.raises(ValueError, match="Output q_out must not overlap input key"):
            frk_impl._check_no_illegal_aliasing(
                query=q_view,
                key=k_view,
                value=v_view,
                q_out=k_view,
                k_cache=kc_w,
                k_scales=ks_w,
                v_cache=vc_w,
                v_scales=vs_w,
            )
        with pytest.raises(
            ValueError, match="Outputs k_cache and v_cache must not overlap"
        ):
            frk_impl._check_no_illegal_aliasing(
                query=q_view,
                key=k_view,
                value=v_view,
                q_out=q_view,
                k_cache=kc_w,
                k_scales=ks_w,
                v_cache=kc_w,
                v_scales=vs_w,
            )

    # Meta tensors
    _assert_pointerless_frk_aliasing(
        torch.empty((4, 12, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 8, 3 * 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 64), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 8), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 64), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 8), dtype=torch.uint8, device="meta"),
    )

    # FakeTensor (CUDA fake) raw and wrapped in FunctionalTensorMode
    with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
        fk_qkv = torch.empty((4, 12, 128), dtype=torch.bfloat16, device="cuda:0")
        fk_qkv_inner = torch.empty(
            (4, 8, 3 * 128), dtype=torch.bfloat16, device="cuda:0"
        )
        fk_kc = torch.empty((2, 16, 2, 64), dtype=torch.uint8, device="cuda:0")
        fk_ks = torch.empty((2, 16, 2, 8), dtype=torch.uint8, device="cuda:0")
        fk_vc = torch.empty((2, 16, 2, 64), dtype=torch.uint8, device="cuda:0")
        fk_vs = torch.empty((2, 16, 2, 8), dtype=torch.uint8, device="cuda:0")
        _assert_pointerless_frk_aliasing(
            fk_qkv, fk_qkv_inner, fk_kc, fk_ks, fk_vc, fk_vs
        )
        with FunctionalTensorMode():
            _assert_pointerless_frk_aliasing(
                fk_qkv,
                fk_qkv_inner,
                fk_kc,
                fk_ks,
                fk_vc,
                fk_vs,
                wrap_fn=FunctionalTensor.to_functional,
            )
        # Mixed concrete + pointerless never aliases.
        assert not frk_impl._tensors_overlap(q_real, fk_qkv.narrow(1, 0, 8))

        # Symbolic-shape FakeTensors: distinct storages do not overlap; aliased
        # storages fail closed without emitting ShapeEnv guards.
        sym_t = fake_mode.shape_env.create_unbacked_symint()
        sym_q = torch.empty((sym_t, 8, 128), dtype=torch.bfloat16, device="cuda:0")
        sym_k = torch.empty((sym_t, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        sym_v = torch.empty((sym_t, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        assert not frk_impl._tensors_overlap(sym_q, sym_k)
        assert frk_impl._tensors_overlap(sym_q, sym_q)
        with pytest.raises(ValueError, match="alias query"):
            frk_impl._check_no_illegal_aliasing(
                query=sym_q,
                key=sym_k,
                value=sym_v,
                q_out=sym_q,
                k_cache=fk_kc,
                k_scales=fk_ks,
                v_cache=fk_vc,
                v_scales=fk_vs,
            )

    # Concrete non-positive routed_rows with a SymInt companion still raises ValueError.
    from b12x.moe import _fused_moe_combine_norm as cn_impl

    with pytest.raises(ValueError, match="positive signed int32"):
        cn_impl._check_routed_rows(0, unbacked_sym)
    with pytest.raises(ValueError, match="positive signed int32"):
        cn_impl._check_routed_rows(unbacked_sym, 0)


def test_all_six_b12x_op_families_trace_under_aot_unbacked_sources():
    # 1a. paged_kv_write (BF16)
    p_bf16 = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    _compile_with_unbacked_sources(
        "b12x.paged_kv_write.default",
        lambda h, k, v, kc, vc, sm: paged_kv_write.run(
            h.plan, key=k, value=v, k_cache=kc, v_cache=vc, slot_mapping=sm
        ),
        _PlanHolder(p_bf16),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
    )

    # 1b. paged_kv_write_scaled (NVFP4)
    p_nv = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype="nvfp4_4o6kv",
        )
    )
    _compile_with_unbacked_sources(
        "b12x.paged_kv_write_scaled.default",
        lambda h, k, v, kc, vc, ks, vs, sm: paged_kv_write.run(
            h.plan,
            key=k,
            value=v,
            k_cache=kc,
            v_cache=vc,
            k_scales=ks,
            v_scales=vs,
            slot_mapping=sm,
        ),
        _PlanHolder(p_nv),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
    )

    # 2. combine_norm
    p_cn = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0",
            hidden_size=16,
            top_k=2,
            has_shared_expert=False,
            has_residual=False,
            norm_dtype="fp32",
            norm_weight_dtype=torch.float32,
        )
    )
    _compile_with_unbacked_sources(
        "b12x.fused_moe_combine_residual_norm.default",
        lambda h, eo, idx, w, out, nw: combine_norm.run(
            h.plan, eo, idx, w, out, norm_weight=nw
        ),
        _PlanHolder(p_cn),
        torch.empty((6, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((3, 2), dtype=torch.int32, device="meta"),
        torch.empty((3, 2), dtype=torch.float32, device="meta"),
        torch.empty((3, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((16,), dtype=torch.float32, device="meta"),
    )

    # 3a. peer_record_gather
    q_g = peer_record_gather.PeerRecordGatherQuery(
        rows=2, topk=4, world_size=2, peer_records=8, record_bytes=64
    )
    p_g = peer_record_gather.plan(q_g, device="cuda:0")
    _compile_with_unbacked_sources(
        "b12x.peer_record_gather.default",
        lambda h, pb, ow, sl, ct, out: peer_record_gather.gather(
            h.plan, pb, ow, sl, ct, out
        ),
        _PlanHolder(p_g),
        torch.empty((2,), dtype=torch.int64, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((2, 4, 64), dtype=torch.uint8, device="meta"),
    )

    # 3b. stage_interleaved_records
    q_s = peer_record_gather.InterleavedStageQuery(
        rows=2,
        topk=4,
        world_size=2,
        page_size=4,
        table_columns=2,
        peer_pages=4,
        capacity=8,
        record_bytes=32,
    )
    p_s = peer_record_gather.plan_interleaved_stage(q_s, device="cuda:0")
    _compile_with_unbacked_sources(
        "b12x.stage_interleaved_records.default",
        lambda h, pb, tb, end, tok, sl, ct, out: (
            peer_record_gather.stage_interleaved_records(
                h.plan, pb, tb, end, tok, sl, ct, out, first=True
            )
        ),
        _PlanHolder(p_s),
        torch.empty((2,), dtype=torch.int64, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((1,), dtype=torch.int64, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((8, 32), dtype=torch.uint8, device="meta"),
    )

    # 4. mtp_feedback
    p_mtp = mtp_feedback.plan(
        mtp_feedback.Caps(device="cuda:0", max_tokens=4, hidden_size=2048, streams=4)
    )
    scratch_bytes = mtp_feedback._impl._scratch_nbytes(
        max_tokens=4, streams=4, hidden_size=2048, dtype=torch.bfloat16
    )[-1]
    _compile_with_unbacked_sources(
        "b12x.mtp_feedback.default",
        lambda h, te, ms, tnw, snw, efw, hfw, sc, out: (
            mtp_feedback._kernels.run_mtp_feedback(
                te, ms, tnw, snw, efw, hfw, sc, out, eps=1e-6, plan=h.plan
            )
        ),
        _PlanHolder(p_mtp),
        torch.empty((2, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((2048,), dtype=torch.bfloat16, device="meta"),
        torch.empty((4 * 2048,), dtype=torch.bfloat16, device="meta"),
        torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((scratch_bytes,), dtype=torch.uint8, device="meta"),
        torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="meta"),
    )

    # 5. fused_rope_nvfp4_kv
    p_frk = fused_rope_nvfp4_kv.plan(
        fused_rope_nvfp4_kv.Caps(
            device="cuda:0",
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=64,
            page_size=64,
            has_qk_norm=True,
            norm_weight_bf16=True,
        )
    )
    _compile_with_unbacked_sources(
        "b12x.fused_rope_nvfp4_kv_write.default",
        lambda h, q, k, v, qo, kc, ks, vc, vs, sm, pos, inv, qnw, knw: (
            fused_rope_nvfp4_kv.run(
                h.plan,
                query=q,
                key=k,
                value=v,
                q_out=qo,
                k_cache=kc,
                k_scales=ks,
                v_cache=vc,
                v_scales=vs,
                slot_mapping=sm,
                positions=pos,
                inv_freq=inv,
                q_norm_weight=qnw,
                k_norm_weight=knw,
            )
        ),
        _PlanHolder(p_frk),
        torch.empty((4, 8, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 8, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="meta"),
        torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="meta"),
        torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="meta"),
        torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
        torch.empty((32,), dtype=torch.float32, device="meta"),
        torch.empty((128,), dtype=torch.bfloat16, device="meta"),
        torch.empty((128,), dtype=torch.bfloat16, device="meta"),
    )

    # 6. row_topk
    p_rtk = row_topk.plan(
        row_topk.RowTopKQuery(rows=2, width=512, topk=512), device="cuda:0"
    )
    object.__setattr__(
        p_rtk,
        "_prepared",
        SimpleNamespace(closed=False, device=SimpleNamespace(ordinal=0)),
    )
    _compile_with_unbacked_sources(
        "b12x.row_topk.default",
        lambda h, sc, ln, gt, ov, oi: row_topk.topk(h.plan, sc, ln, gt, ov, oi),
        _PlanHolder(p_rtk),
        torch.empty((2, 512), dtype=torch.float32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((2, 512), dtype=torch.int32, device="meta"),
        torch.empty((2, 512), dtype=torch.float32, device="meta"),
        torch.empty((2, 512), dtype=torch.int32, device="meta"),
    )

    # 7. short_conv
    p_sc = short_conv.plan(
        short_conv.Caps(
            device="cuda:0",
            mode="prefill",
            channels=32,
            kernel_size=4,
            dilation=1,
            max_tokens=4,
            max_seqs=2,
            max_state_slots=4,
            max_speculative_tokens=0,
        )
    )
    sc_inputs = {
        "x": torch.empty((4, 32), dtype=torch.bfloat16, device="meta"),
        "conv_weight": torch.empty((32, 4), dtype=torch.bfloat16, device="meta"),
        "query_start_loc": torch.empty((3,), dtype=torch.int32, device="meta"),
        "state_slot_ids": torch.empty((2,), dtype=torch.int64, device="meta"),
        "state_is_fresh": torch.empty((2,), dtype=torch.bool, device="meta"),
        "num_accepted_tokens": torch.empty((2,), dtype=torch.int32, device="meta"),
        "request_is_prefill": torch.empty((2,), dtype=torch.bool, device="meta"),
        "num_seqs": torch.empty((1,), dtype=torch.int32, device="meta"),
        "num_tokens": torch.empty((1,), dtype=torch.int32, device="meta"),
        "conv_state": torch.empty((4, 32, 3), dtype=torch.bfloat16, device="meta"),
        "out": torch.empty((4, 32), dtype=torch.bfloat16, device="meta"),
        "gathered_state": torch.empty((2, 32, 3), dtype=torch.bfloat16, device="meta"),
        "request_ids": torch.empty((4,), dtype=torch.int32, device="meta"),
        "conv_bias": None,
    }
    _compile_with_unbacked_sources(
        "b12x.short_conv.default",
        lambda h, *xs: torch.ops.b12x.short_conv(*xs, None, h.handle),
        _PlanHolder(p_sc),
        *(sc_inputs[name] for name in sc_tuning.OPERANDS[:-1]),
    )


def test_functional_tensor_mode_preserves_aliasing_and_unbacked_handle_contracts():
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        u_handle = shape_env.create_unbacked_symint()

        # 1. combine_norm: FunctionalTensorMode catches pooled overlap and admits disjoint slices.
        cn_pool = torch.empty((9, 16), dtype=torch.bfloat16, device="cuda:0")
        cn_idx = torch.empty((3, 2), dtype=torch.int32, device="cuda:0")
        cn_w = torch.empty((3, 2), dtype=torch.float32, device="cuda:0")
        cn_nw = torch.empty((16,), dtype=torch.float32, device="cuda:0")
        with FunctionalTensorMode():
            f_exp = FunctionalTensor.to_functional(cn_pool.narrow(0, 0, 6))
            f_out_ok = FunctionalTensor.to_functional(cn_pool.narrow(0, 6, 3))
            f_out_bad = FunctionalTensor.to_functional(cn_pool.narrow(0, 3, 3))
            f_idx = FunctionalTensor.to_functional(cn_idx)
            f_w = FunctionalTensor.to_functional(cn_w)
            f_nw = FunctionalTensor.to_functional(cn_nw)
            cn_ops._fused_moe_combine_residual_norm_fake(
                u_handle, f_exp, f_idx, f_w, f_out_ok, None, None, f_nw, 1e-6
            )
            torch.ops.b12x.fused_moe_combine_residual_norm(
                u_handle, f_exp, f_idx, f_w, f_out_ok, None, None, f_nw, 1e-6
            )
            with pytest.raises(ValueError, match="overlap"):
                cn_ops._fused_moe_combine_residual_norm_fake(
                    u_handle, f_exp, f_idx, f_w, f_out_bad, None, None, f_nw, 1e-6
                )

        # 2. peer_record_gather + stage_interleaved_records under FunctionalTensorMode.
        pg_pool = torch.empty((1024,), dtype=torch.uint8, device="cuda:0")
        pg_bases = torch.empty((2,), dtype=torch.int64, device="cuda:0")
        pg_slots = torch.empty((2, 4), dtype=torch.int32, device="cuda:0")
        pg_counts = torch.empty((2,), dtype=torch.int32, device="cuda:0")
        pg_table = torch.empty((2,), dtype=torch.int32, device="cuda:0")
        pg_end = torch.empty((1,), dtype=torch.int64, device="cuda:0")
        with FunctionalTensorMode():
            f_owners = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 0, 32).view(torch.int32).view(2, 4)
            )
            f_out_ok = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 64, 512).view(2, 4, 64)
            )
            f_out_bad = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 16, 512).view(2, 4, 64)
            )
            f_bases = FunctionalTensor.to_functional(pg_bases)
            f_slots = FunctionalTensor.to_functional(pg_slots)
            f_counts = FunctionalTensor.to_functional(pg_counts)
            pg_api._fake(u_handle, f_bases, f_owners, f_slots, f_counts, f_out_ok)
            torch.ops.b12x.peer_record_gather(
                u_handle, f_bases, f_owners, f_slots, f_counts, f_out_ok
            )
            with pytest.raises(ValueError, match="overlap"):
                pg_api._fake(u_handle, f_bases, f_owners, f_slots, f_counts, f_out_bad)

            f_table = FunctionalTensor.to_functional(pg_table)
            f_end = FunctionalTensor.to_functional(pg_end)
            f_stage_ok = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 64, 256).view(8, 32)
            )
            f_stage_bad = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 0, 256).view(8, 32)
            )
            pg_api._fake_stage(
                u_handle,
                f_bases,
                f_table,
                f_end,
                f_owners,
                f_slots,
                f_counts,
                f_stage_ok,
                True,
            )
            torch.ops.b12x.stage_interleaved_records(
                u_handle,
                f_bases,
                f_table,
                f_end,
                f_owners,
                f_slots,
                f_counts,
                f_stage_ok,
                True,
            )
            with pytest.raises(ValueError, match="overlap"):
                pg_api._fake_stage(
                    u_handle,
                    f_bases,
                    f_table,
                    f_end,
                    f_owners,
                    f_slots,
                    f_counts,
                    f_stage_bad,
                    True,
                )

        # 3. row_topk under FunctionalTensorMode with pooled outputs.
        rtk_pool = torch.empty((2048,), dtype=torch.float32, device="cuda:0")
        rtk_scores = torch.empty((2, 512), dtype=torch.float32, device="cuda:0")
        rtk_lengths = torch.empty((2,), dtype=torch.int32, device="cuda:0")
        rtk_gather = torch.empty((2, 512), dtype=torch.int32, device="cuda:0")
        with FunctionalTensorMode():
            f_v = FunctionalTensor.to_functional(
                rtk_pool.narrow(0, 0, 1024).view(2, 512)
            )
            f_i_ok = FunctionalTensor.to_functional(
                rtk_pool.narrow(0, 1024, 1024).view(torch.int32).view(2, 512)
            )
            f_i_bad = FunctionalTensor.to_functional(
                rtk_pool.narrow(0, 512, 1024).view(torch.int32).view(2, 512)
            )
            f_sc = FunctionalTensor.to_functional(rtk_scores)
            f_ln = FunctionalTensor.to_functional(rtk_lengths)
            f_gt = FunctionalTensor.to_functional(rtk_gather)
            rtk_api._fake(u_handle, f_sc, f_ln, f_gt, f_v, f_i_ok)
            with pytest.raises(ValueError, match="overlap"):
                rtk_api._fake(u_handle, f_sc, f_ln, f_gt, f_v, f_i_bad)
            torch.ops.b12x.row_topk(u_handle, f_sc, f_ln, f_gt, f_v, f_i_ok)

        # 4. paged_kv_write + paged_kv_write_scaled + fused_rope_nvfp4_kv + mtp_feedback
        # under FunctionalTensorMode with unbacked SymInt handle.
        k_t = torch.empty((4, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        v_t = torch.empty((4, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        kc_t = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        vc_t = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        sm_t = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        with FunctionalTensorMode():
            pkv_api._write_fake(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(kc_t),
                FunctionalTensor.to_functional(vc_t),
                FunctionalTensor.to_functional(sm_t),
                None,
                None,
                None,
            )
            torch.ops.b12x.paged_kv_write(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(kc_t),
                FunctionalTensor.to_functional(vc_t),
                FunctionalTensor.to_functional(sm_t),
                None,
                None,
                None,
            )

        nv_kc = torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="cuda:0")
        nv_vc = torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="cuda:0")
        nv_ks = torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="cuda:0")
        nv_vs = torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="cuda:0")
        with FunctionalTensorMode():
            pkv_api._write_scaled_fake(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(nv_kc),
                FunctionalTensor.to_functional(nv_ks),
                FunctionalTensor.to_functional(nv_vc),
                FunctionalTensor.to_functional(nv_vs),
                FunctionalTensor.to_functional(sm_t),
            )
            torch.ops.b12x.paged_kv_write_scaled(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(nv_kc),
                FunctionalTensor.to_functional(nv_ks),
                FunctionalTensor.to_functional(nv_vc),
                FunctionalTensor.to_functional(nv_vs),
                FunctionalTensor.to_functional(sm_t),
            )

        mtp_te = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda:0")
        mtp_ms = torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="cuda:0")
        mtp_tnw = torch.empty((2048,), dtype=torch.bfloat16, device="cuda:0")
        mtp_snw = torch.empty((4 * 2048,), dtype=torch.bfloat16, device="cuda:0")
        mtp_fc = torch.empty((2048, 2048), dtype=torch.bfloat16, device="cuda:0")
        mtp_sc = torch.empty((4096,), dtype=torch.uint8, device="cuda:0")
        mtp_out = torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            mtp_kernels._mtp_feedback_fake(
                FunctionalTensor.to_functional(mtp_te),
                FunctionalTensor.to_functional(mtp_ms),
                FunctionalTensor.to_functional(mtp_tnw),
                FunctionalTensor.to_functional(mtp_snw),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_sc),
                FunctionalTensor.to_functional(mtp_out),
                1e-6,
                u_handle,
            )
            torch.ops.b12x.mtp_feedback(
                FunctionalTensor.to_functional(mtp_te),
                FunctionalTensor.to_functional(mtp_ms),
                FunctionalTensor.to_functional(mtp_tnw),
                FunctionalTensor.to_functional(mtp_snw),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_sc),
                FunctionalTensor.to_functional(mtp_out),
                1e-6,
                u_handle,
            )

        frk_q = torch.empty((4, 8, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_k = torch.empty((4, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_v = torch.empty((4, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_qo = torch.empty((4, 8, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_kc = torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="cuda:0")
        frk_ks = torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="cuda:0")
        frk_vc = torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="cuda:0")
        frk_vs = torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="cuda:0")
        frk_sm = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        frk_pos = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        frk_inv = torch.empty((32,), dtype=torch.float32, device="cuda:0")
        frk_qnw = torch.empty((128,), dtype=torch.bfloat16, device="cuda:0")
        frk_knw = torch.empty((128,), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            frk_ops._fused_rope_nvfp4_kv_write_fake(
                u_handle,
                FunctionalTensor.to_functional(frk_q),
                FunctionalTensor.to_functional(frk_k),
                FunctionalTensor.to_functional(frk_v),
                FunctionalTensor.to_functional(frk_qo),
                FunctionalTensor.to_functional(frk_kc),
                FunctionalTensor.to_functional(frk_ks),
                FunctionalTensor.to_functional(frk_vc),
                FunctionalTensor.to_functional(frk_vs),
                FunctionalTensor.to_functional(frk_sm),
                FunctionalTensor.to_functional(frk_pos),
                FunctionalTensor.to_functional(frk_inv),
                FunctionalTensor.to_functional(frk_qnw),
                FunctionalTensor.to_functional(frk_knw),
                1e-6,
                1.0,
            )
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                u_handle,
                FunctionalTensor.to_functional(frk_q),
                FunctionalTensor.to_functional(frk_k),
                FunctionalTensor.to_functional(frk_v),
                FunctionalTensor.to_functional(frk_qo),
                FunctionalTensor.to_functional(frk_kc),
                FunctionalTensor.to_functional(frk_ks),
                FunctionalTensor.to_functional(frk_vc),
                FunctionalTensor.to_functional(frk_vs),
                FunctionalTensor.to_functional(frk_sm),
                FunctionalTensor.to_functional(frk_pos),
                FunctionalTensor.to_functional(frk_inv),
                FunctionalTensor.to_functional(frk_qnw),
                FunctionalTensor.to_functional(frk_knw),
                1e-6,
                1.0,
            )


def _is_symint_type_expr(node: ast.expr) -> bool:
    if isinstance(node, ast.Name) and node.id == "SymInt":
        return True
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "torch"
        and node.attr == "SymInt"
    ):
        return True
    if isinstance(node, ast.Tuple):
        return any(_is_symint_type_expr(elt) for elt in node.elts)
    return False


def _match_isinstance_symint(
    test: ast.expr, symint_flags: dict[str, tuple[str, bool]] | None = None
) -> tuple[str | None, bool]:
    negated = False
    expr = test
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        negated = True
        expr = expr.operand
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "isinstance"
        and len(expr.args) == 2
        and isinstance(expr.args[0], ast.Name)
        and _is_symint_type_expr(expr.args[1])
    ):
        return expr.args[0].id, negated
    if symint_flags and isinstance(expr, ast.Name) and expr.id in symint_flags:
        target_var, flag_negated = symint_flags[expr.id]
        return target_var, negated ^ flag_negated
    return None, False


def _assigned_name_targets(stmt: ast.stmt) -> set[str]:
    targets: list[ast.expr] = []
    if isinstance(stmt, ast.Assign):
        targets.extend(stmt.targets)
    elif isinstance(stmt, ast.AnnAssign):
        targets.append(stmt.target)
    elif isinstance(stmt, ast.AugAssign):
        targets.append(stmt.target)
    names: set[str] = set()
    for target in targets:
        for node in ast.walk(target):
            if isinstance(node, ast.Name):
                names.add(node.id)
    return names


def _assigned_names_in_stmts(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                names.update(_assigned_name_targets(node))
    return names


def _drop_invalidated_flags(
    flags: dict[str, tuple[str, bool]], assigned: set[str]
) -> dict[str, tuple[str, bool]]:
    if not assigned:
        return flags
    return {
        k: v for k, v in flags.items() if k not in assigned and v[0] not in assigned
    }


def _block_always_exits(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Return, ast.Raise)) for s in stmts)


def _is_plan_from_handle_call(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Name) and call.func.id == "plan_from_handle":
        return True
    if isinstance(call.func, ast.Attribute) and call.func.attr == "plan_from_handle":
        return True
    return False


def _expr_has_unguarded_plan_from_handle(
    expr: ast.AST, guarded_vars: frozenset[str]
) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and _is_plan_from_handle_call(node):
            arg0 = node.args[0] if node.args else None
            if arg0 is None:
                for kw in node.keywords:
                    if kw.arg in ("handle", "plan_handle"):
                        arg0 = kw.value
                        break
            if not (isinstance(arg0, ast.Name) and arg0.id in guarded_vars):
                return True
    return False


def _stmts_have_unguarded_plan_from_handle(
    stmts: list[ast.stmt],
    guarded_vars: frozenset[str],
    symint_flags: dict[str, tuple[str, bool]] | None = None,
) -> bool:
    current_guarded = guarded_vars
    current_flags = dict(symint_flags) if symint_flags else {}
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            if _expr_has_unguarded_plan_from_handle(stmt.test, current_guarded):
                return True
            var_name, negated = _match_isinstance_symint(stmt.test, current_flags)
            if var_name is not None and not negated:
                if _stmts_have_unguarded_plan_from_handle(
                    stmt.body, current_guarded, current_flags
                ):
                    return True
                if _stmts_have_unguarded_plan_from_handle(
                    stmt.orelse, current_guarded | {var_name}, current_flags
                ):
                    return True
                if _block_always_exits(stmt.body):
                    current_guarded = current_guarded | {var_name}
            elif var_name is not None and negated:
                if _stmts_have_unguarded_plan_from_handle(
                    stmt.body, current_guarded | {var_name}, current_flags
                ):
                    return True
                if _stmts_have_unguarded_plan_from_handle(
                    stmt.orelse, current_guarded, current_flags
                ):
                    return True
                if _block_always_exits(stmt.orelse):
                    current_guarded = current_guarded | {var_name}
            else:
                if _stmts_have_unguarded_plan_from_handle(
                    stmt.body, current_guarded, current_flags
                ):
                    return True
                if _stmts_have_unguarded_plan_from_handle(
                    stmt.orelse, current_guarded, current_flags
                ):
                    return True
            # Drop cached flag bindings overwritten anywhere inside either branch.
            branch_assigned = _assigned_names_in_stmts([*stmt.body, *stmt.orelse])
            current_flags = _drop_invalidated_flags(current_flags, branch_assigned)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            for field in ("iter", "test"):
                sub = getattr(stmt, field, None)
                if sub is not None and _expr_has_unguarded_plan_from_handle(
                    sub, current_guarded
                ):
                    return True
            if _stmts_have_unguarded_plan_from_handle(
                stmt.body, current_guarded, current_flags
            ):
                return True
            if _stmts_have_unguarded_plan_from_handle(
                stmt.orelse, current_guarded, current_flags
            ):
                return True
            loop_assigned = _assigned_names_in_stmts([*stmt.body, *stmt.orelse])
            current_flags = _drop_invalidated_flags(current_flags, loop_assigned)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if _expr_has_unguarded_plan_from_handle(
                    item.context_expr, current_guarded
                ):
                    return True
            if _stmts_have_unguarded_plan_from_handle(
                stmt.body, current_guarded, current_flags
            ):
                return True
            current_flags = _drop_invalidated_flags(
                current_flags, _assigned_names_in_stmts(stmt.body)
            )
        elif isinstance(stmt, ast.Try):
            if _stmts_have_unguarded_plan_from_handle(
                stmt.body, current_guarded, current_flags
            ):
                return True
            for handler in stmt.handlers:
                if _stmts_have_unguarded_plan_from_handle(
                    handler.body, current_guarded, current_flags
                ):
                    return True
            if _stmts_have_unguarded_plan_from_handle(
                stmt.orelse, current_guarded, current_flags
            ):
                return True
            if _stmts_have_unguarded_plan_from_handle(
                stmt.finalbody, current_guarded, current_flags
            ):
                return True
            try_assigned = _assigned_names_in_stmts(
                [
                    *stmt.body,
                    *(s for h in stmt.handlers for s in h.body),
                    *stmt.orelse,
                    *stmt.finalbody,
                ]
            )
            current_flags = _drop_invalidated_flags(current_flags, try_assigned)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Nested definitions are checked if called or separately.
            continue
        else:
            if _expr_has_unguarded_plan_from_handle(stmt, current_guarded):
                return True
            assigned = _assigned_name_targets(stmt)
            if assigned:
                current_flags = {
                    k: v
                    for k, v in current_flags.items()
                    if k not in assigned and v[0] not in assigned
                }
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    flag_var, flag_negated = _match_isinstance_symint(stmt.value)
                    if flag_var is not None:
                        current_flags[stmt.targets[0].id] = (flag_var, flag_negated)
                elif (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.value is not None
                ):
                    flag_var, flag_negated = _match_isinstance_symint(stmt.value)
                    if flag_var is not None:
                        current_flags[stmt.target.id] = (flag_var, flag_negated)
    return False


def _resolve_import_module(
    cur_mod: str, is_pkg: bool, level: int, module: str | None
) -> str | None:
    if level == 0:
        if module is None:
            return None
        if module == "b12x":
            return ""
        if module.startswith("b12x."):
            return module[len("b12x.") :]
        return None
    parts = cur_mod.split(".") if cur_mod else []
    pkg_parts = parts if is_pkg else parts[:-1]
    drop = level - 1
    if drop > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - drop]
    if module:
        base.extend(module.split("."))
    return ".".join(base)


def _collect_imports(
    stmts: list[ast.stmt], cur_mod: str, is_pkg: bool, all_mods: set[str]
) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    sym_map: dict[str, tuple[str, str]] = {}
    mod_map: dict[str, str] = {}
    for node in stmts:
        if isinstance(node, ast.ImportFrom):
            target = _resolve_import_module(cur_mod, is_pkg, node.level, node.module)
            if target is None:
                continue
            for alias in node.names:
                local = alias.asname or alias.name
                submod = f"{target}.{alias.name}" if target else alias.name
                if submod in all_mods:
                    mod_map[local] = submod
                elif target in all_mods:
                    sym_map[local] = (target, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("b12x."):
                    target = alias.name[len("b12x.") :]
                    if target in all_mods:
                        local = alias.asname or alias.name
                        mod_map[local] = target
    return sym_map, mod_map


def _scan_register_fake_plan_handle_violations(
    b12x_root: pathlib.Path, *, allowlist: frozenset[str] = frozenset()
) -> list[str]:
    modules: dict[str, tuple[str, bool, ast.Module, dict[str, ast.FunctionDef]]] = {}
    for path in sorted(b12x_root.rglob("*.py")):
        rel = path.relative_to(b12x_root).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        is_pkg = path.name == "__init__.py"
        if is_pkg:
            mod_name = ".".join(path.relative_to(b12x_root).parent.parts)
        else:
            mod_name = ".".join(path.relative_to(b12x_root).with_suffix("").parts)
        top_funcs = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        modules[mod_name] = (rel, is_pkg, tree, top_funcs)

    all_mods = set(modules)
    mod_imports: dict[str, tuple[dict[str, tuple[str, str]], dict[str, str]]] = {}
    for mod_name, (_, is_pkg, tree, _) in modules.items():
        mod_imports[mod_name] = _collect_imports(tree.body, mod_name, is_pkg, all_mods)

    violations: list[str] = []
    for mod_name, (rel, is_pkg, _, top_funcs) in sorted(modules.items()):
        if rel in allowlist:
            continue
        for fn_node in top_funcs.values():
            is_fake = any(
                (isinstance(d, ast.Attribute) and d.attr == "register_fake")
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr == "register_fake"
                )
                for d in fn_node.decorator_list
            )
            if not is_fake:
                continue

            queue: list[tuple[str, str]] = [(mod_name, fn_node.name)]
            visited: set[tuple[str, str]] = set()
            while queue:
                cur_m, cur_fn_name = queue.pop(0)
                if (cur_m, cur_fn_name) in visited:
                    continue
                visited.add((cur_m, cur_fn_name))
                if (cur_m, cur_fn_name) == (
                    "preparation._tracing",
                    "resolve_fake_plan_handle",
                ):
                    continue
                mod_entry = modules.get(cur_m)
                if mod_entry is None:
                    continue
                cur_rel, cur_is_pkg, _, cur_funcs = mod_entry
                cur_fn = cur_funcs.get(cur_fn_name)
                if cur_fn is None:
                    continue
                if _stmts_have_unguarded_plan_from_handle(cur_fn.body, frozenset()):
                    origin = (
                        ""
                        if (cur_m, cur_fn_name) == (mod_name, fn_node.name)
                        else f" (reachable from {rel}:{fn_node.name})"
                    )
                    violations.append(
                        f"{cur_rel}:{cur_fn.lineno} {cur_fn.name}{origin} "
                        "calls plan_from_handle without a SymInt AST guard"
                    )
                sym_map, mod_map = mod_imports[cur_m]
                local_sym, local_mod = _collect_imports(
                    [
                        s
                        for s in ast.walk(cur_fn)
                        if isinstance(s, (ast.Import, ast.ImportFrom))
                    ],
                    cur_m,
                    cur_is_pkg,
                    all_mods,
                )
                merged_sym = {**sym_map, **local_sym}
                merged_mod = {**mod_map, **local_mod}
                for sub in ast.walk(cur_fn):
                    if not isinstance(sub, ast.Call):
                        continue
                    if isinstance(sub.func, ast.Name):
                        callee_name = sub.func.id
                        if callee_name in cur_funcs:
                            queue.append((cur_m, callee_name))
                        elif callee_name in merged_sym:
                            queue.append(merged_sym[callee_name])
                    elif isinstance(sub.func, ast.Attribute) and isinstance(
                        sub.func.value, ast.Name
                    ):
                        target_mod = merged_mod.get(sub.func.value.id)
                        if target_mod is not None:
                            queue.append((target_mod, sub.func.attr))
    return violations


def test_ast_guard_catches_pre_pr_row_topk_and_cross_module_violations(tmp_path):
    """Self-test ensuring the AST guard catches SymInt bypasses and cross-module helpers."""
    # 1. Pre-PR row_topk pattern: isinstance(handle, torch.SymInt) + guard_int + plan_from_handle.
    (tmp_path / "pre_pr_row_topk.py").write_text(
        "import torch\n"
        "@op.register_fake\n"
        "def _fake(handle):\n"
        "    if isinstance(handle, torch.SymInt):\n"
        "        handle_int = guard_int(handle)\n"
        "        return plan_from_handle(handle_int)\n"
        "    return plan_from_handle(handle)\n",
        encoding="utf-8",
    )
    # 2. Comment / type annotation mentioning SymInt with unguarded plan_from_handle.
    (tmp_path / "comment_bypass.py").write_text(
        "@op.register_fake\n"
        "def _fake(handle: 'int | SymInt'):\n"
        "    # SymInt handled later\n"
        "    return plan_from_handle(handle)\n",
        encoding="utf-8",
    )
    # 3. Cross-module helper calling types.plan_from_handle without SymInt guard.
    pkg = tmp_path / "subpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_helper.py").write_text(
        "def _resolve(handle):\n    return types.plan_from_handle(handle)\n",
        encoding="utf-8",
    )
    (pkg / "_entry.py").write_text(
        "from ._helper import _resolve\n"
        "@op.register_fake\n"
        "def _fake(handle):\n"
        "    return _resolve(handle)\n",
        encoding="utf-8",
    )
    # 4. Valid SymInt early-return, negated-branch, and boolean-flag guards should pass cleanly.
    (tmp_path / "valid_guards.py").write_text(
        "import torch\n"
        "def _early_return(plan_handle):\n"
        "    if isinstance(plan_handle, torch.SymInt):\n"
        "        return None\n"
        "    return plan_from_handle(plan_handle)\n"
        "@op.register_fake\n"
        "def _fake_a(plan_handle):\n"
        "    return _early_return(plan_handle)\n"
        "@op.register_fake\n"
        "def _fake_b(plan_handle):\n"
        "    if not isinstance(plan_handle, torch.SymInt):\n"
        "        return plan_from_handle(plan_handle)\n"
        "    return None\n"
        "@op.register_fake\n"
        "def _fake_c(plan_handle):\n"
        "    is_sym = isinstance(plan_handle, torch.SymInt)\n"
        "    if not is_sym:\n"
        "        return plan_from_handle(plan_handle)\n"
        "    return None\n",
        encoding="utf-8",
    )
    # 5. Reassigning a cached SymInt flag invalidates the guard.
    (tmp_path / "overwritten_flag.py").write_text(
        "import torch\n"
        "@op.register_fake\n"
        "def _fake(plan_handle):\n"
        "    is_sym = isinstance(plan_handle, torch.SymInt)\n"
        "    is_sym = False\n"
        "    if not is_sym:\n"
        "        return plan_from_handle(plan_handle)\n"
        "    return None\n",
        encoding="utf-8",
    )

    violations = _scan_register_fake_plan_handle_violations(tmp_path)
    joined = "\n".join(violations)
    assert "pre_pr_row_topk.py" in joined
    assert "comment_bypass.py" in joined
    assert "subpkg/_helper.py" in joined
    assert "overwritten_flag.py" in joined
    assert "valid_guards.py" not in joined


def test_repo_wide_b12x_register_fake_never_concretizes_unbacked_plan_handles():
    """AST guard ensuring every b12x register_fake guards or delegates SymInt plan handles."""
    b12x_root = (
        pathlib.Path(__file__).resolve().parents[3]
        / "flashinfer"
        / "experimental"
        / "b12x"
    )
    assert b12x_root.is_dir()

    violations = _scan_register_fake_plan_handle_violations(b12x_root)
    assert not violations, (
        "Found b12x register_fake handlers that concretize plan handles without "
        "resolve_fake_plan_handle / torch.SymInt AST gating:\n" + "\n".join(violations)
    )
