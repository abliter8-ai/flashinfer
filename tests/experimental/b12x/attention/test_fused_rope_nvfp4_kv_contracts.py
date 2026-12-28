"""Regression tests for fused_rope_nvfp4_kv layout, DLPack detach, aliasing, and fake-op contracts."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.attention import fused_rope_nvfp4_kv as frk
from b12x.attention.fused_rope_nvfp4_kv import _impl, _preparation
from b12x.preparation import PreparedCall, PreparationSession

from ..conftest import require_b12x


def _make_fake_operands(
    tokens,
    *,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    rope_dim: int = 64,
    num_pages=4,
    page_size: int = 64,
    with_norm: bool = True,
    norm_dtype: torch.dtype = torch.bfloat16,
    scale_dtype: torch.dtype = torch.uint8,
    device: str = "cuda:0",
):
    query = torch.empty(
        (tokens, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    key = torch.empty(
        (tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    value = torch.empty(
        (tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    q_out = torch.empty_like(query)
    k_cache = torch.empty(
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device=device,
    )
    v_cache = torch.empty_like(k_cache)
    k_scales = torch.empty(
        (num_pages, page_size, num_kv_heads, head_dim // 16),
        dtype=scale_dtype,
        device=device,
    )
    v_scales = torch.empty_like(k_scales)
    slot_mapping = torch.empty((tokens,), dtype=torch.int64, device=device)
    positions = torch.empty((tokens,), dtype=torch.int64, device=device)
    inv_freq = torch.empty((rope_dim // 2,), dtype=torch.float32, device=device)
    if with_norm:
        q_norm_weight = torch.empty((head_dim,), dtype=norm_dtype, device=device)
        k_norm_weight = torch.empty((head_dim,), dtype=norm_dtype, device=device)
    else:
        q_norm_weight = None
        k_norm_weight = None
    return (
        query,
        key,
        value,
        q_out,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        slot_mapping,
        positions,
        inv_freq,
        q_norm_weight,
        k_norm_weight,
    )


def test_single_element_non_unit_stride_passes_layout_check():
    # B=1 decode slice: shape (1,), stride (8,), PyTorch considers it contiguous.
    pos = torch.arange(8, dtype=torch.int64).view(1, 8)[:, -1].contiguous()
    assert pos.shape == (1,) and pos.stride() == (8,) and pos.is_contiguous()
    _impl._check_tensor_layout(
        "positions", pos, device=pos.device, rank=1, align=8, dtypes=(torch.int64,)
    )
    # Multi-element non-unit inner stride must still be rejected.
    bad = torch.arange(16, dtype=torch.int64).view(2, 8)[:, ::2]
    with pytest.raises(ValueError, match="unit inner stride"):
        _impl._check_tensor_layout(
            "bad", bad, device=bad.device, rank=2, align=8, dtypes=(torch.int64,)
        )


def test_disjoint_fused_qkv_inner_slices_and_overlapping_rejection():
    T, H, D = 4, 8, 128
    qkv = torch.empty((T, H, 3 * D), dtype=torch.bfloat16)
    q = qkv[:, :, :D]
    k = qkv[:, :, D : 2 * D]
    v = qkv[:, :, 2 * D : 3 * D]
    assert not _impl._tensors_overlap(q, k)
    assert not _impl._tensors_overlap(k, q)
    assert not _impl._tensors_overlap(q, v)
    assert not _impl._tensors_overlap(v, q)
    assert not _impl._tensors_overlap(k, v)
    assert not _impl._tensors_overlap(v, k)

    # T == 1 decode slice inside [1, H, 3*D] buffer is also disjoint in both orders.
    qkv_t1 = torch.empty((1, H, 3 * D), dtype=torch.bfloat16)
    assert not _impl._tensors_overlap(qkv_t1[:, :, :D], qkv_t1[:, :, D : 2 * D])
    assert not _impl._tensors_overlap(qkv_t1[:, :, D : 2 * D], qkv_t1[:, :, :D])

    # GQA slice with fewer KV heads inside the same [T, H, 3*D] buffer is also disjoint.
    k_gqa = qkv[:, :2, D : 2 * D]
    v_gqa = qkv[:, :2, 2 * D : 3 * D]
    assert not _impl._tensors_overlap(q, k_gqa)
    assert not _impl._tensors_overlap(q, v_gqa)
    assert not _impl._tensors_overlap(k_gqa, v_gqa)

    # Partial overlap in the last dimension must still be rejected.
    overlap_inner = qkv[:, :, D // 2 : D // 2 + D]
    assert _impl._tensors_overlap(q, overlap_inner)
    assert _impl._tensors_overlap(k, overlap_inner)

    # Cross-head shifted slices share head lanes and must still be rejected.
    shifted_a = qkv[:, :-1, :D]
    shifted_b = qkv[:, 1:, :D]
    assert _impl._tensors_overlap(shifted_a, shifted_b)


def test_materialize_scopes_cuda_device_and_rejects_missing_ordinal_and_cpu(
    monkeypatch,
):
    with pytest.raises(ValueError, match="CUDA device required"):
        frk.plan(
            frk.Caps(
                device="cpu",
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=128,
                rope_dim=64,
                page_size=64,
            )
        )

    target_device = torch.device("cuda", 2)
    active_devices: list[torch.device] = []
    events: list[tuple[str, torch.device | None, object]] = []

    @contextmanager
    def _fake_cuda_device(dev):
        active_devices.append(torch.device(dev))
        try:
            yield
        finally:
            active_devices.pop()

    def _current():
        return active_devices[-1] if active_devices else None

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(
        _preparation,
        "compile_kernel",
        lambda payload, ordinal: (
            events.append(("compile", _current(), ordinal)) or "fake-program"
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "load_programs",
        lambda prog: events.append(("load", _current(), prog)) or prog,
    )
    monkeypatch.setattr(
        _preparation,
        "attach_programs",
        lambda state, prog: state,
    )

    plan = frk.plan(
        frk.Caps(
            device=target_device,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=64,
            page_size=64,
        )
    )
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        plan._materialize(SimpleNamespace(), SimpleNamespace(ordinal=None))
    for bad_ordinal in (-1, True, 0, 256):
        with pytest.raises(ValueError, match="CUDA ordinal"):
            plan._materialize(SimpleNamespace(), SimpleNamespace(ordinal=bad_ordinal))
    assert events == []

    state = plan._materialize(SimpleNamespace(), SimpleNamespace(ordinal=2))
    assert state.device == target_device
    assert events == [
        ("compile", target_device, 2),
        ("load", target_device, "fake-program"),
    ]

    # 0-D tensor raises ValueError (not IndexError) and bool scalars raise TypeError.
    zero_d = torch.empty((), dtype=torch.bfloat16)
    dummy_ops = _make_fake_operands(1, device="meta")
    with pytest.raises(ValueError, match="rank-3"):
        state.run(
            query=zero_d,
            key=dummy_ops[1],
            value=dummy_ops[2],
            q_out=dummy_ops[3],
            k_cache=dummy_ops[4],
            k_scales=dummy_ops[5],
            v_cache=dummy_ops[6],
            v_scales=dummy_ops[7],
            slot_mapping=dummy_ops[8],
            positions=dummy_ops[9],
            inv_freq=dummy_ops[10],
            q_norm_weight=dummy_ops[11],
            k_norm_weight=dummy_ops[12],
        )
    with pytest.raises(TypeError, match="bool"):
        state.run(
            query=dummy_ops[0],
            key=dummy_ops[1],
            value=dummy_ops[2],
            q_out=dummy_ops[3],
            k_cache=dummy_ops[4],
            k_scales=dummy_ops[5],
            v_cache=dummy_ops[6],
            v_scales=dummy_ops[7],
            slot_mapping=dummy_ops[8],
            positions=dummy_ops[9],
            inv_freq=dummy_ops[10],
            q_norm_weight=dummy_ops[11],
            k_norm_weight=dummy_ops[12],
            eps=True,
        )


def test_autograd_contract_rejects_grad_enabled_and_mutable_grad_outputs():
    ops = _make_fake_operands(2, device="meta")
    q_norm_param = torch.nn.Parameter(ops[11].clone())
    k_norm_param = torch.nn.Parameter(ops[12].clone())
    tensors = {
        "query": ops[0],
        "key": ops[1],
        "value": ops[2],
        "q_out": ops[3],
        "k_cache": ops[4],
        "k_scales": ops[5],
        "v_cache": ops[6],
        "v_scales": ops[7],
        "slot_mapping": ops[8],
        "positions": ops[9],
        "inv_freq": ops[10],
        "q_norm_weight": q_norm_param,
        "k_norm_weight": k_norm_param,
    }
    # Under grad mode, read-only nn.Parameter norm weights must fail closed.
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="inference-only"):
            _impl._check_autograd_contract(tensors)

    # Under no_grad, read-only nn.Parameter weights are allowed.
    with torch.no_grad():
        _impl._check_autograd_contract(tensors)

    # Even under no_grad, mutable outputs requiring grad must fail closed.
    mutable_grad = dict(tensors)
    mutable_grad["q_out"] = ops[3].clone().requires_grad_(True)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="cannot mutate q_out"):
            _impl._check_autograd_contract(mutable_grad)


def test_fake_op_validates_cuda_meta_and_symint():
    # Explicitly import op registration so this test runs standalone in a fresh process.
    import b12x.attention.fused_rope_nvfp4_kv._ops as _frk_ops
    from b12x.preparation.types import MemoryRequirements, Plan

    del _frk_ops

    plan_bf16 = frk.plan(
        frk.Caps(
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
    plan_fp32 = frk.plan(
        frk.Caps(
            device="cuda:0",
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=64,
            page_size=64,
            has_qk_norm=True,
            norm_weight_bf16=False,
        )
    )
    plan_no_norm = frk.plan(
        frk.Caps(
            device="cuda:0",
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=64,
            page_size=64,
            has_qk_norm=False,
        )
    )

    # 1. Direct Meta dispatch with real unprepared plans (never triggers lazy preparation).
    meta_ops = _make_fake_operands(
        4, norm_dtype=torch.float32, scale_dtype=torch.float8_e4m3fn, device="meta"
    )
    assert (
        torch.ops.b12x.fused_rope_nvfp4_kv_write(plan_fp32.handle, *meta_ops, 1e-6, 1.0)
        is None
    )
    assert plan_fp32._prepared is None

    meta_no_norm = _make_fake_operands(4, with_norm=False, device="meta")
    assert (
        torch.ops.b12x.fused_rope_nvfp4_kv_write(
            plan_no_norm.handle, *meta_no_norm, 1e-6, 1.0
        )
        is None
    )
    assert plan_no_norm._prepared is None

    # Unknown handle, wrong-component plan, and closed plan fail closed.
    with pytest.raises(RuntimeError, match="does not name a live plan"):
        torch.ops.b12x.fused_rope_nvfp4_kv_write(0, *meta_ops, 1e-6, 1.0)

    foreign_plan = Plan(
        contract=SimpleNamespace(component_id="attention.foreign_dummy"),
        query={},
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: None,
    )
    with pytest.raises(ValueError, match="attention.fused_rope_nvfp4_kv Plan"):
        torch.ops.b12x.fused_rope_nvfp4_kv_write(
            foreign_plan.handle, *meta_ops, 1e-6, 1.0
        )

    closed_plan = frk.plan(
        frk.Caps(
            device="cuda:0",
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=64,
            page_size=64,
            has_qk_norm=True,
            norm_weight_bf16=False,
        )
    )
    object.__setattr__(closed_plan, "_prepared", SimpleNamespace(closed=True))
    with pytest.raises(RuntimeError, match="plan has been closed"):
        torch.ops.b12x.fused_rope_nvfp4_kv_write(
            closed_plan.handle, *meta_ops, 1e-6, 1.0
        )

    # Plan/operand mismatches (norm mode, norm dtype, head count) fail.
    with pytest.raises(ValueError, match="prepared has_qk_norm"):
        torch.ops.b12x.fused_rope_nvfp4_kv_write(
            plan_bf16.handle, *meta_no_norm, 1e-6, 1.0
        )
    with pytest.raises(ValueError, match="must have dtype"):
        torch.ops.b12x.fused_rope_nvfp4_kv_write(plan_bf16.handle, *meta_ops, 1e-6, 1.0)

    # Half-supplied norm weights fail.
    bad_norm = list(meta_ops)
    bad_norm[-1] = None
    with pytest.raises(ValueError, match="both be provided or both be None"):
        torch.ops.b12x.fused_rope_nvfp4_kv_write(plan_fp32.handle, *bad_norm, 1e-6, 1.0)

    # Bool scalars fail on api.run and direct scalar validation.
    with pytest.raises(TypeError, match="bool"):
        _impl._validate_scalar_params(True, 1.0)
    with pytest.raises(TypeError, match="bool"):
        frk.run(
            plan_fp32,
            query=meta_ops[0],
            key=meta_ops[1],
            value=meta_ops[2],
            q_out=meta_ops[3],
            k_cache=meta_ops[4],
            k_scales=meta_ops[5],
            v_cache=meta_ops[6],
            v_scales=meta_ops[7],
            slot_mapping=meta_ops[8],
            positions=meta_ops[9],
            inv_freq=meta_ops[10],
            q_norm_weight=meta_ops[11],
            k_norm_weight=meta_ops[12],
            eps=True,
        )

    # Grad-enabled frk.run fails closed BEFORE custom_op autograd dispatch.
    with FakeTensorMode():
        grad_ops = _make_fake_operands(4, device="cuda:0")
        q_param_fake = torch.nn.Parameter(grad_ops[11].clone())
        k_param_fake = torch.nn.Parameter(grad_ops[12].clone())
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                frk.run(
                    plan_bf16,
                    query=grad_ops[0],
                    key=grad_ops[1],
                    value=grad_ops[2],
                    q_out=grad_ops[3],
                    k_cache=grad_ops[4],
                    k_scales=grad_ops[5],
                    v_cache=grad_ops[6],
                    v_scales=grad_ops[7],
                    slot_mapping=grad_ops[8],
                    positions=grad_ops[9],
                    inv_freq=grad_ops[10],
                    q_norm_weight=q_param_fake,
                    k_norm_weight=k_param_fake,
                    eps=1e-6,
                    mscale=1.0,
                )
        with torch.no_grad():
            assert (
                frk.run(
                    plan_bf16,
                    query=grad_ops[0],
                    key=grad_ops[1],
                    value=grad_ops[2],
                    q_out=grad_ops[3],
                    k_cache=grad_ops[4],
                    k_scales=grad_ops[5],
                    v_cache=grad_ops[6],
                    v_scales=grad_ops[7],
                    slot_mapping=grad_ops[8],
                    positions=grad_ops[9],
                    inv_freq=grad_ops[10],
                    q_norm_weight=q_param_fake,
                    k_norm_weight=k_param_fake,
                    eps=1e-6,
                    mscale=1.0,
                )
                is None
            )

    # 2. Concrete CUDA FakeTensor validation.
    with FakeTensorMode():
        cuda_ops = _make_fake_operands(4, device="cuda:0")
        assert (
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                plan_bf16.handle, *cuda_ops, 1e-6, 1.0
            )
            is None
        )
        assert plan_bf16._prepared is None

        # Wrong CUDA device vs plan fails.
        cuda1_ops = _make_fake_operands(4, device="cuda:1")
        with pytest.raises(ValueError, match="planned device"):
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                plan_bf16.handle, *cuda1_ops, 1e-6, 1.0
            )

        # Non-finite eps fails.
        with pytest.raises(ValueError, match="eps must be finite"):
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                plan_bf16.handle, *cuda_ops, float("nan"), 1.0
            )

        # Mixed CUDA and Meta device fails.
        mixed = list(cuda_ops)
        mixed[3] = torch.empty_like(cuda_ops[3], device="meta")
        with pytest.raises(ValueError, match="must be on"):
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                plan_bf16.handle, *mixed, 1e-6, 1.0
            )

        # Wrong scale shape fails.
        bad_scales = list(cuda_ops)
        bad_scales[5] = torch.empty((4, 64, 2, 4), dtype=torch.uint8, device="cuda:0")
        with pytest.raises(ValueError, match="KV cache/scale shapes"):
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                plan_bf16.handle, *bad_scales, 1e-6, 1.0
            )

        # Wrong head count vs plan fails.
        wrong_heads = _make_fake_operands(4, num_q_heads=4, device="cuda:0")
        with pytest.raises(ValueError, match="differ from plan"):
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                plan_bf16.handle, *wrong_heads, 1e-6, 1.0
            )

    # 3. Symbolic token/page dims (torch.SymInt) and symbolic scalars (torch.SymFloat) pass fake tracing.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_t = shape_env.create_symintnode(
            shape_env.create_symbol(4, source=ConstantSource("frk_t")), hint=4
        )
        sym_p = shape_env.create_symintnode(
            shape_env.create_symbol(8, source=ConstantSource("frk_pages")), hint=8
        )
        sym_eps = shape_env.create_symfloatnode(
            shape_env.create_symbol(1e-6, source=ConstantSource("frk_eps")), hint=1e-6
        )
        sym_mscale = shape_env.create_symfloatnode(
            shape_env.create_symbol(1.0, source=ConstantSource("frk_mscale")), hint=1.0
        )
        assert isinstance(sym_t, torch.SymInt) and isinstance(sym_p, torch.SymInt)
        assert isinstance(sym_eps, torch.SymFloat) and isinstance(
            sym_mscale, torch.SymFloat
        )
        sym_ops = _make_fake_operands(sym_t, num_pages=sym_p, device="cuda:0")
        assert (
            frk.run(
                plan_bf16,
                query=sym_ops[0],
                key=sym_ops[1],
                value=sym_ops[2],
                q_out=sym_ops[3],
                k_cache=sym_ops[4],
                k_scales=sym_ops[5],
                v_cache=sym_ops[6],
                v_scales=sym_ops[7],
                slot_mapping=sym_ops[8],
                positions=sym_ops[9],
                inv_freq=sym_ops[10],
                q_norm_weight=sym_ops[11],
                k_norm_weight=sym_ops[12],
                eps=sym_eps,
                mscale=sym_mscale,
            )
            is None
        )
        assert plan_bf16._prepared is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_b1_non_unit_stride_nn_parameter_and_fused_qkv_slices_on_cuda():
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261401)

    num_q_heads, num_kv_heads, head_dim, rope_dim, page_size, num_pages = (
        8,
        8,
        128,
        64,
        64,
        4,
    )
    inv_freq, _ = frk.make_rope_inv_freq(rope_dim, device=device)

    # 1. B=1 decode with non-unit-stride (1,) positions/slot_mapping AND nn.Parameter weights
    #    inside torch.no_grad() on BOTH direct and prepared paths.
    qkv = (
        torch.randn((1, num_q_heads, 3 * head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    q = qkv[:, :, :head_dim]
    k = qkv[:, :, head_dim : 2 * head_dim]
    v = qkv[:, :, 2 * head_dim : 3 * head_dim]

    pos_2d = torch.tensor([[3, 5, 7, 11]], dtype=torch.int64, device=device)
    slot_2d = torch.tensor([[0, 1, 2, 19]], dtype=torch.int64, device=device)
    positions = pos_2d[:, -1].contiguous()
    slot_mapping = slot_2d[:, -1].contiguous()
    assert positions.shape == (1,) and positions.stride() == (4,)
    assert slot_mapping.shape == (1,) and slot_mapping.stride() == (4,)

    q_norm_param = torch.nn.Parameter(
        torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
    )
    k_norm_param = torch.nn.Parameter(
        torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
    )
    assert q_norm_param.requires_grad and k_norm_param.requires_grad

    ref_q_out = torch.empty_like(q)
    ref_kc = torch.zeros(
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device=device,
    )
    ref_ks = torch.zeros(
        (num_pages, page_size, num_kv_heads, head_dim // 16),
        dtype=torch.uint8,
        device=device,
    )
    ref_vc = torch.zeros_like(ref_kc)
    ref_vs = torch.zeros_like(ref_ks)
    frk.fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=q.detach().clone(),
        key=k.detach().clone(),
        value=v.detach().clone(),
        q_out=ref_q_out,
        k_cache=ref_kc,
        k_scales=ref_ks,
        v_cache=ref_vc,
        v_scales=ref_vs,
        slot_mapping=slot_mapping.clone(),
        positions=positions.clone(),
        inv_freq=inv_freq,
        q_norm_weight=q_norm_param.detach(),
        k_norm_weight=k_norm_param.detach(),
        eps=1e-6,
        mscale=1.0,
    )

    # 1a. Direct path rejects grad-enabled calls with nn.Parameter weights, then succeeds
    #     under torch.no_grad() with in-place q_out == q inside fused [1, H, 3*D] QKV buffer.
    qkv_direct = qkv.clone()
    q_d = qkv_direct[:, :, :head_dim]
    k_d = qkv_direct[:, :, head_dim : 2 * head_dim]
    v_d = qkv_direct[:, :, 2 * head_dim : 3 * head_dim]
    kc_d = torch.zeros_like(ref_kc)
    ks_d = torch.zeros_like(ref_ks)
    vc_d = torch.zeros_like(ref_vc)
    vs_d = torch.zeros_like(ref_vs)
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="inference-only"):
            frk.fused_qk_norm_rope_nvfp4_kv_write(
                query=q_d,
                key=k_d,
                value=v_d,
                q_out=q_d,
                k_cache=kc_d,
                k_scales=ks_d,
                v_cache=vc_d,
                v_scales=vs_d,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=q_norm_param,
                k_norm_weight=k_norm_param,
                eps=1e-6,
                mscale=1.0,
            )
    with torch.no_grad():
        frk.fused_qk_norm_rope_nvfp4_kv_write(
            query=q_d,
            key=k_d,
            value=v_d,
            q_out=q_d,
            k_cache=kc_d,
            k_scales=ks_d,
            v_cache=vc_d,
            v_scales=vs_d,
            slot_mapping=slot_mapping,
            positions=positions,
            inv_freq=inv_freq,
            q_norm_weight=q_norm_param,
            k_norm_weight=k_norm_param,
            eps=1e-6,
            mscale=1.0,
        )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(q_d, ref_q_out, atol=2e-2, rtol=2e-2)
    assert torch.equal(kc_d, ref_kc)
    assert torch.equal(ks_d, ref_ks)
    assert torch.equal(vc_d, ref_vc)
    assert torch.equal(vs_d, ref_vs)

    # 1b. Prepared path (with nn.Parameter weights & B=1 non-unit stride) and
    #     torch.compile(fullgraph=True) with dynamic token count (T=2 then T=3).
    caps = frk.Caps(
        device=device,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        page_size=page_size,
        has_qk_norm=True,
        norm_weight_bf16=True,
    )
    plan = frk.plan(caps)
    qkv_prep = qkv.clone()
    q_p = qkv_prep[:, :, :head_dim]
    k_p = qkv_prep[:, :, head_dim : 2 * head_dim]
    v_p = qkv_prep[:, :, 2 * head_dim : 3 * head_dim]
    kc_p = torch.zeros_like(ref_kc)
    ks_p = torch.zeros_like(ref_ks)
    vc_p = torch.zeros_like(ref_vc)
    vs_p = torch.zeros_like(ref_vs)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="frk-contracts",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            query=q_p,
                            key=k_p,
                            value=v_p,
                            q_out=q_p,
                            k_cache=kc_p,
                            k_scales=ks_p,
                            v_cache=vc_p,
                            v_scales=vs_p,
                            slot_mapping=slot_mapping,
                            positions=positions,
                            inv_freq=inv_freq,
                            q_norm_weight=q_norm_param,
                            k_norm_weight=k_norm_param,
                            eps=1e-6,
                            mscale=1.0,
                        )
                    ),
                ),
            )
        )
        session.freeze()

        qkv_prep.copy_(qkv)
        kc_p.zero_()
        ks_p.zero_()
        vc_p.zero_()
        vs_p.zero_()
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                frk.run(
                    plan,
                    query=q_p,
                    key=k_p,
                    value=v_p,
                    q_out=q_p,
                    k_cache=kc_p,
                    k_scales=ks_p,
                    v_cache=vc_p,
                    v_scales=vs_p,
                    slot_mapping=slot_mapping,
                    positions=positions,
                    inv_freq=inv_freq,
                    q_norm_weight=q_norm_param,
                    k_norm_weight=k_norm_param,
                    eps=1e-6,
                    mscale=1.0,
                )
        with torch.no_grad():
            frk.run(
                plan,
                query=q_p,
                key=k_p,
                value=v_p,
                q_out=q_p,
                k_cache=kc_p,
                k_scales=ks_p,
                v_cache=vc_p,
                v_scales=vs_p,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=q_norm_param,
                k_norm_weight=k_norm_param,
                eps=1e-6,
                mscale=1.0,
            )
        torch.cuda.synchronize(device)
        assert torch.equal(q_p, q_d)
        assert torch.equal(kc_p, kc_d)
        assert torch.equal(ks_p, ks_d)
        assert torch.equal(vc_p, vc_d)
        assert torch.equal(vs_p, vs_d)

        # Trace through torch.compile(fullgraph=True) with a genuinely symbolic token dim (T=2 -> T=3).
        def _run_compiled_batch(compiled_fn, batch_tokens: int):
            q_c = (
                torch.randn(
                    (batch_tokens, num_q_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.5
            )
            k_c = (
                torch.randn(
                    (batch_tokens, num_kv_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.5
            )
            v_c = (
                torch.randn(
                    (batch_tokens, num_kv_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.5
            )
            q_out_c = torch.empty_like(q_c)
            kc_c = torch.zeros_like(ref_kc)
            ks_c = torch.zeros_like(ref_ks)
            vc_c = torch.zeros_like(ref_vc)
            vs_c = torch.zeros_like(ref_vs)
            pos_c = torch.arange(
                10, 10 + batch_tokens, dtype=torch.int64, device=device
            )
            slot_c = torch.arange(
                20, 20 + batch_tokens, dtype=torch.int64, device=device
            )
            for t in (q_c, k_c, v_c, q_out_c, pos_c, slot_c):
                torch._dynamo.mark_dynamic(t, 0)
            with torch.no_grad():
                compiled_fn(
                    q_c, k_c, v_c, q_out_c, kc_c, ks_c, vc_c, vs_c, slot_c, pos_c
                )
            torch.cuda.synchronize(device)
            q_ref = torch.empty_like(q_c)
            kc_ref = torch.zeros_like(ref_kc)
            ks_ref = torch.zeros_like(ref_ks)
            vc_ref = torch.zeros_like(ref_vc)
            vs_ref = torch.zeros_like(ref_vs)
            frk.fused_qk_norm_rope_nvfp4_kv_write_reference(
                query=q_c,
                key=k_c,
                value=v_c,
                q_out=q_ref,
                k_cache=kc_ref,
                k_scales=ks_ref,
                v_cache=vc_ref,
                v_scales=vs_ref,
                slot_mapping=slot_c,
                positions=pos_c,
                inv_freq=inv_freq,
                q_norm_weight=q_norm_param.detach(),
                k_norm_weight=k_norm_param.detach(),
                eps=1e-6,
                mscale=1.0,
            )
            torch.testing.assert_close(q_out_c, q_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(kc_c, kc_ref)
            assert torch.equal(ks_c, ks_ref)
            assert torch.equal(vc_c, vc_ref)
            assert torch.equal(vs_c, vs_ref)

        def _compiled_call(qi, ki, vi, qo, kc, ks, vc, vs, sm, po):
            frk.run(
                plan,
                query=qi,
                key=ki,
                value=vi,
                q_out=qo,
                k_cache=kc,
                k_scales=ks,
                v_cache=vc,
                v_scales=vs,
                slot_mapping=sm,
                positions=po,
                inv_freq=inv_freq,
                q_norm_weight=q_norm_param,
                k_norm_weight=k_norm_param,
                eps=1e-6,
                mscale=1.0,
            )
            return qo

        compiled = torch.compile(_compiled_call, fullgraph=True)
        _run_compiled_batch(compiled, 2)
        _run_compiled_batch(compiled, 3)
