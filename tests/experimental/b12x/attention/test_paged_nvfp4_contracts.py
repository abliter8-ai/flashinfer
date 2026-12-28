"""Contract, aliasing, device, scratch, and live SM120 tests for b12x.attention.paged_nvfp4."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged_nvfp4
from b12x.attention.paged_nvfp4 import _preparation as nvfp4_prep
from b12x.attention.paged_nvfp4 import _tuning as nvfp4_tuning
from b12x.attention.paged_nvfp4 import api as nvfp4_api
from b12x.preparation import Plan, PreparationSession, PreparedCall
from b12x.preparation.device import DetectedDevice
from b12x.preparation.types import DeviceIdentity, Selection, _Prepared


def _base_caps(**overrides):
    kwargs = dict(
        device="cuda:0",
        kv_format="nvfp4_4o6k",
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=2,
        max_q_per_req=16,
        window_left=-1,
        causal=True,
        has_sinks=False,
        sink_layout="head",
        has_factored_relative_bias=False,
        msa_block_sparse=False,
        caller_owned_placeholders=False,
    )
    kwargs.update(overrides)
    return nvfp4_api.Caps(**kwargs)


def _make_detected(ordinal: int = 0) -> DetectedDevice:
    return DetectedDevice(
        ordinal=ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=170,
            product_name="test-sm120",
        ),
    )


def _install_cpu_state(
    plan: Plan,
    *,
    config: nvfp4_tuning.PagedNVFP4Config | None = None,
    closed: bool = False,
) -> nvfp4_prep.PreparedPagedNVFP4:
    query = plan.query
    cfg = nvfp4_tuning.default_config(query, None) if config is None else config
    dev = torch.device("cpu")
    s_shape = (
        (1, query.num_q_heads) if query.sink_layout == "row" else (query.num_q_heads,)
    )
    d_sinks = (
        torch.zeros(s_shape, dtype=torch.float32, device=dev)
        if (not query.has_sinks and not query.caller_owned_placeholders)
        else None
    )
    d_rel = (
        torch.zeros((1, nvfp4_prep.REL_RANK), dtype=torch.bfloat16, device=dev)
        if (
            not query.has_factored_relative_bias and not query.caller_owned_placeholders
        )
        else None
    )
    state = nvfp4_prep.PreparedPagedNVFP4(
        query=query,
        config=cfg,
        device=dev,
        programs={"forward": object(), "merge": object(), "msa_union": object()},
        dummy_sinks=d_sinks,
        dummy_rel_proj=d_rel,
    )
    prepared = _Prepared(
        selection=Selection(
            component_id="attention.paged_nvfp4",
            query=query,
            config=cfg,
            source="default",
        ),
        device=_make_detected(0),
        state=state,
        programs=(),
        retained=None,
        owners=(),
        closers=(),
        closed=closed,
    )
    object.__setattr__(plan, "_prepared", prepared)
    return state


def _make_cpu_operands(
    query: nvfp4_tuning.PagedNVFP4Query,
    *,
    batch: int = 2,
    total_q: int = 4,
    pages: int = 2,
):
    dev = torch.device("cpu")
    return dict(
        q=torch.zeros(
            (total_q, query.num_q_heads, query.head_dim_qk),
            dtype=torch.bfloat16,
            device=dev,
        ),
        k_cache=torch.zeros(
            (pages, query.page_size, query.num_kv_heads, query.head_dim_qk // 2),
            dtype=torch.uint8,
            device=dev,
        ),
        k_scales=torch.zeros(
            (pages, query.page_size, query.num_kv_heads, query.head_dim_qk // 16),
            dtype=torch.float8_e4m3fn,
            device=dev,
        ),
        v_cache=torch.zeros(
            (pages, query.page_size, query.num_kv_heads, query.head_dim_vo // 2),
            dtype=torch.uint8,
            device=dev,
        ),
        v_scales=torch.zeros(
            (pages, query.page_size, query.num_kv_heads, query.head_dim_vo // 16),
            dtype=torch.uint8,
            device=dev,
        ),
        output=torch.zeros(
            (total_q, query.num_q_heads, query.head_dim_vo),
            dtype=torch.bfloat16,
            device=dev,
        ),
        page_table=torch.zeros((batch, 2), dtype=torch.int32, device=dev),
        cache_seqlens=torch.full((batch,), 4, dtype=torch.int32, device=dev),
        cu_seqlens_q=torch.tensor(
            [0, total_q // 2, total_q] if batch == 2 else [0, total_q],
            dtype=torch.int32,
            device=dev,
        ),
    )


def _unaligned_cpu_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, align: int
) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    numel = 1
    for d in shape:
        numel *= d
    nbytes = numel * elem
    raw = bytearray(nbytes + align * 2)
    mv = memoryview(raw)
    base_ptr = torch.frombuffer(mv, dtype=torch.uint8).data_ptr()
    # Pick a shift divisible by elem (so frombuffer succeeds) but not by align.
    shift = elem
    while (base_ptr + shift) % align == 0:
        shift += elem
    tensor = torch.frombuffer(mv[shift : shift + nbytes], dtype=dtype).view(shape)
    assert tensor.data_ptr() % align != 0
    assert tensor.is_contiguous()
    return tensor


def test_supports_and_tuning_reject_lossy_coercions_and_int32_overflow():
    base = dict(
        kv_format="nvfp4_4o6k",
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
    )
    assert nvfp4_api.supports(**base) is True
    assert nvfp4_api.supports(**{**base, "num_q_heads": True}) is False
    assert nvfp4_api.supports(**{**base, "page_size": 64.9}) is False
    assert nvfp4_api.supports(**{**base, "page_size": float("inf")}) is False
    assert nvfp4_api.supports(**{**base, "causal": "false"}) is False
    assert nvfp4_api.supports(**{**base, "has_sinks": "false"}) is False
    assert nvfp4_api.supports(**{**base, "max_q_per_req": 2**31}) is False
    assert nvfp4_api.supports(**{**base, "max_q_per_req": 2**31 - 1}) is False
    assert (
        nvfp4_api.supports(**{**base, "num_q_heads": 65537, "num_kv_heads": 1}) is False
    )

    # Direct query int32 ABI and CUDA grid-dimension checks
    with pytest.raises(ValueError, match="CUDA grid.z"):
        nvfp4_tuning.validate_query(
            nvfp4_tuning.PagedNVFP4Query(
                kv_format="nvfp4_4o6k",
                num_q_heads=1,
                num_kv_heads=1,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=65536,
                max_q_per_req=1,
                window_left=-1,
                causal=True,
                has_sinks=False,
            )
        )
    with pytest.raises(ValueError, match="CUDA grid.y"):
        nvfp4_tuning.validate_query(
            nvfp4_tuning.PagedNVFP4Query(
                kv_format="nvfp4_4o6k",
                num_q_heads=65537,
                num_kv_heads=1,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=1,
                max_q_per_req=1,
                window_left=-1,
                causal=True,
                has_sinks=False,
            )
        )
    high_q_query = nvfp4_tuning.PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=80_000,
        num_kv_heads=10_000,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=1,
        window_left=-1,
        causal=True,
        has_sinks=False,
    )
    nvfp4_tuning.validate_query(high_q_query)
    assert nvfp4_tuning.resolve_split_kv_config(high_q_query, sm_count=170) == (
        False,
        0,
        0,
    )
    with pytest.raises(ValueError, match="CUDA grid.y"):
        nvfp4_tuning.validate_config(
            high_q_query,
            nvfp4_tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=True,
                work_slots=1,
                partial_rows_capacity=1,
            ),
        )
    with pytest.raises(ValueError, match="int32"):
        nvfp4_tuning.validate_query(
            nvfp4_tuning.PagedNVFP4Query(
                kv_format="nvfp4_4o6k",
                num_q_heads=8,
                num_kv_heads=2,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=2**31 - 1,
                max_q_per_req=1,
                window_left=-1,
                causal=True,
                has_sinks=False,
            )
        )
    with pytest.raises(ValueError, match="int32"):
        nvfp4_tuning.validate_query(
            nvfp4_tuning.PagedNVFP4Query(
                kv_format="nvfp4_4o6k",
                num_q_heads=8,
                num_kv_heads=2,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=100_000,
                max_q_per_req=100_000,
                window_left=-1,
                causal=True,
                has_sinks=False,
            )
        )

    # Config strict typing, int32 upper bounds, and decode_config field checks
    q = nvfp4_api.plan(_base_caps()).query
    with pytest.raises(TypeError, match="num_stages"):
        nvfp4_tuning.validate_config(
            q,
            nvfp4_tuning.PagedNVFP4Config(stage_rows=32, num_stages=4.0),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="split_kv"):
        nvfp4_tuning.validate_config(
            q,
            nvfp4_tuning.PagedNVFP4Config(stage_rows=32, num_stages=4, split_kv=1),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="int32"):
        nvfp4_tuning.validate_config(
            q,
            nvfp4_tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=True,
                work_slots=2**31,
                partial_rows_capacity=64,
            ),
        )
    with pytest.raises(ValueError, match="int32"):
        nvfp4_tuning.validate_config(
            q,
            nvfp4_tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=True,
                work_slots=64,
                partial_rows_capacity=2**31,
            ),
        )
    with pytest.raises(ValueError, match="config fields"):
        nvfp4_tuning.TUNING.decode_config({"stage_rows": 32, "extra": 1})


def test_is_supported_and_plan_device_validation(monkeypatch):
    for bad in (
        True,
        False,
        -1,
        128,
        256,
        2**100,
        "cpu",
        torch.device("cpu"),
        "cuda:-1",
        "cuda:01",
        "cuda:+0",
        "cuda:128",
        "cuda:256",
        "not_a_device",
        object(),
    ):
        assert nvfp4_api.is_supported(bad) is False

    seen: list[object] = []

    def fake_default(dev=None, *, requires=()):
        seen.append((dev, requires))
        return True

    monkeypatch.setattr(nvfp4_api, "default_is_supported", fake_default)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert nvfp4_api.is_supported("cuda:0") is False
    assert nvfp4_api.is_supported(None) is True
    assert seen == [(None, nvfp4_api.META.requires)]

    seen.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert nvfp4_api.is_supported(2) is False
    assert nvfp4_api.is_supported("cuda:2") is False
    assert nvfp4_api.is_supported(1) is True
    assert nvfp4_api.is_supported("cuda:0") is True
    assert seen == [
        (torch.device("cuda", 1), nvfp4_api.META.requires),
        (torch.device("cuda", 0), nvfp4_api.META.requires),
    ]

    # make_plan rejects invalid devices and lossy Caps fields
    with pytest.raises(TypeError, match="Caps"):
        nvfp4_api.plan("not_caps")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invocation"):
        nvfp4_api.plan(_base_caps(), invocation={"x": 1})
    with pytest.raises(TypeError, match="CUDA torch.device"):
        nvfp4_api.plan(_base_caps(device=True))
    with pytest.raises(ValueError, match="requires CUDA"):
        nvfp4_api.plan(_base_caps(device="cpu"))
    with pytest.raises(ValueError, match="valid CUDA device"):
        nvfp4_api.plan(_base_caps(device="cuda:01"))
    with pytest.raises(ValueError, match="out of range"):
        nvfp4_api.plan(_base_caps(device="cuda:256"))
    with pytest.raises(ValueError, match="out of range"):
        nvfp4_api.plan(_base_caps(device=2**100))
    with pytest.raises(TypeError, match="num_q_heads"):
        nvfp4_api.plan(_base_caps(num_q_heads=True))
    with pytest.raises(TypeError, match="causal"):
        nvfp4_api.plan(_base_caps(causal="false"))  # type: ignore[arg-type]


def test_materialize_and_compile_validate_ordinal_and_scope_cuda_device(monkeypatch):
    decl = nvfp4_api.plan(_base_caps(device="cuda:1"))
    cfg = nvfp4_tuning.default_config(decl.query, None)
    sel = Selection(
        component_id="attention.paged_nvfp4",
        query=decl.query,
        config=cfg,
        source="default",
    )

    events: list[tuple[str, object]] = []
    active: list[int] = []

    @contextmanager
    def fake_cuda_device(dev):
        idx = dev.index if isinstance(dev, torch.device) else dev
        active.append(idx)
        events.append(("enter", idx))
        try:
            yield
        finally:
            active.pop()
            events.append(("exit", idx))

    fake_programs = {"forward": object()}

    def fake_compile(q_pay, c_pay, ordinal):
        events.append(("compile", (ordinal, list(active))))
        return fake_programs

    def fake_load(programs):
        events.append(("load", (programs is fake_programs, list(active))))

    def fake_alloc(shape, dtype, device):
        events.append(("alloc", (device, list(active))))
        return torch.empty(shape, dtype=dtype, device="cpu")

    def fake_attach(state, *programs):
        events.append(("attach", list(active)))
        return state

    orig_compile = nvfp4_prep.compile_paged_nvfp4
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(nvfp4_prep, "compile_paged_nvfp4", fake_compile)
    monkeypatch.setattr(nvfp4_prep, "load_programs", fake_load)
    monkeypatch.setattr(nvfp4_prep, "allocate_constant", fake_alloc)
    monkeypatch.setattr(nvfp4_prep, "attach_programs", fake_attach)

    for bad_ord in (None, True, -1, 128, "1"):
        with pytest.raises(ValueError, match="ordinal"):
            decl._materialize(sel, SimpleNamespace(ordinal=bad_ord))
        with pytest.raises(ValueError, match="ordinal"):
            decl._memory_requirements(cfg, SimpleNamespace(ordinal=bad_ord))

    with pytest.raises(ValueError, match="does not match detected device"):
        decl._materialize(sel, SimpleNamespace(ordinal=0))
    with pytest.raises(ValueError, match="does not match detected device"):
        decl._memory_requirements(cfg, SimpleNamespace(ordinal=0))

    state = decl._materialize(sel, SimpleNamespace(ordinal=1))
    assert state.device == torch.device("cuda", 1)
    assert events == [
        ("enter", 1),
        ("compile", (1, [1])),
        ("load", (True, [1])),
        ("alloc", (torch.device("cuda", 1), [1])),
        ("alloc", (torch.device("cuda", 1), [1])),
        ("attach", [1]),
        ("exit", 1),
    ]

    # Direct compile_paged_nvfp4 rejects invalid ordinals
    orig_compile.cache_clear()
    for bad_ord in (None, True, -1, 128):
        with pytest.raises(ValueError, match="ordinal"):
            orig_compile(
                nvfp4_tuning.TUNING.encode_query(decl.query), cfg.to_dict(), bad_ord
            )
    orig_compile.cache_clear()


def test_bind_validates_tensor_eligibility_storage_internal_overlap_and_scale():
    decl = nvfp4_api.plan(_base_caps(device="cuda:0"))
    state = _install_cpu_state(decl)
    ops = _make_cpu_operands(decl.query)

    # Valid bind succeeds
    binding = state.bind(plan=decl, scratch=(), **ops)
    assert binding.output is ops["output"]

    # Non-tensor q rejected before q.device in public api.bind
    with pytest.raises(TypeError, match="torch.Tensor"):
        nvfp4_api.bind(decl, **{**ops, "q": "not_a_tensor"})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Plan"):
        nvfp4_api.bind("not_a_plan", **ops)  # type: ignore[arg-type]

    # Sparse, nested, neg, conj, requires_grad rejected (including float8 k_scales)
    with pytest.raises(ValueError, match="strided non-nested"):
        state.bind(plan=decl, scratch=(), **{**ops, "q": ops["q"].to_sparse()})
    with pytest.raises(ValueError, match="strided non-nested"):
        state.bind(
            plan=decl,
            scratch=(),
            **{
                **ops,
                "q": torch.nested.nested_tensor(
                    [torch.zeros((8, 128), dtype=torch.bfloat16)]
                ),
            },
        )
    with pytest.raises(ValueError, match="negated or conjugated"):
        state.bind(plan=decl, scratch=(), **{**ops, "q": torch._neg_view(ops["q"])})
    with pytest.raises(ValueError, match="negated or conjugated"):
        state.bind(
            plan=decl,
            scratch=(),
            **{**ops, "q": torch.conj(torch.zeros((4, 8, 128), dtype=torch.complex64))},
        )
    with pytest.raises(ValueError, match="must not require grad"):
        state.bind(
            plan=decl,
            scratch=(),
            **{**ops, "q": ops["q"].clone().requires_grad_(True)},
        )
    with pytest.raises(ValueError, match="must not require grad"):
        state.bind(
            plan=decl,
            scratch=(),
            **{**ops, "k_scales": ops["k_scales"].clone().requires_grad_(True)},
        )

    # Forward-mode AD dual tensors rejected even though requires_grad is False
    with torch.autograd.forward_ad.dual_level():
        dual_out = torch.autograd.forward_ad.make_dual(
            ops["output"].clone(), torch.ones_like(ops["output"])
        )
        assert not dual_out.requires_grad
        with pytest.raises(ValueError, match="forward-mode AD dual"):
            state.bind(plan=decl, scratch=(), **{**ops, "output": dual_out})
        dual_q = torch.autograd.forward_ad.make_dual(
            ops["q"].clone(), torch.ones_like(ops["q"])
        )
        with pytest.raises(ValueError, match="forward-mode AD dual"):
            state.bind(plan=decl, scratch=(), **{**ops, "q": dual_q})

    # Transposed k_scales (non-unit inner stride) raises ValueError before .view(uint8)
    bad_ks = torch.zeros((2, 128, 8, 2), dtype=torch.float8_e4m3fn).transpose(2, 3)
    with pytest.raises(ValueError, match="unit inner stride"):
        state.bind(plan=decl, scratch=(), **{**ops, "k_scales": bad_ks})

    # Misaligned pointer rejected
    misaligned_q = _unaligned_cpu_tensor((4, 8, 128), torch.bfloat16, 16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        state.bind(plan=decl, scratch=(), **{**ops, "q": misaligned_q})

    # Shrunken backing storage rejected
    shrunk_out = ops["output"].clone()
    shrunk_out.untyped_storage().resize_(0)
    with pytest.raises(ValueError, match="backing storage"):
        state.bind(plan=decl, scratch=(), **{**ops, "output": shrunk_out})

    # Self-overlapping mutable output rejected: expanded (0, 128, 1) and overlapping (128, 128, 1)
    expanded_out = torch.zeros((1, 8, 128), dtype=torch.bfloat16).expand(4, 8, 128)
    with pytest.raises(ValueError, match="zero stride"):
        state.bind(plan=decl, scratch=(), **{**ops, "output": expanded_out})

    backing = torch.zeros((4 * 128 + 8 * 128,), dtype=torch.bfloat16)
    overlap_out = backing.as_strided((4, 8, 128), (128, 128, 1))
    with pytest.raises(ValueError, match="self-overlapping"):
        state.bind(plan=decl, scratch=(), **{**ops, "output": overlap_out})

    # Valid padded, transposed, and coprime non-overlapping strided layouts are allowed
    padded = torch.zeros((4, 8, 136), dtype=torch.bfloat16)[:, :, :128]
    state.bind(plan=decl, scratch=(), **{**ops, "output": padded})
    transposed_outer = torch.zeros((8, 4, 128), dtype=torch.bfloat16).transpose(0, 1)
    state.bind(plan=decl, scratch=(), **{**ops, "output": transposed_outer})
    # (3, 8, 128) with strides (256, 384, 1): 2*t + 3*h is injective on [0,3) x [0,8)
    ops3 = _make_cpu_operands(decl.query, total_q=3)
    coprime_ok = torch.empty_strided((3, 8, 128), (256, 384, 1), dtype=torch.bfloat16)
    state.bind(plan=decl, scratch=(), **{**ops3, "output": coprime_ok})
    # (4, 8, 128) with strides (256, 384, 1): t=3,h=0 collides with t=0,h=2
    coprime_collide = torch.empty_strided(
        (4, 8, 128), (256, 384, 1), dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="self-overlapping"):
        state.bind(plan=decl, scratch=(), **{**ops, "output": coprime_collide})

    # Invalid softmax_scale rejected
    for bad_scale in (
        True,
        False,
        "0.1",
        float("nan"),
        float("inf"),
        float("-inf"),
        1e300,
    ):
        with pytest.raises((TypeError, ValueError)):
            state.bind(plan=decl, scratch=(), softmax_scale=bad_scale, **ops)  # type: ignore[arg-type]


def test_bind_aliasing_and_scratch_contracts():
    # Split-KV plan to exercise split_o & split_lse scratch contracts and aliasing
    decl = nvfp4_api.plan(_base_caps(device="cuda:0"))
    split_cfg = nvfp4_tuning.PagedNVFP4Config(
        stage_rows=32,
        num_stages=4,
        split_kv=True,
        work_slots=4,
        partial_rows_capacity=32,
    )
    state = _install_cpu_state(decl, config=split_cfg)
    ops = _make_cpu_operands(decl.query)
    specs = state.scratch_specs()
    assert len(specs) == 2
    assert all(s.alignment == 16 for s in specs)

    # Tensor passed as scratch container rejected cleanly
    with pytest.raises(TypeError, match="sequence of tensors"):
        state.bind(
            plan=decl,
            scratch=torch.zeros((2, 1024), dtype=torch.uint8),
            **ops,
        )

    # Scalar, complex, bool, non-contiguous, shrunken, and misaligned scratch rejected
    good_sc = [torch.empty(s.nbytes, dtype=torch.uint8) for s in specs]
    with pytest.raises(ValueError, match="non-scalar"):
        state.bind(
            plan=decl,
            scratch=(torch.tensor(0, dtype=torch.uint8), good_sc[1]),
            **ops,
        )
    with pytest.raises(ValueError, match="byte-reinterpretable"):
        state.bind(
            plan=decl,
            scratch=(
                torch.empty(specs[0].nbytes, dtype=torch.bool),
                good_sc[1],
            ),
            **ops,
        )
    with pytest.raises(ValueError, match="byte-reinterpretable"):
        state.bind(
            plan=decl,
            scratch=(
                torch.empty(specs[0].nbytes, dtype=torch.complex64),
                good_sc[1],
            ),
            **ops,
        )
    shrunk_sc = torch.empty(specs[0].nbytes, dtype=torch.uint8)
    shrunk_sc.untyped_storage().resize_(0)
    with pytest.raises(ValueError, match="backing storage"):
        state.bind(plan=decl, scratch=(shrunk_sc, good_sc[1]), **ops)
    misaligned_sc = _unaligned_cpu_tensor((specs[0].nbytes,), torch.uint8, 16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        state.bind(plan=decl, scratch=(misaligned_sc, good_sc[1]), **ops)

    # Both 1D uint8 and N-D spec.dtype scratch buffers are accepted (including contiguous singleton-stride views)
    typed_sc = [torch.empty(s.shape, dtype=s.dtype) for s in specs]
    state.bind(plan=decl, scratch=typed_sc, **ops)
    decl_1h = nvfp4_api.plan(
        _base_caps(num_q_heads=1, num_kv_heads=1, caller_owned_placeholders=True)
    )
    state_1h = _install_cpu_state(decl_1h, config=split_cfg)
    specs_1h = state_1h.scratch_specs()
    ops_1h = _make_cpu_operands(decl_1h.query)
    transposed_lse = torch.empty((1, specs_1h[1].shape[0]), dtype=torch.float32).T
    assert transposed_lse.is_contiguous() and transposed_lse.stride(-1) != 1
    strided_1elem_sinks = torch.empty(2, dtype=torch.float32)[::2]
    assert strided_1elem_sinks.is_contiguous() and strided_1elem_sinks.stride() == (2,)
    b_1h = state_1h.bind(
        plan=decl_1h,
        scratch=[
            torch.empty(specs_1h[0].shape, dtype=specs_1h[0].dtype),
            transposed_lse,
            strided_1elem_sinks,
            torch.empty(specs_1h[3].shape, dtype=specs_1h[3].dtype),
        ],
        **ops_1h,
    )
    assert b_1h.split_lse is not None and b_1h.split_lse.stride(-1) == 1
    assert b_1h.sinks.stride(-1) == 1
    state_1h._validate_binding(b_1h, check_plan_state=True)

    # Post-bind set_() to 4-byte-aligned (non-16-byte-aligned) caller-owned placeholder rejected at run()
    ph_sinks = torch.empty(specs_1h[2].shape, dtype=specs_1h[2].dtype)
    ph_rel = torch.empty(specs_1h[3].shape, dtype=specs_1h[3].dtype)
    b_ph = state_1h.bind(
        plan=decl_1h,
        scratch=[
            torch.empty(specs_1h[0].shape, dtype=specs_1h[0].dtype),
            torch.empty(specs_1h[1].shape, dtype=specs_1h[1].dtype),
            ph_sinks,
            ph_rel,
        ],
        **ops_1h,
    )
    ph_sinks.set_(_unaligned_cpu_tensor(specs_1h[2].shape, specs_1h[2].dtype, 16))
    with pytest.raises(ValueError, match="16-byte aligned"):
        state_1h.run(b_ph)

    ph_sinks2 = torch.empty(specs_1h[2].shape, dtype=specs_1h[2].dtype)
    ph_rel2 = torch.empty(specs_1h[3].shape, dtype=specs_1h[3].dtype)
    b_ph2 = state_1h.bind(
        plan=decl_1h,
        scratch=[
            torch.empty(specs_1h[0].shape, dtype=specs_1h[0].dtype),
            torch.empty(specs_1h[1].shape, dtype=specs_1h[1].dtype),
            ph_sinks2,
            ph_rel2,
        ],
        **ops_1h,
    )
    # Create a 4-byte-aligned but non-16-byte-aligned bfloat16 buffer (2-element offset = 4 bytes)
    rel_numel = int(torch.empty(specs_1h[3].shape, dtype=specs_1h[3].dtype).numel())
    rel_backing = torch.empty(rel_numel + 8, dtype=specs_1h[3].dtype)
    rel_off = next(
        off
        for off in range(1, 8)
        if (rel_backing[off:].data_ptr() % 4 == 0)
        and (rel_backing[off:].data_ptr() % 16 != 0)
    )
    ph_rel2.set_(rel_backing[rel_off : rel_off + rel_numel].view(specs_1h[3].shape))
    with pytest.raises(ValueError, match="16-byte aligned"):
        state_1h.run(b_ph2)

    # Disjoint slices from a single shared scratch pool are allowed
    pad0 = ((specs[0].nbytes + 15) // 16) * 16
    pool = torch.empty(pad0 + specs[1].nbytes, dtype=torch.uint8)
    state.bind(
        plan=decl,
        scratch=(pool[: specs[0].nbytes], pool[pad0 : pad0 + specs[1].nbytes]),
        **ops,
    )

    # Overlapping split_o / split_lse scratch rejected
    with pytest.raises(ValueError, match="overlap"):
        state.bind(
            plan=decl, scratch=(pool[: specs[0].nbytes], pool[: specs[1].nbytes]), **ops
        )

    # Output overlapping q rejected
    with pytest.raises(ValueError, match="overlap"):
        state.bind(plan=decl, scratch=good_sc, **{**ops, "output": ops["q"]})

    # Output overlapping split_o rejected
    split_o_as_out = (
        good_sc[0][: ops["output"].numel() * 2]
        .view(torch.bfloat16)
        .view(ops["output"].shape)
    )
    with pytest.raises(ValueError, match="overlap"):
        state.bind(plan=decl, scratch=good_sc, **{**ops, "output": split_o_as_out})

    # Disjoint interleaved Q and output views from one packed buffer are allowed
    packed = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    q_view = packed[:, :8, :]
    o_disjoint = packed[:, 8:, :]
    o_overlap = packed[:, 4:12, :]
    state.bind(plan=decl, scratch=good_sc, **{**ops, "q": q_view, "output": o_disjoint})
    with pytest.raises(ValueError, match="overlap"):
        state.bind(
            plan=decl, scratch=good_sc, **{**ops, "q": q_view, "output": o_overlap}
        )

    # Disjoint Q and output views with different outer periods (including padded D) are allowed
    ops2 = _make_cpu_operands(decl.query, total_q=2)
    arena = torch.empty((4, 2, 8, 128), dtype=torch.bfloat16)
    state.bind(
        plan=decl,
        scratch=good_sc,
        **{**ops2, "q": arena[::2, 0], "output": arena[:2, 1]},
    )
    arena_padded = torch.empty((4, 2, 8, 256), dtype=torch.bfloat16)
    state.bind(
        plan=decl,
        scratch=good_sc,
        **{
            **ops2,
            "q": arena_padded[::2, 0, :, :128],
            "output": arena_padded[:2, 1, :, :128],
        },
    )
    # Different-period views that actually collide on slab 0 are still rejected
    with pytest.raises(ValueError, match="overlap"):
        state.bind(
            plan=decl,
            scratch=good_sc,
            **{**ops2, "q": arena[::2, 0], "output": arena[:2, 0]},
        )

    # Odd-head interleaved Q (even heads) and output (odd heads) are disjoint
    odd_arena = torch.empty((4, 17, 128), dtype=torch.bfloat16)
    state.bind(
        plan=decl,
        scratch=good_sc,
        **{**ops, "q": odd_arena[:, :16:2, :], "output": odd_arena[:, 1:16:2, :]},
    )
    # Overlapping even-head views on the same odd-stride arena are still rejected
    with pytest.raises(ValueError, match="overlap"):
        state.bind(
            plan=decl,
            scratch=good_sc,
            **{**ops, "q": odd_arena[:, :16:2, :], "output": odd_arena[:, 2:17:2, :]},
        )

    # Large prefill T=8192 with distinct outer strides (4096 vs 4608) sharing leaf GCD 512
    t_large = 8192
    large_arena = torch.empty((t_large, 9, 256), dtype=torch.bfloat16)
    q_large = large_arena.reshape(-1, 256)[: t_large * 8, :128].view(t_large, 8, 128)
    o_large = large_arena[:, :8, 128:]
    assert not nvfp4_prep._tensors_overlap(q_large, o_large)
    assert nvfp4_prep._tensors_overlap(q_large, large_arena[:, :8, :128])

    # Large prefill T=8192 with coprime slab pitches (p vs p+2, GCD 256 bytes)
    p = 2 * t_large + 17
    coprime_arena = torch.empty((8 * (p + 2), 128), dtype=torch.bfloat16)
    q_coprime = coprime_arena.as_strided((t_large, 8, 128), (256, p * 128, 1))
    o_coprime = coprime_arena.as_strided(
        (t_large, 8, 128), (256, (p + 2) * 128, 1), storage_offset=128
    )
    assert not nvfp4_prep._tensors_overlap(q_coprime, o_coprime)
    assert nvfp4_prep._tensors_overlap(
        q_coprime, coprime_arena.as_strided((t_large, 8, 128), (256, (p + 2) * 128, 1))
    )

    # Near-modulus strides (a = m - 16) resolve in O(log m) without recursion overflow
    near_mod_arena = torch.empty(1536 * 32768, dtype=torch.bfloat16)
    q_near = near_mod_arena.as_strided((1536, 8, 128), (32760, 128, 1), 16384)
    o_near = near_mod_arena.as_strided((1536, 8, 128), (32768, 128, 1))
    assert not nvfp4_prep._tensors_overlap(q_near, o_near)

    # Large diagonal-only & multi-diagonal 2-outer-dim layouts (n=4100 > peel cutoff) resolve in O(1)
    n_diag, b_diag = 4100, 256
    assert not nvfp4_prep._layouts_overlap(
        0,
        (((4 * n_diag + 1) * b_diag, n_diag), (2 * b_diag, n_diag)),
        b_diag,
        b_diag,
        (((4 * n_diag + 3) * b_diag, n_diag), (2 * b_diag, n_diag)),
        b_diag,
    )
    assert not nvfp4_prep._layouts_overlap(
        0,
        (((3 * n_diag + 1) * b_diag, n_diag), (3 * b_diag, n_diag)),
        b_diag,
        2 * b_diag,
        (((3 * n_diag + 4) * b_diag, n_diag), (3 * b_diag, n_diag)),
        b_diag,
    )
    # Identical-stride 2-outer-dim layout (8225*di + 32*dj = 16) merges to O(log m) 2-term leaf:
    # disjoint at n=4100 (32*4099 = 131168 < 16*8225 - 16 = 131584), colliding at n=4113.
    same_outer = ((8225 * b_diag, n_diag), (32 * b_diag, n_diag))
    assert not nvfp4_prep._layouts_overlap(
        0, same_outer, b_diag, 16 * b_diag, same_outer, b_diag
    )
    hit_outer = ((8225 * b_diag, 4113), (32 * b_diag, 4113))
    assert nvfp4_prep._layouts_overlap(
        0, hit_outer, b_diag, 16 * b_diag, hit_outer, b_diag
    )

    # Valid MSA block-sparse plan with num_kv_heads=2 (8-byte row pitch on msa_union_counts)
    msa_decl = nvfp4_api.plan(_base_caps(msa_block_sparse=True))
    msa_state = _install_cpu_state(msa_decl)
    msa_ops = _make_cpu_operands(msa_decl.query)
    msa_ops["q2k_indices"] = torch.zeros((2, 4, 16), dtype=torch.int32)
    msa_scratch = [
        torch.empty(s.shape, dtype=s.dtype) for s in msa_state.scratch_specs()
    ]
    msa_binding = msa_state.bind(plan=msa_decl, scratch=msa_scratch, **msa_ops)
    msa_state._validate_binding(msa_binding, check_plan_state=True)


def test_run_rejects_crafted_bindings_wrong_plan_and_post_bind_truncation():
    decl1 = nvfp4_api.plan(_base_caps(device="cuda:0"))
    decl2 = nvfp4_api.plan(_base_caps(device="cuda:0"))
    split_cfg = nvfp4_tuning.PagedNVFP4Config(
        stage_rows=32,
        num_stages=4,
        split_kv=True,
        work_slots=4,
        partial_rows_capacity=32,
    )
    state1 = _install_cpu_state(decl1, config=split_cfg)
    _install_cpu_state(decl2, config=split_cfg)
    ops = _make_cpu_operands(decl1.query)
    sc = [torch.empty(s.nbytes, dtype=torch.uint8) for s in state1.scratch_specs()]
    valid = state1.bind(plan=decl1, scratch=sc, **ops)

    # Non-Binding / non-Plan / non-Tensor q rejected at api.run
    with pytest.raises(TypeError, match="Binding"):
        nvfp4_api.run("not_binding")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Plan"):
        nvfp4_api.run(replace(valid, plan="bad_plan"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        nvfp4_api.run(replace(valid, q="bad_q"))  # type: ignore[arg-type]

    # Crafted binding belonging to another plan or clearing provenance rejected by both state1.run and public api.run
    with pytest.raises(ValueError, match="different paged_nvfp4 plan"):
        state1.run(replace(valid, plan=decl2))
    with pytest.raises(ValueError, match="different paged_nvfp4 plan"):
        nvfp4_api.run(replace(valid, plan=decl2))
    with pytest.raises(ValueError, match="different paged_nvfp4 plan"):
        nvfp4_api.run(replace(valid, plan=decl2, _bound_plan=None, _bound_state=None))
    with pytest.raises(ValueError, match="different paged_nvfp4 plan"):
        state1.run(replace(valid, _bound_plan=None, _bound_state=None))

    # Crafted binding missing split buffers rejected
    with pytest.raises(ValueError, match="split_o and split_lse"):
        state1.run(replace(valid, split_o=None))

    # Crafted binding with overlapping output/q or NaN scale rejected
    with pytest.raises(ValueError, match="overlap"):
        state1.run(replace(valid, output=valid.q))
    with pytest.raises(ValueError, match="softmax_scale"):
        state1.run(replace(valid, softmax_scale=float("nan")))
    with pytest.raises(TypeError, match="softmax_scale"):
        state1.run(replace(valid, softmax_scale=None))  # type: ignore[arg-type]

    # Crafted binding with misaligned (4-byte, non-16-byte) split_lse rejected at run()
    bad_lse = _unaligned_cpu_tensor(valid.split_lse.shape, torch.float32, 16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        state1.run(replace(valid, split_lse=bad_lse))

    # Post-bind autograd mutation on typed scratch or float8 scales caught before launch
    typed_sc = [torch.empty(s.shape, dtype=s.dtype) for s in state1.scratch_specs()]
    typed_binding = state1.bind(plan=decl1, scratch=typed_sc, **ops)
    typed_sc[0].requires_grad_(True)
    with pytest.raises(ValueError, match="must not require grad"):
        state1.run(typed_binding)

    ops_grad_scale = _make_cpu_operands(decl1.query)
    scale_binding = state1.bind(plan=decl1, scratch=sc, **ops_grad_scale)
    ops_grad_scale["k_scales"].requires_grad_(True)
    with pytest.raises(ValueError, match="must not require grad"):
        state1.run(scale_binding)

    # Post-bind KV cache page-count shrink via set_() caught before launch
    ops_shrink_kv = _make_cpu_operands(decl1.query)
    ops_shrink_kv["k_scales"] = ops_shrink_kv["k_scales"].view(torch.uint8)
    kv_binding = state1.bind(plan=decl1, scratch=sc, **ops_shrink_kv)
    for t in (
        kv_binding.k_cache,
        kv_binding.k_scales,
        kv_binding.v_cache,
        kv_binding.v_scales,
    ):
        t.set_(t[:1].clone())
    with pytest.raises(ValueError, match="page count shrank"):
        state1.run(kv_binding)

    # Post-bind raw uint8 scratch layout mutation via as_strided_() caught before launch
    sc_specs = state1.scratch_specs()
    raw_pool = torch.empty(sc_specs[0].nbytes * 2, dtype=torch.uint8)
    raw_slice = raw_pool[: sc_specs[0].nbytes]
    raw_sc_binding = state1.bind(plan=decl1, scratch=[raw_slice, sc[1]], **ops)
    raw_slice.as_strided_((sc_specs[0].nbytes,), (2,))
    with pytest.raises(ValueError, match="layout changed"):
        state1.run(raw_sc_binding)

    # Post-bind simultaneous q+output shrink via set_() caught before launch
    ops_shrink_qo = _make_cpu_operands(decl1.query, total_q=4)
    qo_binding = state1.bind(plan=decl1, scratch=sc, **ops_shrink_qo)
    qo_binding.q.set_(qo_binding.q[:2].clone())
    qo_binding.output.set_(qo_binding.output[:2].clone())
    with pytest.raises(ValueError, match="total_q changed"):
        state1.run(qo_binding)

    # Post-bind page_table width shrink via set_() caught before launch
    ops_shrink_pt = _make_cpu_operands(decl1.query)
    pt_binding = state1.bind(plan=decl1, scratch=sc, **ops_shrink_pt)
    pt_binding.page_table.set_(pt_binding.page_table[:, :1].clone())
    with pytest.raises(ValueError, match="page_table width shrank"):
        state1.run(pt_binding)

    # Retained benchmark state materialized in the same preparation cache validates on its owner plan
    # but cannot bind to an unrelated equal-query plan
    from b12x._lib.program_cache import PreparationProgramCache

    with PreparationProgramCache().activate():
        bench_state = nvfp4_prep.PreparedPagedNVFP4(
            query=decl1.query,
            config=split_cfg,
            device=torch.device("cpu"),
            programs={},
            dummy_sinks=state1.dummy_sinks,
            dummy_rel_proj=state1.dummy_rel_proj,
            _from_materialize=True,
            _owner_plan=decl1,
        )
        bench_ops = _make_cpu_operands(decl1.query)
        bench_binding = bench_state.bind(plan=decl1, scratch=sc, **bench_ops)
        with pytest.raises(RuntimeError, match="released"):
            bench_state.bind(plan=decl2, scratch=sc, **bench_ops)
    bench_state._validate_binding(bench_binding, check_plan_state=True)

    # Stale non-published state cannot re-bind outside its own preparation cache
    with pytest.raises(RuntimeError, match="released"):
        bench_state.bind(plan=decl1, scratch=sc, **bench_ops)

    # Post-bind original float8 k_scales resize via set_() caught even though binding.k_scales holds old uint8 view
    ops_scale_set = _make_cpu_operands(decl1.query)
    scale_set_binding = state1.bind(plan=decl1, scratch=sc, **ops_scale_set)
    ops_scale_set["k_scales"].set_(ops_scale_set["k_scales"][:1].clone())
    with pytest.raises(ValueError, match="backing storage changed"):
        state1.run(scale_set_binding)

    # Closed bound_prepared stays rejected even while another PreparationProgramCache is active
    decl_closed = nvfp4_api.plan(_base_caps(device="cuda:0"))
    state_closed = _install_cpu_state(decl_closed, config=split_cfg)
    closed_ops = _make_cpu_operands(decl_closed.query)
    closed_binding = state_closed.bind(plan=decl_closed, scratch=sc, **closed_ops)
    decl_closed._prepared.closed = True
    decl_closed._clear()
    with PreparationProgramCache().activate():
        with pytest.raises(RuntimeError, match="released"):
            state_closed.run(closed_binding)

    # Post-bind backing storage truncation caught at run() before launch
    valid.output.untyped_storage().resize_(0)
    with pytest.raises(ValueError, match="backing storage"):
        state1.run(valid)

    # Inference tensor output rejected outside torch.inference_mode() at run()
    ops_inf = _make_cpu_operands(decl1.query)
    with torch.inference_mode():
        ops_inf["output"] = torch.zeros_like(ops_inf["output"])
    inf_binding = state1.bind(plan=decl1, scratch=sc, **ops_inf)
    with pytest.raises(RuntimeError, match="inference tensor"):
        state1.run(inf_binding)

    # Functorch-wrapped tensor rejected by _require_eligible_tensor (via vmap)
    def _vmap_bind(q_slice):
        nvfp4_prep._require_eligible_tensor("q", q_slice)
        return q_slice

    with pytest.raises(ValueError, match="functorch-wrapped"):
        torch.func.vmap(_vmap_bind)(torch.zeros((2, 4, 8, 128), dtype=torch.bfloat16))

    # Fast-path layout signature caching & deduplicated eligibility/layout extraction on run()
    ops_fast = _make_cpu_operands(decl1.query)
    fast_binding = state1.bind(plan=decl1, scratch=sc, **ops_fast)
    orig_check = nvfp4_prep._check_aliasing
    orig_extract = nvfp4_prep._extract_byte_layout
    orig_elig_prep = nvfp4_prep._require_eligible_tensor
    orig_elig_api = nvfp4_api._require_eligible_tensor
    calls = {"aliasing": 0, "extract": 0, "q_elig": 0}

    def _counting_aliasing(*, mutable, read_only):
        calls["aliasing"] += 1
        return orig_check(mutable=mutable, read_only=read_only)

    def _counting_extract(t):
        calls["extract"] += 1
        return orig_extract(t)

    def _counting_elig(name, tensor):
        if name == "q":
            calls["q_elig"] += 1
        return orig_elig_prep(name, tensor)

    nvfp4_prep._check_aliasing = _counting_aliasing
    nvfp4_prep._extract_byte_layout = _counting_extract
    nvfp4_prep._require_eligible_tensor = _counting_elig
    nvfp4_api._require_eligible_tensor = _counting_elig
    try:
        # Unchanged layout signature skips aliasing re-solve completely; q eligibility checked once via api.run
        orig_run = state1.run
        orig_req = nvfp4_api.require_prepared

        def _dry_run(b, *, _q_eligibility_checked=False):
            state1._validate_binding(
                b,
                check_plan_state=True,
                check_q_eligibility=not _q_eligibility_checked,
            )
            return b.output

        object.__setattr__(state1, "run", _dry_run)
        nvfp4_api.require_prepared = lambda p, comp, dev: state1
        try:
            assert nvfp4_api.run(fast_binding) is fast_binding.output
        finally:
            nvfp4_api.require_prepared = orig_req
            object.__setattr__(state1, "run", orig_run)
        assert calls["aliasing"] == 0
        assert calls["extract"] == 0
        assert calls["q_elig"] == 1
        # Mutating a bound tensor's layout invalidates the signature and extracts once per distinct tensor
        new_out = torch.zeros_like(fast_binding.output)
        mutated = replace(fast_binding, output=new_out)
        distinct_tensors = {
            id(t)
            for t in (
                mutated.output,
                mutated.split_o,
                mutated.split_lse,
                mutated.q,
                mutated.k_cache,
                mutated.k_scales,
                mutated.v_cache,
                mutated.v_scales,
                mutated.page_table,
                mutated.cache_seqlens,
                mutated.cu_seqlens_q,
                mutated.sinks,
                mutated.relative_bias_factors,
                mutated.relative_bias_projection,
            )
            if t is not None and t.numel() > 0
        }
        state1._validate_binding(mutated, check_plan_state=True)
        assert calls["aliasing"] == 1
        assert calls["extract"] == len(distinct_tensors)
        # Mutating to an overlapping tensor invalidates signature and rejects
        with pytest.raises(ValueError, match="overlap"):
            state1._validate_binding(
                replace(fast_binding, output=fast_binding.q), check_plan_state=True
            )
    finally:
        nvfp4_prep._check_aliasing = orig_check
        nvfp4_prep._extract_byte_layout = orig_extract
        nvfp4_prep._require_eligible_tensor = orig_elig_prep
        nvfp4_api._require_eligible_tensor = orig_elig_api


def test_aliasing_solver_matches_brute_force_oracle():
    import random

    rng = random.Random(20261225)
    # 1. Exhaustive/randomized oracle for _exists_mod_in_range
    for _ in range(400):
        m = rng.randint(2, 40)
        a = rng.randint(0, 60)
        n = rng.randint(0, 40)
        lo = rng.randint(0, m - 1)
        hi = rng.randint(lo, m - 1)
        expected = any(lo <= (a * x) % m <= hi for x in range(n + 1))
        assert nvfp4_prep._exists_mod_in_range(a, m, n, lo, hi) is expected

    # 2. Randomized oracle for _arithmetic_intervals_overlap
    for _ in range(400):
        a_start = rng.randint(0, 30)
        a_len = rng.randint(1, 6)
        a_step = rng.randint(a_len, a_len + 16)
        a_count = rng.randint(1, 12)
        b_start = rng.randint(0, 30)
        b_len = rng.randint(1, 6)
        b_step = rng.randint(b_len, b_len + 16)
        b_count = rng.randint(1, 12)
        a_bytes = {
            a_start + i * a_step + off for i in range(a_count) for off in range(a_len)
        }
        b_bytes = {
            b_start + j * b_step + off for j in range(b_count) for off in range(b_len)
        }
        expected = bool(a_bytes & b_bytes)
        assert (
            nvfp4_prep._arithmetic_intervals_overlap(
                a_start, a_len, a_step, a_count, b_start, b_len, b_step, b_count
            )
            is expected
        )

    # 3. Randomized oracle for _tensors_overlap on 2D and 3D strided views
    pool = torch.empty(512, dtype=torch.uint8)
    for _ in range(250):
        rank = rng.choice((2, 3))
        if rank == 2:
            sh_a = (rng.randint(1, 6), rng.randint(1, 6))
            st_a = (rng.randint(1, 20), rng.randint(1, 8))
            sh_b = (rng.randint(1, 6), rng.randint(1, 6))
            st_b = (rng.randint(1, 20), rng.randint(1, 8))
        else:
            sh_a = (rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4))
            st_a = (rng.randint(1, 16), rng.randint(1, 10), rng.randint(1, 4))
            sh_b = (rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4))
            st_b = (rng.randint(1, 16), rng.randint(1, 10), rng.randint(1, 4))
        off_a = rng.randint(0, 20)
        off_b = rng.randint(0, 20)
        span_a = off_a + sum((s - 1) * st for s, st in zip(sh_a, st_a)) + 1
        span_b = off_b + sum((s - 1) * st for s, st in zip(sh_b, st_b)) + 1
        if span_a > 512 or span_b > 512:
            continue
        ta = pool.as_strided(sh_a, st_a, storage_offset=off_a)
        tb = pool.as_strided(sh_b, st_b, storage_offset=off_b)
        if rank == 2:
            bytes_a = {
                off_a + i * st_a[0] + j * st_a[1]
                for i in range(sh_a[0])
                for j in range(sh_a[1])
            }
            bytes_b = {
                off_b + i * st_b[0] + j * st_b[1]
                for i in range(sh_b[0])
                for j in range(sh_b[1])
            }
        else:
            bytes_a = {
                off_a + i * st_a[0] + j * st_a[1] + k * st_a[2]
                for i in range(sh_a[0])
                for j in range(sh_a[1])
                for k in range(sh_a[2])
            }
            bytes_b = {
                off_b + i * st_b[0] + j * st_b[1] + k * st_b[2]
                for i in range(sh_b[0])
                for j in range(sh_b[1])
                for k in range(sh_b[2])
            }
        expected = bool(bytes_a & bytes_b)
        assert nvfp4_prep._tensors_overlap(ta, tb) is expected


@pytest.mark.skipif(
    not nvfp4_api.is_supported(0),
    reason="requires supported b12x SM12x CUDA device 0",
)
def test_cuda_is_supported_and_live_contract_enforcement():
    device = torch.device("cuda", 0)
    with torch.cuda.device(device):
        assert paged_nvfp4.is_supported() is True
        assert paged_nvfp4.is_supported("cuda") is True
    assert paged_nvfp4.is_supported(0) is True
    assert paged_nvfp4.is_supported("cuda:0") is True
    assert paged_nvfp4.is_supported(device) is True
    assert paged_nvfp4.is_supported("cpu") is False
    assert paged_nvfp4.is_supported(True) is False
    assert paged_nvfp4.is_supported(-1) is False
    assert paged_nvfp4.is_supported("cuda:256") is False
    assert paged_nvfp4.is_supported(2**100) is False
    assert paged_nvfp4.is_supported(torch.cuda.device_count() + 1) is False

    caps = _base_caps(device=device, max_batch=2, max_q_per_req=16)
    caps_win = _base_caps(device=device, max_batch=2, max_q_per_req=16, window_left=64)
    decl = paged_nvfp4.plan(caps)
    decl_win = paged_nvfp4.plan(caps_win)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="contracts",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
                decl_win.request(
                    name="contracts_win",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
            )
        )
        specs = decl.scratch_specs()
        # Carve all scratch buffers as disjoint 16-byte-aligned slices from one pool
        total_bytes = sum(((s.nbytes + 15) // 16) * 16 for s in specs)
        pool = torch.empty(max(total_bytes, 16), dtype=torch.uint8, device=device)
        scratch = []
        off = 0
        for s in specs:
            scratch.append(pool[off : off + s.nbytes])
            off += ((s.nbytes + 15) // 16) * 16

        # Packed Q + output disjoint interleaved views with nonzero position-varying K/V
        torch.manual_seed(20261225)
        packed = torch.randn((8, 16, 128), dtype=torch.bfloat16, device=device)
        q_view = packed[:, :8, :]
        out_view = packed[:, 8:, :]
        k_cache = torch.randint(
            0, 256, (2, 128, 2, 64), dtype=torch.uint8, device=device
        )
        k_scales = (torch.rand((2, 128, 2, 8), device=device) * 0.5 + 0.25).to(
            torch.float8_e4m3fn
        )
        v_cache = torch.randint(
            0, 256, (2, 128, 2, 64), dtype=torch.uint8, device=device
        )
        v_scales = (
            (torch.rand((2, 128, 2, 8), device=device) * 0.5 + 0.25)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        page_table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
        cache_seqlens = torch.tensor([8, 8], dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)

        binding = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_view,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_view,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        out_ref = paged_nvfp4.run(binding)
        torch.cuda.synchronize(device)
        assert out_ref is out_view
        assert torch.isfinite(out_view).all()
        assert out_view.abs().max().item() > 0.0

        # Verify contiguous output matches interleaved output exactly, and depends on Q
        out_contig = torch.empty_like(out_view)
        binding_contig = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_view.contiguous(),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_contig,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        paged_nvfp4.run(binding_contig)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_view, out_contig, rtol=0, atol=0)

        out_zero_q = torch.empty_like(out_view)
        binding_zero_q = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=torch.zeros_like(q_view),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_zero_q,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        paged_nvfp4.run(binding_zero_q)
        torch.cuda.synchronize(device)
        assert not torch.allclose(out_contig, out_zero_q)

        # Odd-head interleaved Q (even heads) and output (odd heads) also execute & match
        odd_arena = torch.empty((8, 17, 128), dtype=torch.bfloat16, device=device)
        odd_arena[:, :16:2, :].copy_(q_view)
        odd_q = odd_arena[:, :16:2, :]
        odd_out = odd_arena[:, 1:16:2, :]
        binding_odd = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=odd_q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=odd_out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        paged_nvfp4.run(binding_odd)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(odd_out, out_contig, rtol=0, atol=0)

        # Public run() rejects forged binding with substituted shape-compatible plan
        with pytest.raises(ValueError, match="different paged_nvfp4 plan"):
            paged_nvfp4.run(replace(binding, plan=decl_win))

        # Version counter bumps on mutable output & scratch catch saved-for-backward overwrites
        v_before = out_contig._version
        x_grad = torch.ones_like(out_contig, requires_grad=True)
        loss_out = (x_grad * out_contig).sum()
        paged_nvfp4.run(binding_contig)
        torch.cuda.synchronize(device)
        assert out_contig._version == v_before + 1
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_out.backward()
        if binding_contig.split_o is not None:
            v_sc_before = binding_contig.split_o._version
            x_sc = torch.ones_like(binding_contig.split_o, requires_grad=True)
            loss_sc = (x_sc * binding_contig.split_o).sum()
            paged_nvfp4.run(binding_contig)
            torch.cuda.synchronize(device)
            # split_o and split_lse are views of one uint8 pool and share its version counter.
            assert binding_contig.split_o._version > v_sc_before
            with pytest.raises(RuntimeError, match="inplace operation"):
                loss_sc.backward()

        # Post-bind q+output and page_table width shrinks rejected before launch with zero bump
        q_sh = q_view.clone()
        o_sh = out_contig.clone()
        b_qo = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_sh,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=o_sh,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        q_sh.set_(q_sh[:2].clone())
        o_sh.set_(o_sh[:2].clone())
        v_sh = o_sh._version
        with pytest.raises(ValueError, match="total_q changed"):
            paged_nvfp4.run(b_qo)
        assert o_sh._version == v_sh

        pt_sh = page_table.clone()
        b_pt = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_view.contiguous(),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_contig,
            page_table=pt_sh,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        pt_sh.set_(pt_sh[:, :1].clone())
        v_pt = out_contig._version
        with pytest.raises(ValueError, match="page_table width shrank"):
            paged_nvfp4.run(b_pt)
        assert out_contig._version == v_pt

        # Post-bind KV page-count shrink via set_() rejected before launch with zero version bump
        k_c2 = k_cache.clone()
        k_s2 = k_scales.clone().view(torch.uint8)
        v_c2 = v_cache.clone()
        v_s2 = v_scales.clone()
        b_kv = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_view.contiguous(),
            k_cache=k_c2,
            k_scales=k_s2,
            v_cache=v_c2,
            v_scales=v_s2,
            output=out_contig,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        for t in (b_kv.k_cache, b_kv.k_scales, b_kv.v_cache, b_kv.v_scales):
            t.set_(t[:1].clone())
        v_reject = out_contig._version
        with pytest.raises(ValueError, match="page count shrank"):
            paged_nvfp4.run(b_kv)
        assert out_contig._version == v_reject

        # Post-bind original float8 k_scales shrink via set_() rejected before launch
        k_s_fp8 = k_scales.clone()
        b_fp8 = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_view.contiguous(),
            k_cache=k_cache,
            k_scales=k_s_fp8,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_contig,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        k_s_fp8.set_(k_s_fp8[:1].clone())
        with pytest.raises(ValueError, match="backing storage changed"):
            paged_nvfp4.run(b_fp8)
        assert out_contig._version == v_reject

        # Live SM120 rejections: overlapping output, requires_grad, post-bind shrink
        with pytest.raises(ValueError, match="overlap"):
            paged_nvfp4.bind(
                decl,
                scratch=scratch,
                q=q_view,
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=packed[:, 4:12, :],
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
        with pytest.raises(ValueError, match="must not require grad"):
            paged_nvfp4.bind(
                decl,
                scratch=scratch,
                q=q_view.contiguous().requires_grad_(True),
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=out_contig,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
        with pytest.raises(ValueError, match="must not require grad"):
            paged_nvfp4.bind(
                decl,
                scratch=scratch,
                q=q_view.contiguous(),
                k_cache=k_cache,
                k_scales=k_scales.clone().requires_grad_(True),
                v_cache=v_cache,
                v_scales=v_scales,
                output=out_contig,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
        if len(specs) >= 2:
            with pytest.raises(ValueError, match="overlap"):
                paged_nvfp4.bind(
                    decl,
                    scratch=[pool[: specs[0].nbytes], pool[: specs[1].nbytes]],
                    q=q_view.contiguous(),
                    k_cache=k_cache,
                    k_scales=k_scales,
                    v_cache=v_cache,
                    v_scales=v_scales,
                    output=out_contig,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                )
        shrunk = torch.empty_like(out_contig)
        b_shrunk = paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_view.contiguous(),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=shrunk,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        shrunk.untyped_storage().resize_(0)
        with pytest.raises(ValueError, match="backing storage"):
            paged_nvfp4.run(b_shrunk)

        # Retained benchmark call runs against its own materialized state alongside published plan
        decl_bench = paged_nvfp4.plan(caps)
        bench_out = torch.empty_like(out_contig)

        def _make_bench_call(state):
            b_specs = state.scratch_specs()
            b_sc = [
                torch.empty(s.nbytes, dtype=torch.uint8, device=device) for s in b_specs
            ]
            b_bind = state.bind(
                plan=decl_bench,
                scratch=b_sc,
                q=q_view.contiguous(),
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=bench_out,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
            return PreparedCall(run=lambda: state.run(b_bind))

        bench_result = session.prepare(
            (
                decl_bench.request(
                    name="contracts_bench",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                    benchmark_call=_make_bench_call,
                    retain_benchmark_call=True,
                ),
            )
        )
        try:
            bench_result.benchmark_calls["contracts_bench"].run()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(bench_out, out_contig, rtol=0, atol=0)
        finally:
            bench_result.close()

        # Releasing the plan rejects public api.run(), direct state.run(), and a prepare_call-stashed binding
        stashed: dict[str, object] = {}
        decl_stash = paged_nvfp4.plan(caps)

        def _stash_prepare_call(state):
            s_specs = state.scratch_specs()
            s_sc = [
                torch.empty(s.nbytes, dtype=torch.uint8, device=device) for s in s_specs
            ]
            s_bind = state.bind(
                plan=decl_stash,
                scratch=s_sc,
                q=q_view.contiguous(),
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=out_contig,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
            stashed["state"] = state
            stashed["binding"] = s_bind
            return PreparedCall(run=lambda: state.run(s_bind))

        session.prepare(
            (
                decl_stash.request(
                    name="contracts_stash",
                    prepare_call=_stash_prepare_call,
                ),
            )
        )
        from b12x._lib.program_cache import PreparationProgramCache

        session.release(decl_stash)
        assert decl_stash._prepared is None
        with pytest.raises(RuntimeError, match="released"):
            stashed["state"].run(stashed["binding"])  # type: ignore[union-attr,arg-type]
        # Stays rejected even when an unrelated PreparationProgramCache is active
        with PreparationProgramCache().activate():
            with pytest.raises(RuntimeError, match="released"):
                stashed["state"].run(stashed["binding"])  # type: ignore[union-attr,arg-type]

        # Even after re-preparing the same plan, the stashed pre-release state cannot run or re-bind
        session.prepare(
            (
                decl_stash.request(
                    name="contracts_stash_reprepared",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
            )
        )
        with pytest.raises(RuntimeError, match="released"):
            stashed["state"].run(stashed["binding"])  # type: ignore[union-attr,arg-type]
        with pytest.raises(RuntimeError, match="released"):
            stashed["state"].bind(  # type: ignore[union-attr]
                plan=decl_stash,
                scratch=scratch,
                q=q_view.contiguous(),
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=out_contig,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )

        published_state = decl._prepared.state
        session.release(decl)
        with pytest.raises(RuntimeError, match="released"):
            paged_nvfp4.run(binding_contig)
        assert decl._prepared is None
        with pytest.raises(RuntimeError, match="released"):
            published_state.run(binding_contig)
        with pytest.raises(TypeError, match="Plan"):
            published_state.bind(
                plan=None,  # type: ignore[arg-type]
                scratch=scratch,
                q=q_view.contiguous(),
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=out_contig,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
