"""Contract, fake-op, autograd, device, and live CUDA tests for b12x.attention.row_topk."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.attention import row_topk
from b12x.attention.row_topk import _preparation as row_topk_prep
from b12x.attention.row_topk import api as row_topk_api
from b12x.preparation import (
    MemoryRequirements,
    Plan,
    PreparationSession,
    PreparedCall,
    make_fixed_contract,
)
from b12x.preparation.device import DetectedDevice
from b12x.preparation.types import DeviceIdentity, Selection, _Prepared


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


def _install_fake_prepared(
    plan: Plan,
    *,
    ordinal: int = 0,
    closed: bool = False,
    launcher: object | None = None,
) -> Plan:
    detected = _make_detected(ordinal)
    selection = Selection(
        component_id=plan.component_id,
        query=plan.query,
        config=None,
        source="default",
    )
    state = row_topk_prep._State(
        plan.query,
        torch.device("cuda", ordinal),
        object() if launcher is None else launcher,
    )
    prepared = _Prepared(
        selection=selection,
        device=detected,
        state=state,
        programs=(),
        retained=None,
        owners=(),
        closers=(),
        closed=closed,
    )
    object.__setattr__(plan, "_prepared", prepared)
    return plan


def _make_foreign_plan(*, ordinal: int = 0) -> Plan:
    contract = make_fixed_contract(
        component_id="attention.foreign_test",
        query_type=row_topk_prep.RowTopKQuery,
        backend="cute",
    )
    query = row_topk_prep.RowTopKQuery(rows=2, width=512, topk=512)
    foreign = Plan(
        contract=contract,
        query=query,
        _device=torch.device("cuda", ordinal),
        _compile_jobs=lambda config, detected: (),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=lambda selection, detected: object(),
    )
    return _install_fake_prepared(foreign, ordinal=ordinal)


def _cpu_tensors(rows: int = 2, width: int = 512, topk: int = 512):
    return (
        torch.zeros((rows, width), dtype=torch.float32),
        torch.zeros((rows,), dtype=torch.int32),
        torch.zeros((rows, width), dtype=torch.int32),
        torch.empty((rows, topk), dtype=torch.float32),
        torch.empty((rows, topk), dtype=torch.int32),
    )


def _fake_cuda_tensors(
    rows: int = 2, width: int = 512, topk: int = 512, ordinal: int = 0
):
    dev = torch.device("cuda", ordinal)
    return (
        torch.empty((rows, width), dtype=torch.float32, device=dev),
        torch.empty((rows,), dtype=torch.int32, device=dev),
        torch.empty((rows, width), dtype=torch.int32, device=dev),
        torch.empty((rows, topk), dtype=torch.float32, device=dev),
        torch.empty((rows, topk), dtype=torch.int32, device=dev),
    )


def _unaligned_cpu_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    nbytes = 1
    for dim in shape:
        nbytes *= dim
    nbytes *= elem
    raw = bytearray(nbytes + 16)
    mv = memoryview(raw)
    base_ptr = torch.frombuffer(mv, dtype=torch.uint8).data_ptr()
    shift = 1 if (base_ptr % elem) == 0 else ((elem + 1 - (base_ptr % elem)) % elem)
    if shift == 0:
        shift = 1
    tensor = torch.frombuffer(mv[shift : shift + nbytes], dtype=dtype).view(shape)
    assert tensor.data_ptr() % elem != 0
    assert tensor.is_contiguous()
    return tensor


def _assert_pair_multiset_match(
    actual_vals: torch.Tensor,
    actual_ids: torch.Tensor,
    expected_vals: torch.Tensor,
    expected_ids: torch.Tensor,
) -> None:
    actual_bits = actual_vals.cpu().view(torch.int32).tolist()
    actual_id_list = actual_ids.cpu().tolist()
    expected_bits = expected_vals.cpu().view(torch.int32).tolist()
    expected_id_list = expected_ids.cpu().tolist()
    assert sorted(zip(actual_bits, actual_id_list)) == sorted(
        zip(expected_bits, expected_id_list)
    )


def _supported_cuda_ordinal() -> int | None:
    if not torch.cuda.is_available():
        return None
    cur = torch.cuda.current_device()
    if row_topk_api.is_supported(cur):
        return cur
    for idx in range(torch.cuda.device_count()):
        if row_topk_api.is_supported(idx):
            return idx
    return None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": True, "width": 512, "topk": 512},
        {"rows": 2, "width": False, "topk": 512},
        {"rows": 2, "width": 512, "topk": True},
        {"rows": -1, "width": 512, "topk": 512},
        {"rows": 2, "width": -5, "topk": 512},
        {"rows": 2, "width": 512, "topk": 256},
        {"rows": 1, "width": 2**31 - 1, "topk": 512},
        {"rows": 1, "width": 2**31 - 1023, "topk": 512},
        {"rows": 2, "width": 2**30, "topk": 512},
        {"rows": 1048576, "width": 1, "topk": 2048},
    ],
)
def test_query_validation_rejects_bad_types_and_scan_overflow(kwargs):
    with pytest.raises(ValueError):
        row_topk_api.RowTopKQuery(**kwargs)


def test_query_accepts_supported_k_and_max_safe_width():
    for k in (512, 1024, 2048):
        q = row_topk_api.RowTopKQuery(rows=4, width=16, topk=k)
        assert q.topk == k
    q_edge = row_topk_api.RowTopKQuery(rows=1, width=2**31 - 1024, topk=512)
    assert q_edge.width == 2**31 - 1024


def test_is_supported_validates_device_and_delegates_to_default_gating(monkeypatch):
    assert row_topk_api.is_supported(True) is False
    assert row_topk_api.is_supported(False) is False
    assert row_topk_api.is_supported(-1) is False
    assert row_topk_api.is_supported(128) is False
    assert row_topk_api.is_supported(256) is False
    assert row_topk_api.is_supported(2**100) is False
    assert row_topk_api.is_supported("cpu") is False
    assert row_topk_api.is_supported(torch.device("cpu")) is False
    assert row_topk_api.is_supported("cuda:-1") is False
    assert row_topk_api.is_supported("cuda:01") is False
    assert row_topk_api.is_supported("cuda:+0") is False
    assert row_topk_api.is_supported("cuda:128") is False
    assert row_topk_api.is_supported("cuda:256") is False
    assert row_topk_api.is_supported("not_a_device") is False
    assert row_topk_api.is_supported(object()) is False

    seen: list[object] = []

    def fake_default(dev=None):
        seen.append(dev)
        return True

    monkeypatch.setattr(row_topk_api, "default_is_supported", fake_default)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert row_topk_api.is_supported("cuda:0") is False
    assert row_topk_api.is_supported(0) is False
    assert row_topk_api.is_supported(None) is True
    assert seen == [None]

    seen.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert row_topk_api.is_supported(2) is False
    assert row_topk_api.is_supported("cuda:2") is False
    assert row_topk_api.is_supported(0) is True
    assert row_topk_api.is_supported("cuda") is True
    assert row_topk_api.is_supported("cuda:1") is True
    assert row_topk_api.is_supported(torch.device("cuda", 1)) is True
    assert seen == [
        torch.device("cuda", 0),
        torch.device("cuda"),
        torch.device("cuda", 1),
        torch.device("cuda", 1),
    ]

    monkeypatch.setattr(row_topk_api, "default_is_supported", lambda dev=None: False)
    assert row_topk_api.is_supported(0) is False
    assert row_topk_api.is_supported(None) is False


def test_plan_device_and_query_validation():
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    with pytest.raises(TypeError, match="RowTopKQuery"):
        row_topk_api.plan(("not", "a", "query"), device="cuda:0")
    with pytest.raises(ValueError, match="invocation"):
        row_topk_api.plan(q, device="cuda:0", invocation={"extra": 1})
    with pytest.raises(TypeError, match="CUDA torch.device"):
        row_topk_api.plan(q, device=True)
    with pytest.raises(ValueError, match="requires CUDA"):
        row_topk_api.plan(q, device="cpu")
    with pytest.raises(ValueError, match="valid CUDA device"):
        row_topk_api.plan(q, device="not_a_device")
    with pytest.raises(ValueError, match="valid CUDA device"):
        row_topk_api.plan(q, device="cuda:-1")
    with pytest.raises(ValueError, match="valid CUDA device"):
        row_topk_api.plan(q, device="cuda:01")
    with pytest.raises(ValueError, match="valid CUDA device"):
        row_topk_api.plan(q, device="cuda:+0")
    with pytest.raises(ValueError, match="out of range"):
        row_topk_api.plan(q, device="cuda:128")
    with pytest.raises(ValueError, match="out of range"):
        row_topk_api.plan(q, device="cuda:256")
    with pytest.raises(ValueError, match="out of range"):
        row_topk_api.plan(q, device=256)
    with pytest.raises(ValueError, match="out of range"):
        row_topk_api.plan(q, device=2**100)
    with pytest.raises(TypeError, match="CUDA torch.device"):
        row_topk_api.plan(q, device=object())

    p = row_topk_api.plan(q, device="cuda:0")
    assert p._device == torch.device("cuda", 0)
    p_unindexed = row_topk_api.plan(q, device="cuda")
    assert p_unindexed._device is None
    p_unindexed_dev = row_topk_api.plan(q, device=torch.device("cuda"))
    assert p_unindexed_dev._device is None


def test_materialize_checks_ordinal_device_match_and_scopes_load_programs(monkeypatch):
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    p_idx = row_topk_api.plan(q, device="cuda:1")
    p_any = row_topk_api.plan(q, device="cuda")

    events: list[tuple[str, object]] = []
    active_devices: list[int] = []

    @contextmanager
    def fake_cuda_device(dev):
        idx = dev.index if isinstance(dev, torch.device) else dev
        active_devices.append(idx)
        events.append(("enter", idx))
        try:
            yield
        finally:
            active_devices.pop()
            events.append(("exit", idx))

    fake_state = object()

    def fake_compile(payload, ordinal):
        events.append(("compile", (ordinal, list(active_devices))))
        return fake_state

    def fake_load(state):
        events.append(("load", (state is fake_state, list(active_devices))))

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(row_topk_prep, "compile_row_topk", fake_compile)
    monkeypatch.setattr(row_topk_prep, "load_programs", fake_load)

    for bad_ordinal in (None, True, False, -1, "0"):
        with pytest.raises(ValueError, match="ordinal"):
            p_any._materialize(None, SimpleNamespace(ordinal=bad_ordinal))

    with pytest.raises(ValueError, match="does not match detected device"):
        p_idx._materialize(None, SimpleNamespace(ordinal=0))

    result = p_idx._materialize(None, SimpleNamespace(ordinal=1))
    assert result is fake_state
    assert events == [
        ("enter", 1),
        ("compile", (1, [1])),
        ("load", (True, [1])),
        ("exit", 1),
    ]

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="out of range"):
        p_idx._materialize(None, SimpleNamespace(ordinal=1))


def test_compile_row_topk_validates_ordinal_and_missing_launcher(monkeypatch):
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    payload = row_topk_prep.TUNING.encode_query(q)
    row_topk_prep.compile_row_topk.cache_clear()

    for bad_ordinal in (None, True, -1):
        with pytest.raises(ValueError, match="ordinal"):
            row_topk_prep.compile_row_topk(payload, bad_ordinal)

    @contextmanager
    def fake_cuda_device(dev):
        yield

    import b12x.attention.dsa_indexer.tiled_topk as tiled_topk

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(tiled_topk, "run_row_topk", lambda **kwargs: (None, None))
    with pytest.raises(RuntimeError, match="did not produce a launcher"):
        row_topk_prep.compile_row_topk(payload, 0)
    row_topk_prep.compile_row_topk.cache_clear()


def test_validate_tensor_hygiene_alignment_storage_and_aliasing():
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    dev = torch.device("cpu")

    # Non-tensor
    tensors = list(_cpu_tensors())
    tensors[0] = [[0.0] * 512, [0.0] * 512]
    with pytest.raises(TypeError, match="torch.Tensor"):
        row_topk_prep._validate(q, dev, *tensors)

    # Sparse (non-strided)
    tensors = list(_cpu_tensors())
    tensors[0] = torch.zeros((2, 512), dtype=torch.float32).to_sparse()
    with pytest.raises(ValueError, match="strided non-nested"):
        row_topk_prep._validate(q, dev, *tensors)

    # Nested tensor
    tensors = list(_cpu_tensors())
    tensors[0] = torch.nested.nested_tensor([torch.zeros(512), torch.zeros(512)])
    with pytest.raises(ValueError, match="strided non-nested"):
        row_topk_prep._validate(q, dev, *tensors)

    # Lazy negated view
    tensors = list(_cpu_tensors())
    tensors[0] = torch._neg_view(tensors[0])
    with pytest.raises(ValueError, match="negated or conjugated"):
        row_topk_prep._validate(q, dev, *tensors)

    # Lazy conjugated view
    tensors = list(_cpu_tensors())
    tensors[0] = torch.conj(torch.zeros((2, 512), dtype=torch.complex64))
    with pytest.raises(ValueError, match="negated or conjugated"):
        row_topk_prep._validate(q, dev, *tensors)

    # Non-contiguous view
    tensors = list(_cpu_tensors())
    tensors[0] = torch.zeros((512, 2), dtype=torch.float32).t()
    with pytest.raises(ValueError, match="contiguous"):
        row_topk_prep._validate(q, dev, *tensors)

    # Wrong rank
    tensors = list(_cpu_tensors())
    tensors[0] = torch.zeros((1024,), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        row_topk_prep._validate(q, dev, *tensors)

    # Misaligned 4-byte data_ptr on scores and out_indices
    tensors = list(_cpu_tensors())
    tensors[0] = _unaligned_cpu_tensor((2, 512), torch.float32)
    with pytest.raises(ValueError, match="4-byte aligned"):
        row_topk_prep._validate(q, dev, *tensors)

    tensors = list(_cpu_tensors())
    tensors[4] = _unaligned_cpu_tensor((2, 512), torch.int32)
    with pytest.raises(ValueError, match="4-byte aligned"):
        row_topk_prep._validate(q, dev, *tensors)

    # Shrunken backing storage (empty and 4-byte short)
    for target_nbytes in (0, 2 * 512 * 4 - 4):
        tensors = list(_cpu_tensors())
        tensors[3].untyped_storage().resize_(target_nbytes)
        with pytest.raises(ValueError, match="backing storage"):
            row_topk_prep._validate(q, dev, *tensors)

    # Mutable/mutable overlap rejected
    shared = torch.empty((2048,), dtype=torch.float32)
    scores = torch.zeros((2, 512), dtype=torch.float32)
    lengths = torch.zeros((2,), dtype=torch.int32)
    gather = torch.zeros((2, 512), dtype=torch.int32)
    out_v = shared[:1024].view(2, 512)
    out_i_overlap = shared[512:1536].view(torch.int32).view(2, 512)
    with pytest.raises(ValueError, match="overlap"):
        row_topk_prep._validate(q, dev, scores, lengths, gather, out_v, out_i_overlap)

    # Disjoint same-storage slices allowed
    out_i_disjoint = shared[1024:2048].view(torch.int32).view(2, 512)
    row_topk_prep._validate(q, dev, scores, lengths, gather, out_v, out_i_disjoint)


def test_topk_and_binding_reject_invalid_plans():
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    tensors = _cpu_tensors()

    class SpoofPlan:
        handle = 1

    with pytest.raises(TypeError, match="Plan"):
        row_topk_api.topk(SpoofPlan(), *tensors)
    with pytest.raises(TypeError, match="Plan"):
        row_topk_api.bind(SpoofPlan())
    with pytest.raises(TypeError, match="Plan"):
        row_topk_api.Binding(SpoofPlan())

    foreign = _make_foreign_plan(ordinal=0)
    with pytest.raises(ValueError, match="attention.foreign_test"):
        row_topk_api.bind(foreign)
    with pytest.raises(ValueError, match="attention.foreign_test"):
        row_topk_api.Binding(foreign)

    closed = _install_fake_prepared(row_topk_api.plan(q, device="cuda:0"), closed=True)
    with pytest.raises(RuntimeError, match="released"):
        row_topk_api.bind(closed)
    with pytest.raises(RuntimeError, match="released"):
        row_topk_api.Binding(closed)


def test_fake_op_validates_plan_metadata_aliasing_autograd_and_lazy_views(monkeypatch):
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    p = _install_fake_prepared(row_topk_api.plan(q, device="cuda:0"), ordinal=0)
    p_unprepared = row_topk_api.plan(q, device="cuda:0")
    p_closed = _install_fake_prepared(
        row_topk_api.plan(q, device="cuda:0"), ordinal=0, closed=True
    )
    p_foreign = _make_foreign_plan(ordinal=0)

    lazy_called = False

    def fail_lazy(plan):
        nonlocal lazy_called
        lazy_called = True
        raise AssertionError("fake op must not trigger lazy preparation")

    import b12x.preparation.types as prep_types

    monkeypatch.setattr(prep_types, "_LAZY_PREPARER", fail_lazy)

    with FakeTensorMode():
        scores, lengths, gather, out_v, out_i = _fake_cuda_tensors(ordinal=0)
        res_v, res_i = row_topk_api.topk(p, scores, lengths, gather, out_v, out_i)
        assert res_v is out_v and res_i is out_i
        assert not lazy_called

        # Unprepared plan must fail without triggering lazy preparation
        with pytest.raises(RuntimeError, match="not prepared"):
            row_topk_api.topk(p_unprepared, scores, lengths, gather, out_v, out_i)
        assert not lazy_called

        # Closed plan
        with pytest.raises(RuntimeError, match="released"):
            row_topk_api.topk(p_closed, scores, lengths, gather, out_v, out_i)

        # Wrong component
        with pytest.raises(ValueError, match="attention.foreign_test"):
            row_topk_api.topk(p_foreign, scores, lengths, gather, out_v, out_i)

        # Bad handle directly to fake implementation
        with pytest.raises(TypeError, match="handle"):
            row_topk_api._fake(True, scores, lengths, gather, out_v, out_i)
        with pytest.raises(RuntimeError, match="does not name a live plan"):
            row_topk_api._fake(999_999_999, scores, lengths, gather, out_v, out_i)
        with pytest.raises(TypeError, match="scores must be a torch.Tensor"):
            row_topk_api._fake(p.handle, None, lengths, gather, out_v, out_i)

        # Device mismatch (cuda:1 vs cuda:0 and cpu vs cuda:0)
        bad_dev = _fake_cuda_tensors(ordinal=1)
        with pytest.raises(ValueError, match="device"):
            row_topk_api.topk(p, *bad_dev)
        cpu_t = _cpu_tensors()
        with pytest.raises(ValueError, match="device"):
            row_topk_api.topk(p, *cpu_t)

        # Shape, dtype, contiguity, shrunken storage
        with pytest.raises(ValueError, match="shape"):
            row_topk_api.topk(
                p,
                torch.empty((3, 512), dtype=torch.float32, device="cuda:0"),
                lengths,
                gather,
                out_v,
                out_i,
            )
        with pytest.raises(TypeError, match="dtype"):
            row_topk_api.topk(
                p,
                torch.empty((2, 512), dtype=torch.float16, device="cuda:0"),
                lengths,
                gather,
                out_v,
                out_i,
            )
        with pytest.raises(ValueError, match="contiguous"):
            row_topk_api.topk(
                p,
                torch.empty((512, 2), dtype=torch.float32, device="cuda:0").t(),
                lengths,
                gather,
                out_v,
                out_i,
            )

        # Aliasing on FakeTensor (overlapping fails, disjoint same-storage succeeds)
        slab = torch.empty((2048,), dtype=torch.float32, device="cuda:0")
        v_slice = slab.narrow(0, 0, 1024).view(2, 512)
        i_overlap = slab.narrow(0, 512, 1024).view(torch.int32).view(2, 512)
        i_disjoint = slab.narrow(0, 1024, 1024).view(torch.int32).view(2, 512)
        with pytest.raises(ValueError, match="overlap"):
            row_topk_api.topk(p, scores, lengths, gather, v_slice, i_overlap)
        row_topk_api.topk(p, scores, lengths, gather, v_slice, i_disjoint)

        # Lazy negated and conjugated views rejected at dispatch boundary
        with pytest.raises(ValueError, match="negated or conjugated"):
            row_topk_api.topk(p, torch._neg_view(scores), lengths, gather, out_v, out_i)
        with pytest.raises(ValueError, match="negated or conjugated"):
            row_topk_api.topk(p, scores, lengths, gather, torch._neg_view(out_v), out_i)
        with pytest.raises(ValueError, match="negated or conjugated"):
            row_topk_api.topk(
                p,
                torch.conj(
                    torch.empty((2, 512), dtype=torch.complex64, device="cuda:0")
                ),
                lengths,
                gather,
                out_v,
                out_i,
            )

        # Autograd contract
        scores_grad = torch.empty(
            (2, 512), dtype=torch.float32, device="cuda:0", requires_grad=True
        )
        out_v_grad = torch.empty(
            (2, 512), dtype=torch.float32, device="cuda:0", requires_grad=True
        )
        with pytest.raises(RuntimeError, match="does not support autograd"):
            row_topk_api.topk(p, scores_grad, lengths, gather, out_v, out_i)
        with pytest.raises(RuntimeError, match="destination out_values"):
            row_topk_api.topk(p, scores, lengths, gather, out_v_grad, out_i)
        with torch.no_grad():
            row_topk_api.topk(p, scores_grad, lengths, gather, out_v, out_i)
            with pytest.raises(RuntimeError, match="destination out_values"):
                row_topk_api.topk(p, scores, lengths, gather, out_v_grad, out_i)
        with torch.inference_mode():
            row_topk_api.topk(p, scores_grad, lengths, gather, out_v, out_i)
            with pytest.raises(RuntimeError, match="destination out_values"):
                row_topk_api.topk(p, scores, lengths, gather, out_v_grad, out_i)


def test_fake_op_symbolic_handles_shapes_and_offsets():
    q = row_topk_api.RowTopKQuery(rows=2, width=512, topk=512)
    p = _install_fake_prepared(row_topk_api.plan(q, device="cuda:0"), ordinal=0)

    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        # Backed SymInt handle succeeds without forcing specialization
        backed_handle = env.create_symintnode(
            env.create_symbol(
                p.handle, source=torch._dynamo.source.ConstantSource("plan_handle")
            ),
            hint=p.handle,
        )
        scores, lengths, gather, out_v, out_i = _fake_cuda_tensors(ordinal=0)
        row_topk_api._fake(backed_handle, scores, lengths, gather, out_v, out_i)

        # Unbacked SymInt handle (e.g. ignition AOT unbacked_sources) traces
        # cleanly while still enforcing plan-independent operand contracts
        unbacked_handle = env.create_unbacked_symint()
        row_topk_api._fake(unbacked_handle, scores, lengths, gather, out_v, out_i)
        with pytest.raises(ValueError, match="device"):
            row_topk_api._fake(
                unbacked_handle,
                *_cpu_tensors(),
            )
        with pytest.raises(ValueError, match="supports K=512, 1024, or 2048"):
            row_topk_api._fake(
                unbacked_handle,
                scores,
                lengths,
                gather,
                torch.empty((2, 256), dtype=torch.float32, device="cuda:0"),
                torch.empty((2, 256), dtype=torch.int32, device="cuda:0"),
            )

        # Backed SymInt wrong shape raises ValueError
        s_bad = env.create_symintnode(
            env.create_symbol(3, source=torch._dynamo.source.ConstantSource("rows")),
            hint=3,
        )
        with pytest.raises(ValueError, match="shape"):
            row_topk_api.topk(
                p,
                torch.empty((s_bad, 512), dtype=torch.float32, device="cuda:0"),
                lengths,
                gather,
                out_v,
                out_i,
            )

        # Unbacked SymInt shape records deferred check without crashing
        u_rows = env.create_unbacked_symint()
        u_rows_sym = u_rows.node.expr
        u_scores = torch.empty((u_rows, 512), dtype=torch.float32, device="cuda:0")
        u_lengths = torch.empty((u_rows,), dtype=torch.int32, device="cuda:0")
        u_gather = torch.empty((u_rows, 512), dtype=torch.int32, device="cuda:0")
        u_out_v = torch.empty((u_rows, 512), dtype=torch.float32, device="cuda:0")
        u_out_i = torch.empty((u_rows, 512), dtype=torch.int32, device="cuda:0")
        row_topk_api.topk(p, u_scores, u_lengths, u_gather, u_out_v, u_out_i)
        deferred_exprs = [
            ra.expr for ras in env.deferred_runtime_asserts.values() for ra in ras
        ]
        assert sympy.Eq(u_rows_sym, 2) in deferred_exprs

        # Symbolic same-storage offsets:
        # 1) provably disjoint passes without deferred assert
        # 2) provably overlapping fails immediately with ValueError
        # 3) unresolved (u_off in [0, 1024], valid at endpoint u_off == 1024) records
        #    a deferred runtime check instead of rejecting valid endpoints at trace time
        slab = torch.empty((4096,), dtype=torch.float32, device="cuda:0")
        i_fixed = slab.narrow(0, 0, 1024).view(torch.int32).view(2, 512)

        u_provably_bad = env.create_unbacked_symint()
        torch._check(u_provably_bad >= 0)
        torch._check(u_provably_bad <= 1023)
        v_bad = slab.narrow(0, u_provably_bad, 1024).view(2, 512)
        with pytest.raises(ValueError, match="overlap"):
            row_topk_api.topk(p, scores, lengths, gather, v_bad, i_fixed)

        u_off = env.create_unbacked_symint()
        u_off_sym = u_off.node.expr
        torch._check(u_off >= 0)
        torch._check(u_off <= 1024)
        v_sym = slab.narrow(0, u_off, 1024).view(2, 512)
        i_sym_disjoint = (
            slab.narrow(0, u_off + 1024, 1024).view(torch.int32).view(2, 512)
        )
        before_disjoint_ids = {
            id(ra) for ras in env.deferred_runtime_asserts.values() for ra in ras
        }
        row_topk_api.topk(p, scores, lengths, gather, v_sym, i_sym_disjoint)
        after_disjoint_ids = {
            id(ra) for ras in env.deferred_runtime_asserts.values() for ra in ras
        }
        assert after_disjoint_ids == before_disjoint_ids
        row_topk_api.topk(p, scores, lengths, gather, v_sym, i_fixed)
        alias_exprs = [
            ra.expr
            for ras in env.deferred_runtime_asserts.values()
            for ra in ras
            if id(ra) not in after_disjoint_ids and u_off_sym in ra.expr.free_symbols
        ]
        assert alias_exprs
        assert all(bool(expr.subs(u_off_sym, 1024)) for expr in alias_exprs)
        assert not all(bool(expr.subs(u_off_sym, 512)) for expr in alias_exprs)


@pytest.mark.skipif(
    _supported_cuda_ordinal() is None,
    reason="requires supported b12x SM12x CUDA device",
)
def test_cuda_is_supported_and_error_contracts():
    ordinal = _supported_cuda_ordinal()
    assert ordinal is not None
    device = torch.device("cuda", ordinal)
    with torch.cuda.device(device):
        assert row_topk.is_supported() is True
        assert row_topk.is_supported("cuda") is True
    assert row_topk.is_supported(ordinal) is True
    assert row_topk.is_supported(f"cuda:{ordinal}") is True
    assert row_topk.is_supported(device) is True
    assert row_topk.is_supported("cpu") is False
    assert row_topk.is_supported(True) is False
    assert row_topk.is_supported(-1) is False
    assert row_topk.is_supported(torch.cuda.device_count() + 1) is False
    assert row_topk.is_supported(f"cuda:{torch.cuda.device_count() + 1}") is False

    q = row_topk.RowTopKQuery(rows=2, width=512, topk=512)
    scores = torch.randn((2, 512), dtype=torch.float32, device=device)
    lengths = torch.tensor([512, 128], dtype=torch.int32, device=device)
    ids = torch.arange(512, dtype=torch.int32, device=device).repeat(2, 1)
    out_v = torch.empty((2, 512), dtype=torch.float32, device=device)
    out_i = torch.empty((2, 512), dtype=torch.int32, device=device)
    p = row_topk.plan(q, device=device)
    p_unindexed = row_topk.plan(q, device="cuda")
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p.request(
                    name="contracts",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(scores, lengths, ids, out_v, out_i),
                        owners=(scores, lengths, ids, out_v, out_i),
                    ),
                ),
                p_unindexed.request(
                    name="contracts_unindexed",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(scores, lengths, ids, out_v, out_i),
                        owners=(scores, lengths, ids, out_v, out_i),
                    ),
                ),
            )
        )
        bound = row_topk.bind(p)
        bound_unindexed = row_topk.bind(p_unindexed)

        # Public unindexed device="cuda" plan executes cleanly through PreparationSession.prepare
        out_v_u = torch.empty_like(out_v)
        out_i_u = torch.empty_like(out_i)
        bound_unindexed(scores, lengths, ids, out_v_u, out_i_u)
        bound(scores, lengths, ids, out_v, out_i)
        torch.cuda.synchronize(device)
        for r in range(2):
            _assert_pair_multiset_match(out_v_u[r], out_i_u[r], out_v[r], out_i[r])

        # Adjacent valid endpoint (offset=1024) succeeds; overlapping offset (offset=512) raises ValueError
        slab_real = torch.empty((4096,), dtype=torch.float32, device=device)
        i_fixed_real = slab_real[:1024].view(torch.int32).view(2, 512)
        v_adj_real = slab_real[1024:2048].view(2, 512)
        v_ovl_real = slab_real[512:1536].view(2, 512)
        bound(scores, lengths, ids, v_adj_real, i_fixed_real)
        torch.cuda.synchronize(device)
        for r in range(2):
            _assert_pair_multiset_match(
                v_adj_real[r], i_fixed_real[r], out_v[r], out_i[r]
            )
        with pytest.raises(ValueError, match="overlap"):
            bound(scores, lengths, ids, v_ovl_real, i_fixed_real)

        # Compiled unresolved symbolic offset enforces deferred runtime disjointness
        slab_compiled = torch.full((4096,), -999.0, dtype=torch.float32, device=device)
        launcher_calls = 0
        orig_run = row_topk_prep._State.run

        def _counting_run(self, *args, **kwargs):
            nonlocal launcher_calls
            launcher_calls += 1
            return orig_run(self, *args, **kwargs)

        try:
            with (
                pytest.MonkeyPatch.context() as mp,
                torch._dynamo.config.patch(capture_scalar_outputs=True),
            ):
                mp.setattr(row_topk_prep._State, "run", _counting_run)

                @torch.compile(fullgraph=True, backend="aot_eager")
                def _compiled_offset_topk(s, l, g, slab, off_t):
                    off = (off_t + 0).item()
                    torch._check(off >= 0)
                    torch._check(off <= 1024)
                    v_slice = slab[off : off + 1024].view(2, 512)
                    i_slice = slab[:1024].view(torch.int32).view(2, 512)
                    torch.ops.b12x.row_topk(p.handle, s, l, g, v_slice, i_slice)
                    return v_slice, i_slice

                v_c, i_c = _compiled_offset_topk(
                    scores,
                    lengths,
                    ids,
                    slab_compiled,
                    torch.tensor(1024, dtype=torch.int64, device="cpu"),
                )
                torch.cuda.synchronize(device)
                assert launcher_calls == 1
                for r in range(2):
                    _assert_pair_multiset_match(v_c[r], i_c[r], out_v[r], out_i[r])
                with (
                    torch._dynamo.config.patch(error_on_recompile=True),
                    pytest.raises(RuntimeError, match="Runtime assertion failed"),
                ):
                    _compiled_offset_topk(
                        scores,
                        lengths,
                        ids,
                        slab_compiled,
                        torch.tensor(512, dtype=torch.int64, device="cpu"),
                    )
                assert launcher_calls == 1
        finally:
            torch._dynamo.reset()

        # Autograd rejection on real CUDA tensors
        scores_grad = scores.clone().requires_grad_(True)
        out_v_grad = out_v.clone().requires_grad_(True)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            bound(scores_grad, lengths, ids, out_v, out_i)
        with pytest.raises(RuntimeError, match="destination out_values"):
            bound(scores, lengths, ids, out_v_grad, out_i)
        with torch.no_grad():
            bound(scores_grad, lengths, ids, out_v, out_i)
            with pytest.raises(RuntimeError, match="destination out_values"):
                bound(scores, lengths, ids, out_v_grad, out_i)
        with torch.inference_mode():
            bound(scores_grad, lengths, ids, out_v, out_i)
            with pytest.raises(RuntimeError, match="destination out_values"):
                bound(scores, lengths, ids, out_v_grad, out_i)

        # Lazy negated view rejection on real CUDA tensors
        with pytest.raises(ValueError, match="negated or conjugated"):
            bound(torch._neg_view(scores), lengths, ids, out_v, out_i)
        with pytest.raises(ValueError, match="negated or conjugated"):
            bound(scores, lengths, ids, torch._neg_view(out_v), out_i)

        # Shrunken backing storage rejection on real CUDA tensor
        shrunk = torch.empty((2, 512), dtype=torch.float32, device=device)
        shrunk.untyped_storage().resize_(0)
        with pytest.raises(ValueError, match="backing storage"):
            bound(scores, lengths, ids, shrunk, out_i)


@pytest.mark.skipif(
    _supported_cuda_ordinal() is None,
    reason="requires supported b12x SM12x CUDA device",
)
@pytest.mark.parametrize(
    ("topk", "width"),
    [
        (512, 256),
        (512, 4096),
        (1024, 4096),
        (2048, 4096),
    ],
)
def test_cuda_exact_pair_selection_edge_cases_and_disjoint_slices(topk, width):
    ordinal = _supported_cuda_ordinal()
    assert ordinal is not None
    device = torch.device("cuda", ordinal)
    rows = 8
    q = row_topk.RowTopKQuery(rows=rows, width=width, topk=topk)

    gen = torch.Generator(device="cpu").manual_seed(1234 + topk + width)
    host_scores = torch.randn((rows, width), generator=gen, dtype=torch.float32)
    host_ids = (
        torch.arange(width, dtype=torch.int32).unsqueeze(0).repeat(rows, 1) * 5 + 3
    )
    # Row 0: negative length -> clamped to 0
    # Row 1: zero length
    # Row 2: length > width -> clamped to width
    # Row 3: partial underfull length
    # Row 4: full width with finite scores and negative candidate IDs (-1, -2, -7, INT32_MIN)
    # Row 5: all equal scores (tie stress)
    # Row 6: +/-inf and -0.0 with large non-negative IDs including INT32_MAX
    # Row 7: exact min(width, topk) boundary
    host_lengths = torch.tensor(
        [-17, 0, width + 99, min(37, width), width, width, width, min(width, topk)],
        dtype=torch.int32,
    )
    host_scores[4] = torch.linspace(-10.0, 100.0, width, dtype=torch.float32)
    host_ids[4, -1] = -2
    host_ids[4, -2] = -7
    host_ids[4, -3] = -(2**31)
    host_ids[4, -4] = -1
    host_ids[4, -5] = 0

    host_scores[5].fill_(1.25)
    host_ids[5] = torch.full((width,), 77, dtype=torch.int32)

    host_scores[6] = torch.linspace(-5.0, 5.0, width, dtype=torch.float32)
    host_scores[6, 0] = float("inf")
    host_scores[6, 1] = float("-inf")
    host_scores[6, 2] = -0.0
    host_ids[6, 0] = 2**31 - 1

    scores = host_scores.to(device)
    lengths = host_lengths.to(device)
    ids = host_ids.to(device)

    # Disjoint same-storage output buffers
    slab = torch.empty((2 * rows * topk,), dtype=torch.float32, device=device)
    out_v = slab[: rows * topk].view(rows, topk)
    out_i = slab[rows * topk :].view(torch.int32).view(rows, topk)

    p = row_topk.plan(q, device=device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p.request(
                    name=f"edge_k{topk}_w{width}",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(scores, lengths, ids, out_v, out_i),
                        owners=(scores, lengths, ids, out_v, out_i),
                    ),
                ),
            )
        )
        out_v.fill_(12345.0)
        out_i.fill_(-999)
        row_topk.topk(p, scores, lengths, ids, out_v, out_i)
        torch.cuda.synchronize(device)

        for r in range(rows):
            eff_len = max(0, min(int(host_lengths[r].item()), width))
            keep = min(eff_len, topk)
            if keep == 0:
                assert torch.isneginf(out_v[r]).all()
                assert (out_i[r] == -1).all()
                continue
            exp_vals, exp_pos = host_scores[r, :eff_len].topk(keep)
            raw_ids = host_ids[r].gather(0, exp_pos)
            exp_ids = torch.where(raw_ids >= 0, raw_ids, torch.full_like(raw_ids, -1))
            if keep < topk:
                pad = topk - keep
                exp_vals = torch.cat(
                    (exp_vals, torch.full((pad,), float("-inf"), dtype=torch.float32))
                )
                exp_ids = torch.cat(
                    (exp_ids, torch.full((pad,), -1, dtype=torch.int32))
                )
            _assert_pair_multiset_match(out_v[r], out_i[r], exp_vals, exp_ids)


@pytest.mark.skipif(
    _supported_cuda_ordinal() is None,
    reason="requires supported b12x SM12x CUDA device",
)
def test_cuda_torch_compile_multi_plan_symint_handle_and_graph_replay(monkeypatch):
    ordinal = _supported_cuda_ordinal()
    assert ordinal is not None
    device = torch.device("cuda", ordinal)
    q1 = row_topk.RowTopKQuery(rows=2, width=1024, topk=512)
    q2 = row_topk.RowTopKQuery(rows=2, width=1024, topk=512)
    scores = torch.randn((2, 1024), dtype=torch.float32, device=device)
    lengths = torch.tensor([1024, 600], dtype=torch.int32, device=device)
    ids = torch.arange(1024, dtype=torch.int32, device=device).repeat(2, 1)
    out_v = torch.empty((2, 512), dtype=torch.float32, device=device)
    out_i = torch.empty((2, 512), dtype=torch.int32, device=device)

    p1 = row_topk.plan(q1, device=device)
    p2 = row_topk.plan(q2, device=device)
    graph = torch.cuda.CUDAGraph()
    torch._dynamo.reset()

    seen_handles: list[object] = []
    orig_resolve = row_topk_api._resolve_fake_plan

    def spy_resolve(handle, component_id, tensor_device):
        seen_handles.append(handle)
        return orig_resolve(handle, component_id, tensor_device)

    monkeypatch.setattr(row_topk_api, "_resolve_fake_plan", spy_resolve)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p1.request(
                    name="plan1",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(scores, lengths, ids, out_v, out_i),
                        owners=(scores, lengths, ids, out_v, out_i),
                    ),
                ),
                p2.request(
                    name="plan2",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(scores, lengths, ids, out_v, out_i),
                        owners=(scores, lengths, ids, out_v, out_i),
                    ),
                ),
            )
        )

        def compiled_entry(handle, s, l, g, ov, oi):
            torch.ops.b12x.row_topk(handle, s, l, g, ov, oi)
            return ov, oi

        fn = torch.compile(compiled_entry, fullgraph=True, dynamic=None)
        # Calling with two distinct plan handles promotes handle to a backed SymInt
        fn(p1.handle, scores, lengths, ids, out_v, out_i)
        fn(p2.handle, scores, lengths, ids, out_v, out_i)
        assert any(isinstance(h, torch.SymInt) for h in seen_handles)

        capture_stream = torch.cuda.Stream(device=device)
        with (
            torch.cuda.device(device),
            session.capture(),
            torch.cuda.graph(graph, stream=capture_stream),
        ):
            fn(p2.handle, scores, lengths, ids, out_v, out_i)
        session.freeze()
        try:
            scores.mul_(-1.0)
            torch.cuda.synchronize(device)
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            with torch.cuda.device(device):
                graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            for r in range(2):
                eff_len = int(lengths[r].item())
                exp_v, exp_pos = scores[r, :eff_len].cpu().topk(512)
                exp_id = ids[r].cpu().gather(0, exp_pos)
                _assert_pair_multiset_match(out_v[r], out_i[r], exp_v, exp_id)
        finally:
            graph.reset()
            torch._dynamo.reset()
