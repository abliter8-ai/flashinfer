"""Contract, alignment, launch-geometry, fake-op, and CUDA parity tests for peer_record_gather."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import device as device_utils
from b12x.comm import peer_record_gather
from b12x.comm.peer_record_gather import api as gather_api
from b12x.comm.peer_record_gather import _preparation as gather_prep
from b12x.comm.peer_record_gather import _stage as stage_mod
from b12x.preparation import PreparationSession, PreparedCall


def _make_gather_query(**overrides):
    opts = dict(rows=2, topk=5, world_size=4, peer_records=16, record_bytes=64)
    opts.update(overrides)
    return peer_record_gather.PeerRecordGatherQuery(**opts)


def _make_stage_query(**overrides):
    opts = dict(
        rows=2,
        topk=4,
        world_size=3,
        page_size=4,
        table_columns=3,
        peer_pages=4,
        capacity=12,
        record_bytes=36,
    )
    opts.update(overrides)
    return peer_record_gather.InterleavedStageQuery(**opts)


def _cpu_gather_tensors(q, *, out_dtype=torch.uint8):
    return (
        torch.zeros((q.world_size,), dtype=torch.int64),
        torch.zeros((q.rows, q.topk), dtype=torch.int32),
        torch.zeros((q.rows, q.topk), dtype=torch.int32),
        torch.zeros((q.rows,), dtype=torch.int32),
        torch.zeros((q.rows, q.topk, q.record_bytes), dtype=out_dtype),
    )


def _cpu_stage_tensors(q, *, out_dtype=torch.uint8):
    return (
        torch.zeros((q.world_size,), dtype=torch.int64),
        torch.zeros((q.table_columns,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int64),
        torch.zeros((q.rows, q.topk), dtype=torch.int32),
        torch.zeros((q.rows, q.topk), dtype=torch.int32),
        torch.zeros((q.rows,), dtype=torch.int32),
        torch.zeros((q.capacity, q.record_bytes), dtype=out_dtype),
    )


def _install_fake_prepared(plan, state, *, ordinal: int = 0):
    object.__setattr__(
        plan,
        "_prepared",
        SimpleNamespace(
            device=SimpleNamespace(ordinal=ordinal),
            selection=None,
            state=state,
            closed=False,
        ),
    )
    return plan


def test_is_supported_validates_device_and_cuda(monkeypatch):
    monkeypatch.setattr(gather_api, "has_triton", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert peer_record_gather.is_supported() is False
    assert peer_record_gather.is_supported("cuda:0") is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert peer_record_gather.is_supported() is True
    assert peer_record_gather.is_supported(0) is True
    assert peer_record_gather.is_supported(1) is True
    assert peer_record_gather.is_supported("cuda") is True
    assert peer_record_gather.is_supported("cuda:0") is True
    assert peer_record_gather.is_supported(torch.device("cuda", 1)) is True

    for bad in (
        True,
        False,
        -1,
        2,
        "cpu",
        torch.device("cpu"),
        "cuda:2",
        "cuda:-1",
        "not_a_device",
        object(),
    ):
        assert peer_record_gather.is_supported(bad) is False

    monkeypatch.setattr(gather_api, "has_triton", lambda: False)
    assert peer_record_gather.is_supported("cuda:0") is False


def test_plan_and_config_entry_point_validation():
    q_g = _make_gather_query()
    q_s = _make_stage_query()

    with pytest.raises(TypeError, match="PeerRecordGatherQuery"):
        peer_record_gather.plan(q_s, device="cuda:0")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="InterleavedStageQuery"):
        peer_record_gather.plan_interleaved_stage(q_g, device="cuda:0")
    with pytest.raises(TypeError, match="device"):
        peer_record_gather.plan(q_g, device=True)
    with pytest.raises(TypeError, match="device"):
        peer_record_gather.plan_interleaved_stage(q_s, device=False)
    with pytest.raises(ValueError, match="CUDA"):
        peer_record_gather.plan(q_g, device="cpu")
    with pytest.raises(ValueError, match="CUDA"):
        peer_record_gather.plan_interleaved_stage(q_s, device="cpu")
    with pytest.raises(ValueError, match="CUDA"):
        peer_record_gather.plan(q_g, device="cuda:-1")

    with pytest.raises(ValueError, match="block geometry"):
        stage_mod._validate_config(q_s, stage_mod._Config(8.0), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block geometry"):
        stage_mod._validate_config(q_s, stage_mod._Config(True), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block geometry"):
        stage_mod.compile_stage(stage_mod.TUNING.encode_query(q_s), 8.0, 0)

    for bad_ordinal in (None, True, False, -1, 1.5, "0"):
        with pytest.raises(ValueError, match="ordinal"):
            gather_prep.compile_gather(
                gather_prep.TUNING.encode_query(q_g), bad_ordinal
            )
        with pytest.raises(ValueError, match="ordinal"):
            stage_mod.compile_stage(stage_mod.TUNING.encode_query(q_s), 8, bad_ordinal)

    g_tensors = _cpu_gather_tensors(q_g)
    s_tensors = _cpu_stage_tensors(q_s)
    fake_plan_like = SimpleNamespace(handle=123456)
    with pytest.raises(TypeError, match="Plan"):
        peer_record_gather.gather(fake_plan_like, *g_tensors)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Plan"):
        peer_record_gather.bind(fake_plan_like)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Plan"):
        peer_record_gather.stage_interleaved_records(
            fake_plan_like, *s_tensors, first=True
        )
    p_s = peer_record_gather.plan_interleaved_stage(q_s, device="cuda:0")
    with pytest.raises(TypeError, match="first"):
        peer_record_gather.stage_interleaved_records(p_s, *s_tensors, first=1)


def test_materialize_validates_ordinal_and_scopes_load_programs(monkeypatch):
    q_g = _make_gather_query()
    q_s = _make_stage_query()
    events: list[tuple[str, int]] = []

    class _TrackedDevice:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            events.append(("enter", self.dev))

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", self.dev))
            return False

    monkeypatch.setattr(torch.cuda, "device", _TrackedDevice)
    monkeypatch.setattr(
        gather_prep, "compile_gather", lambda payload, ordinal: ("gather", ordinal)
    )
    monkeypatch.setattr(
        stage_mod, "compile_stage", lambda payload, tile, ordinal: ("stage", ordinal)
    )
    monkeypatch.setattr(
        gather_prep, "load_programs", lambda state: events.append(("load", state[1]))
    )
    monkeypatch.setattr(
        stage_mod, "load_programs", lambda state: events.append(("load", state[1]))
    )

    p_g = peer_record_gather.plan(q_g, device="cuda:1")
    p_s = peer_record_gather.plan_interleaved_stage(q_s, device="cuda:1")
    sel_s = SimpleNamespace(config=stage_mod._Config(8))

    for bad_detected in (
        SimpleNamespace(ordinal=None),
        SimpleNamespace(ordinal=True),
        SimpleNamespace(ordinal=-1),
        SimpleNamespace(ordinal=0),
    ):
        with pytest.raises(ValueError):
            p_g._materialize(None, bad_detected)
        with pytest.raises(ValueError):
            p_s._materialize(sel_s, bad_detected)

    events.clear()
    assert p_g._materialize(None, SimpleNamespace(ordinal=1)) == ("gather", 1)
    assert events == [("enter", 1), ("load", 1), ("exit", 1)]

    events.clear()
    assert p_s._materialize(sel_s, SimpleNamespace(ordinal=1)) == ("stage", 1)
    assert events == [("enter", 1), ("load", 1), ("exit", 1)]


def test_bounded_byte_and_chunked_word_launch_geometry(monkeypatch):
    pytest.importorskip("triton")
    from b12x.comm.peer_record_gather import _kernel as gather_kernel

    # Query boundary: rows * topk must stay within CUDA gridDim.x < 2**31.
    q_max_grid_x = _make_gather_query(
        rows=(1 << 31) - 1, topk=1, world_size=1, peer_records=1, record_bytes=1
    )
    assert q_max_grid_x.rows * q_max_grid_x.topk == (1 << 31) - 1
    with pytest.raises(ValueError, match="int32"):
        _make_gather_query(
            rows=1 << 30, topk=2, world_size=1, peer_records=1, record_bytes=1
        )

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )

    warmup_calls: list[tuple[str, tuple, tuple]] = []

    def _make_fake_warmup(name):
        def _warmup(*args, **kwargs):
            warmup_calls.append((name, args, tuple(kwargs["grid"])))
            launcher = SimpleNamespace(__b12x_programs__=(ProgramKey("triton", name),))
            return launcher

        return _warmup

    monkeypatch.setattr(
        gather_kernel._gather_records, "warmup", _make_fake_warmup("byte")
    )
    monkeypatch.setattr(
        gather_kernel._gather_records_words_chunked,
        "warmup",
        _make_fake_warmup("chunked"),
    )

    cache = PreparationProgramCache()
    try:
        with cache.activate():
            q_big_byte = _make_gather_query(rows=2, topk=3, record_bytes=1_048_577)
            state_byte = gather_prep.compile_gather(
                gather_prep.TUNING.encode_query(q_big_byte), 0
            )
            assert state_byte.word_mode == 0

            q_huge_byte = _make_gather_query(
                rows=1, topk=1, peer_records=1, record_bytes=(1 << 30) + 1
            )
            gather_prep.compile_gather(gather_prep.TUNING.encode_query(q_huge_byte), 0)

            q_huge_word = _make_gather_query(
                rows=1, topk=1, peer_records=1, record_bytes=1 << 30
            )
            state_word = gather_prep.compile_gather(
                gather_prep.TUNING.encode_query(q_huge_word), 0
            )
            assert state_word.word_mode == 2
    finally:
        cache.clear()

    assert warmup_calls[0][0] == "byte"
    assert warmup_calls[0][1][-1] == gather_prep._BYTE_CHUNK
    assert warmup_calls[0][2] == (6, 257, 1)

    assert warmup_calls[1][0] == "byte"
    assert warmup_calls[1][1][-1] == gather_prep._BYTE_CHUNK
    assert warmup_calls[1][2] == (1, gather_prep._MAX_GRID_Y, 1)

    assert warmup_calls[2][0] == "chunked"
    assert warmup_calls[2][2] == (1, gather_prep._MAX_GRID_Y, 1)


def test_cpu_alignment_stride_storage_aliasing_and_autograd_contracts():
    cpu = torch.device("cpu")
    q_word = _make_gather_query(
        rows=1, topk=1, world_size=2, peer_records=4, record_bytes=64
    )
    bases, owners, slots, counts, out = _cpu_gather_tensors(q_word)
    gather_prep._validate(q_word, cpu, bases, owners, slots, counts, out)

    # 1, 2, 3 byte offsets must fail closed in word mode; 4-byte offset and unit-dim weird stride pass.
    raw = torch.zeros(128, dtype=torch.uint8)
    for off in (1, 2, 3):
        bad_out = raw[off : off + 64].view(1, 1, 64)
        assert bad_out.is_contiguous()
        with pytest.raises(ValueError, match="4-byte aligned"):
            gather_prep._validate(q_word, cpu, bases, owners, slots, counts, bad_out)
    ok_out4 = raw[4:68].view(1, 1, 64)
    gather_prep._validate(q_word, cpu, bases, owners, slots, counts, ok_out4)

    unit_stride_out = raw[:64].as_strided((1, 1, 64), (1, 1, 1))
    assert unit_stride_out.is_contiguous()
    gather_prep._validate(q_word, cpu, bases, owners, slots, counts, unit_stride_out)
    assert gather_prep._as_word_view(unit_stride_out).shape == (16,)

    # Byte mode accepts 1-byte offset.
    q_byte = _make_gather_query(
        rows=1, topk=1, world_size=2, peer_records=4, record_bytes=63
    )
    b_bases, b_owners, b_slots, b_counts, _ = _cpu_gather_tensors(q_byte)
    odd_out = raw[1:64].view(1, 1, 63)
    gather_prep._validate(q_byte, cpu, b_bases, b_owners, b_slots, b_counts, odd_out)

    # Misaligned metadata via frombuffer offset=1 must fail closed.
    raw_meta = bytearray(64)
    misaligned_owners = torch.frombuffer(
        raw_meta, dtype=torch.int32, count=1, offset=1
    ).view(1, 1)
    with pytest.raises(ValueError, match="4-byte aligned"):
        gather_prep._validate(q_word, cpu, bases, misaligned_owners, slots, counts, out)

    # Shrunken storage bounds, sparse/nested/neg views, and metadata aliasing fail closed.
    shrunk = torch.zeros((1, 1, 64), dtype=torch.uint8)
    shrunk.untyped_storage().resize_(16)
    with pytest.raises(ValueError, match="backing storage bounds"):
        gather_prep._validate(q_word, cpu, bases, owners, slots, counts, shrunk)
    tensor_like = SimpleNamespace(
        shape=(1, 1),
        dtype=torch.int32,
        device=cpu,
        is_contiguous=lambda: True,
        data_ptr=lambda: 16,
        view=lambda *_a: None,
    )
    with pytest.raises(TypeError, match="torch.Tensor"):
        gather_prep._validate(q_word, cpu, bases, tensor_like, slots, counts, out)
    with pytest.raises(ValueError, match="strided non-nested"):
        gather_prep._validate(
            q_word, cpu, bases, owners.to_sparse(), slots, counts, out
        )
    with pytest.raises(ValueError, match="lazy negated"):
        gather_prep._validate(
            q_word, cpu, bases, torch._neg_view(owners), slots, counts, out
        )

    alias_pool = torch.zeros(128, dtype=torch.uint8)
    alias_owners = alias_pool[:4].view(torch.int32).view(1, 1)
    alias_out = alias_pool[:64].view(1, 1, 64)
    with pytest.raises(ValueError, match="must not overlap"):
        gather_prep._validate(
            q_word, cpu, bases, alias_owners, slots, counts, alias_out
        )

    # FP8 output with requires_grad=True fails closed even inside no_grad().
    grad_out = torch.zeros((1, 1, 64), dtype=torch.float8_e4m3fn, requires_grad=True)
    with pytest.raises(RuntimeError, match="must not require grad"):
        gather_prep._validate(q_word, cpu, bases, owners, slots, counts, grad_out)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="must not require grad"):
            gather_prep._validate(q_word, cpu, bases, owners, slots, counts, grad_out)

    # Staging alignment, aliasing, and autograd contracts.
    q_s = _make_stage_query(rows=1, topk=2, world_size=2, capacity=2, record_bytes=36)
    s_peers, s_table, s_end, s_tokens, s_slots, s_counts, s_out = _cpu_stage_tensors(
        q_s
    )
    stage_mod._validate_stage(
        q_s, cpu, s_peers, s_table, s_end, s_tokens, s_slots, s_counts, s_out, True
    )
    raw_s = torch.zeros(128, dtype=torch.uint8)
    with pytest.raises(ValueError, match="4-byte aligned"):
        stage_mod._validate_stage(
            q_s,
            cpu,
            s_peers,
            s_table,
            s_end,
            s_tokens,
            s_slots,
            s_counts,
            raw_s[2 : 2 + 72].view(2, 36),
            True,
        )
    s_grad_out = torch.zeros((2, 36), dtype=torch.float8_e4m3fn, requires_grad=True)
    with pytest.raises(RuntimeError, match="must not require grad"):
        stage_mod._validate_stage(
            q_s,
            cpu,
            s_peers,
            s_table,
            s_end,
            s_tokens,
            s_slots,
            s_counts,
            s_grad_out,
            True,
        )


def test_fake_ops_and_autograd_dispatch_validate_contracts():
    q_g = _make_gather_query(
        rows=2, topk=4, world_size=3, peer_records=8, record_bytes=64
    )
    q_s = _make_stage_query()
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    p_g = _install_fake_prepared(
        peer_record_gather.plan(q_g, device=dev0),
        gather_prep._State(q_g, dev0, object(), 1, 8),
        ordinal=0,
    )
    p_s = _install_fake_prepared(
        peer_record_gather.plan_interleaved_stage(q_s, device=dev0),
        stage_mod._State(q_s, dev0, object(), (), 8),
        ordinal=0,
    )
    p_unprepared = peer_record_gather.plan(q_g, device=dev0)
    p_unprepared_any = peer_record_gather.plan(q_g, device="cuda")
    p_s_unprepared = peer_record_gather.plan_interleaved_stage(q_s, device=dev0)
    p_s_unprepared_any = peer_record_gather.plan_interleaved_stage(q_s, device="cuda")
    p_g_closed = _install_fake_prepared(
        peer_record_gather.plan(q_g, device=dev0),
        gather_prep._State(q_g, dev0, object(), 1, 8),
        ordinal=0,
    )
    p_g_closed._prepared.closed = True
    p_s_closed = _install_fake_prepared(
        peer_record_gather.plan_interleaved_stage(q_s, device=dev0),
        stage_mod._State(q_s, dev0, object(), (), 8),
        ordinal=0,
    )
    p_s_closed._prepared.closed = True

    with FakeTensorMode():
        g_bases = torch.empty((q_g.world_size,), dtype=torch.int64, device=dev0)
        g_owners = torch.empty((q_g.rows, q_g.topk), dtype=torch.int32, device=dev0)
        g_slots = torch.empty((q_g.rows, q_g.topk), dtype=torch.int32, device=dev0)
        g_counts = torch.empty((q_g.rows,), dtype=torch.int32, device=dev0)
        g_out = torch.empty(
            (q_g.rows, q_g.topk, q_g.record_bytes),
            dtype=torch.float8_e4m3fn,
            device=dev0,
        )

        # Valid fake gather passes without touching data_ptr().
        assert (
            peer_record_gather.gather(p_g, g_bases, g_owners, g_slots, g_counts, g_out)
            is g_out
        )

        # Fresh unprepared plans trace cleanly via declared metadata without materializing.
        assert (
            peer_record_gather.gather(
                p_unprepared, g_bases, g_owners, g_slots, g_counts, g_out
            )
            is g_out
        )
        assert p_unprepared._prepared is None
        assert (
            peer_record_gather.gather(
                p_unprepared_any, g_bases, g_owners, g_slots, g_counts, g_out
            )
            is g_out
        )
        assert p_unprepared_any._prepared is None
        with pytest.raises(ValueError, match="device"):
            peer_record_gather.gather(
                p_unprepared,
                g_bases,
                g_owners,
                g_slots,
                g_counts,
                torch.empty_like(g_out, device=dev1),
            )
        with pytest.raises(ValueError, match="device"):
            peer_record_gather.gather(
                p_unprepared_any,
                g_bases,
                g_owners,
                g_slots,
                g_counts,
                torch.empty_like(g_out, device=torch.device("cpu")),
            )
        with pytest.raises(ValueError, match="contiguous"):
            peer_record_gather.gather(
                p_unprepared_any,
                g_bases.to(dev1),
                g_owners,
                g_slots,
                g_counts,
                g_out,
            )
        assert p_unprepared._prepared is None
        assert p_unprepared_any._prepared is None

        # Attached closed _Prepared payloads, wrong-component, unknown handle, wrong device/shape/dtype, misaligned, aliased, autograd fail closed.
        with pytest.raises(RuntimeError, match="released"):
            peer_record_gather.gather(
                p_g_closed, g_bases, g_owners, g_slots, g_counts, g_out
            )
        with pytest.raises(ValueError):
            peer_record_gather.gather(p_s, g_bases, g_owners, g_slots, g_counts, g_out)
        with pytest.raises(RuntimeError, match="live plan"):
            torch.ops.b12x.peer_record_gather(
                999_999_999, g_bases, g_owners, g_slots, g_counts, g_out
            )
        with pytest.raises(ValueError, match="device"):
            peer_record_gather.gather(
                p_g,
                g_bases,
                g_owners,
                g_slots,
                g_counts,
                torch.empty_like(g_out, device=dev1),
            )
        with pytest.raises(ValueError, match="shape"):
            peer_record_gather.gather(
                p_g, g_bases.narrow(0, 0, 1), g_owners, g_slots, g_counts, g_out
            )
        with pytest.raises(TypeError, match="dtype"):
            peer_record_gather.gather(
                p_g, g_bases, g_owners.to(torch.int64), g_slots, g_counts, g_out
            )
        with pytest.raises(ValueError, match="contiguous"):
            peer_record_gather.gather(
                p_g,
                g_bases,
                torch.empty_strided(
                    g_owners.shape,
                    (1, g_owners.shape[0]),
                    dtype=g_owners.dtype,
                    device=dev0,
                ),
                g_slots,
                g_counts,
                g_out,
            )
        raw_fake = torch.empty(g_out.numel() + 8, dtype=torch.uint8, device=dev0)
        with pytest.raises(ValueError, match="4-byte aligned"):
            peer_record_gather.gather(
                p_g,
                g_bases,
                g_owners,
                g_slots,
                g_counts,
                raw_fake.narrow(0, 1, g_out.numel()).view_as(g_out),
            )
        shared_fake = torch.empty(g_out.numel() + 64, dtype=torch.uint8, device=dev0)
        alias_owners = (
            shared_fake.narrow(0, 0, g_owners.numel() * 4)
            .view(torch.int32)
            .view_as(g_owners)
        )
        alias_out = shared_fake.narrow(0, 0, g_out.numel()).view_as(g_out)
        with pytest.raises(ValueError, match="must not overlap"):
            peer_record_gather.gather(
                p_g, g_bases, alias_owners, g_slots, g_counts, alias_out
            )
        grad_fake_out = torch.empty_like(g_out, requires_grad=True)
        with pytest.raises(RuntimeError, match="must not require grad"):
            torch.ops.b12x.peer_record_gather(
                p_g.handle, g_bases, g_owners, g_slots, g_counts, grad_fake_out
            )
        shrunk_fake = torch.empty_like(g_out)
        shrunk_fake.untyped_storage().resize_(16)
        with pytest.raises(ValueError, match="backing storage bounds"):
            peer_record_gather.gather(
                p_g, g_bases, g_owners, g_slots, g_counts, shrunk_fake
            )

        # Fake stage_interleaved_records valid & invalid cases.
        s_peers = torch.empty((q_s.world_size,), dtype=torch.int64, device=dev0)
        s_table = torch.empty((q_s.table_columns,), dtype=torch.int32, device=dev0)
        s_end = torch.empty((1,), dtype=torch.int64, device=dev0)
        s_tokens = torch.empty((q_s.rows, q_s.topk), dtype=torch.int32, device=dev0)
        s_slots = torch.empty((q_s.rows, q_s.topk), dtype=torch.int32, device=dev0)
        s_counts = torch.empty((q_s.rows,), dtype=torch.int32, device=dev0)
        s_out = torch.empty(
            (q_s.capacity, q_s.record_bytes), dtype=torch.float8_e4m3fn, device=dev0
        )

        assert (
            peer_record_gather.stage_interleaved_records(
                p_s,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                s_out,
                first=True,
            )
            is s_out
        )
        assert (
            peer_record_gather.stage_interleaved_records(
                p_s_unprepared,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                s_out,
                first=True,
            )
            is s_out
        )
        assert (
            peer_record_gather.stage_interleaved_records(
                p_s_unprepared_any,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                s_out,
                first=True,
            )
            is s_out
        )
        assert p_s_unprepared._prepared is None
        assert p_s_unprepared_any._prepared is None
        with pytest.raises(ValueError, match="device"):
            peer_record_gather.stage_interleaved_records(
                p_s_unprepared,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                torch.empty_like(s_out, device=dev1),
                first=True,
            )
        with pytest.raises(RuntimeError, match="released"):
            peer_record_gather.stage_interleaved_records(
                p_s_closed,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                s_out,
                first=True,
            )
        with pytest.raises(ValueError):
            peer_record_gather.stage_interleaved_records(
                p_g,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                s_out,
                first=True,
            )
        with pytest.raises(ValueError, match="4-byte aligned"):
            raw_s = torch.empty(s_out.numel() + 8, dtype=torch.uint8, device=dev0)
            peer_record_gather.stage_interleaved_records(
                p_s,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                raw_s.narrow(0, 2, s_out.numel()).view_as(s_out),
                first=True,
            )
        with pytest.raises(RuntimeError, match="must not require grad"):
            torch.ops.b12x.stage_interleaved_records(
                p_s.handle,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                torch.empty_like(s_out, requires_grad=True),
                True,
            )

    # Symbolic storage offsets, symbolic bounds/disjointness, and SymBool staging flag.
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    sym_s = shape_env.create_unbacked_symint()
    torch._check(sym_s >= 0)
    torch._check(sym_s <= 8)
    sym_first = sym_s > 0  # genuine torch.SymBool

    with FakeTensorMode(shape_env=shape_env):
        g_bases = torch.empty((q_g.world_size,), dtype=torch.int64, device=dev0)
        g_slots = torch.empty((q_g.rows, q_g.topk), dtype=torch.int32, device=dev0)
        g_counts = torch.empty((q_g.rows,), dtype=torch.int32, device=dev0)
        sym_pool = torch.empty(4096, dtype=torch.uint8, device=dev0)

        # Provably 4-byte-aligned symbolic offset and provably disjoint shared storage pass.
        sym_i32_pool = sym_pool.view(torch.int32)
        sym_owners_ok = sym_i32_pool.as_strided(
            (q_g.rows, q_g.topk), (q_g.topk, 1), storage_offset=sym_s
        )
        sym_out_ok = sym_pool.as_strided(
            (q_g.rows, q_g.topk, q_g.record_bytes),
            (q_g.topk * q_g.record_bytes, q_g.record_bytes, 1),
            storage_offset=sym_s * 4 + 512,
        )
        assert (
            peer_record_gather.gather(
                p_g, g_bases, sym_owners_ok, g_slots, g_counts, sym_out_ok
            )
            is sym_out_ok
        )

        # Provably misaligned symbolic offset (4*s + 513) must raise ValueError even when disjoint.
        sym_out_misaligned = sym_pool.as_strided(
            (q_g.rows, q_g.topk, q_g.record_bytes),
            (q_g.topk * q_g.record_bytes, q_g.record_bytes, 1),
            storage_offset=sym_s * 4 + 513,
        )
        with pytest.raises(ValueError, match="4-byte aligned"):
            peer_record_gather.gather(
                p_g, g_bases, sym_owners_ok, g_slots, g_counts, sym_out_misaligned
            )

        # Provably out-of-bounds symbolic offset must raise ValueError.
        sym_out_oob = sym_pool.as_strided(
            (q_g.rows, q_g.topk, q_g.record_bytes),
            (q_g.topk * q_g.record_bytes, q_g.record_bytes, 1),
            storage_offset=sym_s * 4 + 4000,
        )
        with pytest.raises(ValueError, match="backing storage bounds"):
            peer_record_gather.gather(
                p_g, g_bases, sym_owners_ok, g_slots, g_counts, sym_out_oob
            )

        # Non-concrete torch.SymBool is rejected consistently before custom-op bool dispatch.
        assert isinstance(sym_first, torch.SymBool)
        s_peers = torch.empty((q_s.world_size,), dtype=torch.int64, device=dev0)
        s_table = torch.empty((q_s.table_columns,), dtype=torch.int32, device=dev0)
        s_end = torch.empty((1,), dtype=torch.int64, device=dev0)
        s_tokens = torch.empty((q_s.rows, q_s.topk), dtype=torch.int32, device=dev0)
        s_slots = torch.empty((q_s.rows, q_s.topk), dtype=torch.int32, device=dev0)
        s_counts = torch.empty((q_s.rows,), dtype=torch.int32, device=dev0)
        s_out = torch.empty(
            (q_s.capacity, q_s.record_bytes), dtype=torch.float8_e4m3fn, device=dev0
        )
        with pytest.raises(TypeError, match="first"):
            peer_record_gather.stage_interleaved_records(
                p_s,
                s_peers,
                s_table,
                s_end,
                s_tokens,
                s_slots,
                s_counts,
                s_out,
                first=sym_first,
            )

    # Deferred symbolic shape equality (unbacked n in [2, 4] for a 3-row plan) and symbolic overlap checks.
    q_g3 = _make_gather_query(
        rows=3, topk=4, world_size=3, peer_records=8, record_bytes=64
    )
    q_s3 = _make_stage_query(rows=3, topk=4, capacity=12)
    p_g3 = _install_fake_prepared(
        peer_record_gather.plan(q_g3, device=dev0),
        gather_prep._State(q_g3, dev0, object(), 1, 8),
        ordinal=0,
    )
    p_s3 = _install_fake_prepared(
        peer_record_gather.plan_interleaved_stage(q_s3, device=dev0),
        stage_mod._State(q_s3, dev0, object(), (), 8),
        ordinal=0,
    )

    # 1) Unbacked n in [2, 4] traces cleanly and records Eq(n, 3) admitting 3 and rejecting 4.
    se_shape_g = ShapeEnv()
    sym_n = se_shape_g.create_unbacked_symint()
    n_sym = sym_n.node.expr
    torch._check(sym_n >= 2)
    torch._check(sym_n <= 4)
    with FakeTensorMode(shape_env=se_shape_g):
        g3_bases = torch.empty((q_g3.world_size,), dtype=torch.int64, device=dev0)
        g3_owners = torch.empty((sym_n, q_g3.topk), dtype=torch.int32, device=dev0)
        g3_slots = torch.empty((q_g3.rows, q_g3.topk), dtype=torch.int32, device=dev0)
        g3_counts = torch.empty((q_g3.rows,), dtype=torch.int32, device=dev0)
        g3_out = torch.empty(
            (q_g3.rows, q_g3.topk, q_g3.record_bytes), dtype=torch.uint8, device=dev0
        )
        assert (
            peer_record_gather.gather(
                p_g3, g3_bases, g3_owners, g3_slots, g3_counts, g3_out
            )
            is g3_out
        )
    g_asserts = se_shape_g.deferred_runtime_asserts[n_sym]
    assert all(bool(ra.expr.subs(n_sym, 3)) for ra in g_asserts)
    assert not all(bool(ra.expr.subs(n_sym, 4)) for ra in g_asserts)

    se_shape_s = ShapeEnv()
    sym_ns = se_shape_s.create_unbacked_symint()
    ns_sym = sym_ns.node.expr
    torch._check(sym_ns >= 2)
    torch._check(sym_ns <= 4)
    with FakeTensorMode(shape_env=se_shape_s):
        s3_peers = torch.empty((q_s3.world_size,), dtype=torch.int64, device=dev0)
        s3_table = torch.empty((q_s3.table_columns,), dtype=torch.int32, device=dev0)
        s3_end = torch.empty((1,), dtype=torch.int64, device=dev0)
        s3_tokens = torch.empty((sym_ns, q_s3.topk), dtype=torch.int32, device=dev0)
        s3_slots = torch.empty((q_s3.rows, q_s3.topk), dtype=torch.int32, device=dev0)
        s3_counts = torch.empty((q_s3.rows,), dtype=torch.int32, device=dev0)
        s3_out = torch.empty(
            (q_s3.capacity, q_s3.record_bytes), dtype=torch.uint8, device=dev0
        )
        assert (
            peer_record_gather.stage_interleaved_records(
                p_s3,
                s3_peers,
                s3_table,
                s3_end,
                s3_tokens,
                s3_slots,
                s3_counts,
                s3_out,
                first=True,
            )
            is s3_out
        )
    s_asserts = se_shape_s.deferred_runtime_asserts[ns_sym]
    assert all(bool(ra.expr.subs(ns_sym, 3)) for ra in s_asserts)
    assert not all(bool(ra.expr.subs(ns_sym, 4)) for ra in s_asserts)

    # Symbolic sum dim (a + b == 3), impossible range [4, 6], wrong rank, and non-contiguous symbolic view.
    se_shape_err = ShapeEnv()
    sym_a = se_shape_err.create_unbacked_symint()
    sym_b = se_shape_err.create_unbacked_symint()
    sym_bad = se_shape_err.create_unbacked_symint()
    sym_nc = se_shape_err.create_unbacked_symint()
    torch._check(sym_a >= 1)
    torch._check(sym_a <= 2)
    torch._check(sym_b >= 1)
    torch._check(sym_b <= 2)
    torch._check(sym_bad >= 4)
    torch._check(sym_bad <= 6)
    torch._check(sym_nc >= 2)
    torch._check(sym_nc <= 4)
    with FakeTensorMode(shape_env=se_shape_err):
        g3_bases = torch.empty((q_g3.world_size,), dtype=torch.int64, device=dev0)
        g3_slots = torch.empty((q_g3.rows, q_g3.topk), dtype=torch.int32, device=dev0)
        g3_counts = torch.empty((q_g3.rows,), dtype=torch.int32, device=dev0)
        g3_out = torch.empty(
            (q_g3.rows, q_g3.topk, q_g3.record_bytes), dtype=torch.uint8, device=dev0
        )
        sum_owners = torch.empty(
            (sym_a + sym_b, q_g3.topk), dtype=torch.int32, device=dev0
        )
        assert (
            peer_record_gather.gather(
                p_g3, g3_bases, sum_owners, g3_slots, g3_counts, g3_out
            )
            is g3_out
        )
        with pytest.raises(ValueError, match="shape"):
            peer_record_gather.gather(
                p_g3,
                g3_bases,
                torch.empty((sym_bad, q_g3.topk), dtype=torch.int32, device=dev0),
                g3_slots,
                g3_counts,
                g3_out,
            )
        with pytest.raises(ValueError, match="shape"):
            peer_record_gather.gather(
                p_g3,
                g3_bases,
                torch.empty((sym_nc,), dtype=torch.int32, device=dev0),
                g3_slots,
                g3_counts,
                g3_out,
            )
        nc_buf = torch.empty((4, q_g3.topk * 2), dtype=torch.int32, device=dev0)
        with pytest.raises(ValueError, match="contiguous"):
            peer_record_gather.gather(
                p_g3,
                g3_bases,
                nc_buf.narrow(0, 0, sym_nc).narrow(1, 0, q_g3.topk),
                g3_slots,
                g3_counts,
                g3_out,
            )

    # 2) Undecidable shared-storage overlap: owners at [0, 32), 512-byte out at 4*s (4 <= s <= 12).
    # s=8 is adjacent and valid; s=7 overlaps and is rejected by the deferred check.
    se_ov = ShapeEnv()
    sym_off = se_ov.create_unbacked_symint()
    off_sym = sym_off.node.expr
    torch._check(sym_off >= 4)
    torch._check(sym_off <= 12)
    with FakeTensorMode(shape_env=se_ov):
        g_bases = torch.empty((q_g.world_size,), dtype=torch.int64, device=dev0)
        g_slots = torch.empty((q_g.rows, q_g.topk), dtype=torch.int32, device=dev0)
        g_counts = torch.empty((q_g.rows,), dtype=torch.int32, device=dev0)
        ov_pool = torch.empty(4096, dtype=torch.uint8, device=dev0)
        ov_owners = ov_pool.narrow(0, 0, 32).view(torch.int32).view(q_g.rows, q_g.topk)
        ov_out = ov_pool.as_strided(
            (q_g.rows, q_g.topk, q_g.record_bytes),
            (q_g.topk * q_g.record_bytes, q_g.record_bytes, 1),
            storage_offset=sym_off * 4,
        )
        assert (
            peer_record_gather.gather(
                p_g, g_bases, ov_owners, g_slots, g_counts, ov_out
            )
            is ov_out
        )
    ov_asserts = se_ov.deferred_runtime_asserts[off_sym]
    assert all(bool(ra.expr.subs(off_sym, 8)) for ra in ov_asserts)
    assert not all(bool(ra.expr.subs(off_sym, 7)) for ra in ov_asserts)

    # Symmetric direction: owners at [544, 576), 512-byte out at [4*s, 4*s + 512) (s=8 valid, s=9 overlaps).
    se_ov_rev = ShapeEnv()
    sym_rev = se_ov_rev.create_unbacked_symint()
    rev_sym = sym_rev.node.expr
    torch._check(sym_rev >= 4)
    torch._check(sym_rev <= 12)
    with FakeTensorMode(shape_env=se_ov_rev):
        g_bases = torch.empty((q_g.world_size,), dtype=torch.int64, device=dev0)
        g_slots = torch.empty((q_g.rows, q_g.topk), dtype=torch.int32, device=dev0)
        g_counts = torch.empty((q_g.rows,), dtype=torch.int32, device=dev0)
        rev_pool = torch.empty(4096, dtype=torch.uint8, device=dev0)
        rev_owners = (
            rev_pool.narrow(0, 544, 32).view(torch.int32).view(q_g.rows, q_g.topk)
        )
        rev_out = rev_pool.as_strided(
            (q_g.rows, q_g.topk, q_g.record_bytes),
            (q_g.topk * q_g.record_bytes, q_g.record_bytes, 1),
            storage_offset=sym_rev * 4,
        )
        assert (
            peer_record_gather.gather(
                p_g, g_bases, rev_owners, g_slots, g_counts, rev_out
            )
            is rev_out
        )
    rev_asserts = se_ov_rev.deferred_runtime_asserts[rev_sym]
    assert all(bool(ra.expr.subs(rev_sym, 8)) for ra in rev_asserts)
    assert not all(bool(ra.expr.subs(rev_sym, 9)) for ra in rev_asserts)

    # Stage op undecidable overlap and provably overlapping symbolic ranges.
    se_ov_stage = ShapeEnv()
    sym_soff = se_ov_stage.create_unbacked_symint()
    soff_sym = sym_soff.node.expr
    sym_always_ov = se_ov_stage.create_unbacked_symint()
    torch._check(sym_soff >= 4)
    torch._check(sym_soff <= 12)
    torch._check(sym_always_ov >= 4)
    torch._check(sym_always_ov <= 7)
    with FakeTensorMode(shape_env=se_ov_stage):
        s_peers = torch.empty((q_s.world_size,), dtype=torch.int64, device=dev0)
        s_table = torch.empty((q_s.table_columns,), dtype=torch.int32, device=dev0)
        s_end = torch.empty((1,), dtype=torch.int64, device=dev0)
        s_slots = torch.empty((q_s.rows, q_s.topk), dtype=torch.int32, device=dev0)
        s_counts = torch.empty((q_s.rows,), dtype=torch.int32, device=dev0)
        s_pool = torch.empty(4096, dtype=torch.uint8, device=dev0)
        s_tok = s_pool.narrow(0, 0, 32).view(torch.int32).view(q_s.rows, q_s.topk)
        s_ov_out = s_pool.as_strided(
            (q_s.capacity, q_s.record_bytes),
            (q_s.record_bytes, 1),
            storage_offset=sym_soff * 4,
        )
        assert (
            peer_record_gather.stage_interleaved_records(
                p_s,
                s_peers,
                s_table,
                s_end,
                s_tok,
                s_slots,
                s_counts,
                s_ov_out,
                first=True,
            )
            is s_ov_out
        )
        s_bad_out = s_pool.as_strided(
            (q_s.capacity, q_s.record_bytes),
            (q_s.record_bytes, 1),
            storage_offset=sym_always_ov * 4,
        )
        with pytest.raises(ValueError, match="must not overlap"):
            peer_record_gather.stage_interleaved_records(
                p_s,
                s_peers,
                s_table,
                s_end,
                s_tok,
                s_slots,
                s_counts,
                s_bad_out,
                first=True,
            )
    soff_asserts = se_ov_stage.deferred_runtime_asserts[soff_sym]
    assert all(bool(ra.expr.subs(soff_sym, 8)) for ra in soff_asserts)
    assert not all(bool(ra.expr.subs(soff_sym, 7)) for ra in soff_asserts)


def test_offline_sm120_compilation_bounds_and_no_pointer_div16():
    pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from b12x.comm.peer_record_gather import _kernel as gather_kernel

    # Verify the JIT decorators explicitly disable pointer alignment specialization on all 4 kernels.
    assert set(gather_kernel._gather_records.do_not_specialize_on_alignment) >= {
        "peer_bases",
        "owners",
        "slots",
        "counts",
        "out",
    }
    assert set(gather_kernel._gather_records_words.do_not_specialize_on_alignment) >= {
        "peer_bases",
        "owners",
        "slots",
        "counts",
        "out",
    }
    assert set(
        gather_kernel._gather_records_words_chunked.do_not_specialize_on_alignment
    ) >= {"peer_bases", "owners", "slots", "counts", "out"}
    assert set(gather_kernel._stage_interleaved.do_not_specialize_on_alignment) >= {
        "Peers",
        "Table",
        "End",
        "Tokens",
        "Slots",
        "Counts",
        "Out",
    }

    target = GPUTarget("cuda", 120, 32)
    cases = [
        (
            gather_kernel._gather_records,
            {
                "peer_bases": "*i64",
                "owners": "*i32",
                "slots": "*i32",
                "counts": "*i32",
                "out": "*u8",
            },
            {
                "TOPK": 4,
                "WORLD": 4,
                "PEER_RECORDS": 16,
                "RECORD_BYTES": 1_048_577,
                "BLOCK": gather_prep._BYTE_CHUNK,
            },
            4,
        ),
        (
            gather_kernel._gather_records_words,
            {
                "peer_bases": "*i64",
                "owners": "*i32",
                "slots": "*i32",
                "counts": "*i32",
                "out": "*i32",
            },
            {
                "TOTAL": 16,
                "TOPK": 4,
                "WORLD": 4,
                "PEER_RECORDS": 16,
                "WORDS": 144,
                "TILE": 8,
                "BLOCK": 256,
            },
            4,
        ),
        (
            gather_kernel._gather_records_words_chunked,
            {
                "peer_bases": "*i64",
                "owners": "*i32",
                "slots": "*i32",
                "counts": "*i32",
                "out": "*i32",
            },
            {
                "TOPK": 4,
                "WORLD": 4,
                "PEER_RECORDS": 16,
                "WORDS": 1 << 28,
                "CHUNK": gather_prep._WORD_CHUNK,
            },
            8,
        ),
        (
            gather_kernel._stage_interleaved,
            {
                "Peers": "*i64",
                "Table": "*i32",
                "End": "*i64",
                "Tokens": "*i32",
                "Slots": "*i32",
                "Counts": "*i32",
                "Out": "*i32",
                "first": "i32",
            },
            {
                "ROWS": 2,
                "TOPK": 4,
                "WORLD": 3,
                "PAGE": 4,
                "COLUMNS": 3,
                "PEER_PAGES": 4,
                "CAPACITY": 12,
                "WORDS": 9,
                "TILE": 8,
                "BLOCK": 16,
            },
            4,
        ),
    ]
    for fn, sig, consts, num_warps in cases:
        compiled = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": num_warps},
        )
        assert len(compiled.asm["cubin"]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_warmup_disables_pointer_div16_and_grid_stride_multi_iteration(
    monkeypatch,
):
    device = torch.device("cuda", 0)
    # 1) Inspect real JIT warmup TTIR on all 4 kernels to prove dtype-placeholder warmup
    # never emits tt.divisibility = 16 pointer assumptions.
    cache = PreparationProgramCache()
    try:
        with cache.activate():
            s_word = gather_prep.compile_gather(
                gather_prep.TUNING.encode_query(
                    _make_gather_query(rows=2, topk=4, record_bytes=64)
                ),
                0,
            )
            s_chunked = gather_prep.compile_gather(
                gather_prep.TUNING.encode_query(
                    _make_gather_query(rows=1, topk=2, record_bytes=32772)
                ),
                0,
            )
            s_byte = gather_prep.compile_gather(
                gather_prep.TUNING.encode_query(
                    _make_gather_query(rows=1, topk=2, record_bytes=8195)
                ),
                0,
            )
            s_stage = stage_mod.compile_stage(
                stage_mod.TUNING.encode_query(_make_stage_query()), 8, 0
            )
            for compiled in (
                s_word.launcher,
                s_chunked.launcher,
                s_byte.launcher,
                s_stage.launch,
            ):
                ttir = compiled.asm["ttir"]
                func_sig = [
                    line for line in ttir.splitlines() if "tt.func public" in line
                ]
                assert func_sig, "expected tt.func public signature in warmup TTIR"
                assert "tt.divisibility = 16" not in func_sig[0]
    finally:
        cache.clear()

    # 2) Cap _MAX_GRID_Y=2 so both 8195-byte (3 byte splits) and 32772-byte (3 word splits)
    # execute >= 2 iterations of the Y grid-stride loop on live CUDA.
    monkeypatch.setattr(gather_prep, "_MAX_GRID_Y", 2)
    for record_bytes, out_off in ((8195, 3), (32772, 4)):
        q = peer_record_gather.PeerRecordGatherQuery(
            rows=2, topk=3, world_size=2, peer_records=4, record_bytes=record_bytes
        )
        storage = torch.randint(
            0, 256, (2, q.peer_records, record_bytes), dtype=torch.uint8, device=device
        )
        bases = torch.tensor(
            [storage[0].data_ptr(), storage[1].data_ptr()],
            dtype=torch.int64,
            device=device,
        )
        owners = torch.tensor([[0, 1, -1], [1, 0, 1]], dtype=torch.int32, device=device)
        slots = torch.tensor([[3, 1, 0], [2, 0, 4]], dtype=torch.int32, device=device)
        counts = torch.tensor([3, 2], dtype=torch.int32, device=device)
        out_pool = torch.full(
            (q.rows * q.topk * record_bytes + out_off + 16,),
            211,
            dtype=torch.uint8,
            device=device,
        )
        out = out_pool[out_off : out_off + q.rows * q.topk * record_bytes].view(
            q.rows, q.topk, record_bytes
        )
        p = peer_record_gather.plan(q, device=device)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    p.request(
                        name=f"stride_{record_bytes}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(bases, owners, slots, counts, out),
                            owners=(storage, bases, owners, slots, counts, out_pool),
                        ),
                    ),
                )
            )
            # Wrap the prepared launcher to verify runtime gridDim.y == 2 (forcing >= 2 split iterations).
            state = p._prepared.state
            real_launcher = state.launcher
            observed_grids: list[tuple[int, ...]] = []

            class _GridRecorder:
                def __getitem__(self, grid):
                    observed_grids.append(tuple(grid))
                    return real_launcher[grid]

            object.__setattr__(state, "launcher", _GridRecorder())
            try:
                peer_record_gather.gather(p, bases, owners, slots, counts, out)
            finally:
                object.__setattr__(state, "launcher", real_launcher)
            torch.cuda.synchronize(device)
            assert observed_grids == [(q.rows * q.topk, 2, 1)]
            expected = torch.zeros((q.rows, q.topk, record_bytes), dtype=torch.uint8)
            expected[0, 0] = storage[0, 3].cpu()
            expected[0, 1] = storage[1, 1].cpu()
            expected[1, 0] = storage[1, 2].cpu()
            expected[1, 1] = storage[0, 0].cpu()
            assert torch.equal(out.cpu(), expected)
            assert (out_pool[:out_off].cpu() == 211).all()
            assert (
                out_pool[out_off + q.rows * q.topk * record_bytes :].cpu() == 211
            ).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "record_bytes,out_byte_offset",
    [
        (1, 1),
        (3, 1),
        (575, 1),
        (4097, 1),
        (8195, 3),
        (576, 4),
        (4100, 4),
        (16388, 4),
        (32772, 4),
    ],
)
def test_cuda_all_gather_modes_and_unaligned_slices(record_bytes, out_byte_offset):
    device = torch.device("cuda", 0)
    assert peer_record_gather.is_supported(device) is True
    assert peer_record_gather.is_supported("cpu") is False

    q = peer_record_gather.PeerRecordGatherQuery(
        rows=2, topk=5, world_size=4, peer_records=7, record_bytes=record_bytes
    )
    storage = torch.randint(
        0, 256, (2, q.peer_records, record_bytes), dtype=torch.uint8, device=device
    )
    bases_pool = torch.zeros(q.world_size + 1, dtype=torch.int64, device=device)
    bases = bases_pool[1:]
    bases.copy_(
        torch.tensor(
            [storage[0].data_ptr(), storage[1].data_ptr(), 0, 1],
            dtype=torch.int64,
            device=device,
        )
    )
    owners_pool = torch.zeros(q.rows * q.topk + 1, dtype=torch.int32, device=device)
    owners = owners_pool[1:].view(q.rows, q.topk)
    owners.copy_(
        torch.tensor(
            [[0, 1, -1, 4, 2], [1, 0, 1, 3, 0]], dtype=torch.int32, device=device
        )
    )
    slots_pool = torch.zeros(q.rows * q.topk + 1, dtype=torch.int32, device=device)
    slots = slots_pool[1:].view(q.rows, q.topk)
    slots.copy_(
        torch.tensor(
            [[0, 6, 0, 0, 1], [3, -1, 7, -1, 2]], dtype=torch.int32, device=device
        )
    )
    counts_pool = torch.zeros(q.rows + 1, dtype=torch.int32, device=device)
    counts = counts_pool[1:]
    counts.copy_(torch.tensor([9, 4], dtype=torch.int32, device=device))

    out_pool = torch.full(
        (q.rows * q.topk * record_bytes + out_byte_offset + 16,),
        173,
        dtype=torch.uint8,
        device=device,
    )
    out = out_pool[
        out_byte_offset : out_byte_offset + q.rows * q.topk * record_bytes
    ].view(q.rows, q.topk, record_bytes)

    p = peer_record_gather.plan(q, device=device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p.request(
                    name="gather_mode",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(bases, owners, slots, counts, out),
                        owners=(
                            storage,
                            bases_pool,
                            owners_pool,
                            slots_pool,
                            counts_pool,
                            out_pool,
                        ),
                    ),
                ),
            )
        )
        peer_record_gather.gather(p, bases, owners, slots, counts, out)
        torch.cuda.synchronize(device)

        expected = torch.zeros((q.rows, q.topk, record_bytes), dtype=torch.uint8)
        expected[0, 0] = storage[0, 0].cpu()
        expected[0, 1] = storage[1, 6].cpu()
        expected[1, 0] = storage[1, 3].cpu()
        assert torch.equal(out.cpu(), expected)
        # Adjacent guard bytes outside the sliced output must remain untouched.
        assert (out_pool[:out_byte_offset].cpu() == 173).all()
        assert (
            out_pool[out_byte_offset + q.rows * q.topk * record_bytes :].cpu() == 173
        ).all()

        # Autograd rejection must fail without mutating destination storage.
        fp8_grad = torch.full(
            (q.rows, q.topk, record_bytes),
            1.0,
            dtype=torch.float8_e4m3fn,
            device=device,
            requires_grad=True,
        )
        before = fp8_grad.detach().view(torch.uint8).clone()
        with pytest.raises(RuntimeError, match="must not require grad"):
            peer_record_gather.gather(p, bases, owners, slots, counts, fp8_grad)
        assert torch.equal(fp8_grad.detach().view(torch.uint8), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_stage_non_pow2_world_and_4byte_sliced_output():
    device = torch.device("cuda", 0)
    # page_size=2, table_columns=2, peer_pages=3 (6 slots/peer), world_size=3, capacity=16:
    # prefix end=15 exercises page_column=0 (valid page 2), page_column=1 (negative page -1),
    # and page_column=2 (missing column >= table_columns), plus a second table with OOB page 3.
    q = _make_stage_query(
        rows=2,
        topk=5,
        world_size=3,
        page_size=2,
        table_columns=2,
        peer_pages=3,
        capacity=16,
        record_bytes=36,
    )
    source = torch.randint(0, 256, (3, 6, 36), dtype=torch.uint8, device=device)
    peers = torch.tensor(
        [source[0].data_ptr(), 0, source[2].data_ptr()],
        dtype=torch.int64,
        device=device,
    )
    table = torch.tensor([2, -1], dtype=torch.int32, device=device)
    end = torch.tensor([15], dtype=torch.int64, device=device)
    # Active entries (within counts=[5, 4]) exercise: valid tokens, null peer (tok=1),
    # token==end (18), token>end (25), negative slot (-1), and OOB slot (6 >= peer_pages*page_size).
    tokens = torch.tensor(
        [[0, 1, 2, 18, 25], [3, 6, 9, 12, 0]], dtype=torch.int32, device=device
    )
    slots = torch.tensor(
        [[4, 0, 5, 1, 0], [-1, 6, 2, 3, 0]], dtype=torch.int32, device=device
    )
    counts = torch.tensor([5, 4], dtype=torch.int32, device=device)

    out_pool = torch.full(
        (q.capacity * q.record_bytes + 8,), 99, dtype=torch.uint8, device=device
    )
    out = out_pool[4 : 4 + q.capacity * q.record_bytes].view(q.capacity, q.record_bytes)

    p = peer_record_gather.plan_interleaved_stage(q, device=device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p.request(
                    name="stage_slice",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            peers, table, end, tokens, slots, counts, out, True
                        ),
                        owners=(
                            source,
                            peers,
                            table,
                            end,
                            tokens,
                            slots,
                            counts,
                            out_pool,
                        ),
                    ),
                ),
            )
        )

        # Prefix mode (end=15 <= capacity=16), first=True populates [0, 15), leaves row 15 untouched.
        out.fill_(77)
        peer_record_gather.stage_interleaved_records(
            p, peers, table, end, tokens, slots, counts, out, first=True
        )
        torch.cuda.synchronize(device)
        expected_prefix = torch.full((q.capacity, 36), 77, dtype=torch.uint8)
        for pos in range(15):
            owner = pos % 3
            local = pos // 3
            page_col = local // 2
            page = [2, -1][page_col] if page_col < 2 else -1
            slot = page * 2 + (local % 2)
            if owner != 1 and 0 <= slot < 6:
                expected_prefix[pos] = source[owner, slot].cpu()
            else:
                expected_prefix[pos].zero_()
        assert torch.equal(out.cpu(), expected_prefix)

        # Out-of-range positive page (page=3 >= peer_pages=3) reads zeros.
        table_oob = torch.tensor([3, 0], dtype=torch.int32, device=device)
        out.fill_(77)
        peer_record_gather.stage_interleaved_records(
            p, peers, table_oob, end, tokens, slots, counts, out, first=True
        )
        torch.cuda.synchronize(device)
        expected_oob = torch.full((q.capacity, 36), 77, dtype=torch.uint8)
        for pos in range(15):
            owner = pos % 3
            local = pos // 3
            page_col = local // 2
            page = [3, 0][page_col] if page_col < 2 else -1
            slot = page * 2 + (local % 2)
            if owner != 1 and 0 <= slot < 6:
                expected_oob[pos] = source[owner, slot].cpu()
            else:
                expected_oob[pos].zero_()
        assert torch.equal(out.cpu(), expected_oob)

        # torch.compile(fullgraph=True) with toggling first=True / first=False preserves prefix on first=False.
        torch._dynamo.reset()

        def compiled_stage_fn(first_flag: bool):
            return peer_record_gather.stage_interleaved_records(
                p, peers, table, end, tokens, slots, counts, out, first=first_flag
            )

        compiled_stage = torch.compile(compiled_stage_fn, fullgraph=True)
        out.fill_(77)
        compiled_stage(True)
        torch.cuda.synchronize(device)
        assert torch.equal(out.cpu(), expected_prefix)

        sentinel = out.clone()
        source.bitwise_xor_(15)
        compiled_stage(False)
        torch.cuda.synchronize(device)
        assert torch.equal(out, sentinel)

        # Selection mode (end=18 > capacity=16) writes rows [0, rows*topk) regardless of first=False.
        end.fill_(18)
        out.fill_(55)
        compiled_stage(False)
        torch.cuda.synchronize(device)
        expected_sel = torch.full((q.capacity, 36), 55, dtype=torch.uint8)
        expected_sel[: q.rows * q.topk].zero_()
        for r in range(q.rows):
            for c in range(int(counts[r])):
                tok = int(tokens[r, c])
                sl = int(slots[r, c])
                if 0 <= tok < 18 and 0 <= sl < 6 and (tok % 3) != 1:
                    expected_sel[r * q.topk + c] = source[tok % 3, sl].cpu()
        assert torch.equal(out.cpu(), expected_sel)
        assert (out_pool[:4].cpu() == 99).all()
        assert (out_pool[4 + q.capacity * q.record_bytes :].cpu() == 99).all()

        # Compiled gather parity + autograd rejection under torch.compile(fullgraph=True).
        q_g = _make_gather_query(
            rows=2, topk=3, world_size=2, peer_records=4, record_bytes=63
        )
        g_src = torch.randint(0, 256, (2, 4, 63), dtype=torch.uint8, device=device)
        g_bases = torch.tensor(
            [g_src[0].data_ptr(), g_src[1].data_ptr()],
            dtype=torch.int64,
            device=device,
        )
        g_owners = torch.tensor(
            [[0, 1, 0], [1, -1, 0]], dtype=torch.int32, device=device
        )
        g_slots = torch.tensor([[2, 3, 1], [0, 0, 3]], dtype=torch.int32, device=device)
        g_counts = torch.tensor([2, 3], dtype=torch.int32, device=device)
        g_out = torch.empty((2, 3, 63), dtype=torch.float8_e4m3fn, device=device)
        p_g = peer_record_gather.plan(q_g, device=device)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as g_session:
            g_session.prepare(
                (
                    p_g.request(
                        name="gather_compiled",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(
                                g_bases, g_owners, g_slots, g_counts, g_out
                            ),
                            owners=(g_src, g_bases, g_owners, g_slots, g_counts, g_out),
                        ),
                    ),
                )
            )
            torch._dynamo.reset()

            def compiled_gather_fn(dst):
                return peer_record_gather.gather(
                    p_g, g_bases, g_owners, g_slots, g_counts, dst
                )

            compiled_gather = torch.compile(compiled_gather_fn, fullgraph=True)
            for xor_val in (0, 29):
                if xor_val:
                    g_src.bitwise_xor_(xor_val)
                compiled_gather(g_out)
                torch.cuda.synchronize(device)
                exp_g = torch.zeros((2, 3, 63), dtype=torch.uint8)
                exp_g[0, 0] = g_src[0, 2].cpu()
                exp_g[0, 1] = g_src[1, 3].cpu()
                exp_g[1, 0] = g_src[1, 0].cpu()
                exp_g[1, 2] = g_src[0, 3].cpu()
                assert torch.equal(g_out.view(torch.uint8).cpu(), exp_g)

            grad_dst = torch.full(
                (2, 3, 63),
                1.0,
                dtype=torch.float8_e4m3fn,
                device=device,
                requires_grad=True,
            )
            before = grad_dst.detach().view(torch.uint8).clone()
            with pytest.raises(RuntimeError, match="must not require grad"):
                compiled_gather(grad_dst)
            assert torch.equal(grad_dst.detach().view(torch.uint8), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_compiled_fresh_plan_and_deferred_symbolic_checks():
    device = torch.device("cuda", 0)

    # 1) Fresh unprepared gather and stage plans trace without preparing, then succeed on first compiled real call.
    q_g = _make_gather_query(
        rows=2, topk=4, world_size=2, peer_records=4, record_bytes=64
    )
    g_src = torch.randint(0, 256, (2, 4, 64), dtype=torch.uint8, device=device)
    g_bases = torch.tensor(
        [g_src[0].data_ptr(), g_src[1].data_ptr()], dtype=torch.int64, device=device
    )
    g_owners = torch.tensor(
        [[0, 1, 0, -1], [1, 0, 1, 0]], dtype=torch.int32, device=device
    )
    g_slots = torch.tensor(
        [[1, 2, 3, 0], [0, 3, 2, 1]], dtype=torch.int32, device=device
    )
    g_counts = torch.tensor([3, 2], dtype=torch.int32, device=device)
    g_out = torch.empty((2, 4, 64), dtype=torch.uint8, device=device)
    p_fresh_g = peer_record_gather.plan(q_g, device=device)

    with FakeTensorMode():
        peer_record_gather.gather(
            p_fresh_g,
            torch.empty((2,), dtype=torch.int64, device=device),
            torch.empty((2, 4), dtype=torch.int32, device=device),
            torch.empty((2, 4), dtype=torch.int32, device=device),
            torch.empty((2,), dtype=torch.int32, device=device),
            torch.empty((2, 4, 64), dtype=torch.uint8, device=device),
        )
    assert p_fresh_g._prepared is None

    # Capture guard still rejects lazy preparation during real execution while tracing leaves plan unprepared.
    p_capture_g = peer_record_gather.plan(q_g, device=device)
    torch._dynamo.reset()
    compiled_capture_g = torch.compile(
        lambda: peer_record_gather.gather(
            p_capture_g, g_bases, g_owners, g_slots, g_counts, g_out
        ),
        fullgraph=True,
    )
    with kernel_resolution_guard("capture"):
        with pytest.raises(RuntimeError, match="kernel resolution is frozen"):
            compiled_capture_g()
    assert p_capture_g._prepared is None

    torch._dynamo.reset()
    compiled_fresh_g = torch.compile(
        lambda: peer_record_gather.gather(
            p_fresh_g, g_bases, g_owners, g_slots, g_counts, g_out
        ),
        fullgraph=True,
    )
    compiled_fresh_g()
    torch.cuda.synchronize(device)
    assert p_fresh_g._prepared is not None
    exp_g = torch.zeros((2, 4, 64), dtype=torch.uint8)
    exp_g[0, 0] = g_src[0, 1].cpu()
    exp_g[0, 1] = g_src[1, 2].cpu()
    exp_g[0, 2] = g_src[0, 3].cpu()
    exp_g[1, 0] = g_src[1, 0].cpu()
    exp_g[1, 1] = g_src[0, 3].cpu()
    assert torch.equal(g_out.cpu(), exp_g)

    q_s = _make_stage_query(
        rows=2,
        topk=4,
        world_size=2,
        page_size=4,
        table_columns=2,
        peer_pages=2,
        capacity=8,
        record_bytes=36,
    )
    s_src = torch.randint(0, 256, (2, 8, 36), dtype=torch.uint8, device=device)
    s_peers = torch.tensor(
        [s_src[0].data_ptr(), s_src[1].data_ptr()], dtype=torch.int64, device=device
    )
    s_table = torch.tensor([0, 1], dtype=torch.int32, device=device)
    s_end = torch.tensor([6], dtype=torch.int64, device=device)
    s_tokens = torch.zeros((2, 4), dtype=torch.int32, device=device)
    s_slots = torch.zeros((2, 4), dtype=torch.int32, device=device)
    s_counts = torch.tensor([4, 4], dtype=torch.int32, device=device)
    s_out = torch.full((8, 36), 55, dtype=torch.uint8, device=device)
    p_fresh_s = peer_record_gather.plan_interleaved_stage(q_s, device=device)

    with FakeTensorMode():
        peer_record_gather.stage_interleaved_records(
            p_fresh_s,
            torch.empty((2,), dtype=torch.int64, device=device),
            torch.empty((2,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int64, device=device),
            torch.empty((2, 4), dtype=torch.int32, device=device),
            torch.empty((2, 4), dtype=torch.int32, device=device),
            torch.empty((2,), dtype=torch.int32, device=device),
            torch.empty((8, 36), dtype=torch.uint8, device=device),
            first=True,
        )
    assert p_fresh_s._prepared is None

    torch._dynamo.reset()
    compiled_fresh_s = torch.compile(
        lambda: peer_record_gather.stage_interleaved_records(
            p_fresh_s,
            s_peers,
            s_table,
            s_end,
            s_tokens,
            s_slots,
            s_counts,
            s_out,
            first=True,
        ),
        fullgraph=True,
    )
    compiled_fresh_s()
    torch.cuda.synchronize(device)
    assert p_fresh_s._prepared is not None
    for pos in range(6):
        assert torch.equal(s_out[pos].cpu(), s_src[pos % 2, pos // 2].cpu())

    # 2) Deferred unbacked shape check under torch.compile(fullgraph=True): 3 rows admitted, 4 rejected.
    q_g3 = _make_gather_query(
        rows=3, topk=4, world_size=2, peer_records=4, record_bytes=64
    )
    g3_owners_pool = torch.tensor(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 0, 0]],
        dtype=torch.int32,
        device=device,
    )
    g3_slots = torch.tensor(
        [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]], dtype=torch.int32, device=device
    )
    g3_counts = torch.tensor([4, 3, 2], dtype=torch.int32, device=device)
    g3_out = torch.empty((3, 4, 64), dtype=torch.uint8, device=device)
    p_g3 = peer_record_gather.plan(q_g3, device=device)

    # 3) Deferred unbacked shared-storage overlap check under torch.compile(fullgraph=True): s=8 valid, s=7 rejected.
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p_g3.request(
                    name="sym_shape_3",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            g_bases, g3_owners_pool[:3], g3_slots, g3_counts, g3_out
                        ),
                        owners=(
                            g_src,
                            g_bases,
                            g3_owners_pool,
                            g3_slots,
                            g3_counts,
                            g3_out,
                        ),
                    ),
                ),
            )
        )
        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            torch._dynamo.reset()

            def compiled_sym_shape(n_tensor):
                n = n_tensor.item()
                torch._check(n >= 2)
                torch._check(n <= 4)
                owners = g3_owners_pool[:n]
                return peer_record_gather.gather(
                    p_g3, g_bases, owners, g3_slots, g3_counts, g3_out
                )

            c_shape = torch.compile(compiled_sym_shape, fullgraph=True)
            n_t = torch.tensor([3], dtype=torch.int64)
            c_shape(n_t)
            torch.cuda.synchronize(device)
            assert torch.equal(g3_out[0, 0].cpu(), g_src[0, 0].cpu())
            assert torch.equal(g3_out[2, 1].cpu(), g_src[0, 3].cpu())
            assert (g3_out[2, 2:].cpu() == 0).all()

            n_t.fill_(4)
            with pytest.raises((RuntimeError, ValueError)):
                c_shape(n_t)

            torch._dynamo.reset()
            shared_buf = torch.zeros(4096, dtype=torch.uint8, device=device)
            shared_buf[:32].view(torch.int32).view(2, 4).copy_(g_owners)
            owners_snapshot = shared_buf[:32].clone()

            def compiled_sym_overlap(s_tensor):
                s = s_tensor.item()
                torch._check(s >= 4)
                torch._check(s <= 12)
                owners = shared_buf[:32].view(torch.int32).view(2, 4)
                out = shared_buf[4 * s : 4 * s + 512].view(2, 4, 64)
                return peer_record_gather.gather(
                    p_fresh_g, g_bases, owners, g_slots, g_counts, out
                )

            c_overlap = torch.compile(
                compiled_sym_overlap, fullgraph=True, backend="aot_eager"
            )
            s_t = torch.tensor([8], dtype=torch.int64)
            out_valid = c_overlap(s_t)
            torch.cuda.synchronize(device)
            assert torch.equal(out_valid.cpu(), exp_g)
            assert torch.equal(shared_buf[:32], owners_snapshot)

            s_t.fill_(7)
            with pytest.raises(RuntimeError, match="Runtime assertion failed"):
                c_overlap(s_t)
            assert torch.equal(shared_buf[:32], owners_snapshot)

        # Real session.release(p) clears _prepared; tracing leaves it unprepared and next compiled call lazily re-prepares.
        session.release(p_g3)
        assert p_g3._prepared is None
        with FakeTensorMode():
            peer_record_gather.gather(
                p_g3,
                torch.empty((2,), dtype=torch.int64, device=device),
                torch.empty((3, 4), dtype=torch.int32, device=device),
                torch.empty((3, 4), dtype=torch.int32, device=device),
                torch.empty((3,), dtype=torch.int32, device=device),
                torch.empty((3, 4, 64), dtype=torch.uint8, device=device),
            )
        assert p_g3._prepared is None
        torch._dynamo.reset()
        compiled_reprep = torch.compile(
            lambda: peer_record_gather.gather(
                p_g3, g_bases, g3_owners_pool[:3], g3_slots, g3_counts, g3_out
            ),
            fullgraph=True,
        )
        g3_out.zero_()
        compiled_reprep()
        torch.cuda.synchronize(device)
        assert p_g3._prepared is not None
        assert torch.equal(g3_out[0, 0].cpu(), g_src[0, 0].cpu())
