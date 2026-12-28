"""Contract and regression tests for b12x.sequence.kda_prefill."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.preparation import PreparationSession
from b12x.preparation.types import MemoryRequirements, Plan, PreparedCall
from b12x.sequence import kda_prefill as op
from b12x.sequence.kda_prefill import _impl, _ops, _segment, _tuning
from ..conftest import require_b12x


def _make_fake_kda_operands(
    *,
    tokens=32,
    seqs=2,
    heads: int = 4,
    slots: int = 18,
    device: str = "cuda:0",
    idx_dtype: torch.dtype = torch.int32,
    a_log_dtype: torch.dtype = torch.float32,
    dt_bias_dtype: torch.dtype = torch.float32,
    segment: bool = False,
):
    q = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    k = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    v = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    raw_g = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    raw_beta = torch.empty((tokens, heads), dtype=torch.bfloat16, device=device)
    A_log = torch.empty((heads,), dtype=a_log_dtype, device=device)
    dt_bias = torch.empty((heads, 128), dtype=dt_bias_dtype, device=device)
    cu_seqlens = torch.empty((seqs + 1,), dtype=torch.int32, device=device)
    ckpt_idx = torch.empty((seqs,), dtype=idx_dtype, device=device)
    ckpt_off = torch.empty((seqs,), dtype=torch.int32, device=device)
    num_seqs = torch.empty((1,), dtype=torch.int32, device=device)
    num_tokens = torch.empty((1,), dtype=torch.int32, device=device)
    scratch = torch.empty((4096,), dtype=torch.uint8, device=device)
    state = torch.empty((slots, heads, 128, 128), dtype=torch.float32, device=device)
    output = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    if segment:
        inputs = [
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            cu_seqlens,
            ckpt_idx,
            ckpt_off,
            num_seqs,
            num_tokens,
        ]
    else:
        init_idx = torch.empty((seqs,), dtype=idx_dtype, device=device)
        final_idx = torch.empty((seqs,), dtype=idx_dtype, device=device)
        inputs = [
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            cu_seqlens,
            init_idx,
            final_idx,
            ckpt_idx,
            ckpt_off,
            num_seqs,
            num_tokens,
        ]
    return inputs, scratch, state, output


def test_caps_rejects_lossy_and_bool_fields():
    base = dict(
        device="cuda:0",
        max_tokens=64,
        max_seqs=2,
        max_state_slots=16,
        heads=4,
    )
    assert op.Caps(**base).head_dim == 128

    for field, bad_values in (
        ("max_tokens", (True, 64.5, "64")),
        ("max_seqs", (True, 2.0, "2")),
        ("max_state_slots", (True, 16.0)),
        ("heads", (True, 4.0)),
        ("head_dim", (128.9, "128", True)),
        ("chunk_tokens", (16.0, "16", True)),
        ("null_state_index", (False, True, -0.5, 0.0, "0")),
    ):
        for bad in bad_values:
            with pytest.raises(TypeError):
                op.Caps(**{**base, field: bad})

    for flag in ("qk_l2norm", "checkpoint_export"):
        for bad in ("False", 1, 0):
            with pytest.raises(TypeError):
                op.Caps(**{**base, flag: bad})


def test_tuning_and_segment_config_reject_non_int_fields():
    query = op.KdaPrefillQuery(
        heads=4,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=False,
        max_tokens=128,
        max_seqs=2,
        max_state_slots=16,
        null_state_index=0,
    )
    valid = op.KdaPrefillConfig(
        backend=_tuning.BACKEND, v_split=64, k_split=1, stages=2, window_tiles=8
    )
    _tuning.TUNING.validate_config(query, valid, None)
    _segment.SEGMENT_TUNING.validate_config(query, valid, None)

    bad_configs = (
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND, v_split=64.0, k_split=1, stages=2, window_tiles=8
        ),
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND, v_split=64, k_split=True, stages=2, window_tiles=8
        ),
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND, v_split=64, k_split=1, stages=2.0, window_tiles=8
        ),
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND, v_split=64, k_split=1, stages=2, window_tiles=8.9
        ),
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND, v_split=64, k_split=1, stages=2, window_tiles="8"
        ),
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND, v_split=64, k_split=1, stages=2, window_tiles=True
        ),
    )
    for bad in bad_configs:
        with pytest.raises(TypeError, match="must be an integer"):
            _tuning.TUNING.validate_config(query, bad, None)
        with pytest.raises(TypeError, match="must be an integer"):
            _segment.SEGMENT_TUNING.validate_config(query, bad, None)


def test_run_scalars_and_public_plan_guards():
    with pytest.raises(TypeError, match="lower_bound must not be a bool"):
        _impl._check_run_scalars(False, None, 1e-6)
    with pytest.raises(TypeError, match="scale must not be a bool"):
        _impl._check_run_scalars(-5.0, True, 1e-6)
    with pytest.raises(TypeError, match="eps must not be a bool"):
        _impl._check_run_scalars(-5.0, None, True)

    # Binding without a Plan raises TypeError instead of AttributeError.
    planless = _impl.Binding(
        _state=None,
        scratch=torch.empty((1,), dtype=torch.uint8),
        band_base=torch.empty((1,), dtype=torch.int32),
        sorted_seq=torch.empty((1,), dtype=torch.int32),
        rank_of=torch.empty((1,), dtype=torch.int32),
        pos_seq=torch.empty((1,), dtype=torch.int32),
        pos_local=torch.empty((1,), dtype=torch.int32),
        window_table=torch.empty((1,), dtype=torch.int32),
        ready_flags=torch.empty((1,), dtype=torch.int32),
        ws=torch.empty((1,), dtype=torch.uint8),
        q=torch.empty((1,), dtype=torch.bfloat16),
        k=torch.empty((1,), dtype=torch.bfloat16),
        v=torch.empty((1,), dtype=torch.bfloat16),
        raw_g=torch.empty((1,), dtype=torch.bfloat16),
        raw_beta=torch.empty((1,), dtype=torch.bfloat16),
        A_log=torch.empty((1,), dtype=torch.float32),
        dt_bias=torch.empty((1,), dtype=torch.float32),
        recurrent_state=torch.empty((1,), dtype=torch.float32),
        cu_seqlens=torch.empty((2,), dtype=torch.int32),
        initial_state_indices=torch.empty((1,), dtype=torch.int32),
        final_state_indices=torch.empty((1,), dtype=torch.int32),
        checkpoint_state_indices=torch.empty((1,), dtype=torch.int32),
        checkpoint_offsets=torch.empty((1,), dtype=torch.int32),
        num_seqs=torch.empty((1,), dtype=torch.int32),
        num_tokens=torch.empty((1,), dtype=torch.int32),
        output=torch.empty((1,), dtype=torch.bfloat16),
        token_capacity=1,
        seq_capacity=1,
        plan=None,
    )
    with pytest.raises(TypeError, match="prepared KDA prefill plan"):
        op.run(planless, lower_bound=-5.0)

    dummy_plan = op.plan(
        op.Caps(
            device="cuda:0",
            max_tokens=32,
            max_seqs=2,
            max_state_slots=16,
            heads=4,
            null_state_index=0,
        )
    )
    with_plan = _impl.Binding(**{**planless.__dict__, "plan": dummy_plan})
    with pytest.raises(TypeError, match="scale must not be a bool"):
        op.run(with_plan, lower_bound=-5.0, scale=True)
    with pytest.raises(TypeError, match="eps must not be a bool"):
        op.run(with_plan, lower_bound=-5.0, eps=True)
    with pytest.raises(TypeError, match="max_live_tokens must be an integer or None"):
        op.run(with_plan, lower_bound=-5.0, max_live_tokens=True)
    with pytest.raises(TypeError, match="max_live_seqs must be an integer or None"):
        op.run(with_plan, lower_bound=-5.0, max_live_seqs=1.5)

    # Segment wrappers reject non-Plan objects with TypeError and bool scalars early.
    t = torch.empty((1,))
    seg_kwargs = dict(
        q=t,
        k=t,
        v=t,
        raw_g=t,
        raw_beta=t,
        A_log=t,
        dt_bias=t,
        cu_seqlens=t,
        checkpoint_state_indices=t,
        checkpoint_offsets=t,
        num_seqs=t,
        num_tokens=t,
        scratch=t,
        pool=t,
        output=t,
    )
    with pytest.raises(TypeError, match="plan must be a Plan"):
        op.segment_summarize(SimpleNamespace(), lower_bound=-5.0, **seg_kwargs)
    with pytest.raises(TypeError, match="plan must be a Plan"):
        op.segment_finalize(SimpleNamespace(), **seg_kwargs)

    seg_plan = op.segment_plan(
        op.Caps(
            device="cuda:0",
            max_tokens=32,
            max_seqs=2,
            max_state_slots=16,
            heads=4,
            null_state_index=0,
        ),
        invocation={},
    )
    with pytest.raises(TypeError, match="eps must not be a bool"):
        op.segment_summarize(seg_plan, lower_bound=-5.0, eps=True, **seg_kwargs)


def test_segment_materialize_and_launch_device_guards(monkeypatch):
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
        _segment,
        "compile_segment",
        lambda q, c, ordinal: (
            events.append(("compile", _current(), ordinal))
            or ("p0", "p1", "p2", "p3", "p4")
        ),
    )
    monkeypatch.setattr(
        _segment,
        "load_programs",
        lambda progs: events.append(("load", _current(), progs)) or progs,
    )
    monkeypatch.setattr(
        _segment,
        "allocate_constant",
        lambda shape, dtype, device: (
            events.append(("alloc", _current(), torch.device(device)))
            or torch.empty(shape, dtype=dtype, device="cpu")
        ),
    )
    monkeypatch.setattr(
        _segment,
        "copy_to_device_constant",
        lambda tensor, device: (
            events.append(("copy", _current(), torch.device(device))) or tensor.clone()
        ),
    )

    caps = op.Caps(
        device=target_device,
        max_tokens=64,
        max_seqs=4,
        max_state_slots=20,
        heads=4,
        null_state_index=0,
    )
    plan = op.segment_plan(caps, invocation={})
    cfg = op.KdaPrefillConfig(
        backend=_tuning.BACKEND,
        v_split=64,
        k_split=1,
        stages=2,
        window_tiles=caps.tiles_capacity,
    )
    selection = SimpleNamespace(config=cfg)

    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        plan._materialize(selection, SimpleNamespace(ordinal=None))
    for bad_ordinal in (-1, 0, 2.0, 256):
        with pytest.raises(ValueError, match="CUDA ordinal"):
            plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))

    caps_cuda1 = op.Caps(
        device=torch.device("cuda", 1),
        max_tokens=64,
        max_seqs=4,
        max_state_slots=20,
        heads=4,
        null_state_index=0,
    )
    plan_cuda1 = op.segment_plan(caps_cuda1, invocation={})
    with pytest.raises(ValueError, match="CUDA ordinal"):
        plan_cuda1._materialize(selection, SimpleNamespace(ordinal=True))
    assert events == []

    state = plan._materialize(selection, SimpleNamespace(ordinal=2))
    assert state.layout.max_windows == 1
    assert events[0] == ("compile", target_device, 2)
    assert events[1][0] == "load" and events[1][1] == target_device
    # All 7 constant allocations/copies ran under target_device.
    const_events = events[2:]
    assert len(const_events) == 7
    assert all(ev[1] == target_device and ev[2] == target_device for ev in const_events)

    # Single-window summarize and finalize both enter torch.cuda.device(output.device)
    # and slice internal index tensors to smaller live seq_capacity (2 < max_seqs=4).
    launch_events: list[tuple[str, torch.device | None, tuple[int, ...]]] = []

    def _rec(tag):
        def _fn(binding, *args):
            launch_events.append(
                (tag, _current(), tuple(binding.initial_state_indices.shape))
            )

        return _fn

    fake_state = _segment._SegmentState(
        query=state.query,
        layout=state.layout,
        full_layout=state.full_layout,
        programs=(
            _rec("prologue"),
            _rec("prepare"),
            _rec("transfer"),
            _rec("local"),
            _rec("finalize"),
        ),
        resources=None,
        submit_lock=threading.Lock(),
        parameter_dtypes=state.parameter_dtypes,
        zero_indices=state.zero_indices,
        identity_indices=state.identity_indices,
        transfer_indices=state.transfer_indices,
        local_indices=state.local_indices,
        output_indices=state.output_indices,
        no_checkpoint_indices=state.no_checkpoint_indices,
        no_checkpoint_offsets=state.no_checkpoint_offsets,
    )

    seen_shapes: list[tuple[int, int, int, int]] = []

    def _fake_bind(
        layout,
        *,
        initial_state_indices,
        final_state_indices,
        checkpoint_state_indices,
        checkpoint_offsets,
        **kwargs,
    ):
        del layout, kwargs
        seen_shapes.append(
            (
                initial_state_indices.numel(),
                final_state_indices.numel(),
                checkpoint_state_indices.numel(),
                checkpoint_offsets.numel(),
            )
        )
        return SimpleNamespace(
            A_log=torch.empty((4,), dtype=torch.float32),
            dt_bias=torch.empty((4, 128), dtype=torch.float32),
            initial_state_indices=initial_state_indices,
        )

    monkeypatch.setattr(_impl, "_bind", _fake_bind)

    fake_out = SimpleNamespace(device=target_device)
    fake_inputs = {
        "q": None,
        "k": None,
        "v": None,
        "raw_g": None,
        "raw_beta": None,
        "A_log": None,
        "dt_bias": None,
        "cu_seqlens": torch.tensor([0, 16, 32], dtype=torch.int32),
        "checkpoint_state_indices": torch.zeros((2,), dtype=torch.int32),
        "checkpoint_offsets": torch.zeros((2,), dtype=torch.int32),
        "num_seqs": None,
        "num_tokens": None,
    }
    fake_state.summarize(
        plan=plan,
        inputs=fake_inputs,
        scratch=None,
        pool=None,
        output=fake_out,
        lower_bound=-5.0,
        scale=None,
        eps=1e-6,
    )
    fake_state.finalize(
        plan=plan,
        inputs=fake_inputs,
        scratch=None,
        pool=None,
        output=fake_out,
    )
    assert seen_shapes == [(2, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2)]
    assert launch_events == [
        ("prologue", target_device, (2,)),
        ("prepare", target_device, (2,)),
        ("transfer", target_device, (2,)),
        ("local", target_device, (2,)),
        ("finalize", target_device, (2,)),
    ]


def test_kda_prefill_and_segment_fake_ops_validate_contracts():
    caps = op.Caps(
        device="cuda:0",
        max_tokens=64,
        max_seqs=4,
        max_state_slots=18,
        heads=4,
        null_state_index=0,
    )
    plan_seq = op.plan(caps)
    plan_seg = op.segment_plan(caps, invocation={})

    # 1. All-Meta dispatch succeeds on real unprepared plans without lazy preparation.
    seq_inputs, seq_sc, seq_st, seq_out = _make_fake_kda_operands(
        tokens=32, seqs=2, heads=4, slots=18, device="meta", segment=False
    )
    assert (
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            32,
            2,
        )
        is None
    )
    assert plan_seq._prepared is None

    seg_inputs, seg_sc, seg_pool, seg_out = _make_fake_kda_operands(
        tokens=32, seqs=2, heads=4, slots=18, device="meta", segment=True
    )
    assert (
        torch.ops.b12x.kda_segment_summarize(
            seg_inputs, seg_sc, seg_pool, seg_out, plan_seg.handle, -5.0, None, 1e-6
        )
        is None
    )
    # segment_finalize allows q=v, k=v read-only aliasing.
    seg_fin_inputs = list(seg_inputs)
    seg_fin_inputs[0] = seg_fin_inputs[2]
    seg_fin_inputs[1] = seg_fin_inputs[2]
    assert (
        torch.ops.b12x.kda_segment_finalize(
            seg_fin_inputs, seg_sc, seg_pool, seg_out, plan_seg.handle
        )
        is None
    )
    assert plan_seg._prepared is None

    # 2. Plan validation failures: unknown handle, wrong component, closed plan, CPU plan.
    with pytest.raises(RuntimeError, match="does not name a live plan"):
        torch.ops.b12x.kda_prefill(
            seq_inputs, seq_sc, seq_st, seq_out, 0, -5.0, None, 1e-6, None, None
        )
    with pytest.raises(ValueError, match="sequence.kda_prefill Plan"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_out,
            plan_seg.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(ValueError, match="sequence.kda_prefill.segment Plan"):
        torch.ops.b12x.kda_segment_finalize(
            seg_inputs, seg_sc, seg_pool, seg_out, plan_seq.handle
        )

    closed_plan = op.plan(caps)
    object.__setattr__(closed_plan, "_prepared", SimpleNamespace(closed=True))
    with pytest.raises(RuntimeError, match="closed"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_out,
            closed_plan.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )

    cpu_plan = Plan(
        contract=SimpleNamespace(component_id="sequence.kda_prefill"),
        query=plan_seq.query,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: None,
        _device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="requires a CUDA device"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_out,
            cpu_plan.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )

    # Prepared plan enforces exact scratch workspace size in fake dispatch without
    # triggering preparation (exact min_scratch passes, min_scratch - 1 fails).
    prepared_plan = op.plan(caps)
    fake_layout = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(nbytes=8192),))
    object.__setattr__(
        prepared_plan,
        "_prepared",
        SimpleNamespace(closed=False, state=SimpleNamespace(layout=fake_layout)),
    )
    exact_sc = torch.empty((8192,), dtype=torch.uint8, device="meta")
    short_sc = torch.empty((8191,), dtype=torch.uint8, device="meta")
    assert (
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            exact_sc,
            seq_st,
            seq_out,
            prepared_plan.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
        is None
    )
    with pytest.raises(ValueError, match="scratch bytes"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            short_sc,
            seq_st,
            seq_out,
            prepared_plan.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )

    # 3. Operand, scalar, live-bound, and aliasing defects fail closed.
    with pytest.raises(ValueError, match="expected 14 input tensors"):
        torch.ops.b12x.kda_prefill(
            seq_inputs[:-1],
            seq_sc,
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(ValueError, match="lower_bound"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_out,
            plan_seq.handle,
            0.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(ValueError, match="max_live_tokens"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            65,
            None,
        )
    # Mutable output aliasing read-only v fails in both prefill and segment finalize.
    with pytest.raises(ValueError, match="must not overlap"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            seq_inputs[2],
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(ValueError, match="must not overlap"):
        torch.ops.b12x.kda_segment_finalize(
            seg_inputs, seg_sc, seg_pool, seg_inputs[2], plan_seg.handle
        )
    # Wrong checkpoint index dtype vs preparation fails with ValueError.
    bad_idx = list(seg_inputs)
    bad_idx[8] = torch.empty((2,), dtype=torch.int64, device="meta")
    with pytest.raises(ValueError, match="differs from preparation"):
        torch.ops.b12x.kda_segment_summarize(
            bad_idx, seg_sc, seg_pool, seg_out, plan_seg.handle, -5.0, None, 1e-6
        )
    # Base operand dtype mismatches raise TypeError (matching eager bind_tensors /
    # scratch_tensor), while rank mismatches raise ValueError.
    dtype_cases = [
        ("q", 0, torch.empty((32, 4, 128), dtype=torch.float32, device="meta")),
        ("raw_beta", 4, torch.empty((32, 4), dtype=torch.float32, device="meta")),
        ("A_log", 5, torch.empty((4,), dtype=torch.float16, device="meta")),
        ("dt_bias", 6, torch.empty((4, 128), dtype=torch.float16, device="meta")),
        ("cu_seqlens", 7, torch.empty((3,), dtype=torch.int64, device="meta")),
        (
            "initial_state_indices",
            8,
            torch.empty((2,), dtype=torch.int16, device="meta"),
        ),
        (
            "checkpoint_offsets",
            11,
            torch.empty((2,), dtype=torch.int64, device="meta"),
        ),
        ("num_seqs", 12, torch.empty((1,), dtype=torch.int64, device="meta")),
        ("num_tokens", 13, torch.empty((1,), dtype=torch.int64, device="meta")),
    ]
    for label, idx, bad_tensor in dtype_cases:
        mut_inputs = list(seq_inputs)
        mut_inputs[idx] = bad_tensor
        with pytest.raises(TypeError, match=f"{label} must have dtype"):
            torch.ops.b12x.kda_prefill(
                mut_inputs,
                seq_sc,
                seq_st,
                seq_out,
                plan_seq.handle,
                -5.0,
                None,
                1e-6,
                None,
                None,
            )
    with pytest.raises(TypeError, match="output must have dtype"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            seq_st,
            torch.empty((32, 4, 128), dtype=torch.float32, device="meta"),
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(TypeError, match="recurrent_state must have dtype"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            seq_sc,
            torch.empty((18, 4, 128, 128), dtype=torch.bfloat16, device="meta"),
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(TypeError, match="scratch must have dtype"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            torch.empty((4096,), dtype=torch.int8, device="meta"),
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(ValueError, match="raw_beta must be 2D"):
        bad_rank = list(seq_inputs)
        bad_rank[4] = torch.empty((32, 4, 1), dtype=torch.bfloat16, device="meta")
        torch.ops.b12x.kda_prefill(
            bad_rank,
            seq_sc,
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    # Multi-dimensional contiguous uint8 scratch matches eager scratch_tensor, while
    # empty or non-contiguous scratch fails with ValueError.
    scratch_2d = torch.empty((2, 2048), dtype=torch.uint8, device="meta")
    assert (
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            scratch_2d,
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
        is None
    )
    with pytest.raises(ValueError, match="scratch bytes"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            torch.empty((0, 16), dtype=torch.uint8, device="meta"),
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    with pytest.raises(ValueError, match="scratch must be contiguous"):
        torch.ops.b12x.kda_prefill(
            seq_inputs,
            torch.empty((4, 2048), dtype=torch.uint8, device="meta")[::2],
            seq_st,
            seq_out,
            plan_seq.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
    # _fake_byte_interval matches tensors.byte_interval on empty and negative-stride views.
    from b12x.sequence._shared import tensors as shared_tensors

    base_buf = torch.empty((8,), dtype=torch.float32)
    empty_view = base_buf[2:2]
    neg_view = SimpleNamespace(
        untyped_storage=base_buf.untyped_storage,
        element_size=lambda: 4,
        storage_offset=lambda: 5,
        shape=(4,),
        stride=lambda: (-1,),
    )
    for view in (empty_view, neg_view):
        _, f_start, f_end = _ops._fake_byte_interval(view)
        t_start, t_end = shared_tensors.byte_interval(view)
        base_ptr = int(view.untyped_storage().data_ptr())
        assert (f_start, f_end) == (t_start - base_ptr, t_end - base_ptr)

    # 4. CUDA FakeTensor + symbolic plan_handle + symbolic token/seq dims + symbolic stride checks.
    with FakeTensorMode():
        cuda1_in, cuda1_sc, cuda1_st, cuda1_out = _make_fake_kda_operands(
            tokens=32, seqs=2, heads=4, slots=18, device="cuda:1", segment=False
        )
        with pytest.raises(ValueError, match="must be on"):
            torch.ops.b12x.kda_prefill(
                cuda1_in,
                cuda1_sc,
                cuda1_st,
                cuda1_out,
                plan_seq.handle,
                -5.0,
                None,
                1e-6,
                None,
                None,
            )

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_tok = shape_env.create_symintnode(
            shape_env.create_symbol(32, source=ConstantSource("kda_tok")), hint=32
        )
        sym_seq = shape_env.create_symintnode(
            shape_env.create_symbol(2, source=ConstantSource("kda_seq")), hint=2
        )
        sym_heads = shape_env.create_symintnode(
            shape_env.create_symbol(4, source=ConstantSource("kda_heads")), hint=4
        )
        sym_dim = shape_env.create_symintnode(
            shape_env.create_symbol(128, source=ConstantSource("kda_dim")), hint=128
        )
        sym_handle = shape_env.create_symintnode(
            shape_env.create_symbol(plan_seg.handle, source=ConstantSource("kda_h")),
            hint=plan_seg.handle,
        )
        sym_seq_handle = shape_env.create_symintnode(
            shape_env.create_symbol(
                plan_seq.handle, source=ConstantSource("kda_seq_h")
            ),
            hint=plan_seq.handle,
        )
        sym_in, sym_sc, sym_pool, sym_out = _make_fake_kda_operands(
            tokens=sym_tok,
            seqs=sym_seq,
            heads=sym_heads,
            slots=18,
            device="cuda:0",
            segment=True,
        )
        assert (
            torch.ops.b12x.kda_segment_summarize(
                sym_in, sym_sc, sym_pool, sym_out, sym_handle, -5.0, None, 1e-6
            )
            is None
        )
        # Undersized segment pool (< 2 + 4 * seq_capacity) fails even with symbolic plan_handle.
        tiny_pool = torch.empty(
            (9, sym_heads, 128, 128), dtype=torch.float32, device="cuda:0"
        )
        with pytest.raises(RuntimeError, match="Expected cond"):
            torch.ops.b12x.kda_segment_summarize(
                sym_in, sym_sc, tiny_pool, sym_out, sym_handle, -5.0, None, 1e-6
            )
        with pytest.raises(RuntimeError, match="Expected cond"):
            torch.ops.b12x.kda_segment_finalize(
                sym_in, sym_sc, tiny_pool, sym_out, sym_handle
            )
        # Legal singleton dimensions (tokens=1, seqs=1, heads=1) pass cleanly.
        one_in, one_sc, one_pool, one_out = _make_fake_kda_operands(
            tokens=1, seqs=1, heads=1, slots=18, device="cuda:0", segment=True
        )
        assert (
            torch.ops.b12x.kda_segment_summarize(
                one_in, one_sc, one_pool, one_out, sym_handle, -5.0, None, 1e-6
            )
            is None
        )
        # Symbolic plan_handle still enforces unconditional live-bound checks on kda_prefill.
        sym_seq_in, sym_seq_sc, sym_seq_st, sym_seq_out = _make_fake_kda_operands(
            tokens=sym_tok,
            seqs=sym_seq,
            heads=sym_heads,
            slots=18,
            device="cuda:0",
            segment=False,
        )
        with pytest.raises(ValueError, match="max_live_tokens"):
            torch.ops.b12x.kda_prefill(
                sym_seq_in,
                sym_seq_sc,
                sym_seq_st,
                sym_seq_out,
                sym_seq_handle,
                -5.0,
                None,
                1e-6,
                -1,
                None,
            )
        with pytest.raises(ValueError, match="max_live_seqs"):
            torch.ops.b12x.kda_prefill(
                sym_seq_in,
                sym_seq_sc,
                sym_seq_st,
                sym_seq_out,
                sym_seq_handle,
                -5.0,
                None,
                1e-6,
                None,
                4097,
            )
        # Genuinely symbolic overlapping outer stride on output must be rejected.
        bad_sym_out = torch.as_strided(
            torch.empty(
                (sym_tok, sym_heads, 128), dtype=torch.bfloat16, device="cuda:0"
            ),
            (sym_tok, sym_heads, 128),
            (sym_tok, 128, 1),
        )
        with pytest.raises(RuntimeError, match="Expected cond"):
            torch.ops.b12x.kda_segment_summarize(
                sym_in, sym_sc, sym_pool, bad_sym_out, sym_handle, -5.0, None, 1e-6
            )
        # Symbolic inner extent (128) with invalid symbolic outer stride on dt_bias must fail.
        bad_sym_dt_bias = torch.as_strided(
            torch.empty((sym_heads, sym_dim + 1), dtype=torch.float32, device="cuda:0"),
            (sym_heads, sym_dim),
            (sym_dim + 1, 1),
        )
        bad_dt_in = list(sym_in)
        bad_dt_in[6] = bad_sym_dt_bias
        with pytest.raises(RuntimeError, match="Expected cond"):
            torch.ops.b12x.kda_segment_summarize(
                bad_dt_in, sym_sc, sym_pool, sym_out, sym_handle, -5.0, None, 1e-6
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("window_tiles", [None, 8])
def test_kda_segment_smaller_live_seq_capacity_matches_sequential_on_cuda(window_tiles):
    require_b12x()
    device = torch.device("cuda:0")
    torch.manual_seed(123)
    heads = 4
    head_dim = 128
    max_seqs = 4
    live_seqs = 2
    seg_tokens = 256
    world = 2
    total_tokens = seg_tokens * world

    # Two 256-token sequences spanning both segments: each rank processes two
    # contiguous 128-token slices (seq 0 and seq 1) = 256 tokens per rank.
    # Weak decay ensures S_in @ A_rank1 contributes substantially to the final state.
    q = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.4
    )
    k = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.4
    )
    v = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.4
    )
    raw_g = (
        torch.full(
            (total_tokens, heads, head_dim), -8.0, dtype=torch.bfloat16, device=device
        )
        + torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    raw_beta = (
        torch.full((total_tokens, heads), -4.0, dtype=torch.bfloat16, device=device)
        + torch.randn((total_tokens, heads), dtype=torch.bfloat16, device=device) * 0.2
    )
    A_log = torch.zeros((heads,), dtype=torch.float32, device=device)
    dt_bias = torch.randn((heads, head_dim), dtype=torch.float32, device=device) * 0.1

    # Pack each sequence contiguously for sequential reference:
    # seq 0 = tokens [0..128) (rank 0) + [256..384) (rank 1)
    # seq 1 = tokens [128..256) (rank 0) + [384..512) (rank 1)
    def _concat_seqs(t):
        return torch.cat(
            [t[:128], t[256:384], t[128:256], t[384:512]], dim=0
        ).contiguous()

    q_seq, k_seq, v_seq = _concat_seqs(q), _concat_seqs(k), _concat_seqs(v)
    g_seq, b_seq = _concat_seqs(raw_g), _concat_seqs(raw_beta)

    init_states = (
        torch.randn(
            (live_seqs, heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        * 0.5
    )
    seq_pool = torch.zeros(
        (4, heads, head_dim, head_dim), dtype=torch.float32, device=device
    )
    seq_pool[1].copy_(init_states[0])
    seq_pool[2].copy_(init_states[1])

    idx_init = torch.tensor([1, 2], dtype=torch.int32, device=device)
    idx_final = torch.tensor([1, 2], dtype=torch.int32, device=device)
    ckpt_zero = torch.zeros((live_seqs,), dtype=torch.int32, device=device)
    off_zero = torch.zeros((live_seqs,), dtype=torch.int32, device=device)
    cu_seq = torch.tensor([0, 256, 512], dtype=torch.int32, device=device)
    ns_live = torch.tensor([live_seqs], dtype=torch.int32, device=device)
    nt_full = torch.tensor([total_tokens], dtype=torch.int32, device=device)

    inv = op.invocation_from_tensors(
        A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_init
    )
    seq_caps = op.Caps(
        device=device,
        max_tokens=total_tokens,
        max_seqs=max_seqs,
        max_state_slots=4,
        heads=heads,
        null_state_index=0,
    )
    seg_caps = op.Caps(
        device=device,
        max_tokens=seg_tokens,
        max_seqs=max_seqs,
        max_state_slots=2 + 4 * max_seqs,
        heads=heads,
        null_state_index=0,
    )
    override = (
        op.KdaPrefillConfig(
            backend=_tuning.BACKEND,
            v_split=64,
            k_split=1,
            stages=2,
            window_tiles=window_tiles,
        )
        if window_tiles is not None
        else None
    )
    seq_plan = op.plan(seq_caps, invocation=inv)
    seg_plan = op.segment_plan(seg_caps, invocation=inv, override=override)

    session = PreparationSession(device=device, autotune=False)
    noop = lambda st: PreparedCall(run=lambda: None)
    result = session.prepare(
        (
            seq_plan.request(name="seq", prepare_call=noop),
            seg_plan.request(name="seg", prepare_call=noop),
        )
    )
    try:
        seq_out = torch.zeros_like(q_seq)
        seq_sc = torch.empty(
            seq_plan.memory_requirements().scratch[0].nbytes,
            dtype=torch.uint8,
            device=device,
        )
        seq_binding = op.bind(
            seq_plan,
            scratch=seq_sc,
            q=q_seq,
            k=k_seq,
            v=v_seq,
            raw_g=g_seq,
            raw_beta=b_seq,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=seq_pool,
            cu_seqlens=cu_seq,
            initial_state_indices=idx_init,
            final_state_indices=idx_final,
            checkpoint_state_indices=ckpt_zero,
            checkpoint_offsets=off_zero,
            num_seqs=ns_live,
            num_tokens=nt_full,
            output=seq_out,
        )
        op.run(seq_binding, lower_bound=-5.0, eps=1e-6)

        # Segment parallel with live_seqs=2 < caps.max_seqs=4.
        windows = seg_plan._prepared.state.layout.max_windows
        if window_tiles is None:
            assert windows == 1
        else:
            assert windows > 1
        seg_sc_bytes = seg_plan.memory_requirements().scratch[0].nbytes
        eye = (
            torch.eye(head_dim, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .expand(heads, -1, -1)
            .contiguous()
        )
        cu_seg = torch.tensor([0, 128, 256], dtype=torch.int32, device=device)
        nt_seg = torch.tensor([seg_tokens], dtype=torch.int32, device=device)

        scratches, pools, outs = [], [], []
        A_ranks, B_ranks = [], []
        for r in range(world):
            s = r * seg_tokens
            e = s + seg_tokens
            sc = torch.empty(seg_sc_bytes, dtype=torch.uint8, device=device)
            pool = torch.zeros(
                (2 + 4 * max_seqs, heads, head_dim, head_dim),
                dtype=torch.float32,
                device=device,
            )
            pool[1].copy_(eye)
            out_r = torch.zeros(
                (seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
            )
            op.segment_summarize(
                seg_plan,
                q=q[s:e],
                k=k[s:e],
                v=v[s:e],
                raw_g=raw_g[s:e],
                raw_beta=raw_beta[s:e],
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_seg,
                checkpoint_state_indices=ckpt_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns_live,
                num_tokens=nt_seg,
                scratch=sc,
                pool=pool,
                output=out_r,
                lower_bound=-5.0,
                eps=1e-6,
            )
            scratches.append(sc)
            pools.append(pool)
            outs.append(out_r)
            A_ranks.append(pool[2 : 2 + live_seqs].clone())
            B_ranks.append(pool[2 + max_seqs : 2 + max_seqs + live_seqs].clone())

        # Exact affine scan per live sequence across the 2 ranks.
        S = init_states.clone()
        incoming = []
        for r in range(world):
            incoming.append(S.clone())
            next_S = []
            for seq_i in range(live_seqs):
                next_S.append(
                    torch.bmm(S[seq_i], A_ranks[r][seq_i]) + B_ranks[r][seq_i]
                )
            S = torch.stack(next_S, dim=0)

        for r in range(world):
            s = r * seg_tokens
            e = s + seg_tokens
            pools[r][2 + 2 * max_seqs : 2 + 2 * max_seqs + live_seqs].copy_(incoming[r])
            op.segment_finalize(
                seg_plan,
                v=v[s:e],
                raw_g=raw_g[s:e],
                raw_beta=raw_beta[s:e],
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_seg,
                checkpoint_state_indices=ckpt_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns_live,
                num_tokens=nt_seg,
                scratch=scratches[r],
                pool=pools[r],
                output=outs[r],
            )
        torch.cuda.synchronize(device)

        par_out_seq = torch.cat(
            [outs[0][:128], outs[1][:128], outs[0][128:], outs[1][128:]], dim=0
        )
        assert torch.allclose(
            par_out_seq.float(), seq_out.float(), atol=5e-2, rtol=5e-2
        )
        # Verify rank 1's transfer contribution S_in @ A_rank1 is non-trivial (a zero
        # transfer matrix cannot pass), then verify BOTH the affine-scanned final state S
        # and the finalized pool state against the sequential reference.
        assert not torch.allclose(B_ranks[1], seq_pool[1:3], atol=5e-2, rtol=5e-2)
        assert torch.allclose(S, seq_pool[1:3], atol=5e-2, rtol=5e-2)
        assert torch.allclose(
            pools[1][2 + 2 * max_seqs : 2 + 2 * max_seqs + live_seqs],
            seq_pool[1:3],
            atol=5e-2,
            rtol=5e-2,
        )

        # Bool runtime scalars are rejected before custom-op dispatch on a live prepared plan.
        with pytest.raises(TypeError, match="eps must not be a bool"):
            op.segment_summarize(
                seg_plan,
                q=q[:seg_tokens],
                k=k[:seg_tokens],
                v=v[:seg_tokens],
                raw_g=raw_g[:seg_tokens],
                raw_beta=raw_beta[:seg_tokens],
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_seg,
                checkpoint_state_indices=ckpt_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns_live,
                num_tokens=nt_seg,
                scratch=scratches[0],
                pool=pools[0],
                output=outs[0],
                lower_bound=-5.0,
                eps=True,
            )

        # torch.compile(fullgraph=True) traces cleanly through validated fake ops.
        compiled_seg = torch.compile(
            lambda: op.segment_finalize(
                seg_plan,
                v=v[:seg_tokens],
                raw_g=raw_g[:seg_tokens],
                raw_beta=raw_beta[:seg_tokens],
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_seg,
                checkpoint_state_indices=ckpt_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns_live,
                num_tokens=nt_seg,
                scratch=scratches[0],
                pool=pools[0],
                output=outs[0],
            ),
            fullgraph=True,
        )
        out_before = outs[0].clone()
        outs[0].fill_(float("nan"))
        pools[0][2 + 2 * max_seqs : 2 + 2 * max_seqs + live_seqs].copy_(incoming[0])
        compiled_seg()
        torch.cuda.synchronize(device)
        assert torch.equal(outs[0], out_before)
    finally:
        result.close()
        session.close()
