from __future__ import annotations

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib import gating as b12x_gating
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import mtp_feedback as mtp
from b12x.sequence.mtp_feedback import (
    _cute_norm,
    _cute_prefill,
    _cute_prefill_config as prefill_cfg,
    _impl,
    _kernels,
    _preparation,
    _tuning,
)

from ..conftest import require_b12x as require_sm120


def _make_cpu_layout(
    *,
    max_tokens: int = 8,
    hidden_size: int = 2048,
    streams: int = 4,
    input_alignments: tuple[int, ...] = (16, 16, 16, 16),
):
    caps = object.__new__(_impl.Caps)
    object.__setattr__(caps, "device", torch.device("cpu"))
    object.__setattr__(caps, "max_tokens", max_tokens)
    object.__setattr__(caps, "hidden_size", hidden_size)
    object.__setattr__(caps, "streams", streams)
    object.__setattr__(caps, "dtype", torch.bfloat16)
    query = _tuning.MtpFeedbackQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        streams=streams,
        input_alignments=input_alignments,
    )
    config = _tuning.TUNING.default_config(query, None)
    layout = _impl._materialize_layout(caps, config)
    state = _preparation._MtpState(query=query, layout=layout, programs={})
    return caps, query, layout, state


def _make_cpu_operands(layout, *, tokens: int | None = None):
    caps = layout.caps
    t = caps.max_tokens if tokens is None else tokens
    h = caps.hidden_size
    s = caps.streams
    (spec,) = layout.scratch_specs()
    return {
        "token_embedding": torch.zeros((t, h), dtype=torch.bfloat16),
        "multi_state": torch.zeros((t, s, h), dtype=torch.bfloat16),
        "token_norm_weight": torch.zeros((h,), dtype=torch.bfloat16),
        "state_norm_weight": torch.zeros((s * h,), dtype=torch.bfloat16),
        "embedding_fc_weight": torch.zeros((h, h), dtype=torch.bfloat16),
        "hidden_fc_weight": torch.zeros((h, h), dtype=torch.bfloat16),
        "scratch": torch.zeros(spec.shape, dtype=spec.dtype),
        "output": torch.zeros((t, s, h), dtype=torch.bfloat16),
    }


def _make_cuda_tensors(
    device: torch.device,
    *,
    max_tokens: int = 8,
    hidden_size: int = 2048,
    streams: int = 4,
) -> dict[str, torch.Tensor]:
    return {
        "token_embedding": (
            torch.randn((max_tokens, hidden_size), device=device, dtype=torch.float32)
            * 0.25
        )
        .to(torch.bfloat16)
        .contiguous(),
        "multi_state": (
            torch.randn(
                (max_tokens, streams, hidden_size), device=device, dtype=torch.float32
            )
            * 0.25
        )
        .to(torch.bfloat16)
        .contiguous(),
        "token_norm_weight": torch.full(
            (hidden_size,), 0.05, device=device, dtype=torch.bfloat16
        ),
        "state_norm_weight": torch.full(
            (streams * hidden_size,), 0.05, device=device, dtype=torch.bfloat16
        ),
        "embedding_fc_weight": (
            torch.randn((hidden_size, hidden_size), device=device, dtype=torch.float32)
            * (hidden_size**-0.5)
        )
        .to(torch.bfloat16)
        .contiguous(),
        "hidden_fc_weight": (
            torch.randn((hidden_size, hidden_size), device=device, dtype=torch.float32)
            * (hidden_size**-0.5)
        )
        .to(torch.bfloat16)
        .contiguous(),
        "output": torch.full(
            (max_tokens, streams, hidden_size),
            7.0,
            device=device,
            dtype=torch.bfloat16,
        ),
    }


@contextmanager
def _prepared_cuda_plan(
    device: torch.device,
    *,
    max_tokens: int = 8,
    hidden_size: int = 2048,
    streams: int = 4,
    tensors: dict[str, torch.Tensor] | None = None,
):
    if tensors is None:
        tensors = _make_cuda_tensors(
            device, max_tokens=max_tokens, hidden_size=hidden_size, streams=streams
        )
    caps = mtp.Caps(
        device=device,
        max_tokens=max_tokens,
        streams=streams,
        hidden_size=hidden_size,
    )
    declaration = mtp.plan(caps, invocation=mtp.invocation_from_tensors(**tensors))
    with ExitStack() as stack:
        session = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=0)
        )

        def prepare_call(state):
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            binding = state.bind(**tensors)
            return PreparedCall(run=lambda: state.run(binding), owners=(binding,))

        stack.enter_context(
            session.prepare(
                (declaration.request(name="mtp", prepare_call=prepare_call),)
            )
        )
        yield declaration, tensors


def test_caps_query_config_and_prefill_config_enforce_int32_and_bool_bounds() -> None:
    assert not prefill_cfg.is_qwen_projection_contract(streams=True, hidden_size=2048)
    assert not prefill_cfg.is_qwen_projection_contract(streams=4, hidden_size=True)
    assert not prefill_cfg.supports_prefill(tokens=True, streams=4, hidden_size=2048)
    assert not prefill_cfg.supports_prefill(
        tokens=prefill_cfg.MAX_MTP_TOKENS + 1, streams=4, hidden_size=2048
    )

    with pytest.raises(TypeError, match="integer"):
        prefill_cfg.projection_capacity_rows(
            max_tokens=True, streams=4, hidden_size=2048
        )
    with pytest.raises(ValueError, match="int32"):
        prefill_cfg.projection_capacity_rows(
            max_tokens=prefill_cfg.MAX_MTP_TOKENS + 1, streams=4, hidden_size=2048
        )

    with pytest.raises(TypeError, match="integer"):
        mtp.Caps(device="cuda:0", max_tokens=True)
    with pytest.raises(TypeError, match="integer"):
        mtp.Caps(device="cuda:0", max_tokens=4.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int32"):
        mtp.Caps(device="cuda:0", max_tokens=prefill_cfg.MAX_MTP_TOKENS + 1)

    bad_query = _tuning.MtpFeedbackQuery(
        dtype="bfloat16",
        max_tokens=prefill_cfg.MAX_MTP_TOKENS + 1,
        hidden_size=2048,
        streams=4,
    )
    with pytest.raises(ValueError, match="capacity"):
        _tuning.TUNING.validate_query(bad_query, None)

    bool_query = _tuning.MtpFeedbackQuery(
        dtype="bfloat16",
        max_tokens=True,  # type: ignore[arg-type]
        hidden_size=2048,
        streams=4,
    )
    with pytest.raises(ValueError, match="capacity"):
        _tuning.TUNING.validate_query(bool_query, None)

    valid_query = _tuning.MtpFeedbackQuery(
        dtype="bfloat16",
        max_tokens=8,
        hidden_size=2048,
        streams=4,
    )
    with pytest.raises(TypeError, match="integer"):
        _tuning.MtpFeedbackConfig.from_config(
            {
                "backend": "cutedsl",
                "norm_block_h": 2048,
                "norm_block_s": 4,
                "norm_num_warps": True,
            }
        )
    with pytest.raises(ValueError, match="norm_num_warps"):
        _tuning.TUNING.validate_config(
            valid_query,
            _tuning.MtpFeedbackConfig(
                backend="cutedsl",
                norm_block_h=2048,
                norm_block_s=4,
                norm_num_warps=True,  # type: ignore[arg-type]
            ),
            None,
        )

    _, _, layout, _ = _make_cpu_layout(max_tokens=4)
    with pytest.raises(TypeError, match="integer"):
        layout._live_tokens(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        layout._live_tokens(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokens=-1"):
        layout._live_tokens(-1)
    assert layout.scratch_specs()[0].alignment == prefill_cfg.TMA_ALIGNMENT_BYTES

    with pytest.raises(ValueError, match="capacity"):
        _preparation.compile_feedback(
            _tuning.TUNING.encode_query(bad_query),
            _tuning.TUNING.default_config(valid_query, None).to_dict(),
            0,
        )


def test_reference_validation_and_autocast_isolation() -> None:
    x = torch.randn((2, 16), dtype=torch.bfloat16)
    s = torch.randn((2, 4, 16), dtype=torch.bfloat16)
    w_t = torch.zeros((16,), dtype=torch.bfloat16)
    w_s = torch.zeros((64,), dtype=torch.bfloat16)
    fc = torch.eye(16, dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="eps"):
        mtp.reference.gemma_rmsnorm(x, w_t, eps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eps must be finite and positive"):
        mtp.reference.gemma_rmsnorm(x, w_t, eps=0.0)
    with pytest.raises(TypeError, match="torch.Tensor"):
        mtp.reference.gemma_rmsnorm([1.0], w_t)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="last dimension must be positive"):
        mtp.reference.gemma_rmsnorm(
            torch.empty((2, 0), dtype=torch.bfloat16),
            torch.empty((0,), dtype=torch.bfloat16),
        )
    sparse = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]),
        torch.tensor([1.0], dtype=torch.bfloat16),
        (2, 16),
        check_invariants=False,
    )
    with pytest.raises(ValueError, match="strided"):
        mtp.reference.gemma_rmsnorm(sparse, w_t)

    with pytest.raises(TypeError, match="eps"):
        mtp.reference.feedback(x, s, w_t, w_s, fc, fc, eps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="streams dimension must be positive"):
        mtp.reference.feedback(
            x,
            torch.empty((2, 0, 16), dtype=torch.bfloat16),
            w_t,
            torch.empty((0,), dtype=torch.bfloat16),
            fc,
            fc,
        )

    expected = mtp.reference.feedback(x, s, w_t, w_s, fc, fc)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        under_autocast = mtp.reference.feedback(x, s, w_t, w_s, fc, fc)
    torch.testing.assert_close(under_autocast, expected, rtol=0, atol=0)

    # Meta tensors must work without tripping torch.autocast("meta").
    m_out = mtp.reference.feedback(
        torch.empty((2, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 4, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((16,), dtype=torch.bfloat16, device="meta"),
        torch.empty((64,), dtype=torch.bfloat16, device="meta"),
        torch.empty((16, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((16, 16), dtype=torch.bfloat16, device="meta"),
    )
    assert m_out.device.type == "meta"
    assert tuple(m_out.shape) == (2, 4, 16)


def test_overlaps_handles_empty_fake_and_meta_tensors() -> None:
    real = torch.zeros(16, dtype=torch.bfloat16)
    assert not _impl._overlaps(real, real[2:2])
    assert _impl._overlaps(real[:8], real[4:12])
    assert not _impl._overlaps(real[:8], real[8:])

    with FakeTensorMode():
        a = torch.zeros(16, dtype=torch.bfloat16)
        b = torch.zeros(16, dtype=torch.bfloat16)
        assert not _impl._overlaps(a, b)
        assert not _impl._overlaps(a[:8], a[8:])
        assert not _impl._overlaps(a, a[2:2])
        assert _impl._overlaps(a[:8], a[4:12])
        assert not _impl._overlaps(a, real)

    m_a = torch.empty(16, dtype=torch.bfloat16, device="meta")
    m_b = torch.empty(16, dtype=torch.bfloat16, device="meta")
    assert not _impl._overlaps(m_a, m_b)
    assert not _impl._overlaps(m_a[:8], m_a[8:])
    assert not _impl._overlaps(m_a, m_a[2:2])
    assert _impl._overlaps(m_a[:8], m_a[4:12])
    assert not _impl._overlaps(m_a, real)


def test_materialize_rejects_invalid_or_mismatched_ordinal_and_scopes_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caps = mtp.Caps(device="cuda:0", max_tokens=4, hidden_size=2048, streams=4)
    planned = mtp.plan(caps)
    selection = SimpleNamespace(
        config=_tuning.TUNING.default_config(planned.query, None)
    )
    events: list[tuple[str, object]] = []

    @contextmanager
    def fake_cuda_device(dev):
        events.append(("enter", torch.device(dev)))
        try:
            yield
        finally:
            events.append(("exit", torch.device(dev)))

    def fake_compile(q, cfg, ordinal):
        events.append(("compile", ordinal))
        return {"ok": True}

    def fake_load(programs):
        events.append(("load", programs))

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(_preparation, "compile_feedback", fake_compile)
    monkeypatch.setattr(_preparation, "load_programs", fake_load)

    for bad_ordinal in (None, True, -1, 1, 256):
        with pytest.raises(ValueError, match="materialize"):
            planned._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))
    assert events == []

    state = planned._materialize(selection, SimpleNamespace(ordinal=0))
    assert state.layout.caps == caps
    assert events == [
        ("enter", torch.device("cuda", 0)),
        ("compile", 0),
        ("load", {"ok": True}),
        ("exit", torch.device("cuda", 0)),
    ]


def test_mtp_state_static_and_runtime_validation_contracts() -> None:
    _, _, layout, state = _make_cpu_layout(
        max_tokens=4,
        hidden_size=2048,
        streams=4,
        input_alignments=(8, 8, 8, 8),
    )
    ops = _make_cpu_operands(layout, tokens=2)
    assert state.validate_static_tensors(**ops, eps=1e-6) == 2

    # Stronger alignment (16B) satisfies weaker prepared alignment (8B).
    state._check(
        (
            ops["token_embedding"],
            ops["multi_state"],
            ops["token_norm_weight"],
            ops["state_norm_weight"],
        )
    )
    # Weaker alignment (2B) is rejected.
    unaligned = torch.zeros((2049,), dtype=torch.bfloat16)[1:]
    with pytest.raises(ValueError, match="alignment differs"):
        state._check(
            (
                ops["token_embedding"],
                ops["multi_state"],
                unaligned,
                ops["state_norm_weight"],
            )
        )

    # tokens > max_tokens must be rejected.
    too_many = dict(ops)
    too_many["token_embedding"] = torch.zeros((5, 2048), dtype=torch.bfloat16)
    too_many["multi_state"] = torch.zeros((5, 4, 2048), dtype=torch.bfloat16)
    too_many["output"] = torch.zeros((5, 4, 2048), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tokens=5"):
        state.validate_static_tensors(**too_many, eps=1e-6)

    # Undersized output must be rejected.
    bad_out = dict(ops)
    bad_out["output"] = torch.zeros((1, 4, 2048), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="output must have shape"):
        state.validate_static_tensors(**bad_out, eps=1e-6)

    # Expanded (non-contiguous) input must be rejected.
    bad_stride = dict(ops)
    bad_stride["token_embedding"] = torch.zeros((1, 2048), dtype=torch.bfloat16).expand(
        2, 2048
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        state.validate_static_tensors(**bad_stride, eps=1e-6)

    # Wrong scratch dtype or size must be rejected.
    bad_scratch_dtype = dict(ops)
    bad_scratch_dtype["scratch"] = torch.zeros(
        ops["scratch"].shape, dtype=torch.bfloat16
    )
    with pytest.raises(TypeError, match="scratch must have dtype"):
        state.validate_static_tensors(**bad_scratch_dtype, eps=1e-6)

    bad_scratch_len = dict(ops)
    bad_scratch_len["scratch"] = ops["scratch"][:-1]
    with pytest.raises(ValueError, match="requires"):
        state.validate_static_tensors(**bad_scratch_len, eps=1e-6)

    # Zero-token run_tensors still validates contracts before short-circuiting.
    zero_ops = _make_cpu_operands(layout, tokens=0)
    state.run_tensors(**zero_ops, eps=1e-6)

    zero_bad_alias = dict(zero_ops)
    zero_bad_alias["token_norm_weight"] = (
        zero_ops["scratch"][: 2048 * 2].view(torch.bfloat16).view(2048)
    )
    with pytest.raises(ValueError, match="scratch.*token_norm_weight"):
        state.run_tensors(**zero_bad_alias, eps=1e-6)

    zero_bad_eps = dict(zero_ops)
    with pytest.raises(TypeError, match="eps"):
        state.run_tensors(**zero_bad_eps, eps=True)  # type: ignore[arg-type]


def test_mtp_feedback_fake_validates_plan_eps_and_static_contracts() -> None:
    # Real unprepared mtp.plan() with zero mocking of plan_from_handle/require_prepared.
    caps = mtp.Caps(device="cuda:0", max_tokens=4, hidden_size=2048, streams=4)
    real_plan = mtp.plan(caps)
    assert real_plan._prepared is None
    scratch_bytes = _impl._scratch_nbytes(
        max_tokens=4, streams=4, hidden_size=2048, dtype=torch.bfloat16
    )[-1]

    from b12x.sequence import ple_hash

    foreign_caps = ple_hash.Caps(
        device="cuda:0",
        max_tokens=4,
        max_seqs=2,
        vocab_size=32,
        eos_token_id=31,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=37,
    )
    foreign_plan = ple_hash.plan(
        foreign_caps,
        geometry=ple_hash.compute_geometry(foreign_caps),
        invocation={},
    )

    def make_operands(device: str, tokens: int = 2) -> dict[str, torch.Tensor]:
        return {
            "token_embedding": torch.empty(
                (tokens, 2048), dtype=torch.bfloat16, device=device
            ),
            "multi_state": torch.empty(
                (tokens, 4, 2048), dtype=torch.bfloat16, device=device
            ),
            "token_norm_weight": torch.empty(
                (2048,), dtype=torch.bfloat16, device=device
            ),
            "state_norm_weight": torch.empty(
                (4 * 2048,), dtype=torch.bfloat16, device=device
            ),
            "embedding_fc_weight": torch.empty(
                (2048, 2048), dtype=torch.bfloat16, device=device
            ),
            "hidden_fc_weight": torch.empty(
                (2048, 2048), dtype=torch.bfloat16, device=device
            ),
            "scratch": torch.empty((scratch_bytes,), dtype=torch.uint8, device=device),
            "output": torch.empty(
                (tokens, 4, 2048), dtype=torch.bfloat16, device=device
            ),
        }

    def op_args(tensors_map: dict[str, torch.Tensor]):
        return (
            tensors_map["token_embedding"],
            tensors_map["multi_state"],
            tensors_map["token_norm_weight"],
            tensors_map["state_norm_weight"],
            tensors_map["embedding_fc_weight"],
            tensors_map["hidden_fc_weight"],
            tensors_map["scratch"],
            tensors_map["output"],
        )

    shape_env = torch.fx.experimental.symbolic_shapes.ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        fake_ops = make_operands("cuda:0", tokens=2)
        with pytest.raises(ValueError, match="plan belongs to sequence.ple_hash"):
            torch.ops.b12x.mtp_feedback(*op_args(fake_ops), 1e-6, foreign_plan.handle)

        # Unprepared real Plan traces cleanly without triggering lazy preparation.
        torch.ops.b12x.mtp_feedback(*op_args(fake_ops), 1e-6, real_plan.handle)
        assert real_plan._prepared is None

        # Wrong device (CPU or cuda:1) fake tensors must be rejected.
        cpu_ops = make_operands("cpu", tokens=2)
        with pytest.raises(ValueError, match="must be on cuda:0"):
            torch.ops.b12x.mtp_feedback(*op_args(cpu_ops), 1e-6, real_plan.handle)
        wrong_cuda = make_operands("cuda:1", tokens=2)
        with pytest.raises(ValueError, match="must be on cuda:0"):
            torch.ops.b12x.mtp_feedback(*op_args(wrong_cuda), 1e-6, real_plan.handle)

        # Dynamic SymInt token count must not specialize under FakeTensorMode.
        sym_t = shape_env.create_unbacked_symint()
        torch._check(sym_t >= 1)
        torch._check(sym_t <= 4)
        dyn_ops = dict(fake_ops)
        dyn_ops["token_embedding"] = torch.empty(
            (sym_t, 2048), dtype=torch.bfloat16, device="cuda:0"
        )
        dyn_ops["multi_state"] = torch.empty(
            (sym_t, 4, 2048), dtype=torch.bfloat16, device="cuda:0"
        )
        dyn_ops["output"] = torch.empty(
            (sym_t, 4, 2048), dtype=torch.bfloat16, device="cuda:0"
        )
        torch.ops.b12x.mtp_feedback(*op_args(dyn_ops), 1e-6, real_plan.handle)
        assert isinstance(dyn_ops["token_embedding"].shape[0], torch.SymInt)
        # SymFloat eps is also accepted if forwarded directly to the fake impl.
        sym_eps = shape_env.create_unbacked_symfloat()
        _kernels._mtp_feedback_fake(*op_args(dyn_ops), sym_eps, real_plan.handle)

        bad_fake = dict(fake_ops)
        bad_fake["output"] = torch.empty(
            (1, 4, 2048), dtype=torch.bfloat16, device="cuda:0"
        )
        with pytest.raises(ValueError, match="output must have shape"):
            torch.ops.b12x.mtp_feedback(*op_args(bad_fake), 1e-6, real_plan.handle)

        with pytest.raises(ValueError, match="eps must be finite and positive"):
            torch.ops.b12x.mtp_feedback(*op_args(fake_ops), 0.0, real_plan.handle)

    meta_ops = make_operands("meta", tokens=2)
    torch.ops.b12x.mtp_feedback(*op_args(meta_ops), 1e-6, real_plan.handle)
    assert real_plan._prepared is None

    # Mixed meta and concrete devices must be rejected.
    mixed = dict(meta_ops)
    mixed["scratch"] = torch.empty((scratch_bytes,), dtype=torch.uint8, device="cpu")
    with pytest.raises(ValueError, match="must be on cuda:0"):
        torch.ops.b12x.mtp_feedback(*op_args(mixed), 1e-6, real_plan.handle)

    bad_meta = make_operands("meta", tokens=5)
    with pytest.raises(ValueError, match="tokens=5"):
        torch.ops.b12x.mtp_feedback(*op_args(bad_meta), 1e-6, real_plan.handle)

    # Closed/released Plan must raise RuntimeError.
    closed_plan = mtp.plan(caps)
    object.__setattr__(closed_plan, "_prepared", SimpleNamespace(closed=True))
    with pytest.raises(RuntimeError, match="resources have been released"):
        torch.ops.b12x.mtp_feedback(*op_args(meta_ops), 1e-6, closed_plan.handle)


def test_is_supported_respects_device_and_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not mtp.is_supported("cpu")
    monkeypatch.setattr(b12x_gating, "has_cutlass_dsl", lambda: True)
    monkeypatch.setattr(b12x_gating, "has_triton", lambda: True)
    monkeypatch.setattr(b12x_gating, "get_compute_capability", lambda dev=None: (8, 0))
    assert not mtp.is_supported("cuda:0")
    monkeypatch.setattr(b12x_gating, "get_compute_capability", lambda dev=None: (12, 0))
    assert mtp.is_supported("cuda:0")


def test_cute_norm_cpu_contract_validation() -> None:
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    w = torch.zeros((64,), dtype=torch.bfloat16)
    out = torch.zeros((2, 64), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="hidden_size must be an integer"):
        _cute_norm.token_norm(x, w, out, eps=1e-6, hidden_size=True)
    with pytest.raises(TypeError, match="eps"):
        _cute_norm.token_norm(x, w, out, eps=True, hidden_size=64)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA tensor"):
        _cute_norm.token_norm(x, w, out, eps=1e-6, hidden_size=64)

    sx = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    sw = torch.zeros((256,), dtype=torch.bfloat16)
    sout = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="streams must be an integer"):
        _cute_norm.state_norm(sx, sw, sout, eps=1e-6, streams=True, hidden_size=64)
    with pytest.raises(ValueError, match="CUDA tensor"):
        _cute_norm.state_norm(sx, sw, sout, eps=1e-6, streams=4, hidden_size=64)


def test_cuda_direct_op_rejects_oob_undersized_alias_and_rebound_binding() -> None:
    device = require_sm120()
    with _prepared_cuda_plan(device, max_tokens=4, hidden_size=2048) as (
        plan_a,
        tensors,
    ):
        scratch_before = tensors["scratch"].clone()
        output_before = tensors["output"].clone()

        def call_direct(overrides: dict[str, torch.Tensor], eps: float = 1e-6) -> None:
            merged = dict(tensors)
            merged.update(overrides)
            torch.ops.b12x.mtp_feedback(
                merged["token_embedding"],
                merged["multi_state"],
                merged["token_norm_weight"],
                merged["state_norm_weight"],
                merged["embedding_fc_weight"],
                merged["hidden_fc_weight"],
                merged["scratch"],
                merged["output"],
                float(eps),
                plan_a.handle,
            )

        # 1. tokens > max_tokens must fail without mutating scratch or output.
        with pytest.raises(ValueError, match="tokens=5"):
            call_direct(
                {
                    "token_embedding": torch.zeros(
                        (5, 2048), device=device, dtype=torch.bfloat16
                    ),
                    "multi_state": torch.zeros(
                        (5, 4, 2048), device=device, dtype=torch.bfloat16
                    ),
                    "output": torch.zeros(
                        (5, 4, 2048), device=device, dtype=torch.bfloat16
                    ),
                }
            )
        torch.testing.assert_close(tensors["scratch"], scratch_before, rtol=0, atol=0)
        torch.testing.assert_close(tensors["output"], output_before, rtol=0, atol=0)

        # 2. Undersized output must fail before launching CuTe epilogue.
        small_out = torch.full((1, 4, 2048), 9.0, device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="output must have shape"):
            call_direct({"output": small_out})
        torch.testing.assert_close(
            small_out, torch.full_like(small_out, 9.0), rtol=0, atol=0
        )

        # 3. Non-contiguous expanded input must fail.
        with pytest.raises(ValueError, match="must be contiguous"):
            call_direct(
                {
                    "token_embedding": tensors["token_embedding"][:1].expand(4, 2048),
                }
            )

        # 4. Wrong weight dtype must fail.
        with pytest.raises(TypeError, match="embedding_fc_weight must have dtype"):
            call_direct(
                {
                    "embedding_fc_weight": torch.zeros(
                        (2048, 2048), device=device, dtype=torch.float16
                    )
                }
            )

        # 5. Output aliasing multi_state or scratch must fail.
        with pytest.raises(ValueError, match="output.*multi_state"):
            call_direct({"output": tensors["multi_state"]})
        with pytest.raises(ValueError, match="scratch and output"):
            call_direct(
                {
                    "output": tensors["scratch"][: 4 * 4 * 2048 * 2]
                    .view(torch.bfloat16)
                    .view(4, 4, 2048)
                }
            )

        # 6. Unaligned scratch or output (offset 2 bytes) must fail at both bind() and direct op.
        padded_scratch = torch.empty(
            (tensors["scratch"].numel() + 16,), device=device, dtype=torch.uint8
        )
        unaligned_scratch = padded_scratch[2 : 2 + tensors["scratch"].numel()]
        with pytest.raises(ValueError, match="aligned"):
            mtp.bind(plan_a, **{**tensors, "scratch": unaligned_scratch})
        with pytest.raises(ValueError, match="aligned"):
            call_direct({"scratch": unaligned_scratch})

        padded_out = torch.empty(
            (tensors["output"].numel() + 8,), device=device, dtype=torch.bfloat16
        )
        unaligned_out = padded_out[1 : 1 + tensors["output"].numel()].view(
            tensors["output"].shape
        )
        with pytest.raises(ValueError, match="aligned"):
            mtp.bind(plan_a, **{**tensors, "output": unaligned_out})
        with pytest.raises(ValueError, match="aligned"):
            call_direct({"output": unaligned_out})

        # 7. Zero-token call still enforces output shape and eps contracts.
        with pytest.raises(ValueError, match="output must have shape"):
            call_direct(
                {
                    "token_embedding": tensors["token_embedding"][:0],
                    "multi_state": tensors["multi_state"][:0],
                    "output": tensors["output"][:1],
                }
            )
        with pytest.raises(TypeError, match="eps"):
            mtp.run_mtp_feedback(
                tensors["token_embedding"],
                tensors["multi_state"],
                tensors["token_norm_weight"],
                tensors["state_norm_weight"],
                tensors["embedding_fc_weight"],
                tensors["hidden_fc_weight"],
                tensors["scratch"],
                tensors["output"],
                eps=True,  # type: ignore[arg-type]
                plan=plan_a,
            )

        # 8. Rebound Binding with mismatched plan must be rejected by mtp.run().
        binding_a = mtp.bind(plan_a, **tensors, tokens=2)
        with _prepared_cuda_plan(device, max_tokens=8, hidden_size=2048) as (plan_b, _):
            rebound = _impl.Binding(
                _state=binding_a._state,
                plan=plan_b,
                tokens=binding_a.tokens,
                scratch=binding_a.scratch,
                token_normalized=binding_a.token_normalized,
                state_partial_sums=binding_a.state_partial_sums,
                state_normalized=binding_a.state_normalized,
                token_path=binding_a.token_path,
                token_embedding=binding_a.token_embedding,
                multi_state=binding_a.multi_state,
                token_norm_weight=binding_a.token_norm_weight,
                state_norm_weight=binding_a.state_norm_weight,
                embedding_fc_weight=binding_a.embedding_fc_weight,
                hidden_fc_weight=binding_a.hidden_fc_weight,
                output=binding_a.output,
            )
            with pytest.raises(ValueError, match="another prepared MTP layout"):
                mtp.run(rebound)


def test_cuda_better_alignment_and_unmocked_meta_tracing() -> None:
    device = require_sm120()
    # Prepare with an 8-byte-aligned token_norm_weight (offset by 4 BF16 elements = 8 B).
    base_tensors = _make_cuda_tensors(device, max_tokens=4, hidden_size=2048)
    padded_w = torch.full((2048 + 4,), 0.05, device=device, dtype=torch.bfloat16)
    weak_tensors = dict(base_tensors)
    weak_tensors["token_norm_weight"] = padded_w[4:]
    assert weak_tensors["token_norm_weight"].data_ptr() % 16 == 8

    with _prepared_cuda_plan(
        device, max_tokens=4, hidden_size=2048, tensors=weak_tensors
    ) as (plan_8b, prepared_tensors):
        # Now bind & run with strictly stronger 16-byte-aligned tensors.
        strong = dict(prepared_tensors)
        strong["token_norm_weight"] = base_tensors["token_norm_weight"]
        assert strong["token_norm_weight"].data_ptr() % 16 == 0
        binding = mtp.bind(plan_8b, **strong, tokens=3)
        actual = mtp.run(binding)
        torch.cuda.synchronize(device)
        expected = mtp.reference.feedback(
            binding.token_embedding,
            binding.multi_state,
            binding.token_norm_weight,
            binding.state_norm_weight,
            binding.embedding_fc_weight,
            binding.hidden_fc_weight,
        )
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=4e-2)

        # Unmocked CUDA FakeTensorMode tracing against the real CUDA-prepared plan.
        scratch_shape = prepared_tensors["scratch"].shape
        with FakeTensorMode():
            fake_cuda_args = (
                torch.empty((2, 2048), dtype=torch.bfloat16, device=device),
                torch.empty((2, 4, 2048), dtype=torch.bfloat16, device=device),
                torch.empty((2048,), dtype=torch.bfloat16, device=device),
                torch.empty((4 * 2048,), dtype=torch.bfloat16, device=device),
                torch.empty((2048, 2048), dtype=torch.bfloat16, device=device),
                torch.empty((2048, 2048), dtype=torch.bfloat16, device=device),
                torch.empty(scratch_shape, dtype=torch.uint8, device=device),
                torch.empty((2, 4, 2048), dtype=torch.bfloat16, device=device),
            )
            torch.ops.b12x.mtp_feedback(*fake_cuda_args, 1e-6, plan_8b.handle)

        # Dynamic torch.compile(fullgraph=True, dynamic=True) with varying token counts.
        def compiled_fn(
            tok_emb: torch.Tensor, m_state: torch.Tensor, out_buf: torch.Tensor
        ) -> torch.Tensor:
            mtp.run_mtp_feedback(
                tok_emb,
                m_state,
                strong["token_norm_weight"],
                strong["state_norm_weight"],
                strong["embedding_fc_weight"],
                strong["hidden_fc_weight"],
                strong["scratch"],
                out_buf,
                eps=1e-6,
                plan=plan_8b,
            )
            return out_buf

        compiled = torch.compile(compiled_fn, fullgraph=True, dynamic=True)
        for live in (2, 3):
            out_buf = torch.empty((live, 4, 2048), dtype=torch.bfloat16, device=device)
            res = compiled(
                strong["token_embedding"][:live],
                strong["multi_state"][:live],
                out_buf,
            )
            torch.cuda.synchronize(device)
            ref = mtp.reference.feedback(
                strong["token_embedding"][:live],
                strong["multi_state"][:live],
                strong["token_norm_weight"],
                strong["state_norm_weight"],
                strong["embedding_fc_weight"],
                strong["hidden_fc_weight"],
            )
            torch.testing.assert_close(res, ref, rtol=2e-2, atol=4e-2)

        # Reference oracle must not overflow under CUDA FP16 autocast (131072 > FP16 max).
        ones_x = torch.ones((1, 2048), dtype=torch.bfloat16, device=device)
        ones_s = torch.ones((1, 4, 2048), dtype=torch.bfloat16, device=device)
        zero_wt = torch.zeros((2048,), dtype=torch.bfloat16, device=device)
        zero_ws = torch.zeros((4 * 2048,), dtype=torch.bfloat16, device=device)
        big_w = torch.full((2048, 2048), 64.0, dtype=torch.bfloat16, device=device)
        zero_w = torch.zeros((2048, 2048), dtype=torch.bfloat16, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            ref_fp16_ctx = mtp.reference.feedback(
                ones_x, ones_s, zero_wt, zero_ws, big_w, zero_w
            )
        assert torch.isfinite(ref_fp16_ctx).all()
        assert float(ref_fp16_ctx[0, 0, 0]) == pytest.approx(131072.0, rel=1e-2)

        # Unmocked all-Meta tracing against the real CUDA-prepared plan.
        meta_args = (
            torch.empty((2, 2048), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="meta"),
            torch.empty((2048,), dtype=torch.bfloat16, device="meta"),
            torch.empty((4 * 2048,), dtype=torch.bfloat16, device="meta"),
            torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta"),
            torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta"),
            torch.empty(scratch_shape, dtype=torch.uint8, device="meta"),
            torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="meta"),
        )
        torch.ops.b12x.mtp_feedback(*meta_args, 1e-6, plan_8b.handle)

        bad_meta = list(meta_args)
        bad_meta[7] = torch.empty((1, 4, 2048), dtype=torch.bfloat16, device="meta")
        with pytest.raises(ValueError, match="output must have shape"):
            torch.ops.b12x.mtp_feedback(*bad_meta, 1e-6, plan_8b.handle)


def test_cuda_cute_norm_zero_tokens_inplace_and_overlap_guards() -> None:
    device = require_sm120()
    hidden_size, streams = 2048, 4
    w_t = torch.full((hidden_size,), 0.05, device=device, dtype=torch.bfloat16)
    w_s = torch.full(
        (streams * hidden_size,), 0.05, device=device, dtype=torch.bfloat16
    )

    # Zero-token calls succeed cleanly (no invalid CUDA grid=(0, 1, 1) launch).
    empty_t = torch.empty((0, hidden_size), device=device, dtype=torch.bfloat16)
    empty_t_out = torch.empty_like(empty_t)
    _cute_norm.token_norm(empty_t, w_t, empty_t_out, eps=1e-6, hidden_size=hidden_size)
    empty_s = torch.empty(
        (0, streams, hidden_size), device=device, dtype=torch.bfloat16
    )
    empty_s_out = torch.empty_like(empty_s)
    _cute_norm.state_norm(
        empty_s, w_s, empty_s_out, eps=1e-6, streams=streams, hidden_size=hidden_size
    )

    # Exact in-place output is source works and matches reference.
    src_t = (
        torch.randn((3, hidden_size), device=device, dtype=torch.float32) * 0.3
    ).to(torch.bfloat16)
    expected_t = mtp.reference.gemma_rmsnorm(src_t, w_t)
    _cute_norm.token_norm(src_t, w_t, src_t, eps=1e-6, hidden_size=hidden_size)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(src_t, expected_t, rtol=2e-2, atol=4e-2)

    # Partial shifted overlap between output and source must be rejected.
    buf = torch.zeros((4, hidden_size), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="partially overlap"):
        _cute_norm.token_norm(buf[:2], w_t, buf[1:3], eps=1e-6, hidden_size=hidden_size)

    # Output overlapping weight must be rejected.
    with pytest.raises(ValueError, match="overlap weight"):
        _cute_norm.token_norm(
            buf[:1], buf[0], buf[:1], eps=1e-6, hidden_size=hidden_size
        )


def test_cuda_prefill_launch_validates_contracts_and_zero_live_rows() -> None:
    device = require_sm120()
    rows, n, k = 16, 512, 512
    x = torch.zeros((rows, k), device=device, dtype=torch.bfloat16)
    w = torch.zeros((n, k), device=device, dtype=torch.bfloat16)
    tp = torch.zeros((rows, n), device=device, dtype=torch.bfloat16)
    out = torch.full((rows, n), 3.0, device=device, dtype=torch.bfloat16)

    _cute_prefill._KERNEL_CACHE.clear()
    fn = _cute_prefill.compile_mtp_prefill_bf16_gemm(
        rows, n, k, device=device, streams=1, add_token_path=True
    )
    assert not fn.__b12x_warmed__

    # live_rows=0 validates and returns cleanly without marking warmed.
    fn(x, w, out, token_path=tp, live_rows=0)
    assert not fn.__b12x_warmed__
    torch.testing.assert_close(out, torch.full_like(out, 3.0), rtol=0, atol=0)

    with pytest.raises(TypeError, match="live_rows"):
        fn(x, w, out, token_path=tp, live_rows=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="live_rows"):
        fn(x, w, out, token_path=tp, live_rows=rows + 1)
    with pytest.raises(ValueError, match="inputs must have shape"):
        fn(x[:8], w, out, token_path=tp, live_rows=4)
    with pytest.raises(ValueError, match="weight must have shape"):
        fn(x, w[:256], out, token_path=tp, live_rows=4)
    with pytest.raises(ValueError, match="output has"):
        fn(x, w, out[:2], token_path=tp, live_rows=4)
    with pytest.raises(ValueError, match="token_path has"):
        fn(x, w, out, token_path=tp[:2], live_rows=4)
    with pytest.raises(TypeError, match="dtype torch.bfloat16"):
        fn(x.float(), w, out, token_path=tp, live_rows=4)
    with pytest.raises(ValueError, match="contiguous"):
        fn(x[:1].expand(rows, k), w, out, token_path=tp, live_rows=4)

    padded_out = torch.zeros((rows * n + 8,), device=device, dtype=torch.bfloat16)
    unaligned_out = padded_out[1 : 1 + rows * n].view(rows, n)
    with pytest.raises(ValueError, match="16-byte aligned"):
        fn(x, w, unaligned_out, token_path=tp, live_rows=4)

    # Mutable output must not overlap read-only inputs, weight, or token_path.
    with pytest.raises(ValueError, match="output.*inputs"):
        fn(x, w, x, token_path=tp, live_rows=4)
    with pytest.raises(ValueError, match="output.*weight"):
        fn(x, w, w[:rows], token_path=tp, live_rows=4)
    with pytest.raises(ValueError, match="output.*token_path"):
        fn(x, w, tp, token_path=tp, live_rows=4)
