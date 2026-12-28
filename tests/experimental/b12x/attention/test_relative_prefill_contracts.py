"""CPU and SM120 contract, autograd, aliasing, and numerical regression tests for relative_prefill."""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _require_sm12x_cuda() -> torch.device:
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    return torch.device("cuda", torch.cuda.current_device())


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor subclass that reports a configurable CUDA device for unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, device_index: int = 0):
        t = torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)
        t._fake_device = torch.device("cuda", device_index)
        return t

    @property
    def device(self):
        return self._fake_device

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.device.__get__:
            return args[0]._fake_device
        dev_idx = next(
            (a._fake_device.index for a in args if isinstance(a, cls)),
            0,
        )
        with torch._C.DisableTorchFunctionSubclass():
            res = func(*args, **kwargs)
        if isinstance(res, torch.Tensor) and not isinstance(res, cls):
            return cls(res, dev_idx)
        return res


def _wrap_cuda(tensor: torch.Tensor, device_index: int = 0) -> torch.Tensor:
    return _FakeCudaTensor(tensor, device_index)


def _make_aligned_cpu(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    align: int = 16,
    requires_grad: bool = False,
) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    nbytes = math.prod(shape) * elem
    buf = torch.empty(nbytes + align, dtype=torch.uint8)
    rem = buf.data_ptr() % align
    off = (align - rem) % align
    t = buf.narrow(0, off, nbytes).view(dtype).view(shape)
    if requires_grad:
        t = t.detach().requires_grad_(True)
    return t


def _make_fake_state_and_plan(
    *,
    split_kv: bool = False,
    window_left: int = -1,
    max_batch: int = 2,
    max_total_q: int = 4,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    page_size: int = 64,
    rel_extent: int = 16,
    max_splits: int = 2,
):
    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill._tuning import (
        TUNING,
        RelativePrefillConfig,
        RelativePrefillQuery,
    )
    from b12x.preparation import FrozenMapping, Plan
    from b12x.preparation.types import _Prepared

    query = RelativePrefillQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        page_size=page_size,
        rel_extent=rel_extent,
        max_batch=max_batch,
        max_total_q=max_total_q,
        sm_count=170,
        window_left=window_left,
    )
    cfg = RelativePrefillConfig(
        q_tile_tokens=16,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=2,
        split_kv=split_kv,
        max_splits=max_splits if split_kv else 1,
        min_stages_per_split=4,
    )
    dev = torch.device("cuda:0")
    dummy_o = _wrap_cuda(
        _make_aligned_cpu((1, num_q_heads, 1, 128), dtype=torch.float32)
    )
    dummy_lse = _wrap_cuda(_make_aligned_cpu((1, num_q_heads, 1), dtype=torch.float32))
    programs = {"forward": object()}
    if split_kv:
        programs["merge"] = object()
    state = prep.PreparedRelativePrefill(
        query=query,
        config=cfg,
        device=dev,
        programs=programs,
        dummy_part=(dummy_o, dummy_lse),
    )
    plan = Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping({}),
        override=cfg,
        _compile_jobs=lambda *_: (),
        _memory_requirements=lambda *_: None,
        _materialize=lambda *_: state,
        _device=dev,
    )
    object.__setattr__(
        plan,
        "_prepared",
        _Prepared(
            state=state,
            selection=None,
            programs=frozenset(),
            retained=None,
            owners=(),
            closers=(),
            device=SimpleNamespace(ordinal=0),
        ),
    )
    return state, plan


def _make_fake_inputs(
    state,
    *,
    batch: int = 1,
    total_q: int = 2,
    device_index: int = 0,
):
    q_meta = state.query
    cfg = state.config
    q = _wrap_cuda(
        _make_aligned_cpu((total_q, q_meta.num_q_heads, 128), dtype=torch.bfloat16),
        device_index,
    )
    if q_meta.window_left >= 0:
        staged_rows = (
            (q_meta.window_left + 1 + total_q + cfg.stage_rows - 1)
            // cfg.stage_rows
            * cfg.stage_rows
        )
        kv_shape = (batch, staged_rows, q_meta.num_kv_heads, 128)
    else:
        kv_shape = (2, q_meta.page_size, q_meta.num_kv_heads, 128)
    k_cache = _wrap_cuda(_make_aligned_cpu(kv_shape, dtype=torch.uint8), device_index)
    v_cache = _wrap_cuda(_make_aligned_cpu(kv_shape, dtype=torch.uint8), device_index)
    page_table = _wrap_cuda(
        _make_aligned_cpu((batch, 2), dtype=torch.int32, align=4), device_index
    )
    lengths = _wrap_cuda(
        _make_aligned_cpu((batch,), dtype=torch.int32, align=4), device_index
    )
    cu = _wrap_cuda(
        _make_aligned_cpu((batch + 1,), dtype=torch.int32, align=4), device_index
    )
    bias = _wrap_cuda(
        _make_aligned_cpu(
            (total_q, q_meta.num_q_heads, q_meta.rel_extent),
            dtype=torch.bfloat16,
            align=2,
        ),
        device_index,
    )
    gate = _wrap_cuda(
        _make_aligned_cpu(
            (total_q, q_meta.num_q_heads, 128), dtype=torch.bfloat16, align=8
        ),
        device_index,
    )
    sink = _wrap_cuda(
        _make_aligned_cpu((1, q_meta.num_q_heads), dtype=torch.bfloat16, align=2),
        device_index,
    )
    gated = _wrap_cuda(
        _make_aligned_cpu(
            (total_q, q_meta.num_q_heads, 128), dtype=torch.bfloat16, align=8
        ),
        device_index,
    )
    if cfg.split_kv:
        from b12x.attention.relative_prefill._preparation import scratch_specs

        specs = scratch_specs(q_meta, cfg, torch.device("cuda", device_index))
        scratch = tuple(
            _wrap_cuda(
                _make_aligned_cpu(spec.shape, dtype=torch.float32, align=16),
                device_index,
            )
            for spec in specs
        )
    else:
        scratch = ()
    return dict(
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=gated,
    )


def test_query_config_caps_and_int32_grid_overflow_cpu(monkeypatch):
    from b12x.attention.relative_prefill import api as rp_api
    from b12x.attention.relative_prefill._tuning import (
        TUNING,
        RelativePrefillConfig,
        RelativePrefillQuery,
        _validate_config,
        validate_query,
    )
    from b12x.preparation import DeviceIdentity

    # Bool and custom int-subclass fields rejected in RelativePrefillQuery.
    class _IntSubclass(int):
        pass

    base_kwargs = dict(
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=128,
        page_size=64,
        rel_extent=16,
        max_batch=1,
        max_total_q=16,
        sm_count=48,
        window_left=-1,
    )
    for field_name in (
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "page_size",
        "rel_extent",
        "max_batch",
        "max_total_q",
        "sm_count",
        "window_left",
    ):
        bad = dict(base_kwargs, **{field_name: True})
        with pytest.raises(TypeError, match=field_name):
            validate_query(RelativePrefillQuery(**bad))
        bad_sub = dict(
            base_kwargs, **{field_name: _IntSubclass(base_kwargs[field_name])}
        )
        with pytest.raises(TypeError, match=field_name):
            validate_query(RelativePrefillQuery(**bad_sub))

    # Subclasses of RelativePrefillQuery / RelativePrefillConfig and non-str autotune_effort rejected.
    class _AdversarialQuery(RelativePrefillQuery):
        @property
        def group_size(self):
            return _IntSubclass(super().group_size)

    class _AdversarialConfig(RelativePrefillConfig):
        pass

    class _MatchStr(type):
        def __eq__(cls, other):
            return other is str

    class _FakeEffort(int, metaclass=_MatchStr):
        def __eq__(self, other):
            return other == "default"

    with pytest.raises(TypeError, match="RelativePrefillQuery"):
        validate_query(_AdversarialQuery(**base_kwargs))
    with pytest.raises(ValueError, match="autotune_effort"):
        validate_query(
            RelativePrefillQuery(**dict(base_kwargs, autotune_effort=_FakeEffort(1)))
        )

    # Signed int32 bounds on max_total_q and staged window extent.
    with pytest.raises(ValueError, match="signed int32"):
        validate_query(RelativePrefillQuery(**dict(base_kwargs, max_total_q=1 << 31)))
    with pytest.raises(ValueError, match="signed int32"):
        validate_query(
            RelativePrefillQuery(
                **dict(base_kwargs, window_left=(1 << 31) - 10, max_total_q=16)
            )
        )

    # Bool / non-bool type checks on RelativePrefillConfig.
    valid_q = RelativePrefillQuery(**base_kwargs)
    valid_cfg = RelativePrefillConfig(
        q_tile_tokens=16,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=2,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=4,
        q_in_smem=False,
    )
    _validate_config(valid_q, valid_cfg)
    with pytest.raises(TypeError, match="num_stages"):
        _validate_config(
            valid_q,
            RelativePrefillConfig(**{**valid_cfg.to_dict(), "num_stages": True}),
        )
    with pytest.raises(TypeError, match="num_stages"):
        _validate_config(
            valid_q,
            RelativePrefillConfig(
                **{**valid_cfg.to_dict(), "num_stages": _IntSubclass(2)}
            ),
        )
    with pytest.raises(TypeError, match="RelativePrefillConfig"):
        _validate_config(valid_q, _AdversarialConfig(**valid_cfg.to_dict()))
    with pytest.raises(TypeError, match="grouped"):
        _validate_config(
            valid_q,
            RelativePrefillConfig(**{**valid_cfg.to_dict(), "grouped": 1}),
        )
    with pytest.raises(ValueError, match="q_tile_tokens"):
        _validate_config(
            valid_q,
            RelativePrefillConfig(
                **{**valid_cfg.to_dict(), "grouped": False, "q_tile_tokens": 128}
            ),
        )
    with pytest.raises(ValueError, match="flattened launch grid"):
        validate_query(
            RelativePrefillQuery(
                num_q_heads=32768,
                num_kv_heads=2048,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_batch=1,
                max_total_q=4_194_304,
                sm_count=188,
                window_left=-1,
            )
        )

    # Unsatisfiable flattened SM121 grid overflow (65535 * 32769 > 2^31 - 1) rejected by validate_query.
    overflow_q = RelativePrefillQuery(
        num_q_heads=32769,
        num_kv_heads=32769,
        head_dim=128,
        page_size=64,
        rel_extent=16,
        max_batch=65535,
        max_total_q=1,
        sm_count=48,
        window_left=-1,
        autotune_effort="audit",
    )
    with pytest.raises(ValueError, match="signed int32"):
        validate_query(overflow_q)
    with pytest.raises(ValueError, match="signed int32"):
        _validate_config(overflow_q, valid_cfg)

    # Borderline query where q_tile_tokens=64 fits (16385 * 65535 <= 2^31 - 1)
    # while q_tile_tokens=32 (32769 * 65535) and q_tile_tokens=16 (65537 * 65535)
    # overflow signed int32: _is_legal filters out both 16 and 32.
    borderline_q = RelativePrefillQuery(
        num_q_heads=65535,
        num_kv_heads=65535,
        head_dim=128,
        page_size=64,
        rel_extent=16,
        max_batch=1,
        max_total_q=(1 << 20) + 1,
        sm_count=48,
        window_left=-1,
        autotune_effort="default",
    )
    validate_query(borderline_q)
    with pytest.raises(ValueError, match="signed int32"):
        _validate_config(borderline_q, valid_cfg)
    with pytest.raises(ValueError, match="signed int32"):
        _validate_config(
            borderline_q,
            RelativePrefillConfig(**{**valid_cfg.to_dict(), "q_tile_tokens": 32}),
        )
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "nvidia rtx pro 6000")
    borderline_cfgs = [cfg for _, cfg in TUNING.choices(borderline_q, sm121)]
    assert borderline_cfgs
    assert all(cfg.q_tile_tokens >= 64 for cfg in borderline_cfgs)

    # Unsatisfiable group_size=4 query (grouped q_tile=64 exceeds ncw=12; grouped q_tile=32
    # and ungrouped q_tile=64 both exceed int32 flattened grid) must be rejected by validate_query.
    with pytest.raises(ValueError, match="flattened launch grid"):
        validate_query(
            RelativePrefillQuery(
                num_q_heads=65532,
                num_kv_heads=16383,
                head_dim=128,
                page_size=64,
                rel_extent=1024,
                max_batch=1,
                max_total_q=8_388_608,
                sm_count=188,
                window_left=-1,
            )
        )

    # Windowed staged capacity exact alignment boundary (2**31 - 64 = 2_147_483_584):
    # window_left + 1 + max_total_q == 2_147_483_584 is accepted, while 2_147_483_585
    # (still <= INT32_MAX, but rounds up to 2**31 when aligned to stage_rows=64) is rejected.
    validate_query(
        RelativePrefillQuery(
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=16,
            sm_count=48,
            window_left=2_147_483_567,
        )
    )
    with pytest.raises(ValueError, match="staged capacity"):
        validate_query(
            RelativePrefillQuery(
                num_q_heads=4,
                num_kv_heads=2,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_batch=1,
                max_total_q=16,
                sm_count=48,
                window_left=2_147_483_568,
            )
        )

    # Satisfiable near-INT32_MAX queries across group_size in {2, 3, 4, 8, 16}, windowed/full,
    # and SM120/SM121/None devices MUST produce a default_config that validates and belongs to choices().
    near_limit_queries = (
        # SM121 ungrouped-Q64 promotion counterexample (group_size=3)
        RelativePrefillQuery(
            num_q_heads=49152,
            num_kv_heads=16384,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=4_194_304,
            sm_count=48,
            window_left=-1,
        ),
        # Base-default high-batch short-Q counterexample (group_size=2)
        RelativePrefillQuery(
            num_q_heads=65520,
            num_kv_heads=32760,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=65535,
            max_total_q=16,
            sm_count=188,
            window_left=-1,
        ),
        # Base-default windowed high-batch counterexample (group_size=2)
        RelativePrefillQuery(
            num_q_heads=65520,
            num_kv_heads=32760,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=65535,
            max_total_q=1024,
            sm_count=188,
            window_left=1023,
        ),
        # group_size=4 near int32 limit (grouped q_tile=32 fits; grouped q_tile=64 illegal)
        RelativePrefillQuery(
            num_q_heads=65532,
            num_kv_heads=16383,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=4_194_304,
            sm_count=188,
            window_left=-1,
        ),
        # group_size=8 near int32 limit (grouped q_tile=16 fits)
        RelativePrefillQuery(
            num_q_heads=65528,
            num_kv_heads=8191,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=4_194_304,
            sm_count=188,
            window_left=-1,
        ),
        # group_size=16 (ungrouped only, q_tile=64) near int32 limit
        RelativePrefillQuery(
            num_q_heads=65520,
            num_kv_heads=4095,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=2_097_152,
            sm_count=188,
            window_left=-1,
        ),
    )
    for nq in near_limit_queries:
        validate_query(nq)
        for dev_id in (None, sm120, sm121):
            dcfg = TUNING.default_config(nq, dev_id)
            _validate_config(nq, dcfg)
            choices = [cfg for _, cfg in TUNING.choices(nq, dev_id)]
            assert dcfg in choices, (
                f"default {dcfg} not in choices for {nq} on {dev_id}"
            )

    # Non-CUDA Caps.device and bool Caps fields rejected by make_plan.
    with pytest.raises(ValueError, match="CUDA device"):
        rp_api.plan(
            rp_api.Caps(
                device="cpu",
                num_q_heads=4,
                num_kv_heads=2,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_batch=1,
                max_total_q=16,
            )
        )
    monkeypatch.setattr(
        "b12x.attention.relative_prefill._preparation.get_active_sm_count",
        lambda _dev: 48,
    )
    with pytest.raises(TypeError, match="max_batch"):
        rp_api.plan(
            rp_api.Caps(
                device="cuda:0",
                num_q_heads=4,
                num_kv_heads=2,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_batch=True,
                max_total_q=16,
            )
        )

    # supports() returns False on bool integer args instead of coercing True -> 1.
    monkeypatch.setattr(rp_api, "is_supported", lambda _dev=None: True)
    assert (
        rp_api.supports(
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_total_q=True,
        )
        is False
    )


def test_materialize_ordinal_check_and_cuda_device_scoping_cpu(monkeypatch):
    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill import api as rp_api
    from b12x.attention.relative_prefill._tuning import TUNING

    monkeypatch.setattr(prep, "get_active_sm_count", lambda _dev: 48)
    plan = rp_api.plan(
        rp_api.Caps(
            device="cuda:0",
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=16,
        )
    )
    cfg = TUNING.default_config(plan.query, None)
    selection = SimpleNamespace(config=cfg)

    with pytest.raises(ValueError, match="declared on cuda:0"):
        plan._materialize(selection, SimpleNamespace(ordinal=1))

    with pytest.raises(TypeError, match="ordinal"):
        prep.compile_relative_prefill({}, {}, True)
    with pytest.raises(ValueError, match="ordinal"):
        prep.compile_relative_prefill({}, {}, -1)

    events: list[str] = []

    @contextlib.contextmanager
    def fake_cuda_device(dev):
        events.append(f"enter:{dev}")
        try:
            yield
        finally:
            events.append(f"exit:{dev}")

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(
        prep,
        "compile_relative_prefill",
        lambda *_args: {"forward": object()},
    )
    monkeypatch.setattr(
        prep,
        "load_programs",
        lambda _progs: events.append("load_programs"),
    )
    monkeypatch.setattr(
        prep,
        "make_dummy_part",
        lambda *_args: (events.append("make_dummy_part") or (object(), object())),
    )
    monkeypatch.setattr(
        prep,
        "attach_programs",
        lambda state, *_progs: (events.append("attach_programs") or state),
    )

    state = plan._materialize(selection, SimpleNamespace(ordinal=0))
    assert state.device == torch.device("cuda:0")
    assert events == [
        "enter:cuda:0",
        "load_programs",
        "make_dummy_part",
        "attach_programs",
        "exit:cuda:0",
    ]


def test_softmax_scale_and_api_entry_guards_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill import api as rp_api

    state, plan = _make_fake_state_and_plan(split_kv=False)
    inputs = _make_fake_inputs(state)

    # Without monkeypatching, CPU-backed tensor subclasses spoofing .device are rejected.
    with pytest.raises(ValueError, match="backing device cpu"):
        prep._check_concrete_tensor("q", inputs["q"])
    with pytest.raises(ValueError, match="backing device cpu"):
        state.bind(plan=plan, **inputs)

    # Allow CPU-backed _FakeCudaTensor for remaining host-side contract checks.
    monkeypatch.setattr(prep, "_real_tensor_device", lambda t: t.device)

    # Valid default (None), 0.0, and positive finite scale.
    b_def = state.bind(plan=plan, **inputs, softmax_scale=None)
    assert math.isclose(b_def.softmax_scale, 128**-0.5)
    b_zero = state.bind(plan=plan, **inputs, softmax_scale=0.0)
    assert b_zero.softmax_scale == 0.0

    with pytest.raises(TypeError, match="Python real number"):
        state.bind(plan=plan, **inputs, softmax_scale=True)
    with pytest.raises(TypeError, match="Python real number"):
        state.bind(plan=plan, **inputs, softmax_scale="0.5")
    with pytest.raises(TypeError, match="Python real number"):
        state.bind(plan=plan, **inputs, softmax_scale=b"0.5")
    with pytest.raises(TypeError, match="Python real number"):
        state.bind(
            plan=plan, **inputs, softmax_scale=torch.tensor(1.0, requires_grad=True)
        )
    with pytest.raises(TypeError, match="Python real number"):
        state.bind(plan=plan, **inputs, softmax_scale=torch.tensor(1.0))
    for bad_scale in (-1.0, float("nan"), float("inf"), float("-inf"), 10**400, 3.0e38):
        with pytest.raises(ValueError, match="softmax_scale"):
            state.bind(plan=plan, **inputs, softmax_scale=bad_scale)

    # api.bind and api.run reject wrong types and FakeTensor/meta before dereferencing.
    with pytest.raises(TypeError, match="Plan"):
        rp_api.bind("not-a-plan", **inputs)
    with pytest.raises(TypeError, match="torch.Tensor"):
        rp_api.bind(plan, **{**inputs, "q": "not-a-tensor"})
    with FakeTensorMode():
        fake_q = torch.empty((2, 4, 128), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises(ValueError, match="concrete CUDA"):
            rp_api.bind(plan, **{**inputs, "q": fake_q})
    meta_q = torch.empty((2, 4, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="concrete CUDA"):
        rp_api.bind(plan, **{**inputs, "q": meta_q})
    with pytest.raises(TypeError, match="Binding"):
        rp_api.run("not-a-binding")

    # Device validation rejects out-of-range ordinals, huge ints, bools, and non-CUDA strings.
    for bad_dev in (
        "cuda:256",
        "cuda:-1",
        "cpu",
        "cuda:abc",
        2**100,
        -1,
        True,
        object(),
    ):
        assert rp_api.is_supported(bad_dev) is False
        assert (
            rp_api.supports(
                num_q_heads=4,
                num_kv_heads=2,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_total_q=16,
                device=bad_dev,
            )
            is False
        )
    # Even when CUDA is reported available with 1 device, unavailable cuda:1 returns False without raising.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert rp_api.is_supported("cuda:1") is False
    assert (
        rp_api.supports(
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_total_q=16,
            device="cuda:1",
        )
        is False
    )
    for bad_cap_dev, exc_type in (
        ("cuda:256", ValueError),
        (2**100, ValueError),
        ("cpu", ValueError),
        (True, TypeError),
    ):
        with pytest.raises(exc_type):
            rp_api.plan(
                rp_api.Caps(
                    device=bad_cap_dev,
                    num_q_heads=4,
                    num_kv_heads=2,
                    head_dim=128,
                    page_size=64,
                    rel_extent=16,
                    max_batch=1,
                    max_total_q=16,
                )
            )


def test_scratch_validation_and_misaligned_slice_rejected_cpu(monkeypatch):
    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill._preparation import scratch_specs

    monkeypatch.setattr(prep, "_real_tensor_device", lambda t: t.device)

    state_ns, plan_ns = _make_fake_state_and_plan(split_kv=False)
    inputs_ns = _make_fake_inputs(state_ns)
    assert state_ns.bind(plan=plan_ns, **{**inputs_ns, "scratch": None}) is not None
    with pytest.raises(ValueError, match="empty scratch"):
        state_ns.bind(plan=plan_ns, **{**inputs_ns, "scratch": [inputs_ns["q"]]})

    state, plan = _make_fake_state_and_plan(split_kv=True, max_splits=2)
    inputs = _make_fake_inputs(state)
    specs = scratch_specs(state.query, state.config, state.device)
    assert specs[0].alignment == 16
    assert specs[1].alignment == 4
    o_bytes = math.prod(specs[0].shape) * 4
    lse_bytes = math.prod(specs[1].shape) * 4

    # Contiguous aligned uint8 and float32 buffers work (1-D, shaped (N, 1), and spec.shape).
    o_u8 = _wrap_cuda(_make_aligned_cpu((o_bytes,), dtype=torch.uint8, align=16))
    lse_u8 = _wrap_cuda(_make_aligned_cpu((lse_bytes,), dtype=torch.uint8, align=4))
    bd = state.bind(plan=plan, **{**inputs, "scratch": (o_u8, lse_u8)})
    assert tuple(bd.o_part.shape) == specs[0].shape
    assert tuple(bd.lse_part.shape) == specs[1].shape
    o_u8_col = _wrap_cuda(_make_aligned_cpu((o_bytes, 1), dtype=torch.uint8, align=16))
    lse_u8_col = _wrap_cuda(
        _make_aligned_cpu((lse_bytes, 1), dtype=torch.uint8, align=4)
    )
    bd_col = state.bind(plan=plan, **{**inputs, "scratch": (o_u8_col, lse_u8_col)})
    assert tuple(bd_col.o_part.shape) == specs[0].shape
    assert tuple(bd_col.lse_part.shape) == specs[1].shape
    o_f32_col = _wrap_cuda(
        _make_aligned_cpu((o_bytes // 4, 1), dtype=torch.float32, align=16)
    )
    lse_f32_col = _wrap_cuda(
        _make_aligned_cpu((lse_bytes // 4, 1), dtype=torch.float32, align=4)
    )
    bd_f32_col = state.bind(
        plan=plan, **{**inputs, "scratch": (o_f32_col, lse_f32_col)}
    )
    assert tuple(bd_f32_col.o_part.shape) == specs[0].shape
    assert tuple(bd_f32_col.lse_part.shape) == specs[1].shape

    # 4-byte-shifted uint8 slice violates 16-byte alignment for o_part.
    raw_pool = _make_aligned_cpu((o_bytes + 16,), dtype=torch.uint8, align=16)
    misaligned_o = _wrap_cuda(raw_pool.narrow(0, 4, o_bytes))
    assert misaligned_o.data_ptr() % 4 == 0 and misaligned_o.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        state.bind(plan=plan, **{**inputs, "scratch": (misaligned_o, lse_u8)})

    # Wrong count, wrong dtype, wrong size, wrong device, and requires_grad scratch rejected.
    with pytest.raises(TypeError, match="sequence of two"):
        state.bind(plan=plan, **{**inputs, "scratch": None})
    with pytest.raises(ValueError, match="two scratch buffers"):
        state.bind(plan=plan, **{**inputs, "scratch": (o_u8,)})
    with pytest.raises(ValueError, match="uint8 or float32"):
        bad_dt = _wrap_cuda(
            _make_aligned_cpu((o_bytes // 2,), dtype=torch.bfloat16, align=16)
        )
        state.bind(plan=plan, **{**inputs, "scratch": (bad_dt, lse_u8)})
    with pytest.raises(ValueError, match="bytes"):
        short_o = _wrap_cuda(
            _make_aligned_cpu((o_bytes - 16,), dtype=torch.uint8, align=16)
        )
        state.bind(plan=plan, **{**inputs, "scratch": (short_o, lse_u8)})
    with pytest.raises(ValueError, match="on cuda:0"):
        wrong_dev = _wrap_cuda(
            _make_aligned_cpu((o_bytes,), dtype=torch.uint8, align=16), device_index=1
        )
        state.bind(plan=plan, **{**inputs, "scratch": (wrong_dev, lse_u8)})
    with pytest.raises(RuntimeError, match="must not require grad"):
        grad_o = _wrap_cuda(
            _make_aligned_cpu(
                specs[0].shape, dtype=torch.float32, align=16, requires_grad=True
            )
        )
        state.bind(plan=plan, **{**inputs, "scratch": (grad_o, lse_u8)})


def test_aliasing_and_internal_overlap_rejected_cpu(monkeypatch):
    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill._preparation import scratch_specs

    monkeypatch.setattr(prep, "_real_tensor_device", lambda t: t.device)

    state, plan = _make_fake_state_and_plan(split_kv=True, max_splits=2)
    inputs = _make_fake_inputs(state, total_q=2)

    # Internal overlap on gated (broadcast stride 0 across rows).
    one_row = _make_aligned_cpu((1, 4, 128), dtype=torch.bfloat16, align=16)
    expanded_gated = _wrap_cuda(one_row.expand(2, 4, 128))
    with pytest.raises(ValueError, match="internal overlap"):
        state.bind(plan=plan, **{**inputs, "gated": expanded_gated})

    # Overlapping gated with q or gate is rejected.
    with pytest.raises(ValueError, match="must not overlap"):
        state.bind(plan=plan, **{**inputs, "gated": inputs["q"]})
    with pytest.raises(ValueError, match="must not overlap"):
        state.bind(plan=plan, **{**inputs, "gated": inputs["gate"]})

    # Overlapping o_part and lse_part inside a shared scratch buffer is rejected.
    specs = scratch_specs(state.query, state.config, state.device)
    o_bytes = math.prod(specs[0].shape) * 4
    lse_bytes = math.prod(specs[1].shape) * 4
    pool = _make_aligned_cpu((o_bytes + lse_bytes + 64,), dtype=torch.uint8, align=16)
    overlap_o = _wrap_cuda(pool.narrow(0, 0, o_bytes))
    overlap_lse = _wrap_cuda(pool.narrow(0, o_bytes - 16, lse_bytes))
    with pytest.raises(ValueError, match="must not overlap"):
        state.bind(plan=plan, **{**inputs, "scratch": (overlap_o, overlap_lse)})

    # Provably disjoint contiguous slices of the SAME backing storage are accepted.
    disjoint_o = _wrap_cuda(pool.narrow(0, 0, o_bytes))
    disjoint_lse = _wrap_cuda(pool.narrow(0, o_bytes, lse_bytes))
    q_gated_pool = _make_aligned_cpu((4, 4, 128), dtype=torch.bfloat16, align=16)
    disjoint_q = _wrap_cuda(q_gated_pool.narrow(0, 0, 2))
    disjoint_gated = _wrap_cuda(q_gated_pool.narrow(0, 2, 2))
    bd = state.bind(
        plan=plan,
        **{
            **inputs,
            "q": disjoint_q,
            "gated": disjoint_gated,
            "scratch": (disjoint_o, disjoint_lse),
        },
    )
    assert bd.gated is disjoint_gated

    # Disjoint interleaved strided views (pool[:, 0] vs pool[:, 1] on (T, 2, H, 128))
    # have intersecting bounding byte spans for T >= 2 yet are strictly disjoint.
    interleaved = _make_aligned_cpu((2, 2, 4, 128), dtype=torch.bfloat16, align=16)
    strided_q = _wrap_cuda(interleaved[:, 0])
    strided_gated = _wrap_cuda(interleaved[:, 1])
    bd_strided = state.bind(
        plan=plan,
        **{
            **inputs,
            "q": strided_q,
            "gated": strided_gated,
            "scratch": (disjoint_o, disjoint_lse),
        },
    )
    assert bd_strided.gated is strided_gated

    # Disjoint views with shared non-divisible outer stride (640, 256, 1) at offsets 0 vs 128
    # must be accepted, while overlapping offset 64 must be rejected.
    peel_pool = _make_aligned_cpu((1536,), dtype=torch.bfloat16, align=16)
    peel_a = torch.as_strided(
        peel_pool, size=(2, 2, 128), stride=(640, 256, 1), storage_offset=0
    )
    peel_b = torch.as_strided(
        peel_pool, size=(2, 2, 128), stride=(640, 256, 1), storage_offset=128
    )
    peel_overlap = torch.as_strided(
        peel_pool, size=(2, 2, 128), stride=(640, 256, 1), storage_offset=64
    )
    assert prep._tensors_may_overlap(peel_a, peel_b) is False
    assert prep._tensors_may_overlap(peel_a, peel_overlap) is True

    # Disjoint views with unequal outer strides (640, 256, 1) offset 0 vs (896, 256, 1) offset 128.
    unequal_pool = _make_aligned_cpu((2048,), dtype=torch.bfloat16, align=16)
    unequal_a = torch.as_strided(
        unequal_pool, size=(2, 2, 128), stride=(640, 256, 1), storage_offset=0
    )
    unequal_b = torch.as_strided(
        unequal_pool, size=(2, 2, 128), stride=(896, 256, 1), storage_offset=128
    )
    assert prep._tensors_may_overlap(unequal_a, unequal_b) is False

    # Non-monotonic yet strictly disjoint 3-D layout: shape (2, 4, 128), strides (384, 256, 1)
    # covers 8 disjoint 128-element blocks and must be accepted; extending to T=3 collides
    # at (t=2, h=0) == (t=0, h=3) == 768 and must be rejected.
    gapped_pool = _make_aligned_cpu((1280,), dtype=torch.bfloat16, align=16)
    gapped_ok = _wrap_cuda(
        torch.as_strided(gapped_pool, size=(2, 4, 128), stride=(384, 256, 1))
    )
    bd_gapped = state.bind(
        plan=plan,
        **{**inputs, "gated": gapped_ok, "scratch": (disjoint_o, disjoint_lse)},
    )
    assert bd_gapped.gated is gapped_ok

    gapped_pool_3 = _make_aligned_cpu((2048,), dtype=torch.bfloat16, align=16)
    gapped_collide = _wrap_cuda(
        torch.as_strided(gapped_pool_3, size=(3, 4, 128), stride=(384, 256, 1))
    )
    inputs_3 = _make_fake_inputs(state, total_q=3)
    with pytest.raises(ValueError, match="internal overlap"):
        state.bind(
            plan=plan,
            **{
                **inputs_3,
                "gated": gapped_collide,
                "scratch": (disjoint_o, disjoint_lse),
            },
        )


def test_autograd_dual_neg_conj_fabricated_binding_and_version_bump_cpu(monkeypatch):
    from b12x.attention.relative_prefill import _preparation as prep

    monkeypatch.setattr(prep, "_real_tensor_device", lambda t: t.device)

    state, plan = _make_fake_state_and_plan(split_kv=True, max_splits=2)
    inputs = _make_fake_inputs(state, total_q=2)

    # Grad-requiring output is rejected unconditionally (even under no_grad).
    grad_out = _wrap_cuda(
        _make_aligned_cpu((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    )
    with pytest.raises(RuntimeError, match="must not require grad"):
        state.bind(plan=plan, **{**inputs, "gated": grad_out})
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="must not require grad"):
            state.bind(plan=plan, **{**inputs, "gated": grad_out})

    # Grad-requiring input rejected under grad enabled, permitted under no_grad.
    grad_q = _wrap_cuda(
        _make_aligned_cpu((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    )
    with pytest.raises(RuntimeError, match="does not support autograd"):
        state.bind(plan=plan, **{**inputs, "q": grad_q})
    with torch.no_grad():
        assert state.bind(plan=plan, **{**inputs, "q": grad_q}) is not None

    # Forward-mode AD dual tensors rejected even under no_grad (tested directly on
    # plain tensors since _make_subclass strips dual tangents; CUDA end-to-end is
    # also verified on SM120 below).
    with torch.autograd.forward_ad.dual_level():
        dual_in = torch.autograd.forward_ad.make_dual(
            torch.ones((2, 4, 128), dtype=torch.bfloat16),
            torch.ones((2, 4, 128), dtype=torch.bfloat16),
        )
        dual_out = torch.autograd.forward_ad.make_dual(
            torch.ones((2, 4, 128), dtype=torch.bfloat16),
            torch.ones((2, 4, 128), dtype=torch.bfloat16),
        )
        plain_out = torch.ones((2, 4, 128), dtype=torch.bfloat16)
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                prep._check_autograd_contract(
                    (("gated", plain_out),), (("q", dual_in),)
                )
            with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                prep._check_autograd_contract((("gated", dual_out),), ())

    # Inference tensor output and inference scratch (both float32 and uint8) may be bound
    # independently under torch.inference_mode(False) (matching PreparationSession bind
    # factories), then run() rejects each outside inference_mode and succeeds inside it.
    with torch.inference_mode():
        inf_out = _wrap_cuda(_make_aligned_cpu((2, 4, 128), dtype=torch.bfloat16))
        inf_o_f32 = _wrap_cuda(
            _make_aligned_cpu(
                (state.query.max_total_q, 4, 2, 128), dtype=torch.float32, align=16
            )
        )
        inf_lse_f32 = _wrap_cuda(
            _make_aligned_cpu(
                (state.query.max_total_q, 4, 2), dtype=torch.float32, align=4
            )
        )
        inf_o_u8 = _wrap_cuda(
            _make_aligned_cpu(
                (state.query.max_total_q * 4 * 2 * 128 * 4,),
                dtype=torch.uint8,
                align=16,
            )
        )
        inf_lse_u8 = _wrap_cuda(
            _make_aligned_cpu(
                (state.query.max_total_q * 4 * 2 * 4,),
                dtype=torch.uint8,
                align=4,
            )
        )
        assert (
            inf_out.is_inference()
            and inf_o_f32.is_inference()
            and inf_lse_f32.is_inference()
            and inf_o_u8.is_inference()
            and inf_lse_u8.is_inference()
        )
    with torch.inference_mode(False):
        inf_out_bd = state.bind(plan=plan, **{**inputs, "gated": inf_out})
        inf_f32_scratch_bd = state.bind(
            plan=plan, **{**inputs, "scratch": (inf_o_f32, inf_lse_f32)}
        )
        inf_u8_scratch_bd = state.bind(
            plan=plan, **{**inputs, "scratch": (inf_o_u8, inf_lse_u8)}
        )
    for pending_inf_bd in (inf_out_bd, inf_f32_scratch_bd, inf_u8_scratch_bd):
        with pytest.raises(RuntimeError, match="outside torch.inference_mode"):
            state.run(pending_inf_bd)

    # Lazy negative and conjugate views rejected.
    neg_q = _wrap_cuda(
        torch.ops.aten._neg_view(_make_aligned_cpu((2, 4, 128), dtype=torch.bfloat16))
    )
    assert neg_q.is_neg()
    with pytest.raises(ValueError, match="lazy negative or conjugate"):
        state.bind(plan=plan, **{**inputs, "q": neg_q})
    conj_bias = _wrap_cuda(
        _make_aligned_cpu((2, 4, 16), dtype=torch.complex64, align=8).conj()
    )
    assert conj_bias.is_conj()
    with pytest.raises(ValueError, match="lazy negative or conjugate"):
        state.bind(plan=plan, **{**inputs, "bias": conj_bias})

    # Paged zero-page k_cache and mismatched k/v dtypes rejected.
    zero_kv = _wrap_cuda(
        _make_aligned_cpu((0, 64, 2, 128), dtype=torch.uint8, align=16)
    )
    with pytest.raises(ValueError, match="k_cache shape"):
        state.bind(plan=plan, **{**inputs, "k_cache": zero_kv, "v_cache": zero_kv})
    fp8_v = _wrap_cuda(
        _make_aligned_cpu((2, 64, 2, 128), dtype=torch.float8_e4m3fn, align=16)
    )
    with pytest.raises(ValueError, match="dtypes must match"):
        state.bind(plan=plan, **{**inputs, "v_cache": fp8_v})

    # Mock kernel launch to verify run() revalidation, fabricated Binding rejection,
    # post-bind resize_ rejection, and exact +1 version bumps.
    @contextlib.contextmanager
    def fake_dev(_dev):
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_dev)
    monkeypatch.setattr(prep, "current_cuda_stream", lambda: 0)
    seen_operands: list[torch.Tensor] = []

    def _record_operand(t, _dt, _align):
        seen_operands.append(t)
        return t

    monkeypatch.setattr(prep, "kernel_operand", _record_operand)
    run_mock = Mock()
    monkeypatch.setattr(prep, "run_compiled", run_mock)

    # Under no_grad(), requires_grad=True inputs are zero-copy detached before DLPack export.
    raw_grad_q = _make_aligned_cpu(
        (2, 4, 128), dtype=torch.bfloat16, align=16, requires_grad=True
    )
    with pytest.raises(BufferError, match="detach"):
        raw_grad_q.__dlpack__()
    ready_grad_q = prep._dlpack_ready_operand(raw_grad_q)
    assert not ready_grad_q.requires_grad
    assert ready_grad_q.data_ptr() == raw_grad_q.data_ptr()
    assert ready_grad_q.__dlpack__() is not None
    seen_operands.clear()
    with torch.no_grad():
        bd_nograd = state.bind(plan=plan, **{**inputs, "q": _wrap_cuda(raw_grad_q)})
        state.run(bd_nograd)
    assert seen_operands
    assert all(not t.requires_grad for t in seen_operands)
    assert seen_operands[0].data_ptr() == raw_grad_q.data_ptr()
    run_mock.reset_mock()

    # Each preallocated inference binding created under inference_mode(False) runs inside inference_mode().
    with torch.inference_mode():
        assert state.run(inf_out_bd) is inf_out
        assert state.run(inf_f32_scratch_bd) is inputs["gated"]
        assert state.run(inf_u8_scratch_bd) is inputs["gated"]
    assert run_mock.call_count == 6
    run_mock.reset_mock()

    # Valid split-KV run increments o_part, lse_part, and gated versions by exactly +1.
    x = torch.ones((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    raw_gated = _make_aligned_cpu((2, 4, 128), dtype=torch.bfloat16, align=16)
    loss = (x * raw_gated).sum()
    wrapped_gated = _wrap_cuda(raw_gated)
    bd = state.bind(plan=plan, **{**inputs, "gated": wrapped_gated})
    v_g0 = wrapped_gated._version
    v_o0 = bd.o_part._version
    v_l0 = bd.lse_part._version
    assert state.run(bd) is wrapped_gated
    assert run_mock.call_count == 2
    assert wrapped_gated._version == v_g0 + 1
    assert raw_gated._version == v_g0 + 1
    assert bd.o_part._version == v_o0 + 1
    assert bd.lse_part._version == v_l0 + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # Fabricated Binding with negative scale or overlapping output rejected with +0 version bump.
    v_g1 = wrapped_gated._version
    v_o1 = bd.o_part._version
    bad_scale_bd = prep.Binding(
        plan=plan,
        q=bd.q,
        k_cache=bd.k_cache,
        v_cache=bd.v_cache,
        page_table=bd.page_table,
        lengths=bd.lengths,
        cu_seqlens_q=bd.cu_seqlens_q,
        bias=bd.bias,
        gate=bd.gate,
        sink=bd.sink,
        gated=wrapped_gated,
        o_part=bd.o_part,
        lse_part=bd.lse_part,
        softmax_scale=-1.0,
    )
    with pytest.raises(ValueError, match="softmax_scale"):
        state.run(bad_scale_bd)
    assert wrapped_gated._version == v_g1
    assert bd.o_part._version == v_o1

    # Fabricated Binding with softmax_scale=None is rejected at run() with +0 version bump.
    none_scale_bd = prep.Binding(
        plan=plan,
        q=bd.q,
        k_cache=bd.k_cache,
        v_cache=bd.v_cache,
        page_table=bd.page_table,
        lengths=bd.lengths,
        cu_seqlens_q=bd.cu_seqlens_q,
        bias=bd.bias,
        gate=bd.gate,
        sink=bd.sink,
        gated=wrapped_gated,
        o_part=bd.o_part,
        lse_part=bd.lse_part,
        softmax_scale=None,
    )
    with pytest.raises(TypeError, match="NoneType"):
        state.run(none_scale_bd)
    assert wrapped_gated._version == v_g1
    assert bd.o_part._version == v_o1

    # Foreign unprepared Plan with identical component and query is rejected by bind() and run().
    from b12x.preparation import FrozenMapping, Plan

    foreign_plan = Plan(
        contract=plan.contract,
        query=plan.query,
        invocation=FrozenMapping({}),
        override=plan.override,
        _compile_jobs=lambda *_: (),
        _memory_requirements=lambda *_: None,
        _materialize=lambda *_: state,
        _device=state.device,
    )
    with pytest.raises(ValueError, match="does not match"):
        state.bind(plan=foreign_plan, **inputs)
    foreign_bd = prep.Binding(
        plan=foreign_plan,
        q=bd.q,
        k_cache=bd.k_cache,
        v_cache=bd.v_cache,
        page_table=bd.page_table,
        lengths=bd.lengths,
        cu_seqlens_q=bd.cu_seqlens_q,
        bias=bd.bias,
        gate=bd.gate,
        sink=bd.sink,
        gated=wrapped_gated,
        o_part=bd.o_part,
        lse_part=bd.lse_part,
        softmax_scale=bd.softmax_scale,
    )
    with pytest.raises(ValueError, match="does not match"):
        state.run(foreign_bd)
    assert wrapped_gated._version == v_g1

    # Fabricated non-split Binding with foreign dummy partials rejected.
    state_ns, plan_ns = _make_fake_state_and_plan(split_kv=False)
    inputs_ns = _make_fake_inputs(state_ns)
    bd_ns = state_ns.bind(plan=plan_ns, **inputs_ns)
    foreign_o = _wrap_cuda(_make_aligned_cpu((1, 4, 1, 128), dtype=torch.float32))
    bad_ns_bd = prep.Binding(
        plan=plan_ns,
        q=bd_ns.q,
        k_cache=bd_ns.k_cache,
        v_cache=bd_ns.v_cache,
        page_table=bd_ns.page_table,
        lengths=bd_ns.lengths,
        cu_seqlens_q=bd_ns.cu_seqlens_q,
        bias=bd_ns.bias,
        gate=bd_ns.gate,
        sink=bd_ns.sink,
        gated=bd_ns.gated,
        o_part=foreign_o,
        lse_part=bd_ns.lse_part,
        softmax_scale=bd_ns.softmax_scale,
    )
    with pytest.raises(ValueError, match="partial buffers"):
        state_ns.run(bad_ns_bd)

    # Post-bind in-place resize_ of logical shape AND backing storage shrink are caught at run().
    bd_stale = state_ns.bind(plan=plan_ns, **inputs_ns)
    v_stale0 = bd_stale.gated._version
    bd_stale.q.resize_(3, 4, 128)
    with pytest.raises(ValueError, match="gate shape"):
        state_ns.run(bd_stale)
    assert bd_stale.gated._version == v_stale0

    # 1-D requires_grad=True sink bound under torch.no_grad() must still be rejected by run()
    # when grad is re-enabled (preserving original 1-D sink autograd metadata).
    inputs_sink1d = _make_fake_inputs(state_ns)
    raw_sink_1d = _make_aligned_cpu((4,), dtype=torch.bfloat16, align=2).requires_grad_(
        True
    )
    inputs_sink1d["sink"] = _wrap_cuda(raw_sink_1d)
    with torch.no_grad():
        bd_sink1d = state_ns.bind(plan=plan_ns, **inputs_sink1d)
    assert bd_sink1d.sink.ndim == 2
    assert bd_sink1d._raw_sink is inputs_sink1d["sink"]
    with pytest.raises(RuntimeError, match="autograd"):
        state_ns.run(bd_sink1d)

    # Dropped Plan with no external references is collected immediately without gc.collect()
    # both before materialization (closure ownership) and while a materialized
    # PreparedRelativePrefill state is still strongly held (_owner_plan_ref weakref).
    import weakref as _weakref
    from b12x.attention.relative_prefill import api as _rp_api_rc

    monkeypatch.setattr(prep, "get_active_sm_count", lambda _dev: 188)
    plan_for_rc = _rp_api_rc.plan(
        _rp_api_rc.Caps(
            device="cuda:0",
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=1,
            max_total_q=16,
        )
    )
    plan_rc_ref = _weakref.ref(plan_for_rc)
    del plan_for_rc
    assert plan_rc_ref() is None

    from b12x.attention.relative_prefill._tuning import TUNING as _RP_TUNING

    with monkeypatch.context() as mp_rc:
        mp_rc.setattr(
            prep, "compile_relative_prefill", lambda *_a: {"forward": object()}
        )
        mp_rc.setattr(prep, "load_programs", lambda *_a: None)
        mp_rc.setattr(
            prep,
            "make_dummy_part",
            lambda hq, hd, _dev: (
                _wrap_cuda(_make_aligned_cpu((1, hq, 1, hd), dtype=torch.float32)),
                _wrap_cuda(_make_aligned_cpu((1, hq, 1), dtype=torch.float32)),
            ),
        )
        mp_rc.setattr(prep, "attach_programs", lambda st, *_p: st)
        plan_mat_rc = _rp_api_rc.plan(
            _rp_api_rc.Caps(
                device="cuda:0",
                num_q_heads=4,
                num_kv_heads=2,
                head_dim=128,
                page_size=64,
                rel_extent=16,
                max_batch=1,
                max_total_q=16,
            )
        )
        sel_rc = SimpleNamespace(
            config=_RP_TUNING.default_config(plan_mat_rc.query, None)
        )
        retained_state = plan_mat_rc._materialize(sel_rc, SimpleNamespace(ordinal=0))
        plan_mat_rc_ref = _weakref.ref(plan_mat_rc)
        assert retained_state._owner_plan_ref is not None
        assert retained_state._owner_plan_ref() is plan_mat_rc
        del plan_mat_rc
        assert plan_mat_rc_ref() is None
        assert retained_state._owner_plan_ref() is None
        del retained_state

    inputs_shrink = _make_fake_inputs(state_ns)
    bd_shrink = state_ns.bind(plan=plan_ns, **inputs_shrink)
    v_shrink0 = bd_shrink.gated._version
    with torch._C.DisableTorchFunctionSubclass():
        bd_shrink.q.untyped_storage().resize_(16)
    with pytest.raises(ValueError, match="backing storage"):
        state_ns.run(bd_shrink)
    assert bd_shrink.gated._version == v_shrink0

    # PreparationSession lifecycle: initial prepare, split-KV replacement rejecting stale public
    # api.run() bindings with identical scratch geometry, retained benchmark expiring on teardown,
    # and release rejecting stale states and saved bindings.
    import gc
    from b12x._lib.compile_plan import retain_compiled_programs
    from b12x.attention.relative_prefill import api as rp_api
    from b12x.attention.relative_prefill._tuning import RelativePrefillConfig
    from b12x.preparation.device import DetectedDevice
    from b12x.preparation.types import Selection, _Prepared, _plan_scope

    monkeypatch.setattr(prep, "get_active_sm_count", lambda _dev: 188)
    monkeypatch.setattr(
        prep,
        "compile_relative_prefill",
        lambda _q, _c, _o: {"forward": object(), "merge": object()},
    )
    monkeypatch.setattr(prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(
        prep,
        "make_dummy_part",
        lambda hq, hd, _dev: (
            _wrap_cuda(_make_aligned_cpu((1, hq, 1, hd), dtype=torch.float32)),
            _wrap_cuda(_make_aligned_cpu((1, hq, 1), dtype=torch.float32)),
        ),
    )
    monkeypatch.setattr(prep, "attach_programs", lambda s, *_p: s)

    lifecycle_plan = rp_api.plan(
        rp_api.Caps(
            device="cuda:0",
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=128,
            page_size=64,
            rel_extent=16,
            max_batch=4,
            max_total_q=16,
        )
    )
    cfg_a = RelativePrefillConfig(
        q_tile_tokens=64,
        stage_rows=64,
        bn_sub=64,
        num_stages=2,
        grouped=False,
        split_kv=True,
        max_splits=2,
        min_stages_per_split=4,
        q_in_smem=True,
    )
    cfg_b = RelativePrefillConfig(
        q_tile_tokens=64,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        grouped=False,
        split_kv=True,
        max_splits=2,
        min_stages_per_split=4,
        q_in_smem=True,
    )
    det = DetectedDevice(ordinal=0, identity=None)
    sel_a = Selection(
        component_id=lifecycle_plan.component_id,
        query=lifecycle_plan.query,
        config=cfg_a,
        source="default",
    )
    sel_b = Selection(
        component_id=lifecycle_plan.component_id,
        query=lifecycle_plan.query,
        config=cfg_b,
        source="autotune",
    )

    # 1. Initial prepare inside _plan_scope -> bind, prime run, then publish via _install.
    with _plan_scope(lifecycle_plan), retain_compiled_programs():
        state1 = lifecycle_plan._materialize(sel_a, det)
        lc_inputs = _make_fake_inputs(state1)
        prime_bd1 = state1.bind(plan=lifecycle_plan, **lc_inputs)
        state1.run(prime_bd1)
    # Direct bind outside _plan_scope before publish is rejected.
    with pytest.raises(ValueError, match="does not match"):
        state1.bind(plan=lifecycle_plan, **lc_inputs)
    prep1 = _Prepared(
        state=state1,
        selection=sel_a,
        programs=frozenset(),
        retained=None,
        owners=(),
        closers=(),
        device=det,
    )
    lifecycle_plan._install(prep1)
    serve_bd1 = rp_api.bind(lifecycle_plan, **lc_inputs)
    rp_api.run(serve_bd1)

    # 2. Re-preparation replaces installed split-KV state1 with compatible split-KV state2.
    with _plan_scope(lifecycle_plan), retain_compiled_programs():
        state2 = lifecycle_plan._materialize(sel_b, det)
        prime_bd2 = state2.bind(plan=lifecycle_plan, **lc_inputs)
        state2.run(prime_bd2)
    prep2 = _Prepared(
        state=state2,
        selection=sel_b,
        programs=frozenset(),
        retained=None,
        owners=(),
        closers=(),
        device=det,
    )
    lifecycle_plan._install(prep2)
    prep1.closed = True
    prep1.state = None
    # Superseded state1 and stale split-KV public api.run(serve_bd1) are rejected.
    with pytest.raises(ValueError, match="does not match"):
        state1.bind(plan=lifecycle_plan, **lc_inputs)
    with pytest.raises(ValueError, match="does not match"):
        state1.run(prime_bd1)
    with pytest.raises(ValueError, match="does not match"):
        state1.run(serve_bd1)
    with pytest.raises(ValueError, match="different prepared"):
        rp_api.run(serve_bd1)

    # 3. Retained benchmark state runs while its retained token is alive and fails after teardown.
    with _plan_scope(lifecycle_plan), retain_compiled_programs() as bench_retained:
        bench_state = lifecycle_plan._materialize(sel_b, det)
        bench_bd = bench_state.bind(plan=lifecycle_plan, **lc_inputs)
    bench_state.run(bench_bd)
    del bench_retained
    gc.collect()
    with pytest.raises(ValueError, match="expired"):
        bench_state.run(bench_bd)
    with _plan_scope(lifecycle_plan):
        with pytest.raises(ValueError, match="expired"):
            bench_state.run(bench_bd)

    # 4. Releasing lifecycle_plan rejects state2 (even never invoked while published)
    # and rejects stale bindings even if a fresh state3 is lazily installed afterward.
    lifecycle_plan._clear()
    prep2.closed = True
    prep2.state = None
    with pytest.raises(ValueError, match="does not match"):
        state2.bind(plan=lifecycle_plan, **lc_inputs)
    with pytest.raises(ValueError, match="does not match"):
        state2.run(prime_bd2)
    with _plan_scope(lifecycle_plan), retain_compiled_programs():
        state3 = lifecycle_plan._materialize(sel_a, det)
    prep3 = _Prepared(
        state=state3,
        selection=sel_a,
        programs=frozenset(),
        retained=None,
        owners=(),
        closers=(),
        device=det,
    )
    lifecycle_plan._install(prep3)
    with pytest.raises(ValueError, match="different prepared"):
        rp_api.run(serve_bd1)

    # Fast-path hit skips _validate_operands, scratch_specs, _check_no_overlap, and
    # duplicate api.run _check_concrete_tensor while still rejecting post-bind geometry,
    # scale, autograd, and wrong-length _raw_scratch mutations.
    fast_inputs = _make_fake_inputs(state, total_q=2)
    fast_bd = state.bind(plan=plan, **fast_inputs)
    with monkeypatch.context() as mp_fast:
        fail_validate = Mock(
            side_effect=AssertionError("_validate_operands should not run on fast path")
        )
        fail_scratch = Mock(
            side_effect=AssertionError("scratch_specs should not run on fast path")
        )
        fail_overlap = Mock(
            side_effect=AssertionError("_check_no_overlap should not run on fast path")
        )
        fail_concrete = Mock(
            side_effect=AssertionError(
                "api._check_concrete_tensor should not run on bound fast path"
            )
        )
        mp_fast.setattr(
            prep.PreparedRelativePrefill, "_validate_operands", fail_validate
        )
        mp_fast.setattr(prep, "scratch_specs", fail_scratch)
        mp_fast.setattr(prep, "_check_no_overlap", fail_overlap)
        mp_fast.setattr(rp_api, "_check_concrete_tensor", fail_concrete)
        assert rp_api.run(fast_bd) is fast_bd.gated
        assert fail_validate.call_count == 0
        assert fail_scratch.call_count == 0
        assert fail_overlap.call_count == 0
        assert fail_concrete.call_count == 0

    # Post-bind requires_grad_(True) on output is still caught on the fast path.
    grad_mut_bd = state.bind(plan=plan, **_make_fake_inputs(state, total_q=2))
    grad_mut_bd.gated.requires_grad_(True)
    with pytest.raises(RuntimeError, match="must not require grad"):
        state.run(grad_mut_bd)

    # Post-bind in-place stride/offset mutation via set_() falls back to full validation.
    set_mut_bd = state_ns.bind(plan=plan_ns, **_make_fake_inputs(state_ns))
    with torch._C.DisableTorchFunctionSubclass():
        set_mut_bd.gated.set_(
            set_mut_bd.gated.untyped_storage(), 0, (2, 4, 128), (0, 128, 1)
        )
    v_set0 = set_mut_bd.gated._version
    with pytest.raises(ValueError, match="internal overlap"):
        state_ns.run(set_mut_bd)
    assert set_mut_bd.gated._version == v_set0

    # Fabricated split Binding with wrong-length _raw_scratch raises a domain-specific ValueError.
    bad_raw_scratch_bd = prep.Binding(
        plan=plan,
        q=bd.q,
        k_cache=bd.k_cache,
        v_cache=bd.v_cache,
        page_table=bd.page_table,
        lengths=bd.lengths,
        cu_seqlens_q=bd.cu_seqlens_q,
        bias=bd.bias,
        gate=bd.gate,
        sink=bd.sink,
        gated=wrapped_gated,
        o_part=bd.o_part,
        lse_part=bd.lse_part,
        softmax_scale=bd.softmax_scale,
        _raw_scratch=(bd._raw_scratch[0],),
    )
    with pytest.raises(ValueError, match="_raw_scratch must contain 2 tensors"):
        state.run(bad_raw_scratch_bd)

    # dataclasses.replace resets init=False fast-path caches so mutated copies revalidate fully.
    from dataclasses import replace as _dc_replace

    replaced_scratch_bd = _dc_replace(fast_bd, _raw_scratch=(fast_bd._raw_scratch[0],))
    assert replaced_scratch_bd._validated_geometry is None
    with pytest.raises(ValueError, match="_raw_scratch must contain 2 tensors"):
        state.run(replaced_scratch_bd)

    replaced_scale_bd = _dc_replace(
        fast_bd, softmax_scale=torch.tensor(fast_bd.softmax_scale)
    )
    with pytest.raises(TypeError, match="Python real number"):
        state.run(replaced_scale_bd)

    # Post-bind .data replacement mutating dtype (same ptr/shape/stride) falls back and rejects.
    dtype_mut_bd = state_ns.bind(plan=plan_ns, **_make_fake_inputs(state_ns))
    with torch._C.DisableTorchFunctionSubclass():
        dtype_mut_bd.lengths.data = dtype_mut_bd.lengths.view(torch.float32)
    with pytest.raises(ValueError, match="lengths must have dtype"):
        state_ns.run(dtype_mut_bd)


@pytest.mark.parametrize("split_kv", [False, True])
def test_sm120_biased_interior_all_neg_inf_matches_fp32_reference(split_kv):
    """Regression: fully masked (-inf) biased interior tile must not poison later keys with NaN."""
    device = _require_sm12x_cuda()
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._tuning import RelativePrefillConfig
    from tests.experimental.b12x.attention.test_relative_prefill_grid import (
        _batched_relative_prefill_fp32_ref,
    )

    B, T, kv_len, hq, hkv, D, P, rel_extent = 1, 1, 65, 4, 2, 128, 64, 128
    n_pages = (kv_len + P - 1) // P
    q = torch.zeros((T, hq, D), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros(
        (n_pages, P, hkv, D), dtype=torch.float8_e4m3fn, device=device
    )
    v_cache = torch.ones((n_pages, P, hkv, D), dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    page_table = torch.arange(n_pages, dtype=torch.int32, device=device).view(
        B, n_pages
    )
    lengths = torch.tensor([kv_len], dtype=torch.int32, device=device)
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)
    bias = torch.zeros((T, hq, rel_extent), dtype=torch.bfloat16, device=device)
    # Distances 1..64 cover interior tile [0..64) completely with -inf; distance 0 stays finite (0.0).
    bias[:, :, 1:65] = float("-inf")
    gate = torch.zeros((T, hq, D), dtype=torch.bfloat16, device=device)
    sink = torch.zeros((1, hq), dtype=torch.bfloat16, device=device)
    out = torch.full_like(q, float("nan"))

    cfg = RelativePrefillConfig(
        q_tile_tokens=16,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=2,
        split_kv=split_kv,
        max_splits=2 if split_kv else 1,
        min_stages_per_split=1,
    )
    plan = rp.plan(
        rp.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=D,
            page_size=P,
            rel_extent=rel_extent,
            max_batch=B,
            max_total_q=T,
        ),
        override=cfg,
    )
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    bd = rp.bind(
        plan,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out,
    )
    rp.run(bd)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), (
        f"unexpected NaN/Inf in output (split_kv={split_kv})"
    )

    ref = _batched_relative_prefill_fp32_ref(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        scale=D**-0.5,
    )
    # Single finite key (logit 0) vs sink (logit 0) -> prob 0.5; sigmoid(gate=0) = 0.5 -> 0.25.
    torch.testing.assert_close(ref, torch.full_like(ref, 0.25), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)

    # Fully masked query (all distances 0..64 are -inf) must also produce finite zeros, never NaN.
    bias[:, :, 0] = float("-inf")
    out.fill_(float("nan"))
    rp.run(bd)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), torch.zeros_like(ref), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("split_kv", [False, True])
def test_sm120_version_bump_autograd_and_disjoint_storage(split_kv):
    """Verify live SM120 version counters, autograd/inference-mode contracts, and disjoint shared storage."""
    device = _require_sm12x_cuda()
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._tuning import RelativePrefillConfig
    from tests.experimental.b12x.attention.test_relative_prefill_grid import (
        _batched_relative_prefill_fp32_ref,
    )

    B, T, kv_len, hq, hkv, D, P, rel_extent = 1, 16, 128, 4, 2, 128, 64, 64
    n_pages = (kv_len + P - 1) // P
    torch.manual_seed(42)
    shared = torch.randn((2 * T, hq, D), dtype=torch.bfloat16, device=device) * 0.2
    q = shared.narrow(0, 0, T)
    out = shared.narrow(0, T, T)
    k_cache = (
        torch.randn((n_pages, P, hkv, D), dtype=torch.bfloat16, device=device) * 0.2
    ).to(torch.float8_e4m3fn)
    v_cache = (
        torch.randn((n_pages, P, hkv, D), dtype=torch.bfloat16, device=device) * 0.2
    ).to(torch.float8_e4m3fn)
    page_table = torch.arange(n_pages, dtype=torch.int32, device=device).view(
        B, n_pages
    )
    lengths = torch.tensor([kv_len], dtype=torch.int32, device=device)
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)
    bias = torch.randn((T, hq, rel_extent), dtype=torch.bfloat16, device=device) * 0.1
    gate = torch.randn((T, hq, D), dtype=torch.bfloat16, device=device) * 0.25
    sink = torch.randn((1, hq), dtype=torch.bfloat16, device=device) * 0.25

    cfg = RelativePrefillConfig(
        q_tile_tokens=16,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=2,
        split_kv=split_kv,
        max_splits=2 if split_kv else 1,
        min_stages_per_split=1,
    )
    plan = rp.plan(
        rp.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=D,
            page_size=P,
            rel_extent=rel_extent,
            max_batch=B,
            max_total_q=T,
        ),
        override=cfg,
    )
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    bd = rp.bind(
        plan,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out,
    )

    # Live version bump catches saved-for-backward mutation.
    probe = torch.ones_like(out, requires_grad=True)
    loss = (probe * out).sum()
    v_before = out._version
    rp.run(bd)
    torch.cuda.synchronize()
    assert out._version == v_before + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    ref = _batched_relative_prefill_fp32_ref(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        scale=D**-0.5,
    )
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2.5e-2)

    # Real CUDA forward-mode AD dual tensors and inference-mode contract.
    with torch.autograd.forward_ad.dual_level():
        dual_q = torch.autograd.forward_ad.make_dual(q, torch.zeros_like(q))
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="forward-mode AD dual"):
                rp.bind(
                    plan,
                    scratch=scratch,
                    q=dual_q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=page_table,
                    lengths=lengths,
                    cu_seqlens_q=cu,
                    bias=bias,
                    gate=gate,
                    sink=sink,
                    gated=out,
                )
    with torch.inference_mode():
        inf_out = torch.empty_like(out)
        inf_scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        ]
        bd_inf = rp.bind(
            plan,
            scratch=inf_scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=inf_out,
        )
        rp.run(bd_inf)
        torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match="outside torch.inference_mode"):
        rp.run(bd_inf)

    # Grad-requiring inputs under torch.no_grad() execute cleanly through real DLPack export.
    q_grad = q.clone().requires_grad_(True)
    gate_grad = gate.clone().requires_grad_(True)
    sink_grad = sink.clone().requires_grad_(True)
    out_nograd = torch.empty_like(q)
    with torch.no_grad():
        bd_nograd = rp.bind(
            plan,
            scratch=scratch,
            q=q_grad,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate_grad,
            sink=sink_grad,
            gated=out_nograd,
        )
        rp.run(bd_nograd)
        torch.cuda.synchronize()
    ref_nograd = _batched_relative_prefill_fp32_ref(
        q=q_grad.detach(),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate_grad.detach(),
        sink=sink_grad.detach(),
        scale=D**-0.5,
    )
    torch.testing.assert_close(out_nograd.float(), ref_nograd, rtol=2e-2, atol=2.5e-2)

    # Interleaved disjoint strided views (pool[:, 0] vs pool[:, 1]) execute and match FP32 reference.
    interleaved = torch.randn((T, 2, hq, D), dtype=torch.bfloat16, device=device) * 0.2
    strided_q = interleaved[:, 0]
    strided_out = interleaved[:, 1]
    strided_q_snap = strided_q.clone()
    bd_strided = rp.bind(
        plan,
        scratch=scratch,
        q=strided_q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=strided_out,
    )
    rp.run(bd_strided)
    torch.cuda.synchronize()
    assert torch.equal(strided_q, strided_q_snap)
    ref_strided = _batched_relative_prefill_fp32_ref(
        q=strided_q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        scale=D**-0.5,
    )
    torch.testing.assert_close(strided_out.float(), ref_strided, rtol=2e-2, atol=2.5e-2)


def test_cuda_staged_window_total_length_exceeding_window_plus_qo_len():
    """Staged-window prefill clamps valid_lo to 0 when total KV length exceeds window_size + qo_len."""
    device = _require_sm12x_cuda()
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._tuning import RelativePrefillConfig

    torch.manual_seed(20261225)
    hq, hkv, D, P, rel_extent = 4, 2, 128, 64, 16
    window_left = 63
    window_size = window_left + 1
    T = 16
    staged_rows = ((window_size + T + P - 1) // P) * P

    cfg = RelativePrefillConfig(
        q_tile_tokens=16,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=2,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=4,
    )
    plan = rp.plan(
        rp.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=D,
            page_size=P,
            rel_extent=rel_extent,
            max_batch=1,
            max_total_q=T,
            window_left=window_left,
        ),
        override=cfg,
    )

    q = torch.randn((T, hq, D), dtype=torch.bfloat16, device=device) * 0.2
    k_cache = (
        (
            torch.randn((1, staged_rows, hkv, D), dtype=torch.float32, device=device)
            * 0.5
        )
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    v_cache = (
        (
            torch.randn((1, staged_rows, hkv, D), dtype=torch.float32, device=device)
            * 0.5
        )
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    page_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)
    bias = torch.randn((T, hq, rel_extent), dtype=torch.bfloat16, device=device) * 0.1
    gate = torch.randn((T, hq, D), dtype=torch.bfloat16, device=device) * 0.2
    sink = torch.zeros((1, hq), dtype=torch.bfloat16, device=device)

    lengths = torch.tensor([window_size + T], dtype=torch.int32, device=device)
    out_exact = torch.full(
        (T, hq, D), float("nan"), dtype=torch.bfloat16, device=device
    )
    bd_exact = rp.bind(
        plan,
        scratch=[],
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out_exact,
    )
    rp.run(bd_exact)
    torch.cuda.synchronize()
    assert torch.isfinite(out_exact).all()

    # Total KV length strictly exceeding window_size + qo_len (start > window_size)
    # must clamp valid_lo to 0, overwrite NaN-initialized gated, and match length == window_size + qo_len.
    lengths.fill_(window_size + T + 128)
    out_large = torch.full(
        (T, hq, D), float("nan"), dtype=torch.bfloat16, device=device
    )
    bd_large = rp.bind(
        plan,
        scratch=[],
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out_large,
    )
    rp.run(bd_large)
    torch.cuda.synchronize()
    assert torch.isfinite(out_large).all()
    assert torch.equal(out_large, out_exact)

    # Partial history (start < window_size, valid_lo > 0) must still mask out older staging slots.
    lengths.fill_(T + 16)
    out_partial = torch.full(
        (T, hq, D), float("nan"), dtype=torch.bfloat16, device=device
    )
    bd_partial = rp.bind(
        plan,
        scratch=[],
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out_partial,
    )
    rp.run(bd_partial)
    torch.cuda.synchronize()
    assert torch.isfinite(out_partial).all()
    assert not torch.equal(out_partial, out_exact)
