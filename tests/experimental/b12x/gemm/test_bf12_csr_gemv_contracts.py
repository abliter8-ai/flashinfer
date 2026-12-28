"""Contract and regression tests for b12x.gemm.bf12_csr_gemv."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.gemm.bf12_csr_gemv import (
    BF12CSRGemvConfig,
    BF12CSRGemvQuery,
    BF12CSRWeight,
    bf12_csr_gemv,
    bind,
    compile_bf12_csr_gemv,
    mm,
    pack_bf12_csr_weight,
    plan,
    query_from_call,
    unpack_bf12_csr_weight,
)
from b12x.gemm.bf12_csr_gemv import _preparation as prep_mod
from b12x.gemm.bf12_csr_gemv import _weight as weight_mod
from b12x.gemm.bf12_csr_gemv._tuning import TUNING
from b12x.gemm.bf12_csr_gemv._weight import (
    BF12_CHUNK_BYTES,
    BF12_CHUNK_K,
    BF12_MAX_N,
    BF12_TILE_N,
    _MAX_INT32,
    _normalize_exp_lut,
    pack_exp_lut_u32,
    validate_weight_geometry,
)
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparationSession,
    make_fixed_contract,
)

from ..conftest import require_b12x


def _make_dummy_other_plan() -> Plan:
    @dataclass_compat
    class _OtherQuery:
        n: int = 1

    contract = make_fixed_contract(
        component_id="gemm.other_component", query_type=_OtherQuery, backend="cute"
    )
    return Plan(
        contract=contract,
        query=_OtherQuery(),
        _compile_jobs=lambda _cfg, _dev: (),
        _memory_requirements=lambda _cfg, _dev: MemoryRequirements(),
        _materialize=lambda _sel, _dev: None,
    )


def dataclass_compat(cls):
    from dataclasses import dataclass

    return dataclass(frozen=True)(cls)


def _valid_lut() -> tuple[int, ...]:
    return tuple(range(100, 115)) + (0,)


def _make_cpu_packed(
    n: int = 16, k: int = 128, *, with_outliers: bool = True
) -> BF12CSRWeight:
    u16 = torch.empty((n, k), dtype=torch.uint16)
    for idx in range(15):
        u16[idx % n, :] = ((100 + idx) << 7) | (idx + 1)
    if n > 15:
        u16[15:, :] = (100 << 7) | 1
    if with_outliers:
        u16[0, 0] = (140 << 7) | 5
        u16[0, 7] = (141 << 7) | 9
        u16[n - 1, k - 1] = (142 << 7) | 3
    return pack_bf12_csr_weight(u16.view(torch.bfloat16).contiguous())


# ---------------------------------------------------------------------------
# Strict integer / LUT / geometry / direct kernel SMEM contract tests (CPU)
# ---------------------------------------------------------------------------


def test_strict_int_lut_and_geometry_validation_cpu() -> None:
    # Float / bool tensors and non-int sequence entries are rejected instead of truncated.
    with pytest.raises(TypeError, match="integer dtype"):
        _normalize_exp_lut(torch.tensor([127.5] + [0.0] * 14 + [0.5]))
    with pytest.raises(TypeError, match="integer dtype"):
        _normalize_exp_lut(torch.zeros((16,), dtype=torch.bool))
    with pytest.raises(TypeError, match="must be an int"):
        _normalize_exp_lut([127.5] + [0] * 15)
    with pytest.raises(TypeError, match="must be an int"):
        _normalize_exp_lut([True] + [0] * 15)
    with pytest.raises(TypeError, match="sequence of ints"):
        _normalize_exp_lut("0123456789abcdef")

    # Valid integer tensor and tuple canonicalize identically.
    lut_tuple = _valid_lut()
    assert _normalize_exp_lut(torch.tensor(lut_tuple, dtype=torch.int32)) == lut_tuple
    assert _normalize_exp_lut(list(lut_tuple)) == lut_tuple

    # Geometry rejects bool, float, and > BF12_MAX_N.
    with pytest.raises(TypeError, match="must be an int"):
        validate_weight_geometry(True, 128)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        validate_weight_geometry(16.0, 128)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=str(BF12_MAX_N)):
        validate_weight_geometry(BF12_MAX_N + BF12_TILE_N, 128)

    # Query and Config reject bool/float coercion.
    with pytest.raises(TypeError, match="must be an int"):
        BF12CSRGemvQuery(max_rows=True, in_features=128, out_features=16)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        BF12CSRGemvQuery(max_rows=16, in_features=128.0, out_features=16)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer dtype"):
        BF12CSRGemvQuery(
            max_rows=16,
            in_features=128,
            out_features=16,
            exp_lut=torch.tensor([127.5] + [0.0] * 14 + [0.5]),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="must be an int"):
        BF12CSRGemvConfig.from_config(
            FrozenMapping({"warps_per_n": True, "n_groups": 1, "smem_m_tiles": 1})
        )
    with pytest.raises(TypeError, match="must be an int"):
        TUNING.validate_config(
            BF12CSRGemvQuery(max_rows=16, in_features=128, out_features=16),
            BF12CSRGemvConfig(warps_per_n=True, n_groups=1, smem_m_tiles=1),  # type: ignore[arg-type]
            None,
        )


def test_direct_kernel_constructor_enforces_single_launch_max_rows_and_smem() -> None:
    pytest.importorskip("cutlass")
    from b12x.gemm.bf12_csr_gemv._kernel import (
        BF12CSRGemvKernel,
        compile_bf12_csr_gemv,
        validate_schedule,
    )

    with pytest.raises(ValueError, match="in \\[1, 128\\]"):
        BF12CSRGemvKernel(
            n=16,
            k=512,
            max_rows=512,
            warps_per_n=4,
            n_groups=1,
            smem_m_tiles=64,
        )
    with pytest.raises(ValueError, match="exp_lut\\[15\\]"):
        BF12CSRGemvKernel(n=16, k=128, max_rows=8, const_lut=(0, 0, 0, 0x7F000000))
    with pytest.raises(TypeError, match="must be an int"):
        BF12CSRGemvKernel(n=16, k=128, max_rows=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        validate_schedule((True, 1, 1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        weight_mod.select_schedule(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_rows must be positive"):
        weight_mod.select_schedule(0)
    with pytest.raises(TypeError, match="device must be"):
        compile_bf12_csr_gemv(16, 128, 1, device=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        compile_bf12_csr_gemv(16, 128, 1, device=-1)
    with pytest.raises(ValueError, match="CUDA device"):
        compile_bf12_csr_gemv(16, 128, 1, device="cpu")
    with pytest.raises(TypeError, match="must be an int"):
        compile_bf12_csr_gemv(16, 128, True, device=0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# CSR import validation, lazy negative views, and pre-allocated pack tests (CPU)
# ---------------------------------------------------------------------------


def test_csr_import_and_unpack_reject_malformed_metadata_cpu() -> None:
    n, k = 16, 128
    lut = _valid_lut()
    dense_zeros = torch.zeros((1, 1, BF12_CHUNK_BYTES), dtype=torch.uint8)
    # Mark all dense slots as code=15 (0xFF in exp_lh) and sm=0 so dense is all +0.0.
    dense_zeros[:, :, 2048:] = 0xFF

    # 1a. Non-zero trailing entry past row_ptr[-1] (terminal pointer 1 with 2 non-zero col_val entries).
    row_ptr_short = torch.tensor([0] + [1] * n, dtype=torch.int32)
    col_val_two = torch.tensor([0x3F800000, 0x3F800001], dtype=torch.uint32)
    with pytest.raises(ValueError, match="must be zero-padded"):
        BF12CSRWeight.from_tensors(dense_zeros, row_ptr_short, col_val_two, exp_lut=lut)
    unchecked = BF12CSRWeight.from_tensors(
        dense_zeros, row_ptr_short, col_val_two, exp_lut=lut, validate_csr=False
    )
    with pytest.raises(ValueError, match="must be zero-padded"):
        unpack_bf12_csr_weight(unchecked)

    # 1b. row_ptr[-1] > csr_col_val length.
    row_ptr_over = torch.tensor([0] + [3] * n, dtype=torch.int32)
    with pytest.raises(ValueError, match="csr_col_val length"):
        BF12CSRWeight.from_tensors(dense_zeros, row_ptr_over, col_val_two, exp_lut=lut)

    # 1c. Zero-padded trailing capacity (e.g. TP > 1 cross-rank shape parity) is accepted.
    col_val_padded = torch.tensor([0x3F800000, 0], dtype=torch.uint32)
    padded_w = BF12CSRWeight.from_tensors(
        dense_zeros, row_ptr_short, col_val_padded, exp_lut=lut
    )
    unpacked_padded = unpack_bf12_csr_weight(padded_w)
    assert unpacked_padded[0, 0].item() == 1.0
    assert unpacked_padded[0, 1].item() == 0.0

    # 2. row_ptr[0] != 0.
    row_ptr_nz0 = torch.tensor([1] + [1] * n, dtype=torch.int32)
    col_val_one = torch.tensor([0x3F800000], dtype=torch.uint32)
    with pytest.raises(ValueError, match="csr_row_ptr\\[0\\] must be 0"):
        BF12CSRWeight.from_tensors(dense_zeros, row_ptr_nz0, col_val_one, exp_lut=lut)

    # 3. Non-monotonic row_ptr.
    row_ptr_dec = torch.tensor([0, 2, 1] + [2] * (n - 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="non-decreasing"):
        BF12CSRWeight.from_tensors(dense_zeros, row_ptr_dec, col_val_two, exp_lut=lut)

    # 4. Out-of-range column index >= K.
    row_ptr_one = torch.tensor([0] + [1] * n, dtype=torch.int32)
    col_val_oob = torch.tensor([(0x3F80 << 16) | k], dtype=torch.uint32)
    with pytest.raises(ValueError, match="column index >= in_features"):
        BF12CSRWeight.from_tensors(dense_zeros, row_ptr_one, col_val_oob, exp_lut=lut)

    # 5. Duplicate column index in same row.
    row_ptr_two = torch.tensor([0] + [2] * n, dtype=torch.int32)
    col_val_dup = torch.tensor(
        [(0x3F80 << 16) | 3, (0x4000 << 16) | 3], dtype=torch.uint32
    )
    with pytest.raises(ValueError, match="duplicate column"):
        BF12CSRWeight.from_tensors(dense_zeros, row_ptr_two, col_val_dup, exp_lut=lut)

    # 6. CSR outlier at a non-zeroed dense slot (sm != 0 or code != 15).
    dense_nonzero_sm = dense_zeros.clone()
    dense_nonzero_sm[0, 0, 0] = 1  # row 0, col 0 has sm = 1 != 0
    with pytest.raises(ValueError, match="zeroed dense outlier slots"):
        BF12CSRWeight.from_tensors(
            dense_nonzero_sm, row_ptr_one, col_val_one, exp_lut=lut
        )
    dense_bad_code = dense_zeros.clone()
    dense_bad_code[0, 0, 2048] = 0xF0  # row 0, col 0 has code = 0 != 15
    with pytest.raises(ValueError, match="zeroed dense outlier slots"):
        BF12CSRWeight.from_tensors(
            dense_bad_code, row_ptr_one, col_val_one, exp_lut=lut
        )

    # 7. Valid CSR entry at zeroed dense slot succeeds in both from_tensors and unpack.
    valid = BF12CSRWeight.from_tensors(
        dense_zeros, row_ptr_one, col_val_one, exp_lut=lut
    )
    unpacked = unpack_bf12_csr_weight(valid)
    assert float(unpacked[0, 0].item()) == 1.0
    assert float(unpacked[0, 1].item()) == 0.0

    # 8. Meta / FakeTensor from_tensors and unpack skip content scan cleanly.
    w_meta = BF12CSRWeight.from_tensors(
        torch.empty((1, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="meta"),
        torch.empty((n + 1,), dtype=torch.int32, device="meta"),
        torch.empty((2,), dtype=torch.uint32, device="meta"),
        exp_lut=lut,
    )
    assert w_meta.shape == (n, k)
    unpacked_meta = unpack_bf12_csr_weight(w_meta)
    assert unpacked_meta.shape == (n, k)
    assert unpacked_meta.dtype == torch.bfloat16
    assert unpacked_meta.device.type == "meta"

    with FakeTensorMode():
        w_fake = BF12CSRWeight.from_tensors(
            torch.empty((1, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="cuda:0"),
            torch.empty((n + 1,), dtype=torch.int32, device="cuda:0"),
            torch.empty((2,), dtype=torch.uint32, device="cuda:0"),
            exp_lut=lut,
        )
        assert w_fake.shape == (n, k)
        unpacked_fake = unpack_bf12_csr_weight(w_fake)
        assert unpacked_fake.shape == (n, k)
        assert unpacked_fake.dtype == torch.bfloat16

    # 9. Lazy negative views rejected across weight, packed_dense, csr_row_ptr, csr_col_val.
    w_base = torch.ones((16, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="negative view"):
        pack_bf12_csr_weight(torch._neg_view(w_base))
    with pytest.raises(ValueError, match="negative view"):
        BF12CSRWeight(
            packed_dense=torch._neg_view(dense_zeros),
            csr_row_ptr=torch.zeros((n + 1,), dtype=torch.int32),
            csr_col_val=torch.empty((0,), dtype=torch.uint32),
            exp_lut=lut,
            out_features=n,
            in_features=k,
        )
    with pytest.raises(ValueError, match="negative view"):
        BF12CSRWeight(
            packed_dense=dense_zeros,
            csr_row_ptr=torch._neg_view(torch.zeros((n + 1,), dtype=torch.int32)),
            csr_col_val=torch.empty((0,), dtype=torch.uint32),
            exp_lut=lut,
            out_features=n,
            in_features=k,
        )
    with pytest.raises(ValueError, match="negative view"):
        BF12CSRWeight(
            packed_dense=dense_zeros,
            csr_row_ptr=torch.zeros((n + 1,), dtype=torch.int32),
            csr_col_val=torch._neg_view(torch.empty((0,), dtype=torch.uint32)),
            exp_lut=lut,
            out_features=n,
            in_features=k,
        )

    # 11. Packing and from_tensors inside torch.inference_mode() produce version-tracked storage,
    #     while rejecting lazy negative views, broadcast views, and shape/dtype mismatches BEFORE cloning.
    with torch.inference_mode():
        w_inf = torch.ones((16, 128), dtype=torch.bfloat16)
        packed_inf = pack_bf12_csr_weight(w_inf)
        assert not packed_inf.packed_dense.is_inference()
        assert not packed_inf.csr_row_ptr.is_inference()
        assert not packed_inf.csr_col_val.is_inference()

        pd_inf_ok = torch.zeros((1, 1, BF12_CHUNK_BYTES), dtype=torch.uint8)
        rp_inf_ok = torch.zeros((n + 1,), dtype=torch.int32)
        cv_inf_ok = torch.empty((0,), dtype=torch.uint32)
        cv_inf_one = torch.tensor([0], dtype=torch.uint32)

        with pytest.raises(ValueError, match="negative view"):
            BF12CSRWeight.from_tensors(
                torch._neg_view(pd_inf_ok), rp_inf_ok, cv_inf_ok, exp_lut=lut
            )
        with pytest.raises(ValueError, match="negative view"):
            BF12CSRWeight.from_tensors(
                pd_inf_ok, torch._neg_view(rp_inf_ok), cv_inf_ok, exp_lut=lut
            )
        with pytest.raises(ValueError, match="negative view"):
            BF12CSRWeight.from_tensors(
                pd_inf_ok, rp_inf_ok, torch._neg_view(cv_inf_ok), exp_lut=lut
            )

        pd_bcast = torch.zeros((1, 1, 1), dtype=torch.uint8).expand(
            1, 1, BF12_CHUNK_BYTES
        )
        rp_bcast = torch.zeros((1,), dtype=torch.int32).expand(n + 1)
        cv_bcast = cv_inf_one.expand(4)
        with pytest.raises(ValueError, match="packed_dense must be contiguous"):
            BF12CSRWeight.from_tensors(pd_bcast, rp_inf_ok, cv_inf_ok, exp_lut=lut)
        with pytest.raises(ValueError, match="csr_row_ptr must be contiguous"):
            BF12CSRWeight.from_tensors(pd_inf_ok, rp_bcast, cv_inf_ok, exp_lut=lut)
        with pytest.raises(ValueError, match="csr_col_val must be contiguous"):
            BF12CSRWeight.from_tensors(pd_inf_ok, rp_inf_ok, cv_bcast, exp_lut=lut)

        with pytest.raises(ValueError, match="packed_dense must have dtype uint8"):
            BF12CSRWeight.from_tensors(
                torch.zeros((1, 1, BF12_CHUNK_BYTES), dtype=torch.int8),
                rp_inf_ok,
                cv_inf_ok,
                exp_lut=lut,
            )
        assert not packed_inf.csr_row_ptr.is_inference()
        assert not packed_inf.csr_col_val.is_inference()
        assert torch.equal(unpack_bf12_csr_weight(packed_inf), w_inf)

        imported_inf = BF12CSRWeight.from_tensors(
            packed_inf.packed_dense.clone(),
            packed_inf.csr_row_ptr.clone(),
            packed_inf.csr_col_val.clone(),
            exp_lut=packed_inf.exp_lut,
        )
        assert not imported_inf.packed_dense.is_inference()
        assert not imported_inf.csr_row_ptr.is_inference()
        assert not imported_inf.csr_col_val.is_inference()

    # 11b. CPU weights never retain a cached validation certificate across NumPy mutations.
    w_cpu_out = _make_cpu_packed(16, 128, with_outliers=True)
    assert not weight_mod._is_csr_cached_valid(
        w_cpu_out.packed_dense,
        w_cpu_out.csr_row_ptr,
        w_cpu_out.csr_col_val,
        16,
        128,
    )
    w_cpu_out.csr_row_ptr.numpy()[:] = 0
    with pytest.raises(ValueError, match="must be zero-padded"):
        w_cpu_out.validate_csr()
    with pytest.raises(ValueError, match="must be zero-padded"):
        unpack_bf12_csr_weight(w_cpu_out)

    # 12. set_() structural corruption is rejected by both validate_csr() and unpack.
    w_zero = pack_bf12_csr_weight(torch.zeros((16, 128), dtype=torch.bfloat16))
    w_zero.csr_row_ptr.set_(torch.zeros((1,), dtype=torch.int32))
    with pytest.raises(ValueError, match="csr_row_ptr shape must be"):
        w_zero.validate_csr()
    with pytest.raises(ValueError, match="csr_row_ptr shape must be"):
        unpack_bf12_csr_weight(w_zero)

    # 10. Pre-allocation exact_nnz guard rejects overflow before allocating packed_dense.
    monkeypatch_orig = weight_mod._MAX_INT32
    try:
        weight_mod._MAX_INT32 = 1
        with pytest.raises(ValueError, match="exceeds int32 CSR row_ptr capacity"):
            _make_cpu_packed(16, 128, with_outliers=True)
    finally:
        weight_mod._MAX_INT32 = monkeypatch_orig


# ---------------------------------------------------------------------------
# Materialize device scoping, ordinal validation, stream & API contracts (CPU)
# ---------------------------------------------------------------------------


def test_materialize_device_scoping_and_ordinal_validation_cpu(monkeypatch) -> None:
    events: list[tuple[str, object]] = []
    active_devices: list[torch.device] = []

    @contextmanager
    def _fake_cuda_device(dev):
        resolved = (
            torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev)
        )
        active_devices.append(resolved)
        events.append(("enter", resolved))
        try:
            yield
        finally:
            active_devices.pop()
            events.append(("exit", resolved))

    def _fake_compile_gemv(query_payload, config_payload, ordinal):
        assert active_devices and active_devices[-1] == torch.device("cuda", ordinal)
        events.append(("compile_gemv", ordinal))
        return {"gemv": object()}

    def _fake_load_programs(programs):
        assert active_devices and active_devices[-1] == torch.device("cuda", 3)
        events.append(("load_programs", active_devices[-1]))

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(prep_mod, "compile_gemv", _fake_compile_gemv)
    monkeypatch.setattr(prep_mod, "load_programs", _fake_load_programs)
    monkeypatch.setattr(prep_mod, "attach_programs", lambda obj, progs: obj)

    q = BF12CSRGemvQuery(max_rows=8, in_features=128, out_features=16)
    decl = plan(q)
    sel = SimpleNamespace(config=TUNING.default_config(q, None))

    # Reject invalid ordinals before entering device scope or compiling.
    for bad_ord, exc_type in (
        (None, TypeError),
        (True, TypeError),
        ("0", TypeError),
        (-1, ValueError),
    ):
        with pytest.raises(exc_type):
            decl._materialize(sel, SimpleNamespace(ordinal=bad_ord))
    assert events == []

    state = decl._materialize(sel, SimpleNamespace(ordinal=3))
    assert state.device == torch.device("cuda", 3)
    assert events == [
        ("enter", torch.device("cuda", 3)),
        ("compile_gemv", 3),
        ("load_programs", torch.device("cuda", 3)),
        ("exit", torch.device("cuda", 3)),
    ]

    # validate_csr enters weight's CUDA device BEFORE checking capture status.
    cap_events: list[tuple[str, object]] = []
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (cap_events.append(("capturing_check", active_devices[-1])), True)[1],
    )
    w_fake_dev = BF12CSRWeight(
        packed_dense=torch.empty(
            (1, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="meta"
        ),
        csr_row_ptr=torch.empty((17,), dtype=torch.int32, device="meta"),
        csr_col_val=torch.empty((0,), dtype=torch.uint32, device="meta"),
        exp_lut=_valid_lut(),
        out_features=16,
        in_features=128,
    )
    # Exercise _ensure_csr_validated_raw device-before-capture ordering using a mock device attr.
    mock_t = SimpleNamespace(
        device=torch.device("cuda", 3),
        is_inference=lambda: True,
    )
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        weight_mod._ensure_csr_validated_raw(mock_t, mock_t, mock_t, 16, 128)  # type: ignore[arg-type]
    assert cap_events == [("capturing_check", torch.device("cuda", 3))]
    assert w_fake_dev.shape == (16, 128)


def test_resolve_stream_and_api_type_guards_cpu(monkeypatch) -> None:
    pytest.importorskip("cutlass")
    from b12x.gemm.bf12_csr_gemv import _kernel as kernel_mod

    for bad_type in (
        True,
        False,
        0.5,
        -0.5,
        "0",
        SimpleNamespace(cuda_stream=0.5),
        SimpleNamespace(cuda_stream="0"),
        SimpleNamespace(cuda_stream=True),
    ):
        with pytest.raises(TypeError):
            kernel_mod._resolve_stream(bad_type, 0)
        with pytest.raises(TypeError):
            weight_mod._validation_stream_context(torch.device("cuda", 0), bad_type)
    with pytest.raises(ValueError, match="invalid cuda_stream"):
        kernel_mod._resolve_stream(-1, 0)
    with pytest.raises(ValueError, match="special CUDA stream handles"):
        kernel_mod._resolve_stream(1, 0)
    with pytest.raises(ValueError, match="special CUDA stream handles"):
        kernel_mod._resolve_stream(2, 0)
    with pytest.raises(ValueError, match="differs from target device"):
        kernel_mod._resolve_stream(
            SimpleNamespace(device=torch.device("cuda", 1), cuda_stream=12345), 0
        )
    # _validation_stream_context enforces identical device and special-handle guards.
    with pytest.raises(ValueError, match="differs from target device"):
        weight_mod._validation_stream_context(
            torch.device("cuda", 0),
            SimpleNamespace(device=torch.device("cuda", 1), cuda_stream=12345),
        )
    with pytest.raises(ValueError, match="special CUDA stream handles"):
        weight_mod._validation_stream_context(torch.device("cuda", 0), 2)

    # Wrapped torch.cuda.Stream subclasses (such as ExternalStream) cannot bypass
    # reserved-handle or driver-level ownership checks.
    class _FakeExternalStream:
        def __init__(self, handle: int, dev: torch.device):
            self.cuda_stream = handle
            self.device = dev

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "Stream", _FakeExternalStream)
        wrapped_reserved = _FakeExternalStream(2, torch.device("cuda", 0))
        with pytest.raises(ValueError, match="special CUDA stream handles"):
            kernel_mod._resolve_stream(wrapped_reserved, 0)
        with pytest.raises(ValueError, match="special CUDA stream handles"):
            weight_mod._validation_stream_context(
                torch.device("cuda", 0), wrapped_reserved
            )

        # Foreign raw handle and wrapped external stream rejected via strictly non-mutating,
        # capture-safe cuStreamGetCtx_v2 / cuStreamGetCtx primary-context verification
        # (neither cuStreamGetDevice nor cuCtxPushCurrent/PopCurrent/SetCurrent is ever called).
        mp.setattr(torch.cuda, "is_initialized", lambda: True)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(weight_mod, "_PRIMARY_CTX_CACHE", {})
        primary_ctx_0 = 0xAA0000
        foreign_ctx_1 = 0xBB0001
        green_ctx_0 = 0xCC0000
        green_handle = 0xDD0000
        retain_calls: list[int] = []
        current_ctx_ref = [primary_ctx_0]

        def _forbid_call(name: str):
            def _fn(*_args, **_kwargs):
                raise AssertionError(f"{name} must not be called")

            return _fn

        if hasattr(kernel_mod.cuda, "cuStreamGetDevice"):
            mp.setattr(
                kernel_mod.cuda,
                "cuStreamGetDevice",
                _forbid_call("cuStreamGetDevice"),
            )
        mp.setattr(
            kernel_mod.cuda, "cuCtxPushCurrent", _forbid_call("cuCtxPushCurrent")
        )
        mp.setattr(kernel_mod.cuda, "cuCtxPopCurrent", _forbid_call("cuCtxPopCurrent"))
        mp.setattr(kernel_mod.cuda, "cuCtxSetCurrent", _forbid_call("cuCtxSetCurrent"))

        mp.setattr(
            kernel_mod.cuda,
            "cuDeviceGet",
            lambda ordinal: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, ordinal),
        )

        def _mock_retain(cu_dev):
            retain_calls.append(int(cu_dev))
            return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, primary_ctx_0 + int(cu_dev))

        mp.setattr(kernel_mod.cuda, "cuDevicePrimaryCtxRetain", _mock_retain)
        mp.setattr(
            kernel_mod.cuda,
            "cuCtxGetCurrent",
            lambda: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, current_ctx_ref[0]),
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, foreign_ctx_1, 0),
            raising=False,
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, foreign_ctx_1),
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuCtxGetDevice",
            lambda: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, 0),
        )

        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0x123400, 0)
        wrapped_foreign = _FakeExternalStream(0x123400, torch.device("cuda", 0))
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(wrapped_foreign, 0)
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            weight_mod._validation_stream_context(
                torch.device("cuda", 0), wrapped_foreign
            )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            weight_mod._validation_stream_context(torch.device("cuda", 0), 0x123400)
        assert retain_calls == [0]

        # When device 1's primary context is already cached, mismatch reports cuda:1 without pushing.
        with monkeypatch.context() as mp_known:
            mp_known.setattr(
                weight_mod,
                "_PRIMARY_CTX_CACHE",
                {0: primary_ctx_0, 1: foreign_ctx_1},
            )
            with pytest.raises(ValueError, match="belongs to cuda:1, expected cuda:0"):
                kernel_mod._resolve_stream(0x123400, 0)

        # Unsuccessful driver ownership queries (including null context) fail closed.
        for err_code in (
            kernel_mod.cuda.CUresult.CUDA_ERROR_INVALID_HANDLE,
            kernel_mod.cuda.CUresult.CUDA_ERROR_INVALID_CONTEXT,
            kernel_mod.cuda.CUresult.CUDA_ERROR_INVALID_VALUE,
        ):
            mp.setattr(
                kernel_mod.cuda,
                "cuStreamGetCtx_v2",
                lambda _s, _err=err_code: (_err, 0, 0),
                raising=False,
            )
            mp.setattr(
                kernel_mod.cuda,
                "cuStreamGetCtx",
                lambda _s, _err=err_code: (_err, 0),
            )
            with pytest.raises(ValueError, match="invalid or unverifiable cuda_stream"):
                kernel_mod._resolve_stream(0x123400, 0)
            with pytest.raises(ValueError, match="invalid or unverifiable cuda_stream"):
                weight_mod._validation_stream_context(
                    torch.device("cuda", 0), wrapped_foreign
                )

        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, 0, 0),
            raising=False,
        )
        with pytest.raises(ValueError, match="invalid or unverifiable cuda_stream"):
            kernel_mod._resolve_stream(0x123400, 0)

        # Green-context verification on CUDA 12.5+/13.x via cuStreamGetCtx_v2 is 100%
        # non-mutating: same-device green streams match primary_ctx_0 with ZERO pushes
        # (even if another host thread holds the green context current), and foreign
        # green streams fail closed without pushing any context.
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0),
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (
                kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                primary_ctx_0,
                green_handle,
            ),
            raising=False,
        )
        assert int(kernel_mod._resolve_stream(0x123400, 0)) == 0x123400

        # Green-context stream on CUDA 12.5+/13.x also passes when the same green context
        # is current on the calling thread, while an unrelated current context is rejected.
        mp.setattr(
            kernel_mod.cuda,
            "cuCtxFromGreenCtx",
            lambda _gc: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_ctx_0),
            raising=False,
        )
        current_ctx_ref[0] = green_ctx_0
        assert int(kernel_mod._resolve_stream(0x123400, 0)) == 0x123400
        current_ctx_ref[0] = foreign_ctx_1
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0x123400, 0)
        current_ctx_ref[0] = primary_ctx_0

        # Primary-context concrete stream also rejects an unrelated current context.
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, primary_ctx_0, 0),
            raising=False,
        )
        current_ctx_ref[0] = foreign_ctx_1
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0x123400, 0)
        current_ctx_ref[0] = primary_ctx_0

        # Two-GPU regression: both primary contexts initialized on GPU 0 and GPU 1.
        # (1) Negative: a secondary context current on GPU 1 must be rejected across
        #     stream resolution, raw operand validation, GEMV input validation, and
        #     validate_csr BEFORE any torch.cuda.device() switch, preserving sec_ctx_gpu1.
        # (2) Positive: GPU 1's ordinary PyTorch-managed primary context must be accepted
        #     across all four paths, with torch.cuda.device(cuda:0) scoping validation and
        #     restoring GPU 1's primary context on exit.
        sec_ctx_gpu1 = 0x5EC0001
        device_guard_entries: list[object] = []

        class _TrackingDeviceGuard:
            def __init__(self, dev):
                self._dev = dev
                self._prev_ctx = None

            def __enter__(self):
                device_guard_entries.append(self._dev)
                self._prev_ctx = current_ctx_ref[0]
                current_ctx_ref[0] = primary_ctx_0
                return self

            def __exit__(self, exc_type, exc, tb):
                current_ctx_ref[0] = self._prev_ctx
                return False

        with monkeypatch.context() as mp_2gpu:
            mp_2gpu.setattr(
                weight_mod,
                "_PRIMARY_CTX_CACHE",
                {0: primary_ctx_0, 1: foreign_ctx_1},
            )
            mp_2gpu.setattr(torch.cuda, "device", _TrackingDeviceGuard)
            mp_2gpu.setattr(
                torch.cuda,
                "current_stream",
                lambda _dev=None: _FakeExternalStream(0, torch.device("cuda", 0)),
            )
            mp_2gpu.setattr(
                kernel_mod.cuda,
                "cuCtxGetDevice",
                lambda: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, 1),
            )
            mp_2gpu.setattr(
                kernel_mod.cuda,
                "cuStreamGetCtx_v2",
                lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, primary_ctx_0, 0),
                raising=False,
            )
            with FakeTensorMode():
                x_g0 = torch.empty((1, 128), dtype=torch.bfloat16, device="cuda:0")
                pd_g0 = torch.empty(
                    (1, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="cuda:0"
                )
                rp_g0 = torch.empty((17,), dtype=torch.int32, device="cuda:0")
                cv_g0 = torch.empty((0,), dtype=torch.uint32, device="cuda:0")
                out_g0 = torch.empty((1, 16), dtype=torch.float32, device="cuda:0")
            # Stub disjoint aligned FakeTensor data_ptrs so operand validators reach stream guard.
            fake_ptrs = {
                id(x_g0): 0x10000,
                id(pd_g0): 0x20000,
                id(rp_g0): 0x30000,
                id(cv_g0): 0x40000,
                id(out_g0): 0x50000,
            }
            mp_2gpu.setattr(
                torch.Tensor,
                "data_ptr",
                lambda _self: fake_ptrs.get(id(_self), 0x60000),
            )
            exp_lut_g0 = tuple(range(100, 115)) + (0,)
            lut_g0 = pack_exp_lut_u32(exp_lut_g0)
            w_g0 = BF12CSRWeight(
                packed_dense=pd_g0,
                csr_row_ptr=rp_g0,
                csr_col_val=cv_g0,
                exp_lut=exp_lut_g0,
                out_features=16,
                in_features=128,
            )

            # Negative: secondary context on GPU 1 rejected before torch.cuda.device(0).
            current_ctx_ref[0] = sec_ctx_gpu1
            for s_arg in (0, None, 0x123400):
                with pytest.raises(
                    ValueError, match="foreign or non-primary CUDA context"
                ):
                    weight_mod._resolve_validated_stream_int(
                        torch.device("cuda", 0), s_arg, cuda_driver=kernel_mod.cuda
                    )
                assert kernel_mod.cuda.cuCtxGetCurrent() == (
                    kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                    sec_ctx_gpu1,
                )
                with pytest.raises(
                    ValueError, match="foreign or non-primary CUDA context"
                ):
                    kernel_mod._validate_raw_operands(
                        x_g0,
                        pd_g0,
                        rp_g0,
                        cv_g0,
                        out_g0,
                        *lut_g0,
                        expected_n=16,
                        expected_k=128,
                        expected_output_dtype=torch.float32,
                        expected_device=torch.device("cuda", 0),
                        cuda_stream=s_arg,
                    )
                assert kernel_mod.cuda.cuCtxGetCurrent() == (
                    kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                    sec_ctx_gpu1,
                )
                with pytest.raises(
                    ValueError, match="foreign or non-primary CUDA context"
                ):
                    kernel_mod._validate_gemv_inputs_with_stream(
                        x_g0,
                        w_g0,
                        out=out_g0,
                        output_dtype=torch.float32,
                        cuda_stream=s_arg,
                    )
                assert kernel_mod.cuda.cuCtxGetCurrent() == (
                    kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                    sec_ctx_gpu1,
                )
            with monkeypatch.context() as mp_val:
                mp_val.setattr(weight_mod, "is_fake", lambda _t: False)
                for s_arg in (0, None, 0x123400):
                    with pytest.raises(
                        ValueError, match="foreign or non-primary CUDA context"
                    ):
                        w_g0.validate_csr(cuda_stream=s_arg)
                    assert kernel_mod.cuda.cuCtxGetCurrent() == (
                        kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                        sec_ctx_gpu1,
                    )
            assert device_guard_entries == []

            # Positive: GPU 1 ordinary primary context is accepted across all four paths,
            # and validate_csr switches via torch.cuda.device(0) and restores GPU 1 primary ctx.
            current_ctx_ref[0] = foreign_ctx_1
            for s_arg in (0, None, 0x123400):
                expected_s = 0 if s_arg is None else s_arg
                assert (
                    weight_mod._resolve_validated_stream_int(
                        torch.device("cuda", 0), s_arg, cuda_driver=kernel_mod.cuda
                    )
                    == expected_s
                )
                _, resolved_raw_s = kernel_mod._validate_raw_operands(
                    x_g0,
                    pd_g0,
                    rp_g0,
                    cv_g0,
                    out_g0,
                    *lut_g0,
                    expected_n=16,
                    expected_k=128,
                    expected_output_dtype=torch.float32,
                    expected_device=torch.device("cuda", 0),
                    cuda_stream=s_arg,
                )
                assert resolved_raw_s == expected_s
                _, _, resolved_gemv_s = kernel_mod._validate_gemv_inputs_with_stream(
                    x_g0,
                    w_g0,
                    out=out_g0,
                    output_dtype=torch.float32,
                    cuda_stream=s_arg,
                )
                assert resolved_gemv_s == expected_s
                assert kernel_mod.cuda.cuCtxGetCurrent() == (
                    kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                    foreign_ctx_1,
                )
            assert device_guard_entries == []

            with monkeypatch.context() as mp_val_ok:
                mp_val_ok.setattr(weight_mod, "is_fake", lambda _t: False)
                mp_val_ok.setattr(
                    weight_mod,
                    "_stream_context_from_int",
                    lambda _dev, _raw: nullcontext(),
                )
                mp_val_ok.setattr(
                    weight_mod, "_validate_csr_contents", lambda *_a, **_kw: None
                )
                mp_val_ok.setattr(
                    weight_mod, "_record_validated_csr", lambda *_a, **_kw: None
                )
                for s_arg in (0, None, 0x123400):
                    assert w_g0.validate_csr(cuda_stream=s_arg) is w_g0
                    assert kernel_mod.cuda.cuCtxGetCurrent() == (
                        kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                        foreign_ctx_1,
                    )
                assert device_guard_entries == [
                    torch.device("cuda", 0),
                    torch.device("cuda", 0),
                    torch.device("cuda", 0),
                ]
        current_ctx_ref[0] = primary_ctx_0

        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (
                kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                foreign_ctx_1,
                green_handle,
            ),
            raising=False,
        )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0x123400, 0)

        # CUDA 12.4 green-context fallback when cuStreamGetCtx_v2 raises FunctionNotFoundError
        # or is absent: non-mutating when green_ctx_0 is already current on the calling thread,
        # and fails closed with ZERO cuCtxPushCurrent when another thread owns it (not current).
        class _FakeFunctionNotFoundError(RuntimeError):
            pass

        def _missing_v2_entry(_s):
            raise _FakeFunctionNotFoundError("cuStreamGetCtx_v2 not found in driver")

        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            _missing_v2_entry,
            raising=False,
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetGreenCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_handle),
            raising=False,
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuCtxFromGreenCtx",
            lambda _gc: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_ctx_0),
            raising=False,
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuCtxGetDevice",
            lambda: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, 0),
        )
        # Green context held by another thread (calling thread has primary_ctx_0): fail closed.
        with pytest.raises(
            ValueError,
            match="cannot verify non-current green context without cuStreamGetCtx_v2",
        ):
            kernel_mod._resolve_stream(0x123400, 0)

        # Green context already current on calling thread: accepted non-mutatingly.
        current_ctx_ref[0] = green_ctx_0
        assert int(kernel_mod._resolve_stream(0x123400, 0)) == 0x123400
        mp.delattr(kernel_mod.cuda, "cuStreamGetCtx_v2", raising=False)
        assert int(kernel_mod._resolve_stream(0x123400, 0)) == 0x123400

        # Even with a matching current green context on the CUDA 12.4 fallback, failed
        # primary-context retain fails closed up front before entering green-context checks.
        with monkeypatch.context() as mp_green_fail:
            mp_green_fail.setattr(weight_mod, "_PRIMARY_CTX_CACHE", {})
            mp_green_fail.setattr(
                kernel_mod.cuda,
                "cuDevicePrimaryCtxRetain",
                lambda _dev: (kernel_mod.cuda.CUresult.CUDA_ERROR_INVALID_DEVICE, 0),
            )
            with pytest.raises(
                ValueError, match="unable to verify primary CUDA context on cuda:0"
            ):
                kernel_mod._resolve_stream(0x123400, 0)
        current_ctx_ref[0] = primary_ctx_0

        # Default stream 0 also verifies current context non-mutatingly: primary or null
        # context passes, while foreign/secondary current context is rejected.
        assert int(kernel_mod._resolve_stream(0, 0)) == 0
        current_ctx_ref[0] = 0
        assert int(kernel_mod._resolve_stream(0, 0)) == 0
        current_ctx_ref[0] = foreign_ctx_1
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0, 0)
        current_ctx_ref[0] = primary_ctx_0

        # A non-module forwarding adapter claiming __name__ == "cuda.bindings.driver"
        # must never populate _PRIMARY_CTX_CACHE or call cuDevicePrimaryCtxRetain, and
        # fails closed even with a matching current green context or default stream 0.
        adapter_retains = 0

        class _ForwardingAdapter:
            __name__ = "cuda.bindings.driver"
            CUresult = kernel_mod.cuda.CUresult
            CUstream = kernel_mod.cuda.CUstream

            @staticmethod
            def cuStreamGetCtx(_s):
                return (kernel_mod.cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0)

            @staticmethod
            def cuStreamGetGreenCtx(_s):
                return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_handle)

            @staticmethod
            def cuCtxFromGreenCtx(_gc):
                return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_ctx_0)

            @staticmethod
            def cuCtxGetCurrent():
                return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_ctx_0)

            @staticmethod
            def cuCtxGetDevice():
                return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, 0)

            @staticmethod
            def cuDeviceGet(_ordinal):
                return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, _ordinal)

            @staticmethod
            def cuDevicePrimaryCtxRetain(_dev):
                nonlocal adapter_retains
                adapter_retains += 1
                return (kernel_mod.cuda.CUresult.CUDA_SUCCESS, foreign_ctx_1)

        with pytest.raises(
            ValueError, match="unable to verify primary CUDA context on cuda:0"
        ):
            weight_mod._normalize_and_validate_cuda_stream(
                0x123400, 0, cuda_driver=_ForwardingAdapter()
            )
        with pytest.raises(
            ValueError, match="unable to verify primary CUDA context on cuda:0"
        ):
            weight_mod._normalize_and_validate_cuda_stream(
                0, 0, cuda_driver=_ForwardingAdapter()
            )
        assert adapter_retains == 0

        # Unrelated non-primary CUDA context on the SAME device ordinal (e.g. cuCtxCreate)
        # is rejected without pushing, and failed primary-context retain fails closed.
        unrelated_ctx_0 = 0xEE0000
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, unrelated_ctx_0),
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, unrelated_ctx_0, 0),
            raising=False,
        )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0x123400, 0)

        with monkeypatch.context() as mp_cold:
            mp_cold.setattr(weight_mod, "_PRIMARY_CTX_CACHE", {})
            mp_cold.setattr(
                kernel_mod.cuda,
                "cuDevicePrimaryCtxRetain",
                lambda _dev: (kernel_mod.cuda.CUresult.CUDA_ERROR_INVALID_DEVICE, 0),
            )
            with pytest.raises(
                ValueError, match="unable to verify primary CUDA context on cuda:0"
            ):
                kernel_mod._resolve_stream(0x123400, 0)

        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, green_ctx_0),
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx_v2",
            lambda _s: (
                kernel_mod.cuda.CUresult.CUDA_SUCCESS,
                primary_ctx_0,
                green_handle,
            ),
            raising=False,
        )
        assert int(kernel_mod._resolve_stream(0x123400, 0)) == 0x123400

        # CUDA 12.0 surface (without cuStreamGetDevice, cuStreamGetCtx_v2, cuStreamGetGreenCtx,
        # or cuCtxFromGreenCtx) still verifies primary-context streams and rejects foreign streams.
        mp.delattr(kernel_mod.cuda, "cuStreamGetDevice", raising=False)
        mp.delattr(kernel_mod.cuda, "cuStreamGetCtx_v2", raising=False)
        mp.delattr(kernel_mod.cuda, "cuStreamGetGreenCtx", raising=False)
        mp.delattr(kernel_mod.cuda, "cuCtxFromGreenCtx", raising=False)
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, primary_ctx_0),
        )
        assert int(kernel_mod._resolve_stream(0x123400, 0)) == 0x123400
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, foreign_ctx_1),
        )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(0x123400, 0)

        # Implicit current stream (cuda_stream=None) also enforces reserved-handle
        # and driver-level ownership validation.
        mp.setattr(
            torch.cuda,
            "current_stream",
            lambda _dev=None: wrapped_reserved,
        )
        with pytest.raises(ValueError, match="special CUDA stream handles"):
            kernel_mod._resolve_stream(None, 0)
        with pytest.raises(ValueError, match="special CUDA stream handles"):
            weight_mod._validation_stream_context(torch.device("cuda", 0), None)

        mp.setattr(
            torch.cuda,
            "current_stream",
            lambda _dev=None: wrapped_foreign,
        )
        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, foreign_ctx_1),
        )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(None, 0)
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            weight_mod._validation_stream_context(torch.device("cuda", 0), None)

        # During CUDA graph capture, cuStreamGetCtx still verifies stream ownership:
        # foreign streams are rejected while same-device primary-context streams succeed
        # on the single-call fast path without pushing/popping contexts.
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            kernel_mod._resolve_stream(wrapped_foreign, 0)

        mp.setattr(
            kernel_mod.cuda,
            "cuStreamGetCtx",
            lambda _s: (kernel_mod.cuda.CUresult.CUDA_SUCCESS, primary_ctx_0),
        )
        stream = kernel_mod._resolve_stream(0x123400, 0)
        assert int(stream) == 0x123400
        cu_s = kernel_mod.cuda.CUstream(0x123400)
        assert kernel_mod._resolve_stream(cu_s, 0) is cu_s
        assert retain_calls == [0]

    # String device ordinals cannot wrap int8_t or accept non-canonical forms like -0 or 00.
    w_cpu_dev = _make_cpu_packed(16, 128)
    non_ascii_cuda = f"cuda:{chr(0x0660)}"
    for bad_dev in (
        "cuda:256",
        "cuda:-1",
        "cuda:-0",
        "cuda:00",
        "cuda:0_0",
        "cuda:+0",
        non_ascii_cuda,
        "cpu",
        256,
        -1,
    ):
        with pytest.raises(ValueError):
            compile_bf12_csr_gemv(16, 128, 8, device=bad_dev)
    for bad_to_dev in (
        "cuda:256",
        "cuda:-1",
        "cuda:-0",
        "cuda:00",
        "cuda:0_0",
        "cuda:+0",
        non_ascii_cuda,
        256,
        -1,
    ):
        with pytest.raises(ValueError):
            w_cpu_dev.to(bad_to_dev)
    with pytest.raises(TypeError):
        w_cpu_dev.to(True)  # type: ignore[arg-type]
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        with pytest.raises(ValueError, match="out of range"):
            w_cpu_dev.to(2)
        with pytest.raises(ValueError, match="out of range"):
            w_cpu_dev.to("cuda:2")

    # Stateful .cuda_stream property is evaluated at most once per handle extraction.
    class _CountingStreamProp:
        def __init__(self, handle: int):
            self._handle = handle
            self.calls = 0

        @property
        def cuda_stream(self) -> int:
            self.calls += 1
            return self._handle

    counting_prop = _CountingStreamProp(0)
    assert weight_mod._extract_cuda_stream_handle(counting_prop) == 0
    assert counting_prop.calls == 1

    # Public API type / wrong-plan checks.
    w_cpu = _make_cpu_packed(16, 128)
    x_cpu = torch.zeros((4, 128), dtype=torch.bfloat16)
    other_plan = _make_dummy_other_plan()

    with pytest.raises(TypeError, match="plan must be a Plan"):
        mm(x_cpu, w_cpu, plan=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected 'gemm.bf12_csr_gemv'"):
        mm(x_cpu, w_cpu, plan=other_plan)
    with pytest.raises(TypeError, match="x must be a torch.Tensor"):
        mm("bad", w_cpu, plan=other_plan)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="plan must be a Plan"):
        bind(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="specialize_lut must be a bool"):
        bf12_csr_gemv(x_cpu, w_cpu, specialize_lut=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="plan must be a Plan"):
        bf12_csr_gemv(x_cpu, w_cpu, plan="not_a_plan")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="specialize_lut must be a bool"):
        query_from_call(x_cpu, w_cpu, specialize_lut=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bfloat16"):
        query_from_call(x_cpu.float(), w_cpu)
    with pytest.raises(ValueError, match="out shape"):
        query_from_call(x_cpu, w_cpu, out=torch.empty((4, 32), dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# Fake-op validation on Meta, FakeTensorMode, and unbacked SymInt (CPU)
# ---------------------------------------------------------------------------


def test_fake_ops_validate_contracts_without_lazy_prep_or_symint_specialization() -> (
    None
):
    n, k, max_m = 32, 128, 16
    lut = _valid_lut()
    lut_u32 = pack_exp_lut_u32(lut)
    other_lut_u32 = pack_exp_lut_u32(tuple(range(110, 125)) + (0,))
    q = BF12CSRGemvQuery(
        max_rows=max_m,
        in_features=k,
        out_features=n,
        output_dtype="float32",
        exp_lut=lut,
    )
    unprepared_plan = plan(q)
    assert unprepared_plan._prepared is None

    # 1. Meta tensors succeed on unprepared plan without triggering preparation.
    x_meta = torch.empty((4, k), dtype=torch.bfloat16, device="meta")
    pd_meta = torch.empty(
        (n // BF12_TILE_N, k // BF12_CHUNK_K, BF12_CHUNK_BYTES),
        dtype=torch.uint8,
        device="meta",
    )
    rp_meta = torch.empty((n + 1,), dtype=torch.int32, device="meta")
    cv_meta = torch.empty((8,), dtype=torch.uint32, device="meta")
    out_meta = torch.empty((4, n), dtype=torch.float32, device="meta")

    y_meta = torch.ops.b12x.bf12_csr_gemv(
        x_meta,
        pd_meta,
        rp_meta,
        cv_meta,
        *lut_u32,
        unprepared_plan.handle,
        torch.float32,
    )
    assert y_meta.shape == (4, n)
    assert y_meta.dtype == torch.float32
    assert y_meta.device.type == "meta"
    assert unprepared_plan._prepared is None

    torch.ops.b12x.bf12_csr_gemv_out(
        x_meta, pd_meta, rp_meta, cv_meta, out_meta, *lut_u32, unprepared_plan.handle
    )
    assert unprepared_plan._prepared is None

    # 2. Fake-op negative cases on Meta.
    with pytest.raises(RuntimeError, match="does not name a live plan"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta, pd_meta, rp_meta, cv_meta, *lut_u32, 99999999, torch.float32
        )
    other_plan = _make_dummy_other_plan()
    with pytest.raises(ValueError, match="expected 'gemm.bf12_csr_gemv'"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            *lut_u32,
            other_plan.handle,
            torch.float32,
        )
    with pytest.raises(ValueError, match="exp_lut differs"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            *other_lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )
    with pytest.raises(ValueError, match="output_dtype differs"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            *lut_u32,
            unprepared_plan.handle,
            torch.bfloat16,
        )
    with pytest.raises(ValueError, match="disagrees with packed_dense in_features"):
        torch.ops.b12x.bf12_csr_gemv(
            torch.empty((4, k * 2), dtype=torch.bfloat16, device="meta"),
            pd_meta,
            rp_meta,
            cv_meta,
            *lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )
    with pytest.raises(ValueError, match="exceeds its declared preparation geometry"):
        torch.ops.b12x.bf12_csr_gemv(
            torch.empty((max_m + 1, k), dtype=torch.bfloat16, device="meta"),
            pd_meta,
            rp_meta,
            cv_meta,
            *lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )
    with pytest.raises(ValueError, match="out shape"):
        torch.ops.b12x.bf12_csr_gemv_out(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            torch.empty((4, n + 16), dtype=torch.float32, device="meta"),
            *lut_u32,
            unprepared_plan.handle,
        )
    with pytest.raises(ValueError, match="out dtype differs"):
        torch.ops.b12x.bf12_csr_gemv_out(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            torch.empty((4, n), dtype=torch.bfloat16, device="meta"),
            *lut_u32,
            unprepared_plan.handle,
        )
    with pytest.raises(ValueError, match="exceeds int32 capacity"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            pd_meta,
            rp_meta,
            torch.empty((_MAX_INT32 + 1,), dtype=torch.uint32, device="meta"),
            *lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )
    # Non-zero exp_lut[15] in lut3 rejected in fake op.
    q_unspec = BF12CSRGemvQuery(
        max_rows=max_m, in_features=k, out_features=n, output_dtype="float32"
    )
    unspec_plan = plan(q_unspec)
    with pytest.raises(ValueError, match="exp_lut\\[15\\]"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            lut_u32[0],
            lut_u32[1],
            lut_u32[2],
            lut_u32[3] | 0x7F000000,
            unspec_plan.handle,
            torch.float32,
        )
    # Statically provable byte-offset misalignment rejected on Meta tensors.
    x_misaligned = torch.empty((4 * k + 1,), dtype=torch.bfloat16, device="meta")[
        1:
    ].view(4, k)
    with pytest.raises(ValueError, match="16-byte aligned"):
        torch.ops.b12x.bf12_csr_gemv(
            x_misaligned,
            pd_meta,
            rp_meta,
            cv_meta,
            *lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )
    pd_misaligned = torch.empty(
        (2 * BF12_CHUNK_BYTES + 16,), dtype=torch.uint8, device="meta"
    )[16:].view(2, 1, BF12_CHUNK_BYTES)
    with pytest.raises(ValueError, match="32-byte aligned"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            pd_misaligned,
            rp_meta,
            cv_meta,
            *lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )
    out_misaligned = torch.empty((4 * n + 1,), dtype=torch.float32, device="meta")[
        1:
    ].view(4, n)
    with pytest.raises(ValueError, match="16-byte aligned"):
        torch.ops.b12x.bf12_csr_gemv_out(
            x_meta,
            pd_meta,
            rp_meta,
            cv_meta,
            out_misaligned,
            *lut_u32,
            unprepared_plan.handle,
        )
    # Lazy negative packed_dense rejected in fake op.
    with pytest.raises(ValueError, match="packed_dense"):
        torch.ops.b12x.bf12_csr_gemv(
            x_meta,
            torch._neg_view(pd_meta),
            rp_meta,
            cv_meta,
            *lut_u32,
            unprepared_plan.handle,
            torch.float32,
        )

    # 3. Overlap rejection vs disjoint same-storage acceptance on Meta (N == K == 128, bf16).
    q_sq = BF12CSRGemvQuery(
        max_rows=256, in_features=128, out_features=128, output_dtype="bfloat16"
    )
    sq_plan = plan(q_sq)
    pd_sq = torch.empty((8, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="meta")
    rp_sq = torch.empty((129,), dtype=torch.int32, device="meta")
    cv_sq = torch.empty((0,), dtype=torch.uint32, device="meta")
    buf_meta = torch.empty((257, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="must not overlap"):
        torch.ops.b12x.bf12_csr_gemv_out(
            buf_meta[:129],
            pd_sq,
            rp_sq,
            cv_sq,
            buf_meta[128:],
            *lut_u32,
            sq_plan.handle,
        )
    # Disjoint slices of the same storage are allowed.
    torch.ops.b12x.bf12_csr_gemv_out(
        buf_meta[:64], pd_sq, rp_sq, cv_sq, buf_meta[64:128], *lut_u32, sq_plan.handle
    )

    # 4. FakeTensorMode with unbacked SymInt preserves symbolic dims without specializing.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        s_m = shape_env.create_unbacked_symint()
        s_nt = shape_env.create_unbacked_symint()
        s_handle = shape_env.create_unbacked_symint()
        x_sym = torch.empty((s_m, k), dtype=torch.bfloat16, device="cuda:0")
        pd_sym = torch.empty(
            (s_nt, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="cuda:0"
        )
        rp_sym = torch.empty(
            (s_nt * BF12_TILE_N + 1,), dtype=torch.int32, device="cuda:0"
        )
        cv_sym = torch.empty((4,), dtype=torch.uint32, device="cuda:0")

        # BF12CSRWeight.from_tensors preserves unbacked SymInt dimensions without specializing.
        w_sym = BF12CSRWeight.from_tensors(pd_sym, rp_sym, cv_sym, exp_lut=lut)
        assert isinstance(w_sym.out_features, torch.SymInt)
        assert w_sym.out_features == s_nt * BF12_TILE_N

        y_sym = torch.ops.b12x.bf12_csr_gemv(
            x_sym, pd_sym, rp_sym, cv_sym, *lut_u32, s_handle, torch.bfloat16
        )
        assert isinstance(y_sym.shape[0], torch.SymInt)
        assert isinstance(y_sym.shape[1], torch.SymInt)
        assert y_sym.shape[0] == s_m
        assert y_sym.shape[1] == s_nt * BF12_TILE_N

        # Non-contiguous inner stride on symbolic tensor is rejected.
        x_strided = x_sym.as_strided((s_m, k), (k * 2, 2))
        with pytest.raises(ValueError, match="contiguous"):
            torch.ops.b12x.bf12_csr_gemv(
                x_strided, pd_sym, rp_sym, cv_sym, *lut_u32, s_handle, torch.bfloat16
            )

        # Concrete CUDA FakeTensor rejects CPU tensors and closed plan.
        x_cpu_fake = torch.empty((4, k), dtype=torch.bfloat16, device="cpu")
        with pytest.raises(ValueError, match="CUDA or meta"):
            torch.ops.b12x.bf12_csr_gemv(
                x_cpu_fake,
                torch.empty((2, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="cpu"),
                torch.empty((33,), dtype=torch.int32, device="cpu"),
                torch.empty((0,), dtype=torch.uint32, device="cpu"),
                *lut_u32,
                unprepared_plan.handle,
                torch.float32,
            )

        # Autograd contract enforced during fake tracing under grad mode.
        x_grad = torch.empty(
            (4, k), dtype=torch.bfloat16, device="cuda:0", requires_grad=True
        )
        pd_c = torch.empty((2, 1, BF12_CHUNK_BYTES), dtype=torch.uint8, device="cuda:0")
        rp_c = torch.empty((33,), dtype=torch.int32, device="cuda:0")
        cv_c = torch.empty((0,), dtype=torch.uint32, device="cuda:0")
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="does not support autograd"):
                torch.ops.b12x.bf12_csr_gemv(
                    x_grad,
                    pd_c,
                    rp_c,
                    cv_c,
                    *lut_u32,
                    unprepared_plan.handle,
                    torch.float32,
                )
        with torch.no_grad():
            y_ng = torch.ops.b12x.bf12_csr_gemv(
                x_grad,
                pd_c,
                rp_c,
                cv_c,
                *lut_u32,
                unprepared_plan.handle,
                torch.float32,
            )
            assert y_ng.shape == (4, n)

        # Forward-mode AD duals rejected even inside torch.no_grad().
        with torch.autograd.forward_ad.dual_level(), torch.no_grad():
            x_primal = torch.empty((4, k), dtype=torch.bfloat16, device="cuda:0")
            x_dual = torch.autograd.forward_ad.make_dual(
                x_primal, torch.empty_like(x_primal)
            )
            with pytest.raises(RuntimeError, match="forward-mode autograd"):
                torch.ops.b12x.bf12_csr_gemv(
                    x_dual,
                    pd_c,
                    rp_c,
                    cv_c,
                    *lut_u32,
                    unprepared_plan.handle,
                    torch.float32,
                )

        # Mixed symbolic + concrete LUT words still check concrete mismatches.
        s_lut = shape_env.create_unbacked_symint()
        with pytest.raises(ValueError, match="exp_lut differs"):
            torch.ops.b12x.bf12_csr_gemv(
                torch.empty((4, k), dtype=torch.bfloat16, device="cuda:0"),
                pd_c,
                rp_c,
                cv_c,
                other_lut_u32[0],
                s_lut,
                lut_u32[2],
                lut_u32[3],
                unprepared_plan.handle,
                torch.float32,
            )

        # Closed prepared payload rejected.
        object.__setattr__(
            unprepared_plan,
            "_prepared",
            SimpleNamespace(closed=True, state=None),
        )
        with pytest.raises(RuntimeError, match="closed"):
            torch.ops.b12x.bf12_csr_gemv(
                torch.empty((4, k), dtype=torch.bfloat16, device="cuda:0"),
                pd_c,
                rp_c,
                cv_c,
                *lut_u32,
                unprepared_plan.handle,
                torch.float32,
            )


# ---------------------------------------------------------------------------
# Live SM120 GPU regression tests
# ---------------------------------------------------------------------------


def test_cuda_output_overlap_rejected_and_disjoint_slices_parity() -> None:
    device = require_b12x()
    w = torch.eye(128, device=device, dtype=torch.bfloat16)
    packed = pack_bf12_csr_weight(w)

    buf = torch.zeros((257, 128), device=device, dtype=torch.bfloat16)
    buf[128].fill_(1.0)
    x_overlap = buf[:129]
    out_overlap = buf[128:]
    before = buf.clone()

    # Direct path rejects overlap before mutating out.
    with pytest.raises(ValueError, match="must not overlap read-only tensor x"):
        bf12_csr_gemv(x_overlap, packed, out=out_overlap)
    assert torch.equal(buf, before)

    # Compiled launcher rejects overlap.
    launcher = compile_bf12_csr_gemv(
        128, 128, 128, torch.bfloat16, exp_lut=packed.exp_lut, device=device
    )
    with pytest.raises(ValueError, match="must not overlap read-only tensor x"):
        launcher(
            x_overlap,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_overlap,
            *packed.lut_u32,
        )
    assert torch.equal(buf, before)

    # Prepared mm() rejects overlap.
    with PreparationSession(device=device, autotune=False) as session:
        decl = plan(query_from_call(x_overlap, packed, output_dtype=torch.bfloat16))
        session.prepare(
            (
                decl.request(
                    name="overlap",
                    prepare_call=lambda st: st.prepare_call(x_overlap, packed),
                ),
            )
        )
        with pytest.raises(ValueError, match="must not overlap read-only tensor x"):
            mm(x_overlap, packed, plan=decl, out=out_overlap)
        assert torch.equal(buf, before)

        # Disjoint slices of the same storage succeed and produce exact parity.
        x_disj = buf[:64]
        out_disj = buf[64:128]
        x_disj.copy_(torch.randn((64, 128), device=device, dtype=torch.bfloat16))
        out_disj.zero_()
        mm(x_disj, packed, plan=decl, out=out_disj)
        assert torch.allclose(out_disj.float(), x_disj.float(), atol=1e-2, rtol=1e-2)

    # Direct path also succeeds on disjoint same-storage slices.
    out_disj.zero_()
    bf12_csr_gemv(x_disj, packed, out=out_disj)
    assert torch.allclose(out_disj.float(), x_disj.float(), atol=1e-2, rtol=1e-2)


def test_cuda_compiled_launcher_and_neg_view_validation(monkeypatch) -> None:
    device = require_b12x()
    w = torch.ones((16, 128), device=device, dtype=torch.bfloat16)
    packed = pack_bf12_csr_weight(w)
    launcher = compile_bf12_csr_gemv(
        16, 128, 8, torch.float32, exp_lut=packed.exp_lut, device=device
    )

    # Non-contiguous x[:, ::2] rejected at public launcher boundary.
    base = torch.zeros((1, 256), device=device, dtype=torch.bfloat16)
    base[:, ::2] = 1.0
    x_noncontig = base[:, ::2]
    out_ok = torch.empty((1, 16), device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="contiguous"):
        launcher(
            x_noncontig,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_ok,
            *packed.lut_u32,
        )

    # Wrong output dtype rejected.
    with pytest.raises(ValueError, match="out must be contiguous"):
        launcher(
            torch.ones((1, 128), device=device, dtype=torch.bfloat16),
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            torch.empty((1, 16), device=device, dtype=torch.bfloat16),
            *packed.lut_u32,
        )

    # Lazy negative views rejected on direct, compiled, and prepared paths.
    x_pos = torch.ones((1, 128), device=device, dtype=torch.bfloat16)
    x_neg = torch._neg_view(x_pos)
    out_neg = torch._neg_view(out_ok)
    with pytest.raises(ValueError, match="negative view"):
        bf12_csr_gemv(x_neg, packed, output_dtype=torch.float32)
    with pytest.raises(ValueError, match="negative view"):
        bf12_csr_gemv(x_pos, packed, out=out_neg)
    with pytest.raises(ValueError, match="negative view"):
        launcher(
            x_neg,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_ok,
            *packed.lut_u32,
        )
    with pytest.raises(ValueError, match="packed_dense"):
        launcher(
            x_pos,
            torch._neg_view(-packed.packed_dense),
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_ok,
            *packed.lut_u32,
        )

    # Unspecialized runtime-LUT launcher rejects nonzero exp_lut[15] in lut3.
    rt_launcher = compile_bf12_csr_gemv(
        16, 128, 8, torch.float32, exp_lut=None, device=device
    )
    bad_luts = (
        packed.lut_u32[0],
        packed.lut_u32[1],
        packed.lut_u32[2],
        packed.lut_u32[3] | 0x7F000000,
    )
    with pytest.raises(ValueError, match="exp_lut\\[15\\]"):
        rt_launcher(
            x_pos,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_ok,
            *bad_luts,
        )

    # In-place weight CSR mutation invalidates cached validation across direct,
    # compiled-launcher, prepared mm(), and torch.compile() paths.
    u16_out = torch.empty((16, 128), dtype=torch.uint16, device=device)
    for idx in range(15):
        u16_out[idx, :] = ((100 + idx) << 7) | (idx + 1)
    u16_out[15, :] = (100 << 7) | 1
    u16_out[0, 0] = (145 << 7) | 3  # outlier
    packed_mut = pack_bf12_csr_weight(u16_out.view(torch.bfloat16).contiguous())
    assert packed_mut.nnz == 1
    with PreparationSession(device=device, autotune=False) as session:
        decl_mut = plan(query_from_call(x_pos, packed_mut, output_dtype=torch.float32))
        session.prepare(
            (
                decl_mut.request(
                    name="mut",
                    prepare_call=lambda st: st.prepare_call(x_pos, packed_mut),
                ),
            )
        )

        @torch.compile(fullgraph=True, backend="eager")
        def _compiled_mut(x_in: torch.Tensor) -> torch.Tensor:
            return mm(x_in, packed_mut, plan=decl_mut)

        _ = _compiled_mut(x_pos)
        packed_mut.csr_row_ptr.zero_()
        with pytest.raises(ValueError, match="must be zero-padded"):
            bf12_csr_gemv(x_pos, packed_mut, output_dtype=torch.float32)
        with pytest.raises(ValueError, match="must be zero-padded"):
            mm(x_pos, packed_mut, plan=decl_mut)
        with pytest.raises(ValueError, match="must be zero-padded"):
            _compiled_mut(x_pos)
        with pytest.raises(ValueError, match="must be zero-padded"):
            rt_launcher(
                x_pos,
                packed_mut.packed_dense,
                packed_mut.csr_row_ptr,
                packed_mut.csr_col_val,
                out_ok,
                *packed_mut.lut_u32,
            )

    # set_() structural corruption rejected by both validate_csr() and direct execution.
    packed_zero = pack_bf12_csr_weight(
        torch.zeros((16, 128), device=device, dtype=torch.bfloat16)
    )
    packed_zero.csr_row_ptr.set_(torch.zeros((1,), dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match="csr_row_ptr shape must be"):
        packed_zero.validate_csr()
    with pytest.raises(ValueError, match="csr_row_ptr shape must be"):
        bf12_csr_gemv(x_pos, packed_zero, output_dtype=torch.float32)

    # Packing and importing inside torch.inference_mode() work on CUDA and stay capture-ready.
    with torch.inference_mode():
        w_inf_cuda = torch.ones((16, 128), device=device, dtype=torch.bfloat16)
        packed_inf_cuda = pack_bf12_csr_weight(w_inf_cuda)
        assert not packed_inf_cuda.packed_dense.is_inference()
        y_inf = bf12_csr_gemv(x_pos, packed_inf_cuda, output_dtype=torch.float32)
        assert torch.allclose(y_inf, torch.full((1, 16), 128.0, device=device))

        imported_inf_cuda = BF12CSRWeight.from_tensors(
            packed_inf_cuda.packed_dense.clone(),
            packed_inf_cuda.csr_row_ptr.clone(),
            packed_inf_cuda.csr_col_val.clone(),
            exp_lut=packed_inf_cuda.exp_lut,
        )
        assert not imported_inf_cuda.packed_dense.is_inference()
        out_cap_inf = torch.empty((1, 16), device=device, dtype=torch.float32)
        # Warm up kernel then capture imported inference-origin weight with an explicit
        # ExternalStream wrapper and poison out before replay to verify real replay.
        bf12_csr_gemv(x_pos, imported_inf_cuda, out=out_cap_inf)
        g_inf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_inf):
            cap_ext = torch.cuda.ExternalStream(
                torch.cuda.current_stream(device).cuda_stream, device=device
            )
            bf12_csr_gemv(
                x_pos,
                imported_inf_cuda,
                out=out_cap_inf,
                cuda_stream=cap_ext,
            )
        out_cap_inf.fill_(-1.0)
        g_inf.replay()
        torch.cuda.synchronize()
        assert torch.allclose(out_cap_inf, torch.full((1, 16), 128.0, device=device))

    # Non-empty inference output tensor rejected outside inference_mode.
    with torch.inference_mode():
        out_inf = torch.empty((1, 16), device=device, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="Cannot mutate an inference tensor"):
        bf12_csr_gemv(x_pos, packed, out=out_inf)
    with pytest.raises(RuntimeError, match="Cannot mutate an inference tensor"):
        launcher(
            x_pos,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_inf,
            *packed.lut_u32,
        )

    # Direct BF12CSRWeight construction with malformed CSR is validated before execution.
    bad_direct = BF12CSRWeight(
        packed_dense=packed_mut.packed_dense,
        csr_row_ptr=packed_mut.csr_row_ptr,
        csr_col_val=packed_mut.csr_col_val,
        exp_lut=packed_mut.exp_lut,
        out_features=16,
        in_features=128,
    )
    with pytest.raises(ValueError, match="must be zero-padded"):
        bf12_csr_gemv(x_pos, bad_direct, output_dtype=torch.float32)

    # pack/unpack/from_tensors(validate_csr=True)/CUDA exp_lut fail clearly inside capture;
    # host exp_lut with validate_csr=False succeeds.
    cuda_lut = torch.tensor(packed.exp_lut, dtype=torch.uint8, device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            pack_bf12_csr_weight(w)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            unpack_bf12_csr_weight(packed)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            BF12CSRWeight.from_tensors(
                packed.packed_dense,
                packed.csr_row_ptr,
                packed.csr_col_val,
                exp_lut=packed.exp_lut,
                validate_csr=True,
            )
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            BF12CSRWeight.from_tensors(
                packed.packed_dense,
                packed.csr_row_ptr,
                packed.csr_col_val,
                exp_lut=cuda_lut,
                validate_csr=False,
            )
        rebuilt_cap = BF12CSRWeight.from_tensors(
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            exp_lut=packed.exp_lut,
            validate_csr=False,
        )
        assert rebuilt_cap.shape == (16, 128)

    # Non-default stream CSR revalidation executes on the caller's target stream.
    w_stream = pack_bf12_csr_weight(u16_out.view(torch.bfloat16).contiguous())
    s_mut = torch.cuda.Stream(device=device)
    s_mut.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s_mut):
        w_stream.csr_row_ptr.zero_()
    with pytest.raises(ValueError, match="must be zero-padded"):
        bf12_csr_gemv(x_pos, w_stream, output_dtype=torch.float32, cuda_stream=s_mut)
    s_mut.synchronize()

    # ExternalStream wrapping reserved handle 2 and invalid float/str handles are rejected
    # across validate_csr(), direct bf12_csr_gemv() (including empty rows), and launcher.
    ext_reserved = torch.cuda.ExternalStream(2, device=device)
    x_empty_stream = torch.empty((0, 128), device=device, dtype=torch.bfloat16)
    out_empty_stream = torch.empty((0, 16), device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="special CUDA stream handles"):
        packed.validate_csr(cuda_stream=ext_reserved)
    with pytest.raises(ValueError, match="special CUDA stream handles"):
        bf12_csr_gemv(
            x_empty_stream,
            packed,
            output_dtype=torch.float32,
            cuda_stream=ext_reserved,
        )
    with pytest.raises(ValueError, match="special CUDA stream handles"):
        launcher(
            x_empty_stream,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_empty_stream,
            *packed.lut_u32,
            cuda_stream=ext_reserved,
        )
    for bad_stream in (0.5, -0.5, "0"):
        with pytest.raises(TypeError):
            packed.validate_csr(cuda_stream=bad_stream)
        with pytest.raises(TypeError):
            bf12_csr_gemv(
                x_empty_stream,
                packed,
                output_dtype=torch.float32,
                cuda_stream=bad_stream,
            )
    with pytest.raises(TypeError, match="must be an int"):
        bf12_csr_gemv(
            x_empty_stream,
            packed,
            output_dtype=torch.float32,
            schedule=(True, 1, 1),  # type: ignore[arg-type]
        )

    # Real torch.cuda.ExternalStream wrapping a foreign-device stream handle is rejected
    # via capture-safe cuStreamGetCtx + context-device verification even when the wrapper
    # declares the target device, both explicitly and as PyTorch's implicit current stream.
    import cuda.bindings.driver as cuda_drv

    ext_foreign_handle = torch.cuda.ExternalStream(s_mut.cuda_stream, device=device)
    synthetic_foreign_ctx = 0xDEADBEEF
    with monkeypatch.context() as mp:
        mp.setattr(
            cuda_drv,
            "cuStreamGetCtx_v2",
            lambda _s: (cuda_drv.CUresult.CUDA_SUCCESS, synthetic_foreign_ctx, 0),
            raising=False,
        )
        mp.setattr(
            cuda_drv,
            "cuStreamGetCtx",
            lambda _s: (cuda_drv.CUresult.CUDA_SUCCESS, synthetic_foreign_ctx),
        )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            packed.validate_csr(cuda_stream=ext_foreign_handle)
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            bf12_csr_gemv(
                x_empty_stream,
                packed,
                output_dtype=torch.float32,
                cuda_stream=ext_foreign_handle,
            )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            launcher(
                x_empty_stream,
                packed.packed_dense,
                packed.csr_row_ptr,
                packed.csr_col_val,
                out_empty_stream,
                *packed.lut_u32,
                cuda_stream=ext_foreign_handle,
            )
        with torch.cuda.stream(ext_foreign_handle):
            with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
                packed.validate_csr()
            with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
                bf12_csr_gemv(x_empty_stream, packed, output_dtype=torch.float32)
            with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
                launcher(
                    x_empty_stream,
                    packed.packed_dense,
                    packed.csr_row_ptr,
                    packed.csr_col_val,
                    out_empty_stream,
                    *packed.lut_u32,
                )
    with torch.cuda.stream(ext_reserved):
        with pytest.raises(ValueError, match="special CUDA stream handles"):
            packed.validate_csr()
        with pytest.raises(ValueError, match="special CUDA stream handles"):
            bf12_csr_gemv(x_empty_stream, packed, output_dtype=torch.float32)

    # Real independent non-primary CUDA context on the SAME GPU (cuCtxCreate) is rejected
    # without mutating caller context TLS.
    err_dev, cu_dev_handle = cuda_drv.cuDeviceGet(torch.cuda.current_device())
    assert err_dev == cuda_drv.CUresult.CUDA_SUCCESS
    err_cur0, caller_ctx0 = cuda_drv.cuCtxGetCurrent()
    assert err_cur0 == cuda_drv.CUresult.CUDA_SUCCESS
    sec_ctx = None
    sec_stream = None
    ctx_created = False
    ctx_pushed = False
    stream_created = False
    try:
        try:
            err_ctx, sec_ctx = cuda_drv.cuCtxCreate(None, 0, cu_dev_handle)
        except TypeError:
            err_ctx, sec_ctx = cuda_drv.cuCtxCreate(0, cu_dev_handle)
        assert err_ctx == cuda_drv.CUresult.CUDA_SUCCESS
        ctx_created = True
        ctx_pushed = True
        err_st, sec_stream = cuda_drv.cuStreamCreate(0)
        assert err_st == cuda_drv.CUresult.CUDA_SUCCESS
        stream_created = True
        # While the secondary context is current on this thread, explicit default stream 0,
        # implicit default stream (cuda_stream=None), AND a pre-created primary-context stream
        # must all be rejected without mutating cuCtxGetCurrent().
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            bf12_csr_gemv(
                x_empty_stream,
                packed,
                output_dtype=torch.float32,
                cuda_stream=0,
            )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            bf12_csr_gemv(
                x_empty_stream,
                packed,
                output_dtype=torch.float32,
            )
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            bf12_csr_gemv(
                x_empty_stream,
                packed,
                output_dtype=torch.float32,
                cuda_stream=s_mut,
            )
        err_still_sec, ctx_still_sec = cuda_drv.cuCtxGetCurrent()
        assert err_still_sec == cuda_drv.CUresult.CUDA_SUCCESS
        assert int(ctx_still_sec) == int(sec_ctx)
        pop_res = cuda_drv.cuCtxPopCurrent()
        pop_err = pop_res[0] if isinstance(pop_res, tuple) else pop_res
        assert pop_err == cuda_drv.CUresult.CUDA_SUCCESS
        ctx_pushed = False
        err_after_pop, ctx_after_pop = cuda_drv.cuCtxGetCurrent()
        assert err_after_pop == cuda_drv.CUresult.CUDA_SUCCESS
        assert int(ctx_after_pop) == int(caller_ctx0)
        with pytest.raises(ValueError, match="foreign or non-primary CUDA context"):
            bf12_csr_gemv(
                x_empty_stream,
                packed,
                output_dtype=torch.float32,
                cuda_stream=sec_stream,
            )
        err_after_call, ctx_after_call = cuda_drv.cuCtxGetCurrent()
        assert err_after_call == cuda_drv.CUresult.CUDA_SUCCESS
        assert int(ctx_after_call) == int(caller_ctx0)
    finally:
        cleanup_errors: list[str] = []
        if ctx_pushed:
            pop_res = cuda_drv.cuCtxPopCurrent()
            pop_err = pop_res[0] if isinstance(pop_res, tuple) else pop_res
            if pop_err != cuda_drv.CUresult.CUDA_SUCCESS:
                cleanup_errors.append(f"cuCtxPopCurrent={pop_err}")
        err_c2, cur_c2 = cuda_drv.cuCtxGetCurrent()
        if err_c2 != cuda_drv.CUresult.CUDA_SUCCESS or int(cur_c2) != int(caller_ctx0):
            cleanup_errors.append(
                f"unexpected_current_ctx={err_c2}:{int(cur_c2) if cur_c2 is not None else 0}"
            )
            cuda_drv.cuCtxSetCurrent(caller_ctx0)
        if stream_created:
            st_res = cuda_drv.cuStreamDestroy(sec_stream)
            st_err = st_res[0] if isinstance(st_res, tuple) else st_res
            if st_err != cuda_drv.CUresult.CUDA_SUCCESS:
                cleanup_errors.append(f"cuStreamDestroy={st_err}")
        if ctx_created:
            dc_res = cuda_drv.cuCtxDestroy(sec_ctx)
            dc_err = dc_res[0] if isinstance(dc_res, tuple) else dc_res
            if dc_err != cuda_drv.CUresult.CUDA_SUCCESS:
                cleanup_errors.append(f"cuCtxDestroy={dc_err}")
        assert not cleanup_errors, f"CUDA context cleanup errors: {cleanup_errors}"

    # Failed explicit CSR revalidation after unversioned DLPack alias mutation evicts
    # the cached certificate so subsequent execution also rejects the malformed CSR.
    w_dlpack = pack_bf12_csr_weight(u16_out.view(torch.bfloat16).contiguous())
    assert weight_mod._is_csr_cached_valid(
        w_dlpack.packed_dense,
        w_dlpack.csr_row_ptr,
        w_dlpack.csr_col_val,
        16,
        128,
    )
    dl_alias = torch.from_dlpack(w_dlpack.csr_row_ptr)
    dl_alias.zero_()
    with pytest.raises(ValueError, match="must be zero-padded"):
        w_dlpack.validate_csr()
    assert not weight_mod._is_csr_cached_valid(
        w_dlpack.packed_dense,
        w_dlpack.csr_row_ptr,
        w_dlpack.csr_col_val,
        16,
        128,
    )
    with pytest.raises(ValueError, match="must be zero-padded"):
        bf12_csr_gemv(x_empty_stream, w_dlpack, output_dtype=torch.float32)
    with pytest.raises(ValueError, match="must be zero-padded"):
        rt_launcher(
            x_empty_stream,
            w_dlpack.packed_dense,
            w_dlpack.csr_row_ptr,
            w_dlpack.csr_col_val,
            out_empty_stream,
            *w_dlpack.lut_u32,
        )

    # CPU weight mutated via NumPy does not propagate a stale certificate to CUDA.
    w_cpu_mut = _make_cpu_packed(16, 128, with_outliers=True)
    w_cpu_mut.csr_row_ptr.numpy()[:] = 0
    w_gpu_from_cpu = w_cpu_mut.to(device)
    assert not weight_mod._is_csr_cached_valid(
        w_gpu_from_cpu.packed_dense,
        w_gpu_from_cpu.csr_row_ptr,
        w_gpu_from_cpu.csr_col_val,
        16,
        128,
    )
    with pytest.raises(ValueError, match="must be zero-padded"):
        bf12_csr_gemv(x_pos, w_gpu_from_cpu, output_dtype=torch.float32)

    # Explicit-stream internal output allocation (out=None) executes on the target stream
    # in both bf12_csr_gemv() and prepared state.run_raw() to avoid allocator races.
    s_alloc = torch.cuda.Stream(device=device)
    s_alloc.wait_stream(torch.cuda.current_stream(device))
    orig_empty = torch.empty
    observed_alloc_streams: list[int] = []

    def _recording_empty(*args, **kwargs):
        observed_alloc_streams.append(
            int(torch.cuda.current_stream(device).cuda_stream)
        )
        return orig_empty(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _recording_empty)
        y_s_direct = bf12_csr_gemv(
            x_pos, packed, output_dtype=torch.float32, cuda_stream=s_alloc
        )
    s_alloc.synchronize()
    assert observed_alloc_streams == [int(s_alloc.cuda_stream)]
    assert torch.allclose(y_s_direct, torch.full((1, 16), 128.0, device=device))

    # Stateful __index__ stream handle is resolved exactly once across validation,
    # output allocation, and kernel launch (preventing handle drift between steps).
    s_other = torch.cuda.Stream(device=device)
    s_other.wait_stream(torch.cuda.current_stream(device))

    class _FlippingStreamHandle:
        def __init__(self, first: int, second: int):
            self.handles = [first, second]
            self.calls = 0

        def __index__(self) -> int:
            idx = min(self.calls, len(self.handles) - 1)
            self.calls += 1
            return self.handles[idx]

    flip_direct = _FlippingStreamHandle(
        int(s_alloc.cuda_stream), int(s_other.cuda_stream)
    )
    observed_alloc_streams.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _recording_empty)
        y_flip_direct = bf12_csr_gemv(
            x_pos, packed, output_dtype=torch.float32, cuda_stream=flip_direct
        )
    s_alloc.synchronize()
    assert flip_direct.calls == 1
    assert observed_alloc_streams == [int(s_alloc.cuda_stream)]
    assert torch.allclose(y_flip_direct, torch.full((1, 16), 128.0, device=device))

    with PreparationSession(device=device, autotune=False) as sess_alloc:
        decl_alloc = plan(query_from_call(x_pos, packed, output_dtype=torch.float32))
        sess_alloc.prepare(
            (
                decl_alloc.request(
                    name="alloc_stream",
                    prepare_call=lambda st: st.prepare_call(x_pos, packed),
                ),
            )
        )
        flip_prep = _FlippingStreamHandle(
            int(s_alloc.cuda_stream), int(s_other.cuda_stream)
        )
        observed_alloc_streams.clear()
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _recording_empty)
            y_s_prep = decl_alloc._prepared.state.run(
                x_pos, packed, cuda_stream=flip_prep
            )
        s_alloc.synchronize()
        assert flip_prep.calls == 1
        assert observed_alloc_streams == [int(s_alloc.cuda_stream)]
        assert torch.allclose(y_s_prep, torch.full((1, 16), 128.0, device=device))

        # Prepared mm() resolves the implicit current stream exactly once per call
        # on both cold (CSR cache miss) and warm (CSR cache hit) executions.
        from b12x.gemm.bf12_csr_gemv import _kernel as kernel_mod

        orig_resolve = kernel_mod._resolve_validated_stream_int
        orig_current_stream = torch.cuda.current_stream
        resolve_calls = 0
        stream_queries = 0

        def _counting_resolve(*args, **kwargs):
            nonlocal resolve_calls
            resolve_calls += 1
            return orig_resolve(*args, **kwargs)

        def _counting_current_stream(dev=None):
            nonlocal stream_queries
            stream_queries += 1
            return orig_current_stream(dev)

        weight_mod._evict_csr_validated(
            packed.packed_dense, packed.csr_row_ptr, packed.csr_col_val
        )
        with monkeypatch.context() as mp:
            mp.setattr(kernel_mod, "_resolve_validated_stream_int", _counting_resolve)
            mp.setattr(torch.cuda, "current_stream", _counting_current_stream)
            y_mm_cold = mm(x_pos, packed, plan=decl_alloc)
        assert resolve_calls == 1
        assert stream_queries == 1
        assert torch.allclose(y_mm_cold, torch.full((1, 16), 128.0, device=device))

        resolve_calls = 0
        stream_queries = 0
        with monkeypatch.context() as mp:
            mp.setattr(kernel_mod, "_resolve_validated_stream_int", _counting_resolve)
            mp.setattr(torch.cuda, "current_stream", _counting_current_stream)
            y_mm_warm = mm(x_pos, packed, plan=decl_alloc)
        assert resolve_calls == 1
        assert stream_queries == 1
        assert torch.allclose(y_mm_warm, torch.full((1, 16), 128.0, device=device))

        # Direct bf12_csr_gemv() resolves the stream once even on a cold
        # compile_bf12_csr_gemv cache miss, and queries current_stream once once cached.
        compile_bf12_csr_gemv.cache_clear()
        resolve_calls = 0
        with monkeypatch.context() as mp:
            mp.setattr(kernel_mod, "_resolve_validated_stream_int", _counting_resolve)
            y_direct_cold_compile = bf12_csr_gemv(
                x_pos, packed, output_dtype=torch.float32
            )
        assert resolve_calls == 1
        assert torch.allclose(
            y_direct_cold_compile, torch.full((1, 16), 128.0, device=device)
        )

        resolve_calls = 0
        stream_queries = 0
        with monkeypatch.context() as mp:
            mp.setattr(kernel_mod, "_resolve_validated_stream_int", _counting_resolve)
            mp.setattr(torch.cuda, "current_stream", _counting_current_stream)
            y_direct_warm_compile = bf12_csr_gemv(
                x_pos, packed, output_dtype=torch.float32
            )
        assert resolve_calls == 1
        assert stream_queries == 1
        assert torch.allclose(
            y_direct_warm_compile, torch.full((1, 16), 128.0, device=device)
        )

    # Valid call succeeds with exact value 128.0.
    launcher(
        x_pos,
        packed.packed_dense,
        packed.csr_row_ptr,
        packed.csr_col_val,
        out_ok,
        *packed.lut_u32,
    )
    assert torch.allclose(out_ok, torch.full((1, 16), 128.0, device=device))


def test_cuda_autograd_contract_and_version_counter_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_b12x()
    w = torch.ones((16, 128), device=device, dtype=torch.bfloat16)
    packed = pack_bf12_csr_weight(w)

    # 1. requires_grad=True under grad mode rejected; under no_grad/inference_mode accepted.
    x_grad = torch.ones(
        (4, 128), device=device, dtype=torch.bfloat16, requires_grad=True
    )
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="does not support autograd"):
            bf12_csr_gemv(x_grad, packed, output_dtype=torch.float32)

    with torch.no_grad():
        y_ng = bf12_csr_gemv(x_grad, packed, output_dtype=torch.float32)
        assert torch.allclose(y_ng, torch.full((4, 16), 128.0, device=device))
    with torch.inference_mode():
        y_im = bf12_csr_gemv(x_grad, packed, output_dtype=torch.float32)
        assert torch.allclose(y_im, torch.full((4, 16), 128.0, device=device))

    # Forward-mode AD duals rejected even inside torch.no_grad().
    with torch.autograd.forward_ad.dual_level(), torch.no_grad():
        x_primal = torch.ones((2, 128), device=device, dtype=torch.bfloat16)
        x_dual = torch.autograd.forward_ad.make_dual(
            x_primal, torch.ones_like(x_primal)
        )
        with pytest.raises(RuntimeError, match="forward-mode autograd"):
            bf12_csr_gemv(x_dual, packed, output_dtype=torch.float32)

    # 2. Raw mutation bumps out._version so autograd detects overwritten saved tensors.
    x_zero = torch.zeros((2, 128), device=device, dtype=torch.bfloat16)
    out = torch.ones((2, 16), device=device, dtype=torch.bfloat16)
    p = torch.ones_like(out, requires_grad=True)
    v0 = out._version
    loss = (p * out).sum()
    bf12_csr_gemv(x_zero, packed, out=out)
    assert out._version == v0 + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # M == 0 does not bump version counter.
    v_empty = out._version
    out_empty = torch.empty((0, 16), device=device, dtype=torch.bfloat16)
    v_e0 = out_empty._version
    bf12_csr_gemv(
        torch.empty((0, 128), device=device, dtype=torch.bfloat16),
        packed,
        out=out_empty,
    )
    assert out_empty._version == v_e0
    assert out._version == v_empty

    # Prepared bind().run() and mm(..., out=...) each bump version by exact +1.
    with PreparationSession(device=device, autotune=False) as session:
        decl = plan(query_from_call(x_zero, packed, output_dtype=torch.bfloat16))
        session.prepare(
            (
                decl.request(
                    name="ver", prepare_call=lambda st: st.prepare_call(x_zero, packed)
                ),
            )
        )
        b = bind(decl, x_zero, packed, out=out)
        v1 = out._version
        b.run()
        assert out._version == v1 + 1

        v2 = out._version
        from b12x.gemm.bf12_csr_gemv import (
            _kernel as kernel_mod_ver,
            _preparation as prep_mod_ver,
        )

        orig_check_autograd = kernel_mod_ver._check_autograd_contract
        check_calls = 0

        def _counting_check_autograd(*args, **kwargs):
            nonlocal check_calls
            check_calls += 1
            return orig_check_autograd(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(
                kernel_mod_ver, "_check_autograd_contract", _counting_check_autograd
            )
            mp.setattr(
                prep_mod_ver, "_check_autograd_contract", _counting_check_autograd
            )
            mm(x_zero, packed, plan=decl, out=out)
        assert out._version == v2 + 1
        # Single autograd contract check per eager mm(..., out=out) (deduplicated from 4x to 1x).
        assert check_calls == 1

        # All-inference-tensor mm(..., out=...) outside inference_mode still fails closed.
        with torch.inference_mode():
            x_all_inf = torch.zeros((1, 128), device=device, dtype=torch.bfloat16)
            out_all_inf = torch.empty((1, 16), device=device, dtype=torch.bfloat16)
            pd_all_inf = packed.packed_dense.clone()
            rp_all_inf = packed.csr_row_ptr.clone()
            cv_all_inf = packed.csr_col_val.clone()
        with pytest.raises(RuntimeError, match="inference tensor"):
            torch.ops.b12x.bf12_csr_gemv_out(
                x_all_inf,
                pd_all_inf,
                rp_all_inf,
                cv_all_inf,
                out_all_inf,
                *packed.lut_u32,
                decl.handle,
            )

        # Dispatching below Autograd (e.g. _AutoDispatchBelowAutograd) still enforces
        # the autograd contract in raw validation without bypassing requires_grad or duals.
        x_req_grad = torch.zeros(
            (2, 128), device=device, dtype=torch.bfloat16, requires_grad=True
        )
        with torch.enable_grad(), torch._C._AutoDispatchBelowAutograd():
            with pytest.raises(RuntimeError, match="does not support autograd"):
                torch.ops.b12x.bf12_csr_gemv_out(
                    x_req_grad,
                    packed.packed_dense,
                    packed.csr_row_ptr,
                    packed.csr_col_val,
                    out,
                    *packed.lut_u32,
                    decl.handle,
                )
        with torch.autograd.forward_ad.dual_level(), torch.no_grad():
            x_dual_below = torch.autograd.forward_ad.make_dual(
                x_zero, torch.ones_like(x_zero)
            )
            assert (
                torch.autograd.forward_ad.unpack_dual(x_dual_below).tangent is not None
            )
            with torch._C._AutoDispatchBelowAutograd():
                with pytest.raises(RuntimeError, match="forward-mode autograd"):
                    torch.ops.b12x.bf12_csr_gemv_out(
                        x_dual_below,
                        packed.packed_dense,
                        packed.csr_row_ptr,
                        packed.csr_col_val,
                        out,
                        *packed.lut_u32,
                        decl.handle,
                    )

        # Reentrant below-Autograd nested invocation with different operands inside a
        # TorchDispatchMode must not inherit the outer invocation's validation token.
        from torch.utils._python_dispatch import TorchDispatchMode

        nested_rejected = False

        class _ReentrantGuardMode(TorchDispatchMode):
            def __init__(self) -> None:
                self.triggered = False

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                nonlocal nested_rejected
                kwargs = {} if kwargs is None else kwargs
                if (
                    not self.triggered
                    and func is torch.ops.b12x.bf12_csr_gemv_out.default
                ):
                    self.triggered = True
                    with torch.enable_grad(), torch._C._AutoDispatchBelowAutograd():
                        try:
                            torch.ops.b12x.bf12_csr_gemv_out(
                                x_req_grad,
                                packed.packed_dense,
                                packed.csr_row_ptr,
                                packed.csr_col_val,
                                out,
                                *packed.lut_u32,
                                decl.handle,
                            )
                        except RuntimeError as exc:
                            if "does not support autograd" in str(exc):
                                nested_rejected = True
                return func(*args, **kwargs)

        with _ReentrantGuardMode():
            mm(x_zero, packed, plan=decl, out=out)
        assert nested_rejected

        # Same-operand nested below-Autograd call inside a TorchDispatchMode must never
        # share or consume the outer invocation's validation token.
        from b12x.gemm.bf12_csr_gemv import _kernel as kernel_mod

        same_op_backend_checks = 0
        orig_kernel_check = kernel_mod._check_autograd_contract

        def _counting_backend_check(*args, **kwargs):
            nonlocal same_op_backend_checks
            same_op_backend_checks += 1
            return orig_kernel_check(*args, **kwargs)

        class _SameOperandNestedMode(TorchDispatchMode):
            def __init__(self) -> None:
                self.triggered = False

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if (
                    not self.triggered
                    and func is torch.ops.b12x.bf12_csr_gemv_out.default
                ):
                    self.triggered = True
                    with torch._C._AutoDispatchBelowAutograd():
                        torch.ops.b12x.bf12_csr_gemv_out(*args)
                return func(*args, **kwargs)

        with monkeypatch.context() as mp_same:
            mp_same.setattr(
                kernel_mod, "_check_autograd_contract", _counting_backend_check
            )
            with _SameOperandNestedMode():
                mm(x_zero, packed, plan=decl, out=out)
        assert same_op_backend_checks == 2

        # Below-ADInplaceOrView execution (direct and via an output-substituting
        # TorchDispatchMode) must still increment the actual written destination's
        # version counter by +1 and invalidate autograd saved tensors.
        out_below = torch.zeros((2, 16), device=device, dtype=torch.bfloat16)
        p_below = torch.ones_like(out_below, requires_grad=True)
        loss_below = (p_below * out_below).sum()
        v_below = out_below._version
        with torch._C._AutoDispatchBelowADInplaceOrView():
            torch.ops.b12x.bf12_csr_gemv_out(
                x_zero,
                packed.packed_dense,
                packed.csr_row_ptr,
                packed.csr_col_val,
                out_below,
                *packed.lut_u32,
                decl.handle,
            )
        assert out_below._version == v_below + 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_below.backward()

        out_orig = torch.zeros((2, 16), device=device, dtype=torch.bfloat16)
        out_sub = torch.zeros((2, 16), device=device, dtype=torch.bfloat16)
        p_sub = torch.ones_like(out_sub, requires_grad=True)
        loss_sub = (p_sub * out_sub).sum()
        v_orig0 = out_orig._version
        v_sub0 = out_sub._version

        class _SubstituteOutMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if func is torch.ops.b12x.bf12_csr_gemv_out.default:
                    args = (*args[:4], out_sub, *args[5:])
                return func(*args, **kwargs)

        with _SubstituteOutMode():
            mm(x_zero, packed, plan=decl, out=out_orig)
        assert out_orig._version == v_orig0
        assert out_sub._version == v_sub0 + 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_sub.backward()

        # Same-identity forward-tangent injection inside a TorchDispatchMode during an active
        # dual level must still be rejected at the backend boundary for both x and out.
        class _SameIdentityTangentMode(TorchDispatchMode):
            def __init__(
                self,
                target_arg_idx: int,
                dual_src: torch.Tensor,
                outer_inc: torch._C.DispatchKeySet,
                outer_exc: torch._C.DispatchKeySet,
            ) -> None:
                self.target_arg_idx = target_arg_idx
                self.dual_src = dual_src
                self.outer_inc = outer_inc
                self.outer_exc = outer_exc
                self.injected = False

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if (
                    not self.injected
                    and func is torch.ops.b12x.bf12_csr_gemv_out.default
                ):
                    self.injected = True
                    target = args[self.target_arg_idx]
                    with torch._C._ForceDispatchKeyGuard(
                        self.outer_inc, self.outer_exc
                    ):
                        target.copy_(self.dual_src)
                        assert (
                            torch.autograd.forward_ad.unpack_dual(target).tangent
                            is not None
                        )
                return func(*args, **kwargs)

        for target_idx in (0, 4):
            x_inj = torch.zeros((2, 128), device=device, dtype=torch.bfloat16)
            out_inj = torch.zeros((2, 16), device=device, dtype=torch.bfloat16)
            with torch.autograd.forward_ad.dual_level(), torch.no_grad():
                ref_target = x_inj if target_idx == 0 else out_inj
                dual_src = torch.autograd.forward_ad.make_dual(
                    torch.zeros_like(ref_target), torch.ones_like(ref_target)
                )
                outer_inc = torch._C._dispatch_tls_local_include_set()
                outer_exc = torch._C._dispatch_tls_local_exclude_set()
                with _SameIdentityTangentMode(
                    target_idx, dual_src, outer_inc, outer_exc
                ):
                    with pytest.raises(RuntimeError, match="forward-mode autograd"):
                        mm(x_inj, packed, plan=decl, out=out_inj)

        # Prepared M == 0 out call does not bump version counter (eager, raw op, or compiled).
        x_empty_0 = torch.empty((0, 128), device=device, dtype=torch.bfloat16)
        v_e1 = out_empty._version
        mm(x_empty_0, packed, plan=decl, out=out_empty)
        assert out_empty._version == v_e1

        v_e_raw = out_empty._version
        torch.ops.b12x.bf12_csr_gemv_out(
            x_empty_0,
            packed.packed_dense,
            packed.csr_row_ptr,
            packed.csr_col_val,
            out_empty,
            *packed.lut_u32,
            decl.handle,
        )
        assert out_empty._version == v_e_raw

        # Raw mutable empty op inside torch.inference_mode() with normal tensors also preserves version.
        v_e_inf = out_empty._version
        with torch.inference_mode():
            torch.ops.b12x.bf12_csr_gemv_out(
                x_empty_0,
                packed.packed_dense,
                packed.csr_row_ptr,
                packed.csr_col_val,
                out_empty,
                *packed.lut_u32,
                decl.handle,
            )
        assert out_empty._version == v_e_inf

        # Complementary non-empty raw op inside torch.inference_mode() bumps normal out._version by +1.
        v_ne_inf = out._version
        with torch.inference_mode():
            torch.ops.b12x.bf12_csr_gemv_out(
                x_zero,
                packed.packed_dense,
                packed.csr_row_ptr,
                packed.csr_col_val,
                out,
                *packed.lut_u32,
                decl.handle,
            )
        assert out._version == v_ne_inf + 1

        # Inductor-compiled empty call preserves validation (not DCE'd) and version counter.
        u16_ind = torch.empty((16, 128), dtype=torch.uint16, device=device)
        for idx in range(15):
            u16_ind[idx, :] = ((100 + idx) << 7) | (idx + 1)
        u16_ind[15, :] = (100 << 7) | 1
        u16_ind[0, 0] = (145 << 7) | 3
        packed_ind = pack_bf12_csr_weight(u16_ind.view(torch.bfloat16).contiguous())
        decl_ind = plan(
            query_from_call(x_zero, packed_ind, output_dtype=torch.bfloat16)
        )
        with PreparationSession(device=device, autotune=False) as sess_ind:
            sess_ind.prepare(
                (
                    decl_ind.request(
                        name="ind_empty",
                        prepare_call=lambda st: st.prepare_call(x_zero, packed_ind),
                    ),
                )
            )

            @torch.compile(fullgraph=True)
            def _compiled_out_empty(
                x_in: torch.Tensor, out_buf: torch.Tensor
            ) -> torch.Tensor:
                return mm(x_in, packed_ind, plan=decl_ind, out=out_buf)

            v_e2 = out_empty._version
            ret_empty = _compiled_out_empty(x_empty_0, out_empty)
            assert ret_empty is out_empty
            assert out_empty._version == v_e2

            packed_ind.csr_row_ptr.zero_()
            with pytest.raises(ValueError, match="must be zero-padded"):
                _compiled_out_empty(x_empty_0, out_empty)
            assert out_empty._version == v_e2


def test_cuda_torch_compile_fullgraph_dynamic_alloc_and_out() -> None:
    device = require_b12x()
    n, k, max_m = 64, 256, 160
    gen = torch.Generator(device=device).manual_seed(42)
    w = (
        torch.randn((n, k), generator=gen, device=device, dtype=torch.float32) * 0.05
    ).to(torch.bfloat16)
    w[0, :16] = 64.0
    w[31, :8] = -128.0
    packed = pack_bf12_csr_weight(w)
    x_cap = torch.empty((max_m, k), device=device, dtype=torch.bfloat16)

    with PreparationSession(device=device, autotune=False) as session:
        decl = plan(query_from_call(x_cap, packed, output_dtype=torch.float32))
        session.prepare(
            (
                decl.request(
                    name="compile",
                    prepare_call=lambda st: st.prepare_call(x_cap, packed),
                ),
            )
        )

        @torch.compile(fullgraph=True, dynamic=True)
        def _fn_alloc(x_in: torch.Tensor) -> torch.Tensor:
            return mm(x_in, packed, plan=decl)

        @torch.compile(fullgraph=True, dynamic=True)
        def _fn_out(x_in: torch.Tensor, out_buf: torch.Tensor) -> torch.Tensor:
            return mm(x_in, packed, plan=decl, out=out_buf)

        for m in (1, 17, 64, 140):
            x = (
                torch.randn((m, k), generator=gen, device=device, dtype=torch.float32)
                * 0.5
            ).to(torch.bfloat16)
            ref = torch.mm(x.float(), w.float().T)
            y_alloc = _fn_alloc(x)
            assert y_alloc.shape == (m, n)
            assert torch.allclose(y_alloc, ref, atol=1e-3, rtol=1e-3)

            # Under torch.compile, PyTorch's AOTAutograd runtime wrapper increments
            # mutated inputs alongside the custom op's runtime increment (yielding +2 on
            # PyTorch 2.14, matching a bare mutates_args custom op, or +1 if AOTAutograd
            # deduplicates in a future release). Verify bounded version advancement and
            # saved-tensor invalidation.
            y_out = torch.empty((m, n), device=device, dtype=torch.float32)
            p_comp = torch.ones_like(y_out, requires_grad=True)
            loss_comp = (p_comp * y_out).sum()
            v0 = y_out._version
            ret = _fn_out(x, y_out)
            assert ret is y_out
            assert 1 <= (y_out._version - v0) <= 2
            assert torch.allclose(y_out, ref, atol=1e-3, rtol=1e-3)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_comp.backward()

            y_out_inf = torch.empty((m, n), device=device, dtype=torch.float32)
            v0_inf = y_out_inf._version
            with torch.inference_mode():
                ret_inf = _fn_out(x, y_out_inf)
            assert ret_inf is y_out_inf
            assert 1 <= (y_out_inf._version - v0_inf) <= 2
            assert torch.allclose(y_out_inf, ref, atol=1e-3, rtol=1e-3)
