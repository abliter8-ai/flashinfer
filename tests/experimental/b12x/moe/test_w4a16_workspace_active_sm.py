"""CPU and CUDA tests for active-SM transient scratch sizing in W4A16 MoE."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import b12x._lib.device_constants as device_constants
import b12x._lib.utils.device as device_utils
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.utils.device import get_num_sm, limit_active_sm_count
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.w4a16.host import (
    max_packed_route_slots,
    packed_gemm_scratch_elements,
    route_block_sizes_for_capacity,
    select_route_block_size_m,
)
from b12x.moe._shared.kernels.w4a16.prepare import _make_workspace
from b12x.moe.fused_moe import _impl
from b12x.testing.reference.w4a16_reference import (
    compare_to_reference,
    moe_reference_w4a16,
)
from tests.experimental.b12x.conftest import require_b12x


def _specs_by_name(
    plan: _impl._TPCoreWorkspacePlan,
) -> dict[str, _impl._TensorAllocSpec]:
    return {spec.name: spec for spec in plan.tensor_specs}


def _spec_nbytes(spec: _impl._TensorAllocSpec) -> int:
    numel = 1
    for dim in spec.shape:
        numel *= int(dim)
    return numel * int(torch.empty((), dtype=spec.dtype).element_size())


def _expected_standard_w4a16_scratch_elements(
    *,
    routed_rows: int,
    k: int,
    n: int,
    num_topk: int,
    route_E: int,
    sms: int,
    weight_layout: str,
    block_size_m: int | None = None,
) -> tuple[int, int]:
    routed_capacity = max(int(routed_rows), 1)
    fc1_cols = 2 * int(n)
    topk = max(int(num_topk), 1)
    token_capacity = (routed_capacity + topk - 1) // topk
    block_sizes = (
        (int(block_size_m),)
        if block_size_m is not None
        else route_block_sizes_for_capacity(
            max_tokens=token_capacity,
            topk=topk,
            num_experts=route_E,
        )
    )
    fc1_elements = 1
    fc2_elements = 1
    for block_size in block_sizes:
        route_slots = max_packed_route_slots(routed_capacity, int(block_size), route_E)
        fc1_elements = max(
            fc1_elements,
            packed_gemm_scratch_elements(
                size_n=fc1_cols,
                route_slots=route_slots,
                moe_block_size=int(block_size),
                sms=sms,
                weight_layout=weight_layout,
            ),
        )
        fc2_elements = max(
            fc2_elements,
            packed_gemm_scratch_elements(
                size_n=int(k),
                route_slots=route_slots,
                moe_block_size=int(block_size),
                sms=sms,
                weight_layout=weight_layout,
            ),
        )
    return fc1_elements, fc2_elements


def _cuda_active_sm_cap(physical_sms: int) -> int:
    # For experts=8, hidden=1024, intermediate=512, topk=4, capacity=1024,
    # packed_gemm_scratch_elements hits its route-slot ceiling (4,710,400)
    # at 72 SMs. Capping at min(physical_sms // 2, 64) keeps the capped plan
    # strictly below that ceiling across SM121 (40-48 SMs) and SM120/SM103
    # (>= 128 SMs).
    return min(physical_sms // 2, 64)


@pytest.mark.parametrize(
    "physical_sms,sm_cap",
    [(48, 24), (188, 94)],
)
@pytest.mark.parametrize("projection_mixed_trellis", [False, True])
def test_plan_core_workspace_w4a16_respects_active_sm_cap(
    monkeypatch: pytest.MonkeyPatch,
    physical_sms: int,
    sm_cap: int,
    projection_mixed_trellis: bool,
) -> None:
    """_plan_core_workspace sizes transient W4A16 scratch to active SMs, not physical SMs."""
    monkeypatch.setitem(device_utils._num_sm_cache, 0, physical_sms)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_args, **_kw: None
    )

    device = torch.device("cuda", 0)
    experts, k, n, topk, tokens = 128, 4096, 1536, 8, 1024
    routed_rows = tokens * topk

    if projection_mixed_trellis:
        plan_kwargs = dict(
            implementation="w4a16",
            quant_mode="w4a16",
            state_E=experts,
            weight_E=experts,
            k=k,
            n=n,
            num_topk=topk,
            device=device,
            dtype=torch.bfloat16,
            routed_rows=routed_rows,
            max_rows=routed_rows,
            activation="silu",
            source_format="exl3",
            w4a16_weight_layout="trellis_t256",
            w4a16_scale_format="e4m3_k32",
            trellis_bits=3,
            trellis_codebook="mcg",
            projection_mixed_trellis=True,
        )
    else:
        plan_kwargs = dict(
            implementation="w4a16",
            quant_mode="w4a16",
            state_E=experts,
            weight_E=experts,
            k=k,
            n=n,
            num_topk=topk,
            device=device,
            dtype=torch.bfloat16,
            routed_rows=routed_rows,
            max_rows=routed_rows,
            activation="silu",
            source_format="modelopt_nvfp4",
            w4a16_weight_layout="modelopt",
            w4a16_block_size_m=64,
        )

    uncapped = _impl._plan_core_workspace(**plan_kwargs)
    with limit_active_sm_count(sm_cap, device="cuda:0"):
        capped = _impl._plan_core_workspace(**plan_kwargs)

    uncapped_specs = _specs_by_name(uncapped)
    capped_specs = _specs_by_name(capped)

    if projection_mixed_trellis:
        block_size_m = min(
            select_route_block_size_m(tokens, topk, experts),
            _impl._PROJECTION_MIXED_TRELLIS_MAX_ROUTE_BLOCK_SIZE,
        )
        route_slots = max_packed_route_slots(routed_rows, block_size_m, experts)
        exp_fc1_uncapped = packed_gemm_scratch_elements(
            size_n=2 * n,
            route_slots=route_slots,
            moe_block_size=block_size_m,
            sms=physical_sms,
        )
        exp_fc2_uncapped = packed_gemm_scratch_elements(
            size_n=k,
            route_slots=route_slots,
            moe_block_size=block_size_m,
            sms=physical_sms,
        )
        exp_fc1_capped = packed_gemm_scratch_elements(
            size_n=2 * n,
            route_slots=route_slots,
            moe_block_size=block_size_m,
            sms=sm_cap,
        )
        exp_fc2_capped = packed_gemm_scratch_elements(
            size_n=k,
            route_slots=route_slots,
            moe_block_size=block_size_m,
            sms=sm_cap,
        )
        assert uncapped_specs["kernel_workspace"].shape == (physical_sms * 4 + 2,)
        assert capped_specs["kernel_workspace"].shape == (sm_cap * 4 + 2,)
    else:
        exp_fc1_uncapped, exp_fc2_uncapped = _expected_standard_w4a16_scratch_elements(
            routed_rows=routed_rows,
            k=k,
            n=n,
            num_topk=topk,
            route_E=experts,
            sms=physical_sms,
            weight_layout="modelopt",
            block_size_m=64,
        )
        exp_fc1_capped, exp_fc2_capped = _expected_standard_w4a16_scratch_elements(
            routed_rows=routed_rows,
            k=k,
            n=n,
            num_topk=topk,
            route_E=experts,
            sms=sm_cap,
            weight_layout="modelopt",
            block_size_m=64,
        )

    assert uncapped_specs["fc1_c_tmp"].shape == (exp_fc1_uncapped,)
    assert uncapped_specs["fc2_c_tmp"].shape == (exp_fc2_uncapped,)
    assert capped_specs["fc1_c_tmp"].shape == (exp_fc1_capped,)
    assert capped_specs["fc2_c_tmp"].shape == (exp_fc2_capped,)

    assert capped_specs["fc1_c_tmp"].shape[0] < uncapped_specs["fc1_c_tmp"].shape[0]
    assert capped_specs["fc2_c_tmp"].shape[0] < uncapped_specs["fc2_c_tmp"].shape[0]

    fc1_saved = _spec_nbytes(uncapped_specs["fc1_c_tmp"]) - _spec_nbytes(
        capped_specs["fc1_c_tmp"]
    )
    fc2_saved = _spec_nbytes(uncapped_specs["fc2_c_tmp"]) - _spec_nbytes(
        capped_specs["fc2_c_tmp"]
    )
    assert fc1_saved == (exp_fc1_uncapped - exp_fc1_capped) * 4
    assert fc2_saved == (exp_fc2_uncapped - exp_fc2_capped) * 4
    if not projection_mixed_trellis:
        # 64 * 4 * 256 * 4 bytes per SM per projection across both fc1 and fc2.
        assert fc1_saved + fc2_saved == (physical_sms - sm_cap) * 64 * 1024 * 4 * 2

    assert _impl._core_workspace_nbytes(capped) < _impl._core_workspace_nbytes(uncapped)


def test_plan_tp_moe_scratch_reduces_arena_bytes_under_active_sm_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plan_tp_moe_scratch propagates active-SM sizing into the public scratch arena."""
    monkeypatch.setitem(device_utils._num_sm_cache, 0, 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_args, **_kw: None
    )

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=128, hidden_size=4096, intermediate_size=1536
        ),
    )
    caps = _impl.TPMoEScratchCaps(
        device=torch.device("cuda", 0),
        weight_plan=weight_plan._impl,
        quant_mode="w4a16",
        decode_config=fused_moe.MoeDecodeConfig(
            "w4a16", "internal", None, w4a16_route_mode="packed"
        ),
        max_tokens=1024,
        core_token_counts=(1024,),
        num_topk=8,
        route_num_experts=0,
        w4a16_block_size_m=64,
    )

    uncapped = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)
    with limit_active_sm_count(24, device="cuda:0"):
        capped = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)

    uncapped_specs = _specs_by_name(uncapped._core_workspace_plan)
    capped_specs = _specs_by_name(capped._core_workspace_plan)
    expected_delta = (
        _spec_nbytes(uncapped_specs["fc1_c_tmp"])
        - _spec_nbytes(capped_specs["fc1_c_tmp"])
        + _spec_nbytes(uncapped_specs["fc2_c_tmp"])
        - _spec_nbytes(capped_specs["fc2_c_tmp"])
    )
    assert expected_delta == 24 * 64 * 1024 * 4 * 2
    assert uncapped.layout.total_nbytes - capped.layout.total_nbytes == expected_delta


def test_core_arena_satisfies_prevents_undersized_cross_cap_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 24-SM arena must not satisfy an uncapped 48-SM workspace plan."""
    monkeypatch.setitem(device_utils._num_sm_cache, 0, 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_args, **_kw: None
    )

    plan_kwargs = dict(
        implementation="w4a16",
        quant_mode="w4a16",
        state_E=8,
        weight_E=8,
        k=1024,
        n=512,
        num_topk=4,
        device=torch.device("cuda", 0),
        dtype=torch.bfloat16,
        routed_rows=512 * 4,
        max_rows=512 * 4,
        activation="silu",
        source_format="modelopt_nvfp4",
        w4a16_weight_layout="packed",
        w4a16_block_size_m=64,
    )
    plan_48 = _impl._plan_core_workspace(**plan_kwargs)
    with limit_active_sm_count(24, device="cuda:0"):
        plan_24 = _impl._plan_core_workspace(**plan_kwargs)

    def _cpu_arena(plan: _impl._TPCoreWorkspacePlan) -> _impl._TPCoreArena:
        tensors = {
            spec.name: torch.empty(spec.shape, dtype=spec.dtype, device="cpu")
            for spec in plan.tensor_specs
        }
        return _impl._TPCoreArena(
            plan=plan,
            shared_arena=torch.empty((1,), dtype=torch.uint8, device="cpu"),
            tensors=tensors,
        )

    arena_24 = _cpu_arena(plan_24)
    arena_48 = _cpu_arena(plan_48)
    assert plan_24 != plan_48
    assert not _impl._core_arena_satisfies(arena_24, plan_48)
    assert _impl._core_arena_satisfies(arena_48, plan_24)


@pytest.mark.parametrize("physical_sms,sm_cap", [(48, 24), (188, 94)])
def test_w4a16_persistent_weight_workspace_stays_physical_sm_count(
    monkeypatch: pytest.MonkeyPatch,
    physical_sms: int,
    sm_cap: int,
) -> None:
    """Persistent weight barrier storage stays sized to physical SMs for cross-cap reuse."""
    monkeypatch.setitem(device_utils._num_sm_cache, 0, physical_sms)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_args, **_kw: None
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=physical_sms),
    )
    monkeypatch.setattr(
        device_constants,
        "allocate_constant",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device="cpu"),
    )

    with limit_active_sm_count(sm_cap, device="cuda:0"):
        ws = _make_workspace(torch.device("cuda", 0))

    assert ws.dtype == torch.int32
    assert ws.numel() == physical_sms * 4 + 2


@pytest.mark.parametrize("physical_sms", [40, 44, 48, 128, 170, 188])
def test_cuda_shape_active_sm_cap_reduces_scratch_across_sm_counts(
    monkeypatch: pytest.MonkeyPatch,
    physical_sms: int,
) -> None:
    """The CUDA parity test shape and SM cap shrink scratch across SM121 and SM120 SM counts."""
    monkeypatch.setitem(device_utils._num_sm_cache, 0, physical_sms)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_args, **_kw: None
    )

    sm_cap = _cuda_active_sm_cap(physical_sms)
    experts, hidden, intermediate, topk, capacity = 8, 1024, 512, 4, 1024
    routed_rows = capacity * topk
    plan_kwargs = dict(
        implementation="w4a16",
        quant_mode="w4a16",
        state_E=experts,
        weight_E=experts,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        device=torch.device("cuda", 0),
        dtype=torch.bfloat16,
        routed_rows=routed_rows,
        max_rows=routed_rows,
        activation="silu",
        source_format="modelopt_nvfp4",
        w4a16_weight_layout="packed",
    )

    uncapped = _impl._plan_core_workspace(**plan_kwargs)
    with limit_active_sm_count(sm_cap, device="cuda:0"):
        capped = _impl._plan_core_workspace(**plan_kwargs)

    exp_fc1_uncapped, exp_fc2_uncapped = _expected_standard_w4a16_scratch_elements(
        routed_rows=routed_rows,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=physical_sms,
        weight_layout="packed",
    )
    exp_fc1_capped, exp_fc2_capped = _expected_standard_w4a16_scratch_elements(
        routed_rows=routed_rows,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=sm_cap,
        weight_layout="packed",
    )

    uncapped_specs = _specs_by_name(uncapped)
    capped_specs = _specs_by_name(capped)
    assert uncapped_specs["fc1_c_tmp"].shape == (exp_fc1_uncapped,)
    assert uncapped_specs["fc2_c_tmp"].shape == (exp_fc2_uncapped,)
    assert capped_specs["fc1_c_tmp"].shape == (exp_fc1_capped,)
    assert capped_specs["fc2_c_tmp"].shape == (exp_fc2_capped,)
    assert exp_fc1_capped < exp_fc1_uncapped
    assert exp_fc2_capped < exp_fc2_uncapped


@pytest.mark.parametrize("full_rotation", [False, True])
def test_resolve_workspace_pool_w4a16_grows_and_fails_closed_across_sm_caps(
    monkeypatch: pytest.MonkeyPatch,
    full_rotation: bool,
) -> None:
    """_resolve_workspace grows unfrozen pools and fails closed on frozen/capturing pools when active SMs widen."""
    monkeypatch.setitem(device_utils._num_sm_cache, 0, 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_args, **_kw: None
    )

    def _cpu_allocate_core_arena(
        plan: _impl._TPCoreWorkspacePlan,
    ) -> _impl._TPCoreArena:
        tensors = {
            spec.name: torch.empty(spec.shape, dtype=spec.dtype, device="cpu")
            for spec in plan.tensor_specs
        }
        return _impl._TPCoreArena(
            plan=plan,
            shared_arena=torch.empty((1,), dtype=torch.uint8, device="cpu"),
            tensors=tensors,
        )

    monkeypatch.setattr(_impl, "_allocate_core_arena", _cpu_allocate_core_arena)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (12, 1))

    device = torch.device("cuda", 0)
    experts, hidden, intermediate, topk, tokens = 8, 1024, 512, 4, 1024
    routed_rows = tokens * topk

    if full_rotation:
        weight_plan_impl = _impl.plan_b12x_fp4_moe_weights(
            quant_modes="w4a16",
            source_format="exl3",
            trellis_codebook="mcg",
            activation="silu",
            params_dtype=torch.bfloat16,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            trellis_bits=3,
            trellis_tile_config=(64, 256, 64, 256),
        )
        weight_layout = "trellis_t256"
        scale_format = "e4m3_k32"
    else:
        weight_plan_impl = fused_moe.plan_weights(
            source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=fused_moe.ActivationSpec(
                mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=fused_moe.MoEGeometry(
                num_experts=experts, hidden_size=hidden, intermediate_size=intermediate
            ),
        )._impl
        weight_layout = "packed"
        scale_format = "e4m3_k16"

    decode_config = fused_moe.MoeDecodeConfig(
        "w4a16", "internal", None, w4a16_route_mode="packed"
    )
    exec_plan = _impl.plan_tp_moe_execution(
        num_tokens=tokens,
        num_topk=topk,
        device=device,
        weight_plan=weight_plan_impl,
        quant_mode="w4a16",
        decode_config=decode_config,
    )
    resolve_kwargs = dict(
        plan=exec_plan,
        a1_gscale=torch.ones((), dtype=torch.float32),
        a2_gscale=torch.ones((), dtype=torch.float32),
        input_scales_static=True,
        weight_layout=weight_layout,
        scale_format=scale_format,
    )

    exp_fc1_24, exp_fc2_24 = _expected_standard_w4a16_scratch_elements(
        routed_rows=routed_rows,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=24,
        weight_layout=weight_layout,
    )
    exp_fc1_48, exp_fc2_48 = _expected_standard_w4a16_scratch_elements(
        routed_rows=routed_rows,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=48,
        weight_layout=weight_layout,
    )

    pool = _impl.TPMoEWorkspacePool()
    with limit_active_sm_count(24, device="cuda:0"):
        ws_24 = _impl._resolve_workspace(pool, **resolve_kwargs)

    assert isinstance(ws_24, _impl.TPW4A16Workspace)
    assert ws_24.planned_sms == 24
    assert ws_24.fc1_c_tmp.numel() == exp_fc1_24
    assert ws_24.fc2_c_tmp.numel() == exp_fc2_24
    if full_rotation:
        assert ws_24.kernel_workspace is not None
        assert ws_24.kernel_workspace.numel() == 24 * 4 + 2

    # Reusing the unfrozen pool uncapped (48 SMs) at the same routed_rows must grow.
    ws_48 = _impl._resolve_workspace(pool, **resolve_kwargs)
    assert isinstance(ws_48, _impl.TPW4A16Workspace)
    assert ws_48 is not ws_24
    assert ws_48.planned_sms == 48
    assert ws_48.fc1_c_tmp.numel() == exp_fc1_48 > ws_24.fc1_c_tmp.numel()
    assert ws_48.fc2_c_tmp.numel() == exp_fc2_48 > ws_24.fc2_c_tmp.numel()
    if full_rotation:
        assert ws_48.kernel_workspace is not None
        assert ws_48.kernel_workspace.numel() == 48 * 4 + 2

    # Narrowing back to 24 SMs reuses the grown 48-SM workspace without reallocating.
    with limit_active_sm_count(24, device="cuda:0"):
        ws_reused = _impl._resolve_workspace(pool, **resolve_kwargs)
    assert ws_reused is ws_48

    # A frozen 24-SM pool must fail closed when resolved uncapped at 48 SMs.
    frozen_pool = _impl.TPMoEWorkspacePool()
    with limit_active_sm_count(24, device="cuda:0"):
        _impl._resolve_workspace(frozen_pool, **resolve_kwargs)
    frozen_pool.frozen = True
    with pytest.raises(
        RuntimeError,
        match="frozen MoE workspace pool capacity is too small.*active_sms=48, planned_sms=24",
    ):
        _impl._resolve_workspace(frozen_pool, **resolve_kwargs)

    # An unfrozen 24-SM pool must fail closed under CUDA graph capture at 48 SMs.
    capture_pool = _impl.TPMoEWorkspacePool()
    with limit_active_sm_count(24, device="cuda:0"):
        _impl._resolve_workspace(capture_pool, **resolve_kwargs)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(
        RuntimeError,
        match="W4A16 workspace capacity is too small for CUDA graph capture",
    ):
        _impl._resolve_workspace(capture_pool, **resolve_kwargs)


def _make_modelopt_w4a16_weights(
    *,
    experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    def _positive_fp8(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.rand(shape, device=device) * 0.5 + 0.25).to(torch.float8_e4m3fn)

    w13_rows = intermediate_size * 2
    w13 = torch.randint(
        0, 256, (experts, w13_rows, hidden_size // 2), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0,
        256,
        (experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
    )
    w13_blockscale = swizzle_block_scale(
        _positive_fp8((experts, w13_rows, hidden_size // 16))
    )
    w2_blockscale = swizzle_block_scale(
        _positive_fp8((experts, hidden_size, intermediate_size // 16))
    )
    w13_global_scale = (torch.rand(experts, device=device) * 0.1 + 0.05).to(
        torch.float32
    )
    w2_global_scale = (torch.rand(experts, device=device) * 0.1 + 0.05).to(
        torch.float32
    )
    return (
        w13,
        w13_blockscale,
        w13_global_scale,
        w2,
        w2_blockscale,
        w2_global_scale,
    )


def test_w4a16_moe_active_sm_cap_scratch_savings_and_parity_cuda() -> None:
    """Real CUDA W4A16 MoE shrinks scratch under limit_active_sm_count with eager + CUDAGraph parity."""
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    device = require_b12x()
    physical_sms = int(get_num_sm(device))
    if physical_sms < 2:
        pytest.skip(f"requires >= 2 physical SMs, got {physical_sms}")
    sm_cap = _cuda_active_sm_cap(physical_sms)

    torch.manual_seed(20261227)
    experts, hidden, intermediate, topk, capacity = 8, 1024, 512, 4, 1024
    raw = _make_modelopt_w4a16_weights(
        experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        device=device,
    )
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat("modelopt_nvfp4")
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A16,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        ),
    )

    # Prepare weights under the active-SM cap and verify persistent barrier storage
    # remains sized to physical SMs so cross-cap uncapped execution stays valid.
    with limit_active_sm_count(sm_cap, device=device):
        prepared = fused_moe.prepare_weights(
            plan=weight_plan,
            weights=fused_moe.PackedWeights(
                w13=raw[0].clone(),
                w13_block_scales=raw[1].clone(),
                w13_global_scales=raw[2].clone(),
                w2=raw[3].clone(),
                w2_block_scales=raw[4].clone(),
                w2_global_scales=raw[5].clone(),
            ),
        )
    assert prepared._impl.representation.value.workspace.numel() >= physical_sms * 4 + 2

    x = (torch.randn(capacity, hidden, device=device) * 0.125).to(torch.bfloat16)
    ids = torch.randint(experts, (capacity, topk), device=device, dtype=torch.int32)
    weights = torch.softmax(
        torch.randn(capacity, topk, device=device, dtype=torch.float32), dim=-1
    )

    def _prepare_and_allocate(
        *, cap_sms: int | None
    ) -> tuple[
        object, tuple[torch.Tensor, ...], dict[str, _impl._TensorAllocSpec], int
    ]:
        ctx = (
            limit_active_sm_count(cap_sms, device=device)
            if cap_sms is not None
            else torch.cuda.device(device)
        )
        with ctx:
            plan = fused_moe.plan_execution(
                experts=prepared,
                capacity=fused_moe.ExecutionCapacity(max_tokens=capacity, top_k=topk),
                routing=fused_moe.RoutingSpec(),
            )
            prime_out = torch.empty_like(x)

            def primer(state):
                scratch = tuple(
                    torch.empty(s.shape, dtype=s.dtype, device=s.device)
                    for s in state.scratch.scratch_specs()
                )
                binding = state.bind(
                    scratch=scratch,
                    a=x,
                    experts=prepared,
                    topk_weights=weights,
                    topk_ids=ids,
                    output=prime_out,
                )
                return PreparedCall(run=lambda: state.run(binding), owners=scratch)

            with PreparationSession(device=device, autotune=False) as session:
                request = plan.request(name="w4a16_active_sm", prepare_call=primer)
                session.prepare((request,))
                state = require_prepared(request.plan, "moe.decode")
                scratch = tuple(
                    torch.empty(s.shape, dtype=s.dtype, device=s.device)
                    for s in state.scratch.scratch_specs()
                )
                specs = _specs_by_name(state.scratch._core_workspace_plan)
                total_nbytes = sum(t.numel() * t.element_size() for t in scratch)
                return state, scratch, specs, total_nbytes

    uncapped_state, uncapped_scratch, uncapped_specs, uncapped_nbytes = (
        _prepare_and_allocate(cap_sms=None)
    )
    capped_state, capped_scratch, capped_specs, capped_nbytes = _prepare_and_allocate(
        cap_sms=sm_cap
    )

    exp_fc1_uncapped, exp_fc2_uncapped = _expected_standard_w4a16_scratch_elements(
        routed_rows=capacity * topk,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=physical_sms,
        weight_layout="packed",
    )
    exp_fc1_capped, exp_fc2_capped = _expected_standard_w4a16_scratch_elements(
        routed_rows=capacity * topk,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=sm_cap,
        weight_layout="packed",
    )

    fc1_uncapped_bytes = _spec_nbytes(uncapped_specs["fc1_c_tmp"])
    fc2_uncapped_bytes = _spec_nbytes(uncapped_specs["fc2_c_tmp"])
    fc1_capped_bytes = _spec_nbytes(capped_specs["fc1_c_tmp"])
    fc2_capped_bytes = _spec_nbytes(capped_specs["fc2_c_tmp"])
    assert fc1_uncapped_bytes == exp_fc1_uncapped * 4
    assert fc2_uncapped_bytes == exp_fc2_uncapped * 4
    assert fc1_capped_bytes == exp_fc1_capped * 4
    assert fc2_capped_bytes == exp_fc2_capped * 4
    expected_delta = (fc1_uncapped_bytes - fc1_capped_bytes) + (
        fc2_uncapped_bytes - fc2_capped_bytes
    )
    assert fc1_capped_bytes < fc1_uncapped_bytes
    assert fc2_capped_bytes < fc2_uncapped_bytes
    assert uncapped_nbytes - capped_nbytes == expected_delta
    assert expected_delta > 0

    # Uncapped execution (cross-cap reuse of weights prepared under sm_cap).
    out_uncapped = torch.full_like(x, float("nan"))
    uncapped_binding = uncapped_state.bind(
        scratch=uncapped_scratch,
        a=x,
        experts=prepared,
        topk_weights=weights,
        topk_ids=ids,
        output=out_uncapped,
    )
    uncapped_state.run(uncapped_binding)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_uncapped).all()

    # Capped eager + CUDAGraph execution under limit_active_sm_count(sm_cap).
    with limit_active_sm_count(sm_cap, device=device):
        out_capped_eager = torch.full_like(x, float("nan"))
        capped_binding = capped_state.bind(
            scratch=capped_scratch,
            a=x,
            experts=prepared,
            topk_weights=weights,
            topk_ids=ids,
            output=out_capped_eager,
        )
        capped_state.run(capped_binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_capped_eager).all()

        out_capped_graph = torch.full_like(x, float("nan"))
        graph_binding = capped_state.bind(
            scratch=capped_scratch,
            a=x,
            experts=prepared,
            topk_weights=weights,
            topk_ids=ids,
            output=out_capped_graph,
        )
        # Warmup before capture on a dedicated non-default stream.
        capture_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(capture_stream):
            capped_state.run(graph_binding)
        capture_stream.synchronize()

        out_capped_graph.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            capped_state.run(graph_binding)
        capture_stream.synchronize()

        out_capped_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_capped_graph).all()

    # Verify numerical parity against independent FP32 reference and uncapped output.
    ref = moe_reference_w4a16(
        x,
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        raw[4],
        raw[5],
        ids,
        weights,
        experts,
        hidden,
        intermediate,
        activation="silu",
    )
    for label, actual in (
        ("uncapped", out_uncapped),
        ("capped_eager", out_capped_eager),
        ("capped_graph", out_capped_graph),
    ):
        metrics = compare_to_reference(actual, ref)
        assert metrics.cos >= 0.9975, (label, metrics)

    # Capped eager and captured graph replay match uncapped execution closely.
    torch.testing.assert_close(out_capped_eager, out_uncapped, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(out_capped_graph, out_capped_eager, rtol=1e-2, atol=2e-2)


def test_w4a16_workspace_pool_cross_cap_growth_and_parity_cuda() -> None:
    """TPMoEWorkspacePool grows cleanly across capped -> uncapped W4A16 execution and fails closed when frozen."""
    device = require_b12x()
    physical_sms = int(get_num_sm(device))
    if physical_sms < 2:
        pytest.skip(f"requires >= 2 physical SMs, got {physical_sms}")
    sm_cap = _cuda_active_sm_cap(physical_sms)

    torch.manual_seed(20261228)
    experts, hidden, intermediate, topk, capacity = 8, 1024, 512, 4, 1024
    raw = _make_modelopt_w4a16_weights(
        experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        device=device,
    )
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat("modelopt_nvfp4")
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A16,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        ),
    )
    prepared = fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.PackedWeights(
            w13=raw[0].clone(),
            w13_block_scales=raw[1].clone(),
            w13_global_scales=raw[2].clone(),
            w2=raw[3].clone(),
            w2_block_scales=raw[4].clone(),
            w2_global_scales=raw[5].clone(),
        ),
    )

    x = (torch.randn(capacity, hidden, device=device) * 0.125).to(torch.bfloat16)
    ids = torch.randint(experts, (capacity, topk), device=device, dtype=torch.int32)
    weights = torch.softmax(
        torch.randn(capacity, topk, device=device, dtype=torch.float32), dim=-1
    )
    decode_config = fused_moe.MoeDecodeConfig(
        "w4a16", "internal", None, w4a16_route_mode="packed"
    )

    exp_fc1_capped, exp_fc2_capped = _expected_standard_w4a16_scratch_elements(
        routed_rows=capacity * topk,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=sm_cap,
        weight_layout="packed",
    )
    exp_fc1_uncapped, exp_fc2_uncapped = _expected_standard_w4a16_scratch_elements(
        routed_rows=capacity * topk,
        k=hidden,
        n=intermediate,
        num_topk=topk,
        route_E=experts,
        sms=physical_sms,
        weight_layout="packed",
    )

    pool = _impl.TPMoEWorkspacePool()

    # First populate and execute the pool under the narrower active-SM cap.
    out_capped = torch.full_like(x, float("nan"))
    with limit_active_sm_count(sm_cap, device=device):
        capped_binding = _impl.build_tp_moe_fp4_binding(
            scratch=pool,
            a=x,
            experts=prepared._impl,
            topk_weights=weights,
            topk_ids=ids,
            output=out_capped,
            quant_mode="w4a16",
            decode_config=decode_config,
        )
        assert len(pool.workspaces) == 1
        ws_capped = next(iter(pool.workspaces.values()))
        assert isinstance(ws_capped, _impl.TPW4A16Workspace)
        assert ws_capped.planned_sms == sm_cap
        assert capped_binding.fc1_c_tmp is ws_capped.fc1_c_tmp
        assert capped_binding.fc2_c_tmp is ws_capped.fc2_c_tmp
        assert ws_capped.fc1_c_tmp.numel() == exp_fc1_capped
        assert ws_capped.fc2_c_tmp.numel() == exp_fc2_capped
        _impl.b12x_moe_fp4(binding=capped_binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_capped).all()

    # Reuse the same unfrozen pool uncapped at the same token count: it must grow
    # and run cleanly in both eager mode and CUDA graph capture/replay.
    out_uncapped = torch.full_like(x, float("nan"))
    uncapped_binding = _impl.build_tp_moe_fp4_binding(
        scratch=pool,
        a=x,
        experts=prepared._impl,
        topk_weights=weights,
        topk_ids=ids,
        output=out_uncapped,
        quant_mode="w4a16",
        decode_config=decode_config,
    )
    assert len(pool.workspaces) == 1
    ws_uncapped = next(iter(pool.workspaces.values()))
    assert isinstance(ws_uncapped, _impl.TPW4A16Workspace)
    assert ws_uncapped is not ws_capped
    assert ws_uncapped.planned_sms == physical_sms
    assert uncapped_binding.fc1_c_tmp is ws_uncapped.fc1_c_tmp
    assert uncapped_binding.fc2_c_tmp is ws_uncapped.fc2_c_tmp
    assert (
        ws_uncapped.fc1_c_tmp.numel() == exp_fc1_uncapped > ws_capped.fc1_c_tmp.numel()
    )
    assert (
        ws_uncapped.fc2_c_tmp.numel() == exp_fc2_uncapped > ws_capped.fc2_c_tmp.numel()
    )
    _impl.b12x_moe_fp4(binding=uncapped_binding)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_uncapped).all()

    out_uncapped_graph = torch.full_like(x, float("nan"))
    graph_binding = _impl.build_tp_moe_fp4_binding(
        scratch=pool,
        a=x,
        experts=prepared._impl,
        topk_weights=weights,
        topk_ids=ids,
        output=out_uncapped_graph,
        quant_mode="w4a16",
        decode_config=decode_config,
    )
    assert graph_binding.fc1_c_tmp is ws_uncapped.fc1_c_tmp
    assert graph_binding.fc2_c_tmp is ws_uncapped.fc2_c_tmp
    capture_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(capture_stream):
        _impl.b12x_moe_fp4(binding=graph_binding)
    capture_stream.synchronize()

    out_uncapped_graph.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        _impl.b12x_moe_fp4(binding=graph_binding)
    capture_stream.synchronize()

    out_uncapped_graph.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_uncapped_graph).all()

    ref = moe_reference_w4a16(
        x,
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        raw[4],
        raw[5],
        ids,
        weights,
        experts,
        hidden,
        intermediate,
        activation="silu",
    )
    for label, actual in (
        ("pool_capped", out_capped),
        ("pool_uncapped_eager", out_uncapped),
        ("pool_uncapped_graph", out_uncapped_graph),
    ):
        metrics = compare_to_reference(actual, ref)
        assert metrics.cos >= 0.9975, (label, metrics)

    torch.testing.assert_close(out_uncapped, out_capped, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(out_uncapped_graph, out_uncapped, rtol=1e-2, atol=2e-2)

    # Freezing a narrower-cap pool must fail closed when bound uncapped.
    frozen_pool = _impl.TPMoEWorkspacePool()
    with limit_active_sm_count(sm_cap, device=device):
        _impl.build_tp_moe_fp4_binding(
            scratch=frozen_pool,
            a=x,
            experts=prepared._impl,
            topk_weights=weights,
            topk_ids=ids,
            output=torch.empty_like(x),
            quant_mode="w4a16",
            decode_config=decode_config,
        )
    frozen_pool.frozen = True
    with pytest.raises(
        RuntimeError,
        match=f"frozen MoE workspace pool capacity is too small.*active_sms={physical_sms}, planned_sms={sm_cap}",
    ):
        _impl.build_tp_moe_fp4_binding(
            scratch=frozen_pool,
            a=x,
            experts=prepared._impl,
            topk_weights=weights,
            topk_ids=ids,
            output=torch.empty_like(x),
            quant_mode="w4a16",
            decode_config=decode_config,
        )
