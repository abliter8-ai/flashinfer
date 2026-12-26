"""CPU contract tests for weight-neutral W4A8 MoE prefill, routing, and search-space optimizations."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe._shared.routing import (
    _CuteRouteTopKLauncher,
    _WarpRouteTopK384K6HistKernel,
    fused_router_hist_grid_x,
    route_topk,
)
from b12x.moe.fused_moe._impl import (
    _DYNAMIC_RAW_ROUTES_BIT,
    _SmemPrequantRoutePrefixScatterKernel,
    _decode_dynamic_csf_inline_phase2,
    _decode_dynamic_launch_policy,
    _decode_dynamic_packed_m32,
    _decode_dynamic_precomputed_cta_counts,
    _decode_dynamic_skip_zero_scatter,
    _decode_dynamic_split_phase_launch,
    _decode_dynamic_split_phase_pdl,
    _dynamic_uses_split_materialized,
    _encode_dynamic_launch_policy,
)
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _default_config,
    validate_moe_decode_config,
)
from b12x.preparation import AutotuneEffort, DeviceIdentity
from b12x.preparation.types import FrozenMapping


_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="RTX PRO 6000 Blackwell",
)


def _make_w4a8_query(
    *,
    num_tokens: int,
    num_experts: int = 384,
    top_k: int = 6,
    hidden_size: int = 4096,
    intermediate_size: int = 1024,
    csf_inline_scales: bool = False,
    prequantized_input: bool = True,
    autotune_effort: str = "default",
    output_layout: str = "token",
    split_fc1_scales: bool = False,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype="bfloat16",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        csf_inline_scales=csf_inline_scales,
        autotune_effort=(
            autotune_effort.value
            if isinstance(autotune_effort, AutotuneEffort)
            else str(autotune_effort)
        ),
        prequantized_input=prequantized_input,
        output_layout=output_layout,
        split_fc1_scales=split_fc1_scales,
    )


def test_phase1_weight_neutral_defaults_and_packed_m32():
    k128 = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=128,
        n256_tma_b=True,
        cta_budget=2,
    )
    # M128 defaults stay invariant to origin/main on both SM120 and SM121.
    assert k128.p1_single_fence is False
    assert k128.pdl_consumer_only is False
    assert k128.tile_m == 128
    assert k128.launch_cta_budget == 2
    assert k128.fast_m128_src is True
    assert k128.tma_intermediate is True
    assert not hasattr(k128, "prepack_canonical_lane")
    assert not hasattr(k128, "prepack_nibble_split")

    k128_opt_sf = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=128,
        n256_tma_b=True,
        p1_single_fence=True,
    )
    assert k128_opt_sf.p1_single_fence is True
    assert k128.__cache_key__ != k128_opt_sf.__cache_key__

    k128_consumer_only = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=128,
        n256_tma_b=True,
        use_pdl=True,
        pdl_consumer_only=True,
    )
    assert k128_consumer_only.pdl_consumer_only is True
    assert k128_consumer_only.__cache_key__ != k128.__cache_key__

    k32 = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=32,
        n256_tma_b=True,
        cta_budget=4,
    )
    assert k32.tile_m == 32
    assert k32.launch_cta_budget == 4
    assert k32.fast_m128_src is True
    assert k32.use_tma_b is True
    assert k32.tma_intermediate is True
    assert k32.p1_single_fence is False
    assert k32.__cache_key__ != k128.__cache_key__

    k64 = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=64,
    )
    assert k64.p1_single_fence is False
    assert k64.fast_m128_src is False


def test_phase2_weight_neutral_defaults_and_packed_m32():
    k128 = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
    )
    # M128 defaults stay invariant to origin/main on both SM120 and SM121.
    assert k128._use_p2_tma_sfb is False
    assert k128.p2_prologue_overlap is False
    assert k128.tile_m == 128
    assert k128.launch_cta_budget == 2
    assert k128.fast_k64_path is True
    assert k128.tma_intermediate is True
    assert not hasattr(k128, "prepack_canonical_lane")
    assert not hasattr(k128, "prepack_nibble_split")

    k128_opt_sfb = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
        p2_tma_sfb=True,
    )
    assert k128_opt_sfb._use_p2_tma_sfb is True
    assert k128_opt_sfb.__cache_key__ != k128.__cache_key__

    k128_csf = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
        p2_tma_sfb=True,
    )
    k128_csf.csf_inline = True
    assert k128_csf._use_p2_tma_sfb is False
    assert k128_csf.__cache_key__ != k128_opt_sfb.__cache_key__

    k128_opt_overlap = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
        p2_prologue_overlap=True,
    )
    assert k128_opt_overlap.p2_prologue_overlap is True
    assert k128_opt_overlap.__cache_key__ != k128.__cache_key__

    k32 = W4A8MaterializedPhase2Kernel(
        source_tile_m=32,
        n256_tma_b=True,
    )
    assert k32.tile_m == 32
    assert k32.launch_cta_budget == 4
    assert k32.fast_k64_path is True
    assert k32.tma_intermediate is True
    assert k32._use_p2_tma_sfb is True
    assert k32.p2_prologue_overlap is True
    assert k32.__cache_key__ != k128.__cache_key__

    k32_no_sfb = W4A8MaterializedPhase2Kernel(
        source_tile_m=32,
        n256_tma_b=True,
        p2_tma_sfb=False,
        p2_prologue_overlap=False,
    )
    assert k32_no_sfb._use_p2_tma_sfb is False
    assert k32_no_sfb.p2_prologue_overlap is False
    assert k32_no_sfb.__cache_key__ != k32.__cache_key__


def test_dynamic_backend_pdl_split_and_packed_m32_wiring():
    common = dict(
        sf_vec_size=16,
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        external_route_plan=True,
        prequantized_input=True,
        w4a8_n256_tma=True,
        w4a8_pdl=True,
    )

    # Without w4a8_pdl_split, split_phase_launch=1 keeps w4a8_pdl disabled.
    b_no_split = MoEDynamicKernelBackend(
        **common, mma_tiler_mn=(128, 128), split_phase_launch=1, w4a8_pdl_split=False
    )
    assert b_no_split.w4a8_pdl is False
    assert b_no_split.materialized_phase1_kernel.use_pdl is False
    assert b_no_split.materialized_phase1_kernel.pdl_consumer_only is False

    # With w4a8_pdl_split=True, split_phase_launch=1 enables consumer-only PDL on P1.
    b_split = MoEDynamicKernelBackend(
        **common, mma_tiler_mn=(128, 128), split_phase_launch=1, w4a8_pdl_split=True
    )
    assert b_split.w4a8_pdl is True
    assert b_split.materialized_phase1_kernel.use_pdl is True
    assert b_split.materialized_phase1_kernel.pdl_consumer_only is True

    # With skip_zero_scatter=True and split_phase_launch=0, PDL is enabled with full launch_dependents.
    b_skip_zero = MoEDynamicKernelBackend(
        **common,
        mma_tiler_mn=(128, 128),
        split_phase_launch=0,
        skip_zero_scatter=True,
        w4a8_pdl_split=True,
    )
    assert b_skip_zero.w4a8_pdl is True
    assert b_skip_zero.materialized_phase1_kernel.use_pdl is True
    assert b_skip_zero.materialized_phase1_kernel.pdl_consumer_only is False

    # Packed M32 uses 4 CTA/SM and split-materialized P1/P2 kernels.
    b_m32 = MoEDynamicKernelBackend(
        **common,
        mma_tiler_mn=(32, 128),
        w4a8_packed_m32=True,
        w4a8_pdl_split=True,
        split_phase_launch=1,
    )
    assert b_m32.w4a8_m32_materialized is True
    assert b_m32.w4a8_split_materialized is True
    assert b_m32.w4a8_pdl is True
    assert b_m32.materialized_phase1_kernel.tile_m == 32
    assert b_m32.materialized_phase1_kernel.launch_cta_budget == 4
    assert b_m32.materialized_phase1_kernel.pdl_consumer_only is True
    assert b_m32.materialized_phase1_kernel.p1_single_fence is False
    assert b_m32.materialized_phase2_kernel.tile_m == 32
    assert b_m32.materialized_phase2_kernel.launch_cta_budget == 4
    assert b_m32.materialized_phase2_kernel.p2_prologue_overlap is True
    assert b_m32.materialized_phase2_kernel._use_p2_tma_sfb is True

    # M128 backend keeps M128 Phase 1/2 codegen invariant on both SM120 and SM121.
    assert b_no_split.materialized_phase1_kernel.p1_single_fence is False
    assert b_no_split.materialized_phase2_kernel.p2_prologue_overlap is False
    assert b_no_split.materialized_phase2_kernel._use_p2_tma_sfb is False

    # Host _w4a8_packed_m32_enabled enforces tile_n == 128 parity with dynamic/kernel.py.
    from b12x.moe.fused_moe import _impl as fused_impl

    assert (
        fused_impl._w4a8_packed_m32_enabled(
            quant_mode="w4a8_mx",
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            trellis_bits=0,
            materialize_intermediate=True,
            tile_m=32,
            tile_n=128,
            activation="silu",
            packed_m32=True,
        )
        is True
    )
    assert (
        fused_impl._w4a8_packed_m32_enabled(
            quant_mode="w4a8_mx",
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            trellis_bits=0,
            materialize_intermediate=True,
            tile_m=32,
            tile_n=256,
            activation="silu",
            packed_m32=True,
        )
        is False
    )


def test_fused_router_hist_helpers_and_validation(monkeypatch):
    assert fused_router_hist_grid_x(1) == 1
    assert fused_router_hist_grid_x(256) == 32
    assert fused_router_hist_grid_x(512) == 64
    assert fused_router_hist_grid_x(8192) == 128

    from b12x.moe._shared import routing as routing_mod
    from b12x.moe._shared.routing import _CUTE_ROUTE_HIST_MAX_TOKENS
    from b12x.moe.fused_moe import _impl as fused_impl

    assert _CUTE_ROUTE_HIST_MAX_TOKENS == 1024
    # _resolve_fused_router_cta_counts enables fused hist on [256, 1024) and gates off M >= 1024.
    monkeypatch.setattr(routing_mod, "_can_use_cute_route_topk", lambda *a, **kw: True)

    class _FakeCudaBuf:
        is_cuda = True

        def __init__(self, t: torch.Tensor):
            self._t = t

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            return 16

        def view(self, dtype):
            return self._t.view(dtype)

    mat_buf = _FakeCudaBuf(torch.empty((128 * 384 * 4,), dtype=torch.uint8))
    ok_view = fused_impl._resolve_fused_router_cta_counts(
        hidden_states=torch.empty((512, 16), dtype=torch.bfloat16),
        router_logits=torch.empty((512, 384), dtype=torch.bfloat16),
        gate_weight=None,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
        quant_mode="w4a8_mx",
        num_experts=384,
        top_k=6,
        materialized_intermediate=mat_buf,
    )
    assert ok_view is not None and ok_view.shape == (64, 384)
    for blocked_m in (128, 1024, 3072, 16896):
        hidden = torch.empty((blocked_m, 16), dtype=torch.bfloat16)
        assert (
            fused_impl._resolve_fused_router_cta_counts(
                hidden_states=hidden,
                router_logits=torch.empty((blocked_m, 384), dtype=torch.bfloat16),
                gate_weight=None,
                correction_bias=None,
                image_correction_bias=None,
                image_mask=None,
                quant_mode="w4a8_mx",
                num_experts=384,
                top_k=6,
                materialized_intermediate=mat_buf,
            )
            is None
        )

    hist_kernel = _WarpRouteTopK384K6HistKernel(
        is_bf16=True,
        renormalize=True,
        score_func="sigmoid",
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    assert hist_kernel.renormalize is True
    assert hist_kernel.score_func == "sigmoid"
    assert hist_kernel.block_threads == 256

    launcher = _CuteRouteTopKLauncher(
        object(),
        is_bf16=True,
        compiled_hist=object(),
    )
    assert launcher.compiled_hist is not None

    # Signature exposes out_cta_counts=None and CPU tensors are cleanly rejected.
    import inspect

    sig = inspect.signature(route_topk)
    assert "out_cta_counts" in sig.parameters
    assert sig.parameters["out_cta_counts"].default is None

    logits = torch.zeros((256, 384), dtype=torch.bfloat16)
    topk_logits = torch.empty((256, 6), dtype=torch.float32)
    topk_ids = torch.empty((256, 6), dtype=torch.int32)
    topk_weights = torch.empty((256, 6), dtype=torch.float32)
    bad_counts = torch.empty((2, 384), dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA"):
        route_topk(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            renormalize=True,
            out_cta_counts=bad_counts,
        )


def test_dynamic_launch_policy_bitfield_roundtrip_and_split_helper():
    for precomputed in (False, True):
        for split_pdl in (False, True):
            for packed_m32 in (False, True):
                for raw_routes in (False, True):
                    policy = _encode_dynamic_launch_policy(
                        volatile_launch_state=True,
                        external_route_plan_requested=True,
                        policy_max_active_clusters=170,
                        planned_tile_m=32 if packed_m32 else 128,
                        planned_direct_routing=False,
                        w4a8_n64_repacked=False,
                        csf_inline_phase2=True,
                        reserve_sms=12,
                        split_phase_launch=2,
                        skip_zero_scatter=True,
                        precomputed_cta_counts=precomputed,
                        split_phase_pdl=split_pdl,
                        packed_m32=packed_m32,
                    )
                    if raw_routes:
                        policy -= _DYNAMIC_RAW_ROUTES_BIT
                    decoded = _decode_dynamic_launch_policy(policy)
                    assert decoded[2] == (32 if packed_m32 else 128)
                    assert decoded[7] == 170
                    assert _decode_dynamic_csf_inline_phase2(policy) is True
                    assert _decode_dynamic_skip_zero_scatter(policy) is True
                    assert _decode_dynamic_split_phase_launch(policy) == 2
                    assert _decode_dynamic_precomputed_cta_counts(policy) is precomputed
                    assert _decode_dynamic_split_phase_pdl(policy) is split_pdl
                    assert _decode_dynamic_packed_m32(policy) is packed_m32
                    assert bool(policy & _DYNAMIC_RAW_ROUTES_BIT) is raw_routes

    assert (
        _dynamic_uses_split_materialized(
            quant_mode="w4a8_mx",
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            materialize_intermediate=True,
            tile_m=32,
            w4a8_packed_m32=True,
        )
        is True
    )
    assert (
        _dynamic_uses_split_materialized(
            quant_mode="w4a8_mx",
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            materialize_intermediate=True,
            tile_m=32,
            w4a8_packed_m32=False,
        )
        is False
    )

    ps = _SmemPrequantRoutePrefixScatterKernel(
        num_experts=384,
        num_topk=6,
        tile_m=128,
        full_route_plan=True,
        store_pair_idx=False,
        ids_is_i32=True,
        reset_counters=True,
        reset_barrier=False,
        token_chunked=True,
        emit_pdl_launch_dependents=True,
    )
    assert ps.reset_counters is True
    assert ps.reset_barrier is False
    assert ps.token_chunked is True
    assert ps.emit_pdl_launch_dependents is True


def test_tuning_contract_knobs_defaults_and_efficiency_predicates():
    # Backward-compatible deserialization when new keys are absent.
    base_payload = dict(
        TUNING.config_payload(
            MoeDecodeConfig(
                backend="dynamic",
                dynamic_tile_m=128,
                route_planner="triton",
                max_active_clusters=None,
            )
        )
    )
    base_payload.pop("split_phase_pdl", None)
    base_payload.pop("packed_m32", None)
    legacy = MoeDecodeConfig.from_config(FrozenMapping(base_payload))
    assert legacy.packed_m32 is False
    assert legacy.split_phase_pdl is False

    # Validation rejects mismatched packed_m32 or split_phase_pdl configs.
    q512 = _make_w4a8_query(num_tokens=512)
    with pytest.raises(ValueError, match="packed_m32"):
        validate_moe_decode_config(
            q512,
            MoeDecodeConfig(
                backend="dynamic",
                dynamic_tile_m=128,
                route_planner="triton",
                max_active_clusters=None,
                packed_m32=True,
            ),
            _SM120,
        )
    with pytest.raises(ValueError, match="split_phase_pdl"):
        validate_moe_decode_config(
            q512,
            MoeDecodeConfig(
                backend="dynamic",
                dynamic_tile_m=128,
                route_planner="internal",
                max_active_clusters=None,
                split_phase_pdl=True,
            ),
            _SM120,
        )

    # Defaults choose packed_m32 in [256, 2048] (with split_phase_pdl=True on SM120)
    # and M128 above (keeping split_phase_pdl=False by default; M128 PDL regresses
    # ~1.5% at M=3072 on SM120, while explicit overrides and audit search remain valid).
    d512 = _default_config(q512, _SM120)
    assert d512.backend == "dynamic"
    assert d512.dynamic_tile_m == 32
    assert d512.packed_m32 is True
    assert d512.split_phase_pdl is True

    d4096 = _default_config(
        _make_w4a8_query(num_tokens=4096, csf_inline_scales=True), _SM120
    )
    assert d4096.backend == "dynamic"
    assert d4096.dynamic_tile_m == 128
    assert d4096.packed_m32 is False
    assert d4096.route_planner == "triton"
    assert d4096.split_phase_pdl is False

    q3072 = _make_w4a8_query(num_tokens=3072)
    d3072 = _default_config(q3072, _SM120)
    assert d3072.backend == "dynamic"
    assert d3072.dynamic_tile_m == 128
    assert d3072.packed_m32 is False
    assert d3072.route_planner == "triton"
    assert d3072.split_phase_pdl is False

    # Explicit M128 split_phase_pdl=True override remains valid and reachable in AUDIT.
    explicit_m128_pdl = MoeDecodeConfig(
        backend="dynamic",
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        route_planner="triton",
        max_active_clusters=None,
        split_phase_pdl=True,
    )
    validate_moe_decode_config(q3072, explicit_m128_pdl, _SM120)
    cands_default_3072 = [
        cfg
        for _, cfg in TUNING.iterate(
            TUNING.configure(
                _make_w4a8_query(
                    num_tokens=3072, autotune_effort=AutotuneEffort.DEFAULT
                ),
                device=_SM120,
            )
        )
    ]
    cands_audit_3072 = [
        cfg
        for _, cfg in TUNING.iterate(
            TUNING.configure(
                _make_w4a8_query(num_tokens=3072, autotune_effort=AutotuneEffort.AUDIT),
                device=_SM120,
            )
        )
    ]
    assert d3072 in cands_default_3072
    assert all(
        cfg.split_phase_pdl is False
        for cfg in cands_default_3072
        if cfg.dynamic_tile_m == 128
    )
    assert any(
        cfg.dynamic_tile_m == 128 and cfg.split_phase_pdl is True
        for cfg in cands_audit_3072
    )

    # DEFAULT effort prunes W4A8 search space cleanly; AUDIT restores exhaustive search.
    cands_default_512 = [
        cfg
        for _, cfg in TUNING.iterate(
            TUNING.configure(
                _make_w4a8_query(
                    num_tokens=512, autotune_effort=AutotuneEffort.DEFAULT
                ),
                device=_SM120,
            )
        )
    ]
    cands_audit_512 = [
        cfg
        for _, cfg in TUNING.iterate(
            TUNING.configure(
                _make_w4a8_query(num_tokens=512, autotune_effort=AutotuneEffort.AUDIT),
                device=_SM120,
            )
        )
    ]
    assert d512 in cands_default_512
    assert d512 in cands_audit_512
    assert len(cands_default_512) < len(cands_audit_512)
    assert all(cfg.route_planner == "triton" for cfg in cands_default_512)
    assert all(cfg.dynamic_tile_m in (32, 128) for cfg in cands_default_512)
    assert any(cfg.route_planner == "internal" for cfg in cands_audit_512)
    assert any(cfg.split_phase_pdl is False for cfg in cands_audit_512)
    assert any(
        cfg.dynamic_tile_m == 32 and cfg.packed_m32 is False for cfg in cands_audit_512
    )

    # Sweep across token counts, CSF, prequantized_input, and all AutotuneEffort levels:
    # the heuristic default must never be excluded by efficiency_predicates.
    for m in (1, 8, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 8192):
        for csf in (False, True):
            for prequant in (False, True):
                for effort in (
                    AutotuneEffort.OFF,
                    AutotuneEffort.DEFAULT,
                    AutotuneEffort.AUDIT,
                ):
                    q = _make_w4a8_query(
                        num_tokens=m,
                        csf_inline_scales=csf,
                        prequantized_input=prequant,
                        autotune_effort=effort,
                    )
                    default_cfg = _default_config(q, _SM120)
                    cands = [
                        cfg
                        for _, cfg in TUNING.iterate(TUNING.configure(q, device=_SM120))
                    ]
                    assert default_cfg in cands, (
                        f"default missing for M={m} csf={csf} prequant={prequant} "
                        f"effort={effort}"
                    )


def test_weight_neutral_and_zero_env_var_hygiene():
    root = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x/moe"
    checked_files = [
        root / "_shared/kernels/w4a8_phase1.py",
        root / "_shared/kernels/w4a8_phase2.py",
        root / "_shared/kernels/dynamic/kernel.py",
        root / "_shared/kernels/silu.py",
        root / "_shared/kernels/situ.py",
        root / "_shared/routing.py",
        root / "fused_moe/_impl.py",
        root / "fused_moe/_tuning.py",
        root / "fused_moe/_preparation.py",
    ]
    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_DEFAULT_WEIGHT_PACK,
        W4A8_WEIGHT_PACK_STANDARD,
    )

    assert W4A8_DEFAULT_WEIGHT_PACK == W4A8_WEIGHT_PACK_STANDARD
    forbidden_tokens = (
        "CANONICAL_B_PREPACK",
        "B12X_W4A8_P1_SINGLE_FENCE",
        "B12X_W4A8_P2_TMA_SFB",
        "B12X_W4A8_P2_PROLOGUE_OVERLAP",
        "B12X_MOE_FUSED_ROUTER_TAIL",
        "B12X_W4A8_PACKED_M32",
        "B12X_W4A8_PDL_SPLIT",
        "B12X_MOE_W4A8_COMPACT_SEARCH",
    )
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"forbidden symbol {tok!r} found in {path}"
        lines = text.splitlines()
        for lineno, line in enumerate(lines):
            if "e2m1x8_to_qmma_e2m1x8_presplit(" in line:
                window = "\n".join(lines[max(0, lineno - 6) : lineno + 1])
                assert "canonical_presplit" in window, (
                    f"unguarded e2m1x8_to_qmma_e2m1x8_presplit() at {path}:{lineno + 1}"
                )


def test_w4a8_moe_materialized_phase_cluster_budgets() -> None:
    from b12x.moe._shared.kernels.dynamic.kernel import (
        _compute_dynamic_frontend_clusters,
        _dynamic_reserve_ctas_per_sm,
    )
    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
    from b12x.moe.fused_moe import _impl

    p1 = W4A8MaterializedPhase1Kernel(source_tile_m=128)
    p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128)
    assert p1.launch_cta_budget == 2
    assert p2.launch_cta_budget == 2

    # SM120 (188 SMs) with reserve_sms=2: reservation is honored once (186 * 2 = 372 CTAs).
    eff_mac_r2 = _impl._apply_dynamic_reserve_sms(
        188, num_sm=188, blocks_per_sm=1, reserve_sms=2
    )
    assert eff_mac_r2 == 186
    launch_mac_r2, launch_res_r2 = _impl._resolve_dynamic_launch_cluster_args(
        188,
        eff_mac_r2,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=128,
        reserve_sms=2,
    )
    assert (launch_mac_r2, launch_res_r2) == (188, 2)
    assert (launch_mac_r2 - launch_res_r2) * p1.launch_cta_budget == 372
    assert (
        _compute_dynamic_frontend_clusters(
            launch_mac_r2,
            launch_res_r2,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
        )
        == 186
    )

    # SM120 (188 SMs) with reserve_sms=0 (fused or post-join solo Phase 2): 376 CTAs.
    launch_mac_r0, launch_res_r0 = _impl._resolve_dynamic_launch_cluster_args(
        188,
        188,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=128,
        reserve_sms=0,
    )
    assert (launch_mac_r0, launch_res_r0) == (188, 0)
    assert launch_mac_r0 * p2.launch_cta_budget == 376
    # Cooperative frontend without explicit reservation retains -8 deadlock guard.
    assert (
        _compute_dynamic_frontend_clusters(
            188,
            0,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
        )
        == 180
    )

    # Explicit reserve_sms > 0 with clamped unreserved_mac or odd cluster_delta
    # returns sentinel -1 so cooperative frontend uses effective_mac without -8 fallback.
    clamped_mac, clamped_res = _impl._resolve_dynamic_launch_cluster_args(
        120,
        120,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=128,
        reserve_sms=2,
    )
    assert (clamped_mac, clamped_res) == (120, -1)
    assert (
        _compute_dynamic_frontend_clusters(
            clamped_mac,
            clamped_res,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
        )
        == 120
    )

    odd_mac, odd_res = _impl._resolve_dynamic_launch_cluster_args(
        375,
        372,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        reserve_sms=2,
    )
    assert (odd_mac, odd_res) == (372, -1)
    assert (
        _compute_dynamic_frontend_clusters(
            odd_mac,
            odd_res,
            w4a8_repacked=True,
            tile_m=32,
            external_materialized_fc1=True,
        )
        == 372
    )

    # 2-CTA/SM decode reservation scales cleanly without double-subtracting.
    eff_mac_dec = _impl._apply_dynamic_reserve_sms(
        376, num_sm=188, blocks_per_sm=2, reserve_sms=2
    )
    assert eff_mac_dec == 372
    dec_mac, dec_res = _impl._resolve_dynamic_launch_cluster_args(
        376,
        eff_mac_dec,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        reserve_sms=2,
    )
    assert (dec_mac, dec_res) == (376, 2)
    assert (
        _compute_dynamic_frontend_clusters(
            dec_mac, dec_res, w4a8_repacked=True, tile_m=32
        )
        == 372
    )

    # procedural_npk (blocks_per_sm=1) and w4a8_packed_m32 (launch_cta_budget=4)
    # both keep ctas_per_sm == 1 so reserve_sms scales 1:1 with SM units.
    assert (
        _dynamic_reserve_ctas_per_sm(
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            tile_m=32,
            trellis_codebook="procedural_npk",
        )
        == 1
    )
    npk_mac, npk_res = _impl._resolve_dynamic_launch_cluster_args(
        188,
        186,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        trellis_codebook="procedural_npk",
        reserve_sms=2,
    )
    assert (npk_mac, npk_res) == (188, 2)

    assert (
        _dynamic_reserve_ctas_per_sm(
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            tile_m=32,
            w4a8_packed_m32=True,
        )
        == 1
    )
    pm32_mac, pm32_res = _impl._resolve_dynamic_launch_cluster_args(
        188,
        186,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        w4a8_packed_m32=True,
        reserve_sms=2,
    )
    assert (pm32_mac, pm32_res) == (188, 2)


def test_sm121_preserves_monolithic_m32_and_unpruned_default_choices():
    """SM121 (GB10) promotes mid-batch M32 (<= 16 * E) to packed_m32, preserves large-batch monolithic M32, keeps split_phase_pdl=False, and leaves M32 choices unpruned."""
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "Synthetic SM121")
    for num_tokens, expected_tile_m, expected_packed_m32 in (
        (256, 32, True),
        (512, 128, False),
        (1024, 128, False),
        (2048, 128, False),
        (4096, 32, False),
    ):
        q = _make_w4a8_query(
            num_tokens=num_tokens,
            num_experts=256,
            hidden_size=7168,
            intermediate_size=1024,
            top_k=8,
            prequantized_input=True,
            autotune_effort="default",
        )
        cfg = TUNING.default_config(q, sm121)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == expected_tile_m
        assert cfg.packed_m32 is expected_packed_m32
        assert cfg.split_phase_pdl is False
        choices = [c for _, c in TUNING.choices(q, sm121)]
        assert cfg in choices
        assert any(
            c.backend == "dynamic" and c.dynamic_tile_m == 32 and c.packed_m32 is False
            for c in choices
        )


def test_smem_prequant_route_token_chunked_divisibility_and_explicit_ps_key(
    monkeypatch,
):
    """precomputed_cta_counts rejects live_routes % num_topk != 0 and shares spec-v3 keys."""
    from contextlib import nullcontext
    import torch
    from b12x._lib import compiler as b12x_compiler
    from b12x.moe.fused_moe import _impl

    cpu = torch.device("cpu")
    dummy_i32 = torch.zeros(32, dtype=torch.int32, device=cpu)
    dummy_f32 = torch.zeros(32, dtype=torch.float32, device=cpu)
    buf = torch.zeros(2 * 384, dtype=torch.int32, device=cpu)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="divisible by num_topk"):
        _impl._launch_smem_prequant_route(
            flat_ids=dummy_i32,
            flat_weights=dummy_f32,
            row_counts=dummy_i32,
            expert_write_rows=dummy_i32,
            expert_tile_base=dummy_i32,
            token_map=dummy_i32,
            token_weights=dummy_f32,
            task_expert=dummy_i32,
            task_valid_rows=dummy_i32,
            barrier_count=dummy_i32,
            barrier_epoch=dummy_i32,
            task_head=dummy_i32,
            p2_task_head=dummy_i32,
            live_routes=13,
            gate_tile_cnt=1,
            num_experts=384,
            num_topk=6,
            tile_m=32,
            full_route_plan=True,
            store_pair_idx=False,
            ids_is_i32=True,
            cta_counts_buffer=buf,
            precomputed_cta_counts=True,
        )

    # Exercise both _compile_smem_prequant_route_programs and _launch_smem_prequant_route
    # live on CPU and assert their prefix-scatter compile specs match identically (spec v3
    # with explicit reset_counters/reset_barrier fields).
    compiled_specs: list[tuple[str, object, object]] = []
    monkeypatch.setattr(_impl, "_SMEM_PREQUANT_CACHE", {})
    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())
    monkeypatch.setattr(b12x_compiler, "run_compiled", lambda _fn, _args: None)

    def _fake_compile(kernel, *args, compile_spec=None, **kwargs):
        compiled_specs.append((type(kernel).__name__, kernel, compile_spec))
        return object()

    monkeypatch.setattr(_impl, "b12x_compile", _fake_compile)

    for full_route_plan in (True, False):
        compiled_specs.clear()
        _impl._SMEM_PREQUANT_CACHE.clear()
        _impl._compile_smem_prequant_route_programs(
            dev_idx=0,
            num_experts=384,
            num_topk=6,
            tile_m=32,
            full_route_plan=full_route_plan,
            store_pair_idx=False,
            ids_is_i32=True,
            reset_counters=True,
            token_chunked=True,
            emit_pdl_launch_dependents=True,
        )
        pre_ps = [
            item
            for item in compiled_specs
            if item[0] == "_SmemPrequantRoutePrefixScatterKernel"
        ]
        assert len(pre_ps) == 1
        _, pre_kernel, pre_spec = pre_ps[0]

        compiled_specs.clear()
        _impl._SMEM_PREQUANT_CACHE.clear()
        _impl._launch_smem_prequant_route(
            flat_ids=dummy_i32,
            flat_weights=dummy_f32,
            row_counts=dummy_i32,
            expert_write_rows=dummy_i32,
            expert_tile_base=dummy_i32,
            token_map=dummy_i32,
            token_weights=dummy_f32,
            task_expert=dummy_i32,
            task_valid_rows=dummy_i32,
            barrier_count=dummy_i32,
            barrier_epoch=dummy_i32,
            task_head=dummy_i32,
            p2_task_head=dummy_i32,
            live_routes=12,
            gate_tile_cnt=1,
            num_experts=384,
            num_topk=6,
            tile_m=32,
            full_route_plan=full_route_plan,
            store_pair_idx=False,
            ids_is_i32=True,
            cta_counts_buffer=buf,
            precomputed_cta_counts=True,
            emit_pdl_launch_dependents=True,
        )
        run_ps = [
            item
            for item in compiled_specs
            if item[0] == "_SmemPrequantRoutePrefixScatterKernel"
        ]
        assert len(run_ps) == 1
        _, run_kernel, run_spec = run_ps[0]

        assert pre_spec == run_spec
        assert pre_spec.kernel_id == "moe.smem_prequant_route_prefix_scatter"
        assert pre_spec.version == 3
        assert pre_kernel.reset_counters is True
        assert pre_kernel.reset_barrier is (not full_route_plan)
        assert run_kernel.reset_counters is True
        assert run_kernel.reset_barrier is (not full_route_plan)
        assert '"reset_counters"' in pre_spec.json_key
        assert '"reset_barrier"' in pre_spec.json_key


def _call_launch_dynamic_flat_cpu(
    monkeypatch,
    *,
    num_tokens: int = 512,
    num_experts: int = 384,
    k: int = 5120,
    n: int = 512,
    num_topk: int = 6,
    planned_tile_m: int = 32,
    raw_routes: bool = False,
    packed_m32: bool = False,
    split_phase_pdl: bool = False,
    precomputed_cta_counts: bool = False,
    pdl_enabled: bool = True,
    num_sm: int = 188,
    reserve_sms: int = 0,
    split_phase_launch: int = 0,
):
    """Drive ``_impl._launch_dynamic_flat`` on CPU and capture kernel/route calls."""
    import torch
    from b12x.moe._shared.kernels import w4a8_phase1
    from b12x.moe.fused_moe import _impl

    cpu = torch.device("cpu")
    routed_rows = num_tokens * num_topk
    phys_tiles = max(1, routed_rows // planned_tile_m + num_experts)
    captured: dict[str, object] = {}

    def _fake_get_dynamic_kernel(*args, **kwargs):
        captured["dynamic_kwargs"] = dict(kwargs)
        mac = int(kwargs.get("mac_override") or num_sm)

        def _fake_compiled(*c_args):
            captured["compiled_args"] = c_args

        return _fake_compiled, mac

    def _fake_launch_smem_prequant_route(**kwargs):
        captured["smem_route_kwargs"] = dict(kwargs)

    monkeypatch.setattr(_impl, "_get_dynamic_kernel", _fake_get_dynamic_kernel)
    monkeypatch.setattr(
        _impl, "_launch_smem_prequant_route", _fake_launch_smem_prequant_route
    )
    monkeypatch.setattr(_impl, "get_active_sm_count", lambda _dev: num_sm)
    monkeypatch.setattr(
        _impl, "_get_impl_mac", lambda _backend, routed_rows=None: num_sm
    )
    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(w4a8_phase1, "w4a8_pdl_enabled", lambda _dev=None: pdl_enabled)

    a = torch.zeros((num_tokens, k), dtype=torch.float8_e4m3fn, device=cpu)
    flat_ids = torch.zeros(routed_rows, dtype=torch.int32, device=cpu)
    flat_weights = torch.ones(routed_rows, dtype=torch.float32, device=cpu)
    packed_a_flat = torch.zeros(16, dtype=torch.uint8, device=cpu)
    packed_a_view = packed_a_flat
    scale_flat = torch.zeros((num_tokens, k // 32), dtype=torch.uint8, device=cpu)
    # 16B-aligned buffer large enough for both materialized intermediate and cta_counts.
    mat_bytes = max(
        _impl._dynamic_materialized_intermediate_bytes(
            quant_mode="w4a8_mx",
            rows_padded=phys_tiles * planned_tile_m,
            n=n,
        ),
        128 * num_experts * 4,
    )
    materialized_intermediate = torch.zeros(
        (mat_bytes + 3) // 4, dtype=torch.int32, device=cpu
    )
    ctrl_i32 = torch.zeros(4, dtype=torch.int32, device=cpu)
    vec_e = torch.zeros(num_experts + 1, dtype=torch.int32, device=cpu)
    vec_r = torch.zeros(max(routed_rows, phys_tiles), dtype=torch.int32, device=cpu)
    vec_f = torch.zeros(max(routed_rows, num_experts), dtype=torch.float32, device=cpu)
    dummy_u8 = torch.zeros(64, dtype=torch.uint8, device=cpu)
    dummy_u32 = torch.zeros(64, dtype=torch.int32, device=cpu)
    scatter_rows = routed_rows if raw_routes else num_tokens
    scatter_output = torch.zeros(
        (scatter_rows, k),
        dtype=torch.float32 if raw_routes else torch.bfloat16,
        device=cpu,
    )

    _impl._launch_dynamic_flat(
        a=a,
        flat_ids=flat_ids,
        flat_weights=flat_weights,
        packed_a_flat=packed_a_flat,
        packed_a_view=packed_a_view,
        scale_flat=scale_flat,
        materialized_intermediate=materialized_intermediate,
        barrier_count=ctrl_i32,
        barrier_epoch=ctrl_i32,
        pair_head=ctrl_i32,
        producers_done_count=ctrl_i32,
        all_work_published=ctrl_i32,
        task_head=ctrl_i32,
        task_tail=ctrl_i32,
        task_ready=vec_r,
        task_expert=vec_r,
        task_m_tile=vec_r,
        task_slice_begin=vec_r,
        task_slice_count=vec_r,
        task_valid_rows=vec_r,
        tile_write_count=vec_r,
        w13_fp4=dummy_u8,
        w13_sf=dummy_u8,
        down_fp4=dummy_u8,
        down_sf=dummy_u8,
        sfb_w13_mx=dummy_u8,
        sfb_down_mx=dummy_u8,
        w13_residual=dummy_u8,
        down_residual=dummy_u8,
        w13_rp=dummy_u32,
        w13_sfb_rp=dummy_u32,
        down_rp=dummy_u32,
        down_sfb_rp=dummy_u32,
        row_counts=vec_e,
        expert_write_rows=vec_e,
        expert_tile_base=vec_e,
        input_gs=vec_f[:1],
        w1_alpha=vec_f[:num_experts],
        w2_alpha=vec_f[:num_experts],
        down_input_scale=vec_f[:1],
        scatter_output=scatter_output,
        token_map=vec_r,
        token_weights=vec_f,
        E=num_experts,
        m=num_tokens,
        k=k,
        n=n,
        num_topk=num_topk,
        routed_rows=routed_rows,
        max_rows=routed_rows,
        task_capacity=phys_tiles,
        physical_tiles_capacity=phys_tiles,
        topk_ids_are_i32=True,
        fast_math=False,
        activation="silu",
        quant_mode="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        nvfp4_materialize_intermediate=False,
        csf_inline_scales=False,
        share_input_across_experts=True,
        prequantized_input=True,
        deterministic_output=False,
        raw_routes=raw_routes,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        external_route_plan_requested=True,
        policy_max_active_clusters=0,
        volatile_launch_state=False,
        planned_tile_m=planned_tile_m,
        planned_direct_routing=False,
        planned_num_tokens=num_tokens,
        reserve_sms=reserve_sms,
        split_phase_launch=split_phase_launch,
        precomputed_cta_counts=precomputed_cta_counts,
        split_phase_pdl=split_phase_pdl,
        packed_m32=packed_m32,
    )
    captured["materialized_intermediate"] = materialized_intermediate
    return captured


def test_sm120_w4a8_routes_output_layout_smem_pdl_ld_parity(monkeypatch):
    """Precompile and runtime agree on smem_pdl_ld for BOTH output_layout='token' and 'routes'."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from b12x.moe._shared.kernels import raw_route_sum, w4a8_phase1
    from b12x.moe.fused_moe import _impl, _preparation
    from b12x.moe.fused_moe._tuning import (
        MoeDecodeConfig,
        validate_moe_decode_config,
    )

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120")

    # 1. Tuning / validation: token layout enables packed_m32 & split_phase_pdl;
    #    routes and split_fc1_scales forbid both and never prune split_phase_pdl=False.
    q_token = _make_w4a8_query(
        num_tokens=512,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=512,
        top_k=6,
        prequantized_input=True,
        output_layout="token",
    )
    q_routes = _make_w4a8_query(
        num_tokens=512,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=512,
        top_k=6,
        prequantized_input=True,
        output_layout="routes",
    )
    q_split_fc1 = _make_w4a8_query(
        num_tokens=512,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=512,
        top_k=6,
        prequantized_input=True,
        split_fc1_scales=True,
    )

    cfg_token = TUNING.default_config(q_token, sm120)
    assert cfg_token.dynamic_tile_m == 32
    assert cfg_token.packed_m32 is True
    assert cfg_token.split_phase_pdl is True

    for q_mono in (q_routes, q_split_fc1):
        cfg_mono = TUNING.default_config(q_mono, sm120)
        assert cfg_mono.backend == "dynamic"
        assert cfg_mono.packed_m32 is False
        assert cfg_mono.split_phase_pdl is False
        mono_choices = [c for _, c in TUNING.choices(q_mono, sm120)]
        assert cfg_mono in mono_choices
        assert all(not c.packed_m32 and not c.split_phase_pdl for c in mono_choices)
        for bad_cfg in (
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="triton",
                max_active_clusters=None,
                dynamic_tile_m=32,
                dynamic_route_mode="grouped",
                packed_m32=True,
            ),
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="triton",
                max_active_clusters=None,
                dynamic_tile_m=128,
                dynamic_route_mode="grouped",
                split_phase_pdl=True,
            ),
        ):
            with pytest.raises(ValueError, match="monolithic dynamic backend"):
                validate_moe_decode_config(q_mono, bad_cfg, sm120)

    # 2. Preparation (_program_carriers + _plan_uses_split_materialized_dynamic) vs
    #    runtime (_launch_dynamic_flat) agree on emit_pdl_launch_dependents for BOTH
    #    output_layout="token" and output_layout="routes" (even when split_phase_pdl
    #    or packed_m32 is forced in decode_config).
    monkeypatch.setattr(w4a8_phase1, "w4a8_pdl_enabled", lambda _dev=None: True)
    monkeypatch.setattr(
        raw_route_sum, "compile_raw_route_sum", lambda *_a, **_kw: object()
    )

    for output_layout, tile_m, force_packed, force_pdl, expected_pdl_ld in (
        ("token", 32, True, True, True),
        ("token", 128, False, True, True),
        ("routes", 32, False, False, False),
        ("routes", 32, True, True, False),
        ("routes", 128, False, True, False),
    ):
        prep_smem_pdl_lds: list[bool] = []
        prep_dynamic_devices: list[object] = []

        monkeypatch.setattr(
            _impl,
            "_get_dynamic_kernel",
            lambda *a, **kw: (
                prep_dynamic_devices.append(kw.get("device")),
                (object(), 188),
            )[1],
        )
        monkeypatch.setattr(
            _impl,
            "_compile_smem_prequant_route_programs",
            lambda **kw: (
                prep_smem_pdl_lds.append(bool(kw["emit_pdl_launch_dependents"])),
                (object(),),
            )[1],
        )

        decode_cfg = MoeDecodeConfig(
            backend="dynamic",
            route_planner="triton",
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            packed_m32=force_packed,
            split_phase_pdl=force_pdl,
        )
        weight_plan = SimpleNamespace(
            source_format="fp4_e8m0_k32",
            csf_inline_scales=False,
            trellis_bits=0,
            intermediate_hadamard=False,
            required_weight_layout=lambda _qm: "qmma_repacked",
        )
        caps = SimpleNamespace(
            output_layout=output_layout,
            weight_plan=weight_plan,
            prequantized_input=True,
            w4a16_fast_math=False,
            split_fc1_scales=False,
            skip_zero_scatter=False,
            nrv2_rescale_scales=False,
        )
        dev = torch.device("cuda", 1)
        plan = SimpleNamespace(
            implementation="dynamic",
            quant_mode="w4a8_mx",
            activation="silu",
            weight_E=384,
            k=5120,
            n=512,
            num_topk=6,
            routed_rows=512 * 6,
            max_rows=512 * 6,
            deterministic_output=False,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            decode_config=decode_cfg,
            execution=SimpleNamespace(tile_m=tile_m, tile_n=128),
            device=dev,
        )
        scratch = SimpleNamespace(
            launch_plan=plan,
            full_rotation=False,
            _prewarmed_fused_launches=(),
            _prewarmed_topk_sum_launches=(),
            _mixed_trellis_launches=(),
            _exl3_roofline_launches=None,
            _prewarmed_route_pack_launches=None,
        )

        assert _preparation._plan_uses_split_materialized_dynamic(plan, caps) is (
            output_layout == "token"
        )
        _preparation._program_carriers(
            scratch,
            caps,
            None,
            compact_launches=None,
            nvfp4_decode_tc_launches=None,
            input_scale_count=1,
            intermediate_scale_count=1,
        )
        assert prep_dynamic_devices == [dev, dev]
        assert prep_smem_pdl_lds
        assert set(prep_smem_pdl_lds) == {expected_pdl_ld}

        runtime_cap = _call_launch_dynamic_flat_cpu(
            monkeypatch,
            num_tokens=512,
            num_experts=384,
            k=5120,
            n=512,
            num_topk=6,
            planned_tile_m=tile_m,
            raw_routes=(output_layout == "routes"),
            packed_m32=force_packed,
            split_phase_pdl=force_pdl,
            pdl_enabled=True,
        )
        run_pdl_ld = bool(
            runtime_cap["smem_route_kwargs"]["emit_pdl_launch_dependents"]
        )
        assert run_pdl_ld is expected_pdl_ld
        assert set(prep_smem_pdl_lds) == {run_pdl_ld}

    # 3. compile_fused_moe must enter torch.cuda.device(ordinal).
    entered_ordinals: list[int] = []

    def _track_device(ordinal):
        entered_ordinals.append(int(ordinal))
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "device", _track_device)
    monkeypatch.setattr(
        _preparation,
        "_decode_query",
        lambda _p: SimpleNamespace(source_format="fp4_e8m0_k32"),
    )
    monkeypatch.setattr(
        _preparation,
        "plan_b12x_fp4_moe_weights",
        lambda **_kw: SimpleNamespace(source_format="fp4_e8m0_k32"),
    )
    monkeypatch.setattr(
        _preparation,
        "_lower_caps",
        lambda *_a: SimpleNamespace(),
    )
    fake_scratch = SimpleNamespace(
        launch_plan=SimpleNamespace(implementation="dynamic"),
        full_rotation=False,
        _prewarmed_fused_launches=(),
        _prewarmed_topk_sum_launches=(),
        _mixed_trellis_launches=(),
        _exl3_roofline_launches=(),
        _prewarmed_route_pack_launches=(),
    )
    monkeypatch.setattr(
        _preparation, "plan_tp_moe_scratch", lambda *_a, **_kw: fake_scratch
    )

    def fake_compact_launches(plan, caps, *, w4a8_weight_pack):
        assert w4a8_weight_pack == _preparation.W4A8_DEFAULT_WEIGHT_PACK
        return None

    monkeypatch.setattr(_preparation, "_compact_launches", fake_compact_launches)
    monkeypatch.setattr(_preparation, "_nvfp4_decode_tc_launches", lambda *_a: None)
    monkeypatch.setattr(_preparation, "_program_carriers", lambda *_a, **_kw: ())
    monkeypatch.setattr(_preparation, "attach_programs", lambda obj, *_a: obj)

    _preparation.compile_fused_moe.__wrapped__(
        query_payload={},
        config_payload=TUNING.config_payload(
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="triton",
                max_active_clusters=None,
                dynamic_tile_m=32,
                dynamic_route_mode="grouped",
            )
        ),
        weight_payload={"params_dtype": "torch.bfloat16"},
        scale_counts=(1, 1),
        ordinal=2,
        fp32_atomic_source=_impl._m1_fp32_atomic_source("fp4_e8m0_k32"),
    )
    assert entered_ordinals == [2]


def test_launch_dynamic_flat_packed_m32_and_precomputed_cta_counts_behavior(
    monkeypatch,
):
    """Exercise live _launch_dynamic_flat for packed_m32 blocks_per_sm and precomputed buffer forwarding."""
    # packed_m32 keeps blocks_per_sm=1 (mac_override == num_sm == 188);
    # monolithic M32 (packed_m32=False) uses blocks_per_sm=2 (mac_override == 376).
    cap_packed = _call_launch_dynamic_flat_cpu(
        monkeypatch,
        planned_tile_m=32,
        raw_routes=False,
        packed_m32=True,
        num_sm=188,
    )
    assert cap_packed["dynamic_kwargs"]["mac_override"] == 188

    cap_mono = _call_launch_dynamic_flat_cpu(
        monkeypatch,
        planned_tile_m=32,
        raw_routes=False,
        packed_m32=False,
        num_sm=188,
    )
    assert cap_mono["dynamic_kwargs"]["mac_override"] == 376

    # precomputed_cta_counts=True with materialize_intermediate=False (raw_routes=True)
    # MUST still forward materialized_intermediate as cta_counts_buffer.
    cap_precomp = _call_launch_dynamic_flat_cpu(
        monkeypatch,
        planned_tile_m=32,
        raw_routes=True,
        packed_m32=False,
        precomputed_cta_counts=True,
        num_sm=188,
    )
    smem_kw = cap_precomp["smem_route_kwargs"]
    assert smem_kw["precomputed_cta_counts"] is True
    assert smem_kw["cta_counts_buffer"] is cap_precomp["materialized_intermediate"]
    assert smem_kw["emit_pdl_launch_dependents"] is False


def test_sparse_routing_reuse_never_leaks_or_enables_precomputed_cta_counts(
    monkeypatch,
):
    """Returning routing at M=512 never leaks workspace views and reuse disables precomputed counts."""
    import dataclasses
    from types import SimpleNamespace

    from b12x.moe._shared import routing as routing_mod
    from b12x.moe.fused_moe import _impl, _preparation

    # 1. B12XTopKRouting never exposes a workspace-aliased precomputed_cta_counts field.
    field_names = {f.name for f in dataclasses.fields(_impl.B12XTopKRouting)}
    assert "precomputed_cta_counts" not in field_names

    # 2. Exercise live b12x_sparse_moe_fp4: return_routing=True -> routing=selected reuse.
    class _FakeCudaBuf:
        is_cuda = True

        def __init__(self, t: torch.Tensor):
            self._t = t

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            return 16

        def view(self, dtype):
            return self._t.view(dtype)

    monkeypatch.setattr(routing_mod, "_can_use_cute_route_topk", lambda *a, **kw: True)
    monkeypatch.setattr(
        _impl, "_select_prepared_quant_mode", lambda *a, **kw: "w4a8_mx"
    )

    mat_buf = _FakeCudaBuf(torch.zeros((128 * 384 * 4,), dtype=torch.uint8))

    class _FakeDynamicWorkspace(_impl.TPDynamicWorkspace):
        def __init__(self, buf):
            self.materialized_intermediate = buf

    ws = _FakeDynamicWorkspace(mat_buf)
    hidden = torch.zeros((512, 16), dtype=torch.bfloat16)
    logits = torch.zeros((512, 384), dtype=torch.bfloat16)
    topk_ids = torch.zeros((512, 6), dtype=torch.int32)
    topk_weights = torch.ones((512, 6), dtype=torch.float32)

    recorded_precomputed: list[bool] = []
    recorded_out_cta_counts: list[object] = []

    def _fake_route_experts_fast(
        *, binding, route_topk_launcher=None, out_cta_counts=None
    ):
        recorded_out_cta_counts.append(out_cta_counts)
        return _impl.B12XTopKRouting(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=logits,
            flat_ids=topk_ids.view(-1),
            flat_weights=topk_weights.view(-1),
        )

    def _fake_build_fp4_binding(**kwargs):
        recorded_precomputed.append(bool(kwargs.get("precomputed_cta_counts", False)))
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(_impl, "b12x_route_experts_fast", _fake_route_experts_fast)
    monkeypatch.setattr(_impl, "build_tp_moe_fp4_binding", _fake_build_fp4_binding)
    monkeypatch.setattr(
        _impl, "b12x_moe_fp4", lambda *, binding: torch.zeros_like(hidden)
    )

    experts = SimpleNamespace(num_experts=384, _impl=SimpleNamespace(activation="silu"))
    cfg = _impl.MoeDecodeConfig(
        backend="dynamic", route_planner="triton", max_active_clusters=None
    )

    # Call 1: live routing with return_routing=True enables precomputed_cta_counts.
    b1 = _impl.TPMoESparseFP4Binding(
        scratch=ws,
        hidden_states=hidden,
        experts=experts,
        top_k=6,
        router_logits=logits,
        quant_mode="w4a8_mx",
        decode_config=cfg,
        return_routing=True,
    )
    _, selected = _impl.b12x_sparse_moe_fp4(binding=b1)
    assert isinstance(selected, _impl.B12XTopKRouting)
    assert not hasattr(selected, "precomputed_cta_counts")
    assert recorded_out_cta_counts == [recorded_out_cta_counts[0]]
    assert recorded_out_cta_counts[0] is not None
    assert recorded_out_cta_counts[0].shape == (64, 384)
    assert recorded_precomputed == [True]

    # Call 2: passing returned selected back via routing= MUST force precomputed_cta_counts=False.
    b2 = _impl.TPMoESparseFP4Binding(
        scratch=ws,
        hidden_states=hidden,
        experts=experts,
        routing=selected,
        quant_mode="w4a8_mx",
        decode_config=cfg,
    )
    _impl.b12x_sparse_moe_fp4(binding=b2)
    assert recorded_precomputed == [True, False]

    # 3. Exercise _FusedMoeState.run_sparse: return_routing=True -> routing=selected reuse.
    bound_precomputed: list[bool] = []
    pool = _impl.TPMoEWorkspacePool()
    fake_specs = (SimpleNamespace(shape=(16,), dtype=torch.uint8),)
    caps = SimpleNamespace(
        weight_plan=SimpleNamespace(num_experts=384),
        quant_mode="w4a8_mx",
        num_topk=6,
        k=16,
        activation="silu",
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        swiglu_clamp_after_silu=False,
        apply_router_weight_on_input=False,
        w4a16_fast_math=True,
    )
    fake_scratch = SimpleNamespace(
        caps=caps,
        launch_plan=SimpleNamespace(implementation="dynamic"),
        layout=SimpleNamespace(route_workspace_nbytes=0, core_workspace_nbytes=64),
        _core_workspace_plan=object(),
        scratch_specs=lambda: fake_specs,
        shapes_and_dtypes=lambda: ((16,), torch.uint8),
    )
    route_query = SimpleNamespace(
        score_func="softmax",
        renormalize=True,
        routed_scaling_factor=1.0,
        has_correction_bias=False,
        has_image_correction_bias=False,
        has_image_mask=False,
        has_valid_tokens=False,
    )
    fake_launcher = _CuteRouteTopKLauncher(
        object(), is_bf16=True, compiled_hist=object()
    )
    state = _preparation._FusedMoeState(
        experts=experts,
        scratch=fake_scratch,
        config=cfg,
        route_query=route_query,
        launchers=(),
        route_launcher=fake_launcher,
    )
    monkeypatch.setattr(
        _impl,
        "_map_core_workspace_views",
        lambda *a, **kw: {"materialized_intermediate": mat_buf},
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        _preparation._FusedMoeState,
        "bind",
        lambda self, **kw: (
            bound_precomputed.append(bool(kw.get("precomputed_cta_counts", False)))
            or SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(
        _preparation._FusedMoeState,
        "run",
        lambda self, dense: torch.zeros_like(hidden),
    )

    sb1 = _impl.TPMoESparseFP4Binding(
        scratch=pool,
        hidden_states=hidden,
        experts=experts,
        top_k=6,
        router_logits=logits,
        quant_mode="w4a8_mx",
        decode_config=cfg,
        return_routing=True,
    )
    _, selected_prepared = state.run_sparse(sb1)
    assert isinstance(selected_prepared, _impl.B12XTopKRouting)
    assert not hasattr(selected_prepared, "precomputed_cta_counts")
    assert bound_precomputed == [True]

    sb2 = _impl.TPMoESparseFP4Binding(
        scratch=pool,
        hidden_states=hidden,
        experts=experts,
        routing=selected_prepared,
        quant_mode="w4a8_mx",
        decode_config=cfg,
    )
    state.run_sparse(sb2)
    assert bound_precomputed == [True, False]


def test_capacity_4096_warmed_route_launcher_serves_m512_under_frozen_resolution(
    monkeypatch,
):
    """Capacity >= 1024 warmup attaches compiled_hist so M=512 runs with zero JIT under freeze."""
    from types import SimpleNamespace

    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe._shared import routing as routing_mod
    from b12x.moe.fused_moe import _impl, _preparation

    ran_programs: list[object] = []

    class _FakeProgram:
        def __init__(self, name: str):
            self.__b12x_programs__ = (ProgramKey("cute", f"hash_{name}", name),)

        def __call__(self, *args):
            ran_programs.append(self)

    compiled_std = _FakeProgram("route_topk")
    compiled_hist = _FakeProgram("route_topk_hist")
    compile_hist_calls = 0

    def _fake_compile_std(*args, **kwargs):
        return compiled_std

    def _fake_compile_hist(*args, **kwargs):
        nonlocal compile_hist_calls
        compile_hist_calls += 1
        return compiled_hist

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(routing_mod, "_compile_cute_route_topk", _fake_compile_std)
    monkeypatch.setattr(
        routing_mod, "_compile_cute_route_topk_hist", _fake_compile_hist
    )

    # 1. Warmup at capacity=4096 (>= _CUTE_ROUTE_HIST_MAX_TOKENS=1024) MUST prewarm compiled_hist.
    warmed = routing_mod._route_topk_kernel.warmup(
        torch.bfloat16,
        torch.float32,
        torch.int32,
        torch.float32,
        torch.float32,
        torch.float32,
        torch.float32,
        384,
        6,
        6,
        6,
        0,
        0,
        0,
        1.0,
        384,
        torch.int32,
        BLOCK_E=512,
        TOP_K=6,
        TOPK_BLOCK=8,
        RENORMALIZE=True,
        SCORE_FUNC="softmax",
        HAS_CORRECTION_BIAS=False,
        HAS_IMAGE_BIAS=False,
        HAS_VALID_TOKENS=False,
        USE_PDL=True,
        num_warps=4,
        grid=(4096,),
    )
    assert isinstance(warmed, _CuteRouteTopKLauncher)
    assert warmed.compiled_hist is compiled_hist
    assert compile_hist_calls == 1
    assert compiled_hist in warmed.__b12x_dependencies__

    # 2. Under frozen resolution, serving sub-capacity M=512 with out_cta_counts uses warmed.compiled_hist
    #    with ZERO calls to _compile_cute_route_topk_hist and ZERO KernelResolutionFrozenError.
    def _forbid_hist_compile(*args, **kwargs):
        raise AssertionError("unexpected _compile_cute_route_topk_hist under freeze")

    monkeypatch.setattr(
        routing_mod, "_compile_cute_route_topk_hist", _forbid_hist_compile
    )
    monkeypatch.setattr(routing_mod, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(routing_mod, "_can_use_cute_route_topk", lambda *a, **kw: True)
    monkeypatch.setattr(
        routing_mod, "_cute_route_hist_runtime_args", lambda *a, **kw: ("args",)
    )
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())

    class _FakeCudaTensor:
        is_cuda = True

        def __init__(self, t: torch.Tensor, *, data_ptr_override: int | None = None):
            self._t = t
            self._ptr = data_ptr_override
            self.device = torch.device("cuda", 0)

        @property
        def ndim(self) -> int:
            return self._t.ndim

        @property
        def shape(self):
            return self._t.shape

        @property
        def dtype(self):
            return self._t.dtype

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def stride(self, dim=None):
            return self._t.stride() if dim is None else self._t.stride(dim)

        def data_ptr(self) -> int:
            return self._t.data_ptr() if self._ptr is None else self._ptr

    logits_cpu = torch.zeros((512, 384), dtype=torch.bfloat16)
    topk_logits_cpu = torch.empty((512, 6), dtype=torch.float32)
    topk_ids_cpu = torch.empty((512, 6), dtype=torch.int32)
    topk_weights_cpu = torch.empty((512, 6), dtype=torch.float32)
    cta_counts_cpu = torch.zeros((64, 384), dtype=torch.int32)

    logits = _FakeCudaTensor(logits_cpu)
    topk_logits = _FakeCudaTensor(topk_logits_cpu)
    topk_ids = _FakeCudaTensor(topk_ids_cpu)
    topk_weights = _FakeCudaTensor(topk_weights_cpu)
    cta_counts = _FakeCudaTensor(cta_counts_cpu, data_ptr_override=64)

    with kernel_resolution_guard("test_frozen_sub_capacity"):
        route_topk(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            renormalize=True,
            out_cta_counts=cta_counts,
            _launcher=warmed,
        )
    assert ran_programs == [compiled_hist]

    # 3. Defense-in-depth: _FusedMoeState.run_sparse with compiled_hist=None cleanly falls back
    #    to out_cta_counts=None / precomputed_cta_counts=False under freeze.
    class _FakeCudaBuf:
        is_cuda = True

        def __init__(self, t: torch.Tensor):
            self._t = t

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            return 16

        def view(self, dtype):
            return self._t.view(dtype)

    seen_out_counts: list[object] = []
    seen_precomp: list[bool] = []
    mat_buf = _FakeCudaBuf(torch.zeros((128 * 384 * 4,), dtype=torch.uint8))
    hidden = torch.zeros((512, 16), dtype=torch.bfloat16)
    pool = _impl.TPMoEWorkspacePool()
    fake_specs = (SimpleNamespace(shape=(16,), dtype=torch.uint8),)
    caps = SimpleNamespace(
        weight_plan=SimpleNamespace(num_experts=384),
        quant_mode="w4a8_mx",
        num_topk=6,
        k=16,
        activation="silu",
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        swiglu_clamp_after_silu=False,
        apply_router_weight_on_input=False,
        w4a16_fast_math=True,
    )
    fake_scratch = SimpleNamespace(
        caps=caps,
        launch_plan=SimpleNamespace(implementation="dynamic"),
        layout=SimpleNamespace(route_workspace_nbytes=0, core_workspace_nbytes=64),
        _core_workspace_plan=object(),
        scratch_specs=lambda: fake_specs,
        shapes_and_dtypes=lambda: ((16,), torch.uint8),
    )
    route_query = SimpleNamespace(
        score_func="softmax",
        renormalize=True,
        routed_scaling_factor=1.0,
        has_correction_bias=False,
        has_image_correction_bias=False,
        has_image_mask=False,
        has_valid_tokens=False,
    )
    cfg = _impl.MoeDecodeConfig(
        backend="dynamic", route_planner="triton", max_active_clusters=None
    )
    experts = SimpleNamespace(num_experts=384, _impl=SimpleNamespace(activation="silu"))
    state_no_hist = _preparation._FusedMoeState(
        experts=experts,
        scratch=fake_scratch,
        config=cfg,
        route_query=route_query,
        launchers=(),
        route_launcher=_CuteRouteTopKLauncher(
            compiled_std, is_bf16=True, compiled_hist=None
        ),
    )
    monkeypatch.setattr(
        _impl,
        "_map_core_workspace_views",
        lambda *a, **kw: {"materialized_intermediate": mat_buf},
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        _impl,
        "_select_sparse_routing",
        lambda binding, launcher, *, out_cta_counts=None: (
            seen_out_counts.append(out_cta_counts)
            or _impl.B12XTopKRouting(
                topk_weights=topk_weights_cpu,
                topk_ids=topk_ids_cpu,
                router_logits=logits_cpu,
            )
        ),
    )
    monkeypatch.setattr(
        _preparation._FusedMoeState,
        "bind",
        lambda self, **kw: (
            seen_precomp.append(bool(kw.get("precomputed_cta_counts", False)))
            or SimpleNamespace(**kw)
        ),
    )
    monkeypatch.setattr(
        _preparation._FusedMoeState,
        "run",
        lambda self, dense: torch.zeros_like(hidden),
    )
    with kernel_resolution_guard("test_frozen_no_hist_fallback"):
        state_no_hist.run_sparse(
            _impl.TPMoESparseFP4Binding(
                scratch=pool,
                hidden_states=hidden,
                experts=experts,
                top_k=6,
                router_logits=logits_cpu,
                quant_mode="w4a8_mx",
                decode_config=cfg,
            )
        )
    assert seen_out_counts == [None]
    assert seen_precomp == [False]

    # 4. Nit #1: route_topk rejects unaligned (data_ptr % 16 != 0) out_cta_counts.
    unaligned_counts = _FakeCudaTensor(cta_counts_cpu, data_ptr_override=68)
    with pytest.raises(ValueError, match="16B-aligned"):
        route_topk(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            renormalize=True,
            out_cta_counts=unaligned_counts,
        )


def test_split_phase_launch_reserve_sms_post_join_vs_csf_only(monkeypatch):
    """split_for_pre_phase2 drops reserve_sms on Phase 2; split_dynamic_csf-only preserves it."""
    import inspect

    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
    from b12x.moe.fused_moe import _impl

    # Verify the exact split-phase dispatch invariant inside b12x_moe_fp4:
    # phase2_kwargs sets reserve_sms=0 ONLY when split_for_pre_phase2 is True.
    src = inspect.getsource(_impl.b12x_moe_fp4)
    assert (
        "phase2_kwargs = (\n"
        '                {**dynamic_launch_kwargs, "reserve_sms": 0}\n'
        "                if split_for_pre_phase2\n"
        "                else dynamic_launch_kwargs\n"
        "            )"
    ) in src
    assert "_launch_dynamic(**phase2_kwargs, split_phase_launch=2)" in src

    # Verify dynamic/kernel.py no longer unconditionally overrides phase2_clusters
    # on split_phase_launch == 2 (reserve_sms flows through phase1_clusters -> phase2_clusters).
    call_src = inspect.getsource(MoEDynamicKernelBackend.__call__)
    assert "phase2_clusters = phase1_clusters" in call_src

    # Exercise live _launch_dynamic_flat with reserve_sms=2 vs reserve_sms=0 on split_phase_launch=2:
    # - split_dynamic_csf-only (reserve_sms=2 passed to Phase 2) preserves launch_reserve_sms=2.
    # - split_for_pre_phase2 (reserve_sms=0 passed to Phase 2) launches at full width (188, 0).
    cap_csf_p2 = _call_launch_dynamic_flat_cpu(
        monkeypatch,
        planned_tile_m=128,
        raw_routes=False,
        packed_m32=False,
        num_sm=188,
        reserve_sms=2,
        split_phase_launch=2,
    )
    assert cap_csf_p2["dynamic_kwargs"]["mac_override"] == 188
    assert cap_csf_p2["compiled_args"][-5] == 2

    cap_join_p2 = _call_launch_dynamic_flat_cpu(
        monkeypatch,
        planned_tile_m=128,
        raw_routes=False,
        packed_m32=False,
        num_sm=188,
        reserve_sms=0,
        split_phase_launch=2,
    )
    assert cap_join_p2["dynamic_kwargs"]["mac_override"] == 188
    assert cap_join_p2["compiled_args"][-5] == 0


def test_dynamic_route_plan_payloads_packed_m32_full_route_plan_parity(monkeypatch):
    """Nit #3: _dynamic_route_plan_payloads sets full_route_plan=True for packed_m32."""
    from types import SimpleNamespace

    from b12x.moe.fused_moe import _impl, _preparation

    monkeypatch.setattr(_impl, "_w4a8_dynamic_materialized_enabled", lambda **kw: True)
    plan = SimpleNamespace(
        implementation="dynamic",
        weight_E=4096,
        num_topk=6,
        routed_rows=512 * 6,
        k=7168,
        quant_mode="w4a8_mx",
        activation="silu",
        deterministic_output=False,
        decode_config=SimpleNamespace(route_planner="triton"),
    )
    dynamic_pm32 = {
        "external_route_plan": True,
        "prequantized_input": True,
        "raw_routes": False,
        "w4a8_repacked": True,
        "w4a8_n64_repacked": False,
        "direct_routing": False,
        "share_input_across_experts": True,
        "n": 1024,
        "planned_tile_m": 32,
        "packed_m32": True,
    }
    caps = SimpleNamespace(
        weight_plan=SimpleNamespace(trellis_bits=None, trellis_codebook="lut_e4m3")
    )
    monkeypatch.setattr(
        _preparation, "_dynamic_program_arguments", lambda _p, _c: dynamic_pm32
    )
    payloads = _preparation._dynamic_route_plan_payloads(plan, caps)
    assert payloads
    assert all(p["full_route_plan"] is True for p in payloads)

    dynamic_mono = {**dynamic_pm32, "packed_m32": False}
    monkeypatch.setattr(
        _preparation, "_dynamic_program_arguments", lambda _p, _c: dynamic_mono
    )
    payloads_mono = _preparation._dynamic_route_plan_payloads(plan, caps)
    assert payloads_mono
    assert all(p["full_route_plan"] is False for p in payloads_mono)


def test_sm120_small_expert_w4a8_expanded_csf_default_and_sm121_invariance():
    """SM120 keeps expanded CSF scales by default for high-occupancy w4a8_mx M64/M128 prefill when E <= 128 and expanded scales <= 48 MiB."""
    from dataclasses import replace

    from b12x.moe.fused_moe._tuning import (
        _SM120_SMALL_EXPERT_EXPANDED_CSF_MAX_SCALE_BYTES,
        _w4a8_mx_expanded_scale_bytes,
    )

    sm121 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="NVIDIA GB10",
    )
    sm103 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(10, 3),
        sm_count=148,
        product_name="NVIDIA B300",
    )

    # Non-compact BF16 (intermediate % 128 == 0, dynamic_tile_m=64 at r/E=48..64)
    # and compact-N64 prequantized MXFP8 (intermediate % 128 == 64,
    # dynamic_tile_m=128 at r/E=48): SM120 suppresses default inline CSF for
    # E <= 128 whose expanded UE8M0 scale footprint fits within 48 MiB when
    # dynamic_tile_m in {64, 128} and routed_rows > 32 * num_experts, keeps
    # csf_inline_scales=True reachable in TUNING.choices, preserves inline CSF
    # for decode / low-occupancy (<= 32 rows/expert), for E >= 129, and for
    # E <= 128 shapes exceeding 48 MiB, and leaves SM121, SM103, and
    # device=None defaults invariant.
    for hidden_size, intermediate_size, top_k, prequant, expected_tile_m in (
        (2048, 512, 8, False, 64),
        (5120, 576, 6, True, 128),
    ):
        for num_experts in (64, 128):
            # High-occupancy prefill: routed_rows = 48 * num_experts > 32 * num_experts.
            high_tokens = (48 * num_experts) // top_k
            q = _make_w4a8_query(
                num_tokens=high_tokens,
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                csf_inline_scales=True,
                prequantized_input=prequant,
            )
            assert (
                _w4a8_mx_expanded_scale_bytes(q)
                <= _SM120_SMALL_EXPERT_EXPANDED_CSF_MAX_SCALE_BYTES
            )
            cfg_sm120 = TUNING.default_config(q, _SM120)
            validate_moe_decode_config(q, cfg_sm120, _SM120)
            assert cfg_sm120.backend == "dynamic"
            assert cfg_sm120.dynamic_tile_m == expected_tile_m
            assert cfg_sm120.csf_inline_scales is False

            choices_sm120 = [c for _, c in TUNING.choices(q, _SM120)]
            assert cfg_sm120 in choices_sm120
            assert any(c.csf_inline_scales is True for c in choices_sm120)

            cfg_sm121 = TUNING.default_config(q, sm121)
            validate_moe_decode_config(q, cfg_sm121, sm121)
            if prequant or cfg_sm121.dynamic_tile_m == 128:
                # Compact N64 prefill and SM121 W4A8 M128 prefill retain inline CSF.
                assert cfg_sm121.csf_inline_scales is True
            else:
                # Non-compact SM121 M64 dynamic keeps expanded CSF scales.
                assert cfg_sm121.csf_inline_scales is False

            for non_sm120 in (sm103, None):
                cfg_other = TUNING.default_config(q, non_sm120)
                validate_moe_decode_config(q, cfg_other, non_sm120)
                assert cfg_other.csf_inline_scales is False

            # Boundary at <= 32 routed rows/expert (and decode M=16): inline CSF is preserved on SM120.
            for low_tokens in (16, (32 * num_experts) // top_k):
                q_low = _make_w4a8_query(
                    num_tokens=low_tokens,
                    num_experts=num_experts,
                    top_k=top_k,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    csf_inline_scales=True,
                    prequantized_input=prequant,
                )
                cfg_low = TUNING.default_config(q_low, _SM120)
                validate_moe_decode_config(q_low, cfg_low, _SM120)
                assert cfg_low.csf_inline_scales is True

        # Expert tables above the 128-expert L2 threshold retain inline CSF in M64/M128 prefill.
        for num_experts, large_tokens in ((129, (48 * 129) // top_k), (384, 2560)):
            q_large = _make_w4a8_query(
                num_tokens=large_tokens,
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                csf_inline_scales=True,
                prequantized_input=prequant,
            )
            cfg_sm120_large = TUNING.default_config(q_large, _SM120)
            validate_moe_decode_config(q_large, cfg_sm120_large, _SM120)
            assert cfg_sm120_large.dynamic_tile_m in {64, 128}
            assert cfg_sm120_large.csf_inline_scales is True

    # Compact-N64 BF16 micro (M=1, 4, 16) and dynamic M16 (M=128) keep inline CSF on SM120.
    for low_tokens in (1, 4, 16, 128):
        q_compact_bf16 = _make_w4a8_query(
            num_tokens=low_tokens,
            num_experts=128,
            top_k=6,
            hidden_size=5120,
            intermediate_size=576,
            csf_inline_scales=True,
            prequantized_input=False,
        )
        cfg_compact_bf16 = TUNING.default_config(q_compact_bf16, _SM120)
        validate_moe_decode_config(q_compact_bf16, cfg_compact_bf16, _SM120)
        assert cfg_compact_bf16.csf_inline_scales is True

    # Non-compact BF16 M64 boundary (45 MiB <= 48 MiB): E=128, top_k=3, H=5120,
    # inter=768 at M=1536 (r/E=36) and M=2048 (r/E=48) switches to expanded CSF
    # while M=1024 (r/E=24, dynamic_tile_m=32) stays inline.
    for m_tok, exp_inline in ((1024, True), (1536, False), (2048, False)):
        q_768 = _make_w4a8_query(
            num_tokens=m_tok,
            num_experts=128,
            top_k=3,
            hidden_size=5120,
            intermediate_size=768,
            csf_inline_scales=True,
            prequantized_input=False,
        )
        assert _w4a8_mx_expanded_scale_bytes(q_768) == 45 * 1024 * 1024
        cfg_768 = TUNING.default_config(q_768, _SM120)
        validate_moe_decode_config(q_768, cfg_768, _SM120)
        assert cfg_768.csf_inline_scales is exp_inline

    # Additional small-expert shapes within 48 MiB stay on expanded CSF:
    # Qwen-style (E=128, H=4096, I=768 -> 36 MiB) and wide-I E=64 (E=64, H=5120, I=1536 -> 45 MiB).
    for num_experts, top_k, hidden_size, intermediate_size, expected_mib in (
        (128, 8, 4096, 768, 36),
        (64, 6, 5120, 1536, 45),
    ):
        q_small = _make_w4a8_query(
            num_tokens=(48 * num_experts) // top_k,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            csf_inline_scales=True,
            prequantized_input=False,
        )
        assert _w4a8_mx_expanded_scale_bytes(q_small) == expected_mib * 1024 * 1024
        cfg_small = TUNING.default_config(q_small, _SM120)
        validate_moe_decode_config(q_small, cfg_small, _SM120)
        assert cfg_small.dynamic_tile_m in {64, 128}
        assert cfg_small.csf_inline_scales is False

    # Wide-hidden E <= 128 shapes exceeding 48 MiB keep inline CSF on SM120:
    # MiniMax-M3 (E=128, top_k=4, H=6144, I=768 -> 54 MiB) across M=1024..2048,
    # plus wider shapes (E=128, H=5120, I=1024 -> 60 MiB; E=128, H=7168, I=2048 -> 168 MiB).
    for m_tok, expected_tile in ((1024, 32), (1280, 64), (1536, 64), (2048, 64)):
        q_minimax = _make_w4a8_query(
            num_tokens=m_tok,
            num_experts=128,
            top_k=4,
            hidden_size=6144,
            intermediate_size=768,
            csf_inline_scales=True,
            prequantized_input=False,
        )
        assert _w4a8_mx_expanded_scale_bytes(q_minimax) == 54 * 1024 * 1024
        cfg_minimax = TUNING.default_config(q_minimax, _SM120)
        validate_moe_decode_config(q_minimax, cfg_minimax, _SM120)
        assert cfg_minimax.backend == "dynamic"
        assert cfg_minimax.dynamic_tile_m == expected_tile
        assert cfg_minimax.csf_inline_scales is True

    for hidden_size, intermediate_size, expected_mib in (
        (5120, 1024, 60),
        (7168, 2048, 168),
    ):
        q_wide = _make_w4a8_query(
            num_tokens=1536,
            num_experts=128,
            top_k=4,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            csf_inline_scales=True,
            prequantized_input=False,
        )
        assert _w4a8_mx_expanded_scale_bytes(q_wide) == expected_mib * 1024 * 1024
        cfg_wide = TUNING.default_config(q_wide, _SM120)
        validate_moe_decode_config(q_wide, cfg_wide, _SM120)
        assert cfg_wide.dynamic_tile_m == 64
        assert cfg_wide.csf_inline_scales is True

    # Ungated relu2 uses intermediate_size FC1 rows instead of 2 * intermediate_size:
    # E=128, H=6144, I=768 ungated is 36 MiB (2/3 of 54 MiB).
    q_ungated = replace(
        _make_w4a8_query(
            num_tokens=1536,
            num_experts=128,
            top_k=4,
            hidden_size=6144,
            intermediate_size=768,
            csf_inline_scales=True,
            prequantized_input=False,
        ),
        activation="relu2",
    )
    assert _w4a8_mx_expanded_scale_bytes(q_ungated) == 36 * 1024 * 1024

    # SM121 non-compact M16/M32 inline CSF default remains unchanged for E in {64, 128}.
    for num_experts in (64, 128):
        q_sm121 = _make_w4a8_query(
            num_tokens=16,
            num_experts=num_experts,
            top_k=8,
            hidden_size=2048,
            intermediate_size=512,
            csf_inline_scales=True,
            prequantized_input=False,
        )
        cfg_sm121 = TUNING.default_config(q_sm121, sm121)
        validate_moe_decode_config(q_sm121, cfg_sm121, sm121)
        assert cfg_sm121.csf_inline_scales is True

    # NVFP4 queries at E in {64, 128} are unaffected by the SM120 w4a8_mx guard.
    for num_experts in (64, 128):
        q_nvfp4 = replace(
            _make_w4a8_query(
                num_tokens=16,
                num_experts=num_experts,
                top_k=8,
                hidden_size=2048,
                intermediate_size=512,
                csf_inline_scales=True,
                prequantized_input=False,
            ),
            quant_mode="nvfp4",
            quant_modes=("nvfp4",),
            source_format="nvfp4",
            csf_inline_scales_versioned=True,
        )
        cfg_nvfp4_sm120 = TUNING.default_config(q_nvfp4, _SM120)
        validate_moe_decode_config(q_nvfp4, cfg_nvfp4_sm120, _SM120)
        assert cfg_nvfp4_sm120.csf_inline_scales is True
