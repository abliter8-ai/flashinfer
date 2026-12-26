"""Contract, numerical parity, and CUDA-graph tests for clamped-ReLU2 W4A8-MX MoE.

Covers ``nonlinearity="clamped_relu2"`` with ``relu2_clamp_scale`` on
``PackedSourceFormat.MXFP4_E8M0_K32`` + ``ActivationMode.A8``:

* CPU contract tests: ``ActivationSpec`` validation, fail-closed rejection on
  unsupported quantization modes and scale compression, cache-key
  specialization, and tile/backend policy selection.
* SM12x GPU numerical parity tests: clamp saturation and scale sensitivity,
  synthetic ``(E=512, top_k=10, K=768, N in {4096, 2048, 1024})`` across
  ``M in (1, 4, 16, 64, 256, 1024)``, explicit dynamic tile overrides
  (``M16/M32/M64/M128``), inactive route masking, ``output_layout="routes"``,
  direct ``MoEMicroKernelClampedRelu2`` (logical E8M0 K32 scales), real
  Mistral NemoChonk Nano Layer 5 safetensors checkpoint weights (TP1/TP2/TP4),
  and frozen ``PreparationSession`` CUDA-graph capture/replay with zero
  dynamic allocations.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from b12x.moe import fused_moe as fm
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_relu2_clamp_scale_for_activation,
)
from b12x.moe._shared.kernels.reference import (
    _apply_block_scales,
    _dequant_fp4,
    _e8m0_scales_to_float,
    _make_fp4_lut,
    compare_to_reference,
    moe_reference_w4a8_mx,
)
from b12x.moe._shared.kernels.relu2 import (
    MoEDynamicKernelClampedRelu2,
    MoEMicroKernelClampedRelu2,
)
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackendPhase1,
    MoETinyDecodeKernelBackendPhase2,
)
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe.fused_moe import _impl
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

from .conftest import require_b12x

_NEMOCHONK_SNAPSHOT_ENV = "B12X_NEMOCHONK_SNAPSHOT"
_NEMOCHONK_E = 512
_NEMOCHONK_TOP_K = 10
_NEMOCHONK_K = 768
_NEMOCHONK_N_TP1 = 4096
_NEMOCHONK_CLAMP_SCALE = 16.0
_NEMOCHONK_ROUTED_SCALE = 3.16


def _expected_default_clamped_relu2_impl(
    device: torch.device,
    *,
    num_tokens: int,
    intermediate_size: int,
    num_experts: int,
    hidden_size: int = _NEMOCHONK_K,
    deterministic: bool = False,
) -> str:
    if deterministic:
        return "dynamic"
    micro_cap = 8 if num_experts >= 256 else 4
    if num_tokens > micro_cap:
        return "dynamic"
    if (
        torch.cuda.get_device_capability(device) == (12, 1)
        and hidden_size >= 768
        and hidden_size % 256 == 0
        and intermediate_size % 128 == 0
        and (
            (intermediate_size >= 3072 and num_tokens >= 3)
            or (intermediate_size >= 2048 and num_tokens >= 6)
        )
    ):
        return "dynamic"
    return "micro"


def _sm120_device() -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=170,
    )


def _mistral_clamped_relu2_reference(
    x_bf16: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_sf: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    clamp_scale: float,
    output_layout: str = "token",
) -> torch.Tensor:
    """Reference matching Mistral's ``moe.py`` BF16-clamped squared ReLU."""
    num_experts, intermediate, _ = w1_fp4.shape
    hidden = w2_fp4.shape[1]
    m, top_k = topk_ids.shape
    device = x_bf16.device
    lut = _make_fp4_lut(device)
    if output_layout == "routes":
        out = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=device)
    else:
        out = torch.zeros((m, hidden), dtype=torch.float32, device=device)

    active = [
        int(e) for e in torch.unique(topk_ids).tolist() if 0 <= int(e) < num_experts
    ]
    for eid in active:
        route_mask = topk_ids == eid
        token_mask = route_mask.any(dim=1)
        w1_deq = _apply_block_scales(
            _dequant_fp4(w1_fp4[eid], intermediate, hidden, lut),
            _e8m0_scales_to_float(w1_sf[eid]),
            intermediate,
            hidden,
            block_size=32,
        ).to(torch.bfloat16)
        w2_deq = _apply_block_scales(
            _dequant_fp4(w2_fp4[eid], hidden, intermediate, lut),
            _e8m0_scales_to_float(w2_sf[eid]),
            hidden,
            intermediate,
            block_size=32,
        ).to(torch.bfloat16)

        xs = x_bf16[token_mask]
        fc1 = torch.nn.functional.linear(xs, w1_deq)
        clamped = (clamp_scale * torch.tanh(fc1.float() / clamp_scale)).to(fc1.dtype)
        act = torch.relu(clamped).square()
        down = torch.nn.functional.linear(act, w2_deq).float()

        if output_layout == "routes":
            tok_indices = torch.nonzero(token_mask, as_tuple=False).squeeze(-1)
            for local_i, tok_i in enumerate(tok_indices.tolist()):
                slots = torch.nonzero(route_mask[tok_i], as_tuple=False).squeeze(-1)
                out[tok_i, slots] = down[local_i]
        else:
            rw = (topk_weights.float() * route_mask.float()).sum(dim=1)[token_mask]
            out[token_mask] += rw.unsqueeze(1) * down

    return out.to(torch.bfloat16)


def _prepare_w4a8_clamped_relu2_experts(
    *,
    w1_fp4: torch.Tensor,
    w1_sf: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_sf: torch.Tensor,
    clamp_scale: float,
) -> fm.PreparedExperts:
    num_experts, intermediate, _ = w1_fp4.shape
    hidden = w2_fp4.shape[1]
    ones = torch.ones(num_experts, dtype=torch.float32, device=w1_fp4.device)
    weight_plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity=CLAMPED_RELU2,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=clamp_scale,
        ),
        geometry=fm.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        ),
    )
    return fm.prepare_weights(
        plan=weight_plan,
        weights=fm.PackedWeights(
            w13=w1_fp4.clone(),
            w13_block_scales=w1_sf.clone(),
            w13_global_scales=ones.clone(),
            w2=w2_fp4.clone(),
            w2_block_scales=w2_sf.clone(),
            w2_global_scales=ones.clone(),
        ),
    )


def _run_prepared_clamped_relu2(
    *,
    experts: fm.PreparedExperts,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output_layout: str = "token",
    override: fm.MoeDecodeConfig | None = None,
    fast_math: bool = False,
) -> tuple[torch.Tensor, fm.Binding]:
    m, hidden = a.shape
    top_k = topk_ids.shape[1]
    device = a.device
    plan = fm.plan_execution(
        experts=experts,
        capacity=fm.ExecutionCapacity(
            max_tokens=m,
            top_k=top_k,
            output_layout=output_layout,
        ),
        routing=fm.RoutingSpec(),
        invocation={"fast_math": fast_math},
        override=override,
    )
    out_shape = (m, top_k, hidden) if output_layout == "routes" else (m, hidden)
    output = torch.empty(out_shape, dtype=a.dtype, device=device)

    def primer(state):
        sc = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        bd = state.bind(
            a=a,
            experts=experts,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((plan.request(name=f"clamped-m{m}", prepare_call=primer),))
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan.scratch_specs()
        )
        session.freeze()
        binding = fm.bind(
            plan,
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        fm.run(binding=binding)
        torch.cuda.synchronize()
    return output, binding


def _load_real_nemochonk_layer5(device: torch.device):
    snapshot_env = os.environ.get(_NEMOCHONK_SNAPSHOT_ENV)
    if not snapshot_env:
        pytest.skip(
            f"Set {_NEMOCHONK_SNAPSHOT_ENV} to a local NemoChonk snapshot directory to run real checkpoint parity"
        )
    snapshot_dir = Path(snapshot_env)
    if not snapshot_dir.is_dir():
        pytest.skip(f"NemoChonk checkpoint snapshot not found at {snapshot_dir}")
    safetensors = pytest.importorskip("safetensors")
    shard1 = snapshot_dir / "consolidated-00001-of-00004.safetensors"
    shard2 = snapshot_dir / "consolidated-00002-of-00004.safetensors"
    if not shard1.is_file() or not shard2.is_file():
        pytest.skip("NemoChonk safetensors shards 1-2 not present locally")

    with safetensors.safe_open(os.fspath(shard1), framework="pt", device="cpu") as f1:
        router_bias = f1.get_tensor("layers.5.router_biases").to(device)
    with safetensors.safe_open(os.fspath(shard2), framework="pt", device="cpu") as f2:
        gate_w = f2.get_tensor("layers.5.gate.weight").to(device)
        down_proj_w = f2.get_tensor("layers.5.routed_expert_down_proj.weight").to(
            device
        )
        w1_fp4 = torch.stack(
            [
                f2.get_tensor(f"layers.5.experts.{e}.w1.weight")
                for e in range(_NEMOCHONK_E)
            ],
            dim=0,
        ).to(device)
        w1_sf = torch.stack(
            [
                f2.get_tensor(f"layers.5.experts.{e}.w1.weight_scale")
                for e in range(_NEMOCHONK_E)
            ],
            dim=0,
        ).to(device)
        w2_fp4 = torch.stack(
            [
                f2.get_tensor(f"layers.5.experts.{e}.w2.weight")
                for e in range(_NEMOCHONK_E)
            ],
            dim=0,
        ).to(device)
        w2_sf = torch.stack(
            [
                f2.get_tensor(f"layers.5.experts.{e}.w2.weight_scale")
                for e in range(_NEMOCHONK_E)
            ],
            dim=0,
        ).to(device)
    return gate_w, router_bias, down_proj_w, w1_fp4, w1_sf, w2_fp4, w2_sf


# ---------------------------------------------------------------------------
# CPU contract, fail-closed, cache-key, and policy tests
# ---------------------------------------------------------------------------


def test_activation_spec_clamped_relu2_validation():
    assert not is_gated_moe_activation(CLAMPED_RELU2)
    assert moe_activation_w1_rows(CLAMPED_RELU2, 4096) == 4096

    spec = fm.ActivationSpec(
        mode=fm.ActivationMode.A8,
        nonlinearity=CLAMPED_RELU2,
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=16,
    )
    assert spec.nonlinearity == CLAMPED_RELU2
    assert spec.relu2_clamp_scale == 16.0
    assert type(spec.relu2_clamp_scale) is float

    for bad_scale in (None, 0.0, -1.0, float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="relu2_clamp_scale"):
            fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity=CLAMPED_RELU2,
                io_dtype=torch.bfloat16,
                relu2_clamp_scale=bad_scale,
            )

    for bad_type in (True, False, "16.0"):
        with pytest.raises(TypeError, match="relu2_clamp_scale"):
            fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity=CLAMPED_RELU2,
                io_dtype=torch.bfloat16,
                relu2_clamp_scale=bad_type,  # type: ignore[arg-type]
            )

    for other_act in ("relu2", "silu", "situ", "geglu"):
        with pytest.raises(ValueError, match="relu2_clamp_scale"):
            fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity=other_act,
                io_dtype=torch.bfloat16,
                relu2_clamp_scale=16.0,
            )

    with pytest.raises(ValueError, match="swiglu_limit"):
        fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity=CLAMPED_RELU2,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=16.0,
            swiglu_limit=7.0,
        )

    assert normalize_relu2_clamp_scale_for_activation("relu2", None) is None
    assert normalize_relu2_clamp_scale_for_activation(CLAMPED_RELU2, 16.0) == 16.0


@pytest.mark.parametrize("intermediate_size", (4096, 2048, 1024))
def test_plan_weights_w4a8_mx_clamped_relu2_tp_shapes(intermediate_size: int):
    plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity=CLAMPED_RELU2,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        ),
        geometry=fm.MoEGeometry(
            num_experts=_NEMOCHONK_E,
            hidden_size=_NEMOCHONK_K,
            intermediate_size=intermediate_size,
        ),
    )
    assert plan._impl.quant_modes == frozenset({"w4a8_mx"})
    assert plan._impl.activation == CLAMPED_RELU2


def test_plan_weights_clamped_relu2_fails_closed_on_unsupported_backends():
    geom = fm.MoEGeometry(num_experts=16, hidden_size=768, intermediate_size=1024)
    a16_act = fm.ActivationSpec(
        mode=fm.ActivationMode.A16,
        nonlinearity=CLAMPED_RELU2,
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=16.0,
    )
    a8_act = fm.ActivationSpec(
        mode=fm.ActivationMode.A8,
        nonlinearity=CLAMPED_RELU2,
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=16.0,
    )

    for fmt in (
        fm.PackedSourceFormat.MXFP4_E8M0_K32,
        fm.PackedSourceFormat.MODELOPT_NVFP4,
    ):
        with pytest.raises(ValueError, match="clamped_relu2"):
            fm.plan_weights(
                source=fm.PackedSource(format=fmt),
                activation=a16_act,
                geometry=geom,
            )

    for fmt in (
        fm.PackedSourceFormat.MXFP8_E8M0_K32,
        fm.PackedSourceFormat.MXFP6_E8M0_K32,
    ):
        with pytest.raises(ValueError):
            fm.plan_weights(
                source=fm.PackedSource(format=fmt),
                activation=a8_act,
                geometry=geom,
            )

    accepted_csf = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=a8_act,
        geometry=geom,
        constraints=fm.WeightPlanConstraints(scale_compression="csf"),
    )
    assert accepted_csf.scale_compression == "csf"

    unaligned_geom = fm.MoEGeometry(
        num_experts=16, hidden_size=768, intermediate_size=1088
    )
    with pytest.raises(ValueError, match="CSF scale compression"):
        fm.plan_weights(
            source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
            activation=a8_act,
            geometry=unaligned_geom,
            constraints=fm.WeightPlanConstraints(scale_compression="csf"),
        )


def test_tiny_decode_micro_dynamic_cache_keys_and_policy():
    assert _impl._tiny_decode_supports(
        num_tokens=1,
        k=_NEMOCHONK_K,
        n=_NEMOCHONK_N_TP1,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=16.0,
    )
    assert _impl._tiny_decode_supports(
        num_tokens=4,
        k=_NEMOCHONK_K,
        n=1024,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=16.0,
    )
    assert not _impl._tiny_decode_supports(
        num_tokens=5,
        k=_NEMOCHONK_K,
        n=1024,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=16.0,
    )
    for num_experts in (256, _NEMOCHONK_E):
        for num_tokens in (5, 6, 7, 8):
            assert _impl._tiny_decode_supports(
                num_tokens=num_tokens,
                k=_NEMOCHONK_K,
                n=2048,
                activation=CLAMPED_RELU2,
                relu2_clamp_scale=16.0,
                num_experts=num_experts,
            )
    assert not _impl._tiny_decode_supports(
        num_tokens=9,
        k=_NEMOCHONK_K,
        n=2048,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=16.0,
        num_experts=_NEMOCHONK_E,
    )
    for num_experts in (64, 128, 255):
        assert not _impl._tiny_decode_supports(
            num_tokens=5,
            k=_NEMOCHONK_K,
            n=2048,
            activation=CLAMPED_RELU2,
            relu2_clamp_scale=16.0,
            num_experts=num_experts,
        )
    assert not _impl._tiny_decode_supports(
        num_tokens=5,
        k=512,
        n=2048,
        activation="silu",
        num_experts=_NEMOCHONK_E,
    )
    assert _impl._w4a8_mx_micro_supported(
        num_tokens=8,
        k=_NEMOCHONK_K,
        n=2048,
        num_topk=_NEMOCHONK_TOP_K,
        weight_E=_NEMOCHONK_E,
        activation=CLAMPED_RELU2,
        source_format="fp4_e8m0_k32",
        relu2_clamp_scale=16.0,
    )
    assert not _impl._w4a8_mx_micro_supported(
        num_tokens=8,
        k=_NEMOCHONK_K,
        n=2048,
        num_topk=_NEMOCHONK_TOP_K,
        weight_E=128,
        activation=CLAMPED_RELU2,
        source_format="fp4_e8m0_k32",
        relu2_clamp_scale=16.0,
    )
    assert not _impl._w4a8_mx_micro_supported(
        num_tokens=5,
        k=512,
        n=2048,
        num_topk=_NEMOCHONK_TOP_K,
        weight_E=_NEMOCHONK_E,
        activation="silu",
        source_format="fp4_e8m0_k32",
    )
    assert not _impl._tiny_decode_supports(
        num_tokens=1,
        k=_NEMOCHONK_K,
        n=1024,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=None,
    )
    assert not _impl._tiny_decode_supports(
        num_tokens=1,
        k=_NEMOCHONK_K,
        n=1024,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=250.0,
    )

    p1 = MoETinyDecodeKernelBackendPhase1(activation=CLAMPED_RELU2)
    p1.configure(1, _NEMOCHONK_K, _NEMOCHONK_N_TP1, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    assert p1._c["fc1_kt_per_task"] == 2
    assert p1._c["fc1_ktg"] == 3
    assert p1._c["inter_stride"] == _NEMOCHONK_N_TP1

    p1_pdl = MoETinyDecodeKernelBackendPhase1(activation=CLAMPED_RELU2, use_pdl=True)
    p1_pdl.configure(1, _NEMOCHONK_K, _NEMOCHONK_N_TP1, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    assert p1.__cache_key__ != p1_pdl.__cache_key__

    p1_m8 = MoETinyDecodeKernelBackendPhase1(activation=CLAMPED_RELU2)
    p1_m8.configure(8, _NEMOCHONK_K, 2048, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    assert p1_m8._c["rt"] == 8 * _NEMOCHONK_TOP_K
    assert p1_m8.grid_x == 8 * _NEMOCHONK_TOP_K * (2048 // 256) * 3
    with pytest.raises(ValueError, match="1 <= m <= 8"):
        p1_m8.configure(9, _NEMOCHONK_K, 2048, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    with pytest.raises(ValueError, match="1 <= m <= 4"):
        p1_m8.configure(5, _NEMOCHONK_K, 2048, _NEMOCHONK_TOP_K, 128)
    with pytest.raises(ValueError, match="1 <= m <= 4"):
        MoETinyDecodeKernelBackendPhase1(activation="silu").configure(
            5, 512, 2048, _NEMOCHONK_TOP_K, _NEMOCHONK_E
        )

    with pytest.raises(ValueError, match="phase 2 only"):
        MoETinyDecodeKernelBackendPhase2.__bases__[0](
            activation=CLAMPED_RELU2,
            compile_time_phase=1,
            relu2_clamp_scale=16.0,
        )

    p2_a = MoETinyDecodeKernelBackendPhase2(
        activation=CLAMPED_RELU2, relu2_clamp_scale=16.0
    )
    p2_b = MoETinyDecodeKernelBackendPhase2(
        activation=CLAMPED_RELU2, relu2_clamp_scale=8.0
    )
    p2_pdl = MoETinyDecodeKernelBackendPhase2(
        activation=CLAMPED_RELU2, relu2_clamp_scale=16.0, use_pdl=True
    )
    p2_a.configure(1, _NEMOCHONK_K, 1024, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    p2_b.configure(1, _NEMOCHONK_K, 1024, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    p2_pdl.configure(1, _NEMOCHONK_K, 1024, _NEMOCHONK_TOP_K, _NEMOCHONK_E)
    assert p2_a.__cache_key__ != p2_b.__cache_key__
    assert p2_a.__cache_key__ != p2_pdl.__cache_key__

    m_a = MoEMicroKernelClampedRelu2(
        16,
        (64, 128),
        1,
        relu2_clamp_scale=16.0,
        a8_mx_mode=True,
        scale_format="e8m0_k32",
        e8m0_scale_layout="logical",
    )
    m_b = MoEMicroKernelClampedRelu2(
        16,
        (64, 128),
        1,
        relu2_clamp_scale=8.0,
        a8_mx_mode=True,
        scale_format="e8m0_k32",
        e8m0_scale_layout="logical",
    )
    assert m_a.__cache_key__ != m_b.__cache_key__

    d = MoEDynamicKernelClampedRelu2(
        16,
        (16, 128),
        relu2_clamp_scale=16.0,
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
    )
    assert d.is_clamped_relu2 and not d.is_gated and d.relu2_clamp_scale == 16.0

    # W4A8 clamped_relu2 uses the full M16/M32/M64 split-materialized ladder
    # and explicit planned_tile_m permits M64 and M128.
    assert _impl._select_dynamic_tile_mn(
        1024 * 10,
        _NEMOCHONK_N_TP1,
        "w4a8_mx",
        num_experts=_NEMOCHONK_E,
        activation=CLAMPED_RELU2,
        compute_capability=_sm120_device().compute_capability,
    ) == (32, 128)
    assert _impl._select_dynamic_tile_mn(
        2048 * 10,
        _NEMOCHONK_N_TP1,
        "w4a8_mx",
        num_experts=_NEMOCHONK_E,
        activation=CLAMPED_RELU2,
        compute_capability=_sm120_device().compute_capability,
    ) == (64, 128)
    assert _impl._select_dynamic_tile_mn(
        4096 * 10,
        _NEMOCHONK_N_TP1,
        "w4a8_mx",
        num_experts=_NEMOCHONK_E,
        activation=CLAMPED_RELU2,
        compute_capability=_sm120_device().compute_capability,
    ) == (64, 128)
    assert _impl._select_dynamic_tile_mn(
        1024 * 10,
        _NEMOCHONK_N_TP1,
        "w4a8_mx",
        num_experts=_NEMOCHONK_E,
        activation=CLAMPED_RELU2,
        planned_tile_m=64,
    ) == (64, 128)
    assert _impl._select_dynamic_tile_mn(
        1024 * 10,
        _NEMOCHONK_N_TP1,
        "w4a8_mx",
        num_experts=_NEMOCHONK_E,
        activation=CLAMPED_RELU2,
        planned_tile_m=128,
    ) == (128, 128)


def test_w4a8_materialized_phase1_clamped_relu2_contract_and_policy():
    from b12x.moe.fused_moe._tuning import (
        MoeDecodeQuery,
        _default_config,
        _packed_m32_eligible,
        _split_phase_pdl_eligible,
    )
    from b12x.preparation import FrozenMapping

    # Ungated clamped_relu2 Phase 1 halves B+SFB SMEM per stage across every
    # source tile size and stays strictly within 2-CTA/SM (48 KiB) and 4-CTA/SM
    # (24 KiB for M32) SMEM residency ceilings.
    for source_tile_m in (16, 32, 64, 128):
        cta_budget = 4 if source_tile_m == 32 else 2
        p1_gated = W4A8MaterializedPhase1Kernel(
            activation="silu",
            source_tile_m=source_tile_m,
            cta_budget=cta_budget,
            n256_tma_b=(source_tile_m in (32, 128)),
        )
        p1_c16 = W4A8MaterializedPhase1Kernel(
            activation=CLAMPED_RELU2,
            relu2_clamp_scale=16.0,
            source_tile_m=source_tile_m,
            cta_budget=cta_budget,
            n256_tma_b=(source_tile_m in (32, 128)),
        )
        p1_c8 = W4A8MaterializedPhase1Kernel(
            activation=CLAMPED_RELU2,
            relu2_clamp_scale=8.0,
            source_tile_m=source_tile_m,
            cta_budget=cta_budget,
            n256_tma_b=(source_tile_m in (32, 128)),
        )
        assert p1_c16.is_clamped_relu2 and not p1_c16.is_gated
        assert p1_c16.relu2_clamp_scale == 16.0
        assert p1_c16.stage_bytes == (
            p1_gated.stage_bytes - p1_gated.b_payload_bytes - p1_gated.sfb_bytes
        )
        assert p1_c16.shared_words * 4 <= (24576 if source_tile_m == 32 else 49152)
        assert p1_c16.__cache_key__ != p1_gated.__cache_key__
        assert p1_c16.__cache_key__ != p1_c8.__cache_key__

    # Fail-closed validation on invalid clamped_relu2 Phase 1 options.
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        W4A8MaterializedPhase1Kernel(activation=CLAMPED_RELU2, relu2_clamp_scale=None)
    with pytest.raises(ValueError, match="swiglu_limit"):
        W4A8MaterializedPhase1Kernel(
            activation=CLAMPED_RELU2, relu2_clamp_scale=16.0, swiglu_limit=7.0
        )
    with pytest.raises(ValueError, match="n64_repacked"):
        W4A8MaterializedPhase1Kernel(
            activation=CLAMPED_RELU2, relu2_clamp_scale=16.0, n64_repacked=True
        )
    with pytest.raises(ValueError, match="trellis_bits"):
        W4A8MaterializedPhase1Kernel(
            activation=CLAMPED_RELU2, relu2_clamp_scale=16.0, trellis_bits=4
        )

    # Dynamic wrapper propagates clamped_relu2, TMA, packed_m32, and PDL into
    # split-materialized Phase 1 and Phase 2 kernels.
    d_m64 = MoEDynamicKernelClampedRelu2(
        16,
        (64, 128),
        relu2_clamp_scale=16.0,
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        share_input_across_experts=True,
        materialize_intermediate=True,
        num_topk=_NEMOCHONK_TOP_K,
    )
    assert d_m64.w4a8_m64_materialized and d_m64.w4a8_split_materialized
    assert d_m64.materialized_phase1_kernel.is_clamped_relu2
    assert d_m64.materialized_phase1_kernel.relu2_clamp_scale == 16.0

    d_m128 = MoEDynamicKernelClampedRelu2(
        16,
        (128, 128),
        relu2_clamp_scale=16.0,
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n256_tma=True,
        w4a8_l2_multitile=True,
        share_input_across_experts=True,
        materialize_intermediate=True,
        num_topk=_NEMOCHONK_TOP_K,
    )
    assert d_m128.w4a8_m128_materialized and d_m128.materialized_phase1_kernel.use_tma_b
    assert d_m128.materialized_phase1_kernel.is_clamped_relu2

    d_m32_pdl = MoEDynamicKernelClampedRelu2(
        16,
        (32, 128),
        relu2_clamp_scale=16.0,
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_packed_m32=True,
        w4a8_n256_tma=True,
        w4a8_pdl=True,
        w4a8_pdl_split=True,
        external_route_plan=True,
        prequantized_input=True,
        share_input_across_experts=True,
        materialize_intermediate=True,
        num_topk=_NEMOCHONK_TOP_K,
    )
    assert d_m32_pdl.w4a8_m32_materialized and d_m32_pdl.w4a8_pdl
    assert d_m32_pdl.materialized_phase1_kernel.cta_budget == 4
    assert d_m32_pdl.materialized_phase1_kernel.use_pdl
    assert d_m32_pdl.materialized_phase2_kernel.use_pdl

    # Structural predicates and SM120 default policy admit clamped_relu2 across
    # M32 (packed_m32), M64, M128, external route plans, and split-phase PDL.
    assert _impl._w4a8_dynamic_dense_candidate(
        quant_mode="w4a8_mx",
        activation=CLAMPED_RELU2,
        routed_rows=2048 * _NEMOCHONK_TOP_K,
        num_experts=_NEMOCHONK_E,
        k=_NEMOCHONK_K,
        n=2048,
        deterministic_output=False,
    )
    assert _impl._w4a8_dynamic_decode_candidate(
        quant_mode="w4a8_mx",
        activation=CLAMPED_RELU2,
        routed_rows=40,
        num_experts=_NEMOCHONK_E,
        n=2048,
        deterministic_output=False,
    )
    assert _impl._dynamic_external_route_plan_supported(
        quant_mode="w4a8_mx",
        activation=CLAMPED_RELU2,
        routed_rows=2048 * _NEMOCHONK_TOP_K,
        planned_tile_m=128,
        dynamic_route_mode="grouped",
        deterministic_output=False,
        prequantized_input=True,
    )
    assert _impl._w4a8_packed_m32_enabled(
        quant_mode="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        trellis_bits=0,
        materialize_intermediate=True,
        tile_m=32,
        activation=CLAMPED_RELU2,
        packed_m32=True,
    )

    sm120 = _sm120_device()
    for num_tokens, expected_tile_m, expected_packed_m32 in (
        (1024, 32, True),
        (2048, 64, False),
    ):
        q = MoeDecodeQuery(
            quant_mode="w4a8_mx",
            quant_modes=("w4a8_mx",),
            source_format="fp4_e8m0_k32",
            activation=CLAMPED_RELU2,
            io_dtype="bfloat16",
            num_experts=_NEMOCHONK_E,
            hidden_size=_NEMOCHONK_K,
            intermediate_size=2048,
            top_k=_NEMOCHONK_TOP_K,
            num_tokens=num_tokens,
            routed_rows=num_tokens * _NEMOCHONK_TOP_K,
            route_num_experts=None,
            route_logits_dtype=None,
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
            fast_math=False,
            numerical_recipe=None,
            controls=FrozenMapping(),
            relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        cfg = _default_config(q, sm120)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == expected_tile_m
        assert cfg.packed_m32 is expected_packed_m32

    q_prequant = MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation=CLAMPED_RELU2,
        io_dtype="bfloat16",
        num_experts=_NEMOCHONK_E,
        hidden_size=_NEMOCHONK_K,
        intermediate_size=2048,
        top_k=_NEMOCHONK_TOP_K,
        num_tokens=1024,
        routed_rows=1024 * _NEMOCHONK_TOP_K,
        route_num_experts=None,
        route_logits_dtype=None,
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
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(),
        prequantized_input=True,
        relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )
    cfg_pq = _default_config(q_prequant, sm120)
    assert cfg_pq.dynamic_tile_m == 32
    assert cfg_pq.route_planner == "triton"
    assert cfg_pq.packed_m32 is True
    assert cfg_pq.split_phase_pdl is True
    assert _packed_m32_eligible(q_prequant, cfg_pq)
    assert _split_phase_pdl_eligible(q_prequant, cfg_pq, sm120)


# ---------------------------------------------------------------------------
# GPU SM12x numerical parity, direct micro, real checkpoint, and CUDA graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", (1, 16))
def test_gpu_clamped_relu2_saturation_and_scale_sensitivity(num_tokens: int):
    device = require_b12x()
    e, k, n, top_k = 16, _NEMOCHONK_K, 1024, _NEMOCHONK_TOP_K
    torch.manual_seed(11)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.full((e, n, k // 32), 126, dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.full((e, k, n // 32), 118, dtype=torch.uint8, device=device)
    ones = torch.ones(e, dtype=torch.float32, device=device)
    # Large input amplitude pushes pre-activations well past clamp_scale=16.
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device) * 4.0
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)

    out_16, b_16 = _run_prepared_clamped_relu2(
        experts=_prepare_w4a8_clamped_relu2_experts(
            w1_fp4=w1_fp4, w1_sf=w1_sf, w2_fp4=w2_fp4, w2_sf=w2_sf, clamp_scale=16.0
        ),
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    out_4, b_4 = _run_prepared_clamped_relu2(
        experts=_prepare_w4a8_clamped_relu2_experts(
            w1_fp4=w1_fp4, w1_sf=w1_sf, w2_fp4=w2_fp4, w2_sf=w2_sf, clamp_scale=4.0
        ),
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    expected_impl = "micro" if num_tokens <= 4 else "dynamic"
    assert b_16.implementation == expected_impl
    assert b_4.implementation == expected_impl

    ref_16 = _mistral_clamped_relu2_reference(
        x, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_ids, topk_weights, clamp_scale=16.0
    )
    ref_4 = _mistral_clamped_relu2_reference(
        x, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_ids, topk_weights, clamp_scale=4.0
    )
    ref_unclamped = moe_reference_w4a8_mx(
        x,
        w1_fp4,
        w1_sf,
        None,
        ones,
        w2_fp4,
        w2_sf,
        None,
        ones,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="relu2",
    )

    ref_16_mx = moe_reference_w4a8_mx(
        x,
        w1_fp4,
        w1_sf,
        None,
        ones,
        w2_fp4,
        w2_sf,
        None,
        ones,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=16.0,
    )
    ref_4_mx = moe_reference_w4a8_mx(
        x,
        w1_fp4,
        w1_sf,
        None,
        ones,
        w2_fp4,
        w2_sf,
        None,
        ones,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=4.0,
    )

    m16 = compare_to_reference(out_16, ref_16)
    m4 = compare_to_reference(out_4, ref_4)
    m_unclamped = compare_to_reference(out_16, ref_unclamped)
    m_cross = compare_to_reference(out_16, out_4)

    assert m16.cos >= 0.995, f"scale=16 mistral parity failed: {m16}"
    assert m4.cos >= 0.995, f"scale=4 mistral parity failed: {m4}"
    if expected_impl == "dynamic":
        m16_mx = compare_to_reference(out_16, ref_16_mx)
        m4_mx = compare_to_reference(out_4, ref_4_mx)
        assert m16_mx.cos >= 0.999, f"scale=16 w4a8_mx oracle failed: {m16_mx}"
        assert m4_mx.cos >= 0.999, f"scale=4 w4a8_mx oracle failed: {m4_mx}"
    assert m_unclamped.normalized_rmse > 0.25, (
        f"clamped_relu2 did not diverge from unclamped relu2: {m_unclamped}"
    )
    assert m_cross.normalized_rmse > 0.50, (
        f"scale=16 and scale=4 outputs did not diverge: {m_cross}"
    )


@pytest.mark.parametrize("intermediate_size", (4096, 2048, 1024))
def test_gpu_synthetic_nemochonk_geometry_parity(intermediate_size: int):
    device = require_b12x()
    e, k, n, top_k = _NEMOCHONK_E, _NEMOCHONK_K, intermediate_size, _NEMOCHONK_TOP_K
    torch.manual_seed(100 + n)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    ones = torch.ones(e, dtype=torch.float32, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    for num_tokens in (1, 4, 16, 64, 256, 1024):
        x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device)
        logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
        vals, topk_ids = torch.topk(logits, top_k, dim=-1)
        topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        topk_ids = topk_ids.to(torch.int32)

        out, binding = _run_prepared_clamped_relu2(
            experts=experts,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        expected_impl = _expected_default_clamped_relu2_impl(
            device,
            num_tokens=num_tokens,
            intermediate_size=n,
            num_experts=e,
            hidden_size=k,
        )
        assert binding.implementation == expected_impl
        if expected_impl == "dynamic":
            if (
                torch.cuda.get_device_capability(device) == (12, 1)
                and num_tokens >= 128
                and num_tokens * top_k > 16 * e
            ):
                expected_tile_m = 128
            else:
                expected_tile_m = (
                    64
                    if num_tokens * top_k >= 36 * e
                    else (32 if num_tokens * top_k > 16 * e else 16)
                )
            assert binding.execution_plan.execution.tile_m == expected_tile_m

        ref_mistral = _mistral_clamped_relu2_reference(
            x,
            w1_fp4,
            w1_sf,
            w2_fp4,
            w2_sf,
            topk_ids,
            topk_weights,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        m_mis = compare_to_reference(out, ref_mistral)
        if expected_impl == "micro":
            assert m_mis.cos >= 0.9995, (
                f"N={n} M={num_tokens} micro vs mistral: {m_mis}"
            )
        else:
            assert m_mis.cos >= 0.9985, (
                f"N={n} M={num_tokens} dynamic vs mistral: {m_mis}"
            )
            if num_tokens <= 64:
                ref_mx = moe_reference_w4a8_mx(
                    x,
                    w1_fp4,
                    w1_sf,
                    None,
                    ones,
                    w2_fp4,
                    w2_sf,
                    None,
                    ones,
                    topk_ids,
                    topk_weights,
                    e,
                    k,
                    n,
                    activation=CLAMPED_RELU2,
                    relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
                )
                m_mx = compare_to_reference(out, ref_mx)
                assert m_mx.cos >= 0.9995, (
                    f"N={n} M={num_tokens} dynamic vs w4a8_mx oracle: {m_mx}"
                )


def test_gpu_dynamic_tiles_routes_and_inactive_masking():
    device = require_b12x()
    e, k, n, top_k = 32, _NEMOCHONK_K, 1024, _NEMOCHONK_TOP_K
    torch.manual_seed(23)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    # Exercise explicit dynamic tile overrides M16/M32/M64/M128 and inactive routes.
    m = 16
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    logits = torch.randn(m, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)
    topk_ids[0, :4] = -1
    topk_ids[5, :] = -1

    ref = _mistral_clamped_relu2_reference(
        x,
        w1_fp4,
        w1_sf,
        w2_fp4,
        w2_sf,
        topk_ids,
        topk_weights,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )
    for tile_m in (16, 32, 64, 128):
        cfg = fm.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
        )
        out, binding = _run_prepared_clamped_relu2(
            experts=experts,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            override=cfg,
        )
        assert binding.execution_plan.execution.tile_m == tile_m
        assert torch.all(out[5] == 0)
        m_mis = compare_to_reference(out, ref)
        assert m_mis.cos >= 0.9985, f"tile_m={tile_m}: {m_mis}"

    # Verify inactive route masking on tiny_decode (M=2) too.
    x_tiny = x[:2].contiguous()
    ids_tiny = topk_ids[:2].clone()
    ids_tiny[1, :] = -1
    wts_tiny = topk_weights[:2].contiguous()
    out_tiny, b_tiny = _run_prepared_clamped_relu2(
        experts=experts,
        a=x_tiny,
        topk_ids=ids_tiny,
        topk_weights=wts_tiny,
    )
    assert b_tiny.implementation == "micro"
    assert torch.all(out_tiny[1] == 0)
    ref_tiny = _mistral_clamped_relu2_reference(
        x_tiny,
        w1_fp4,
        w1_sf,
        w2_fp4,
        w2_sf,
        ids_tiny,
        wts_tiny,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )
    assert compare_to_reference(out_tiny, ref_tiny).cos >= 0.9995

    # Verify unweighted output_layout="routes".
    ids_routes = topk_ids.clone()
    ids_routes[ids_routes < 0] = 0
    out_routes, b_routes = _run_prepared_clamped_relu2(
        experts=experts,
        a=x,
        topk_ids=ids_routes,
        topk_weights=topk_weights,
        output_layout="routes",
    )
    assert b_routes.implementation == "dynamic"
    assert tuple(out_routes.shape) == (m, top_k, k)
    ref_routes = _mistral_clamped_relu2_reference(
        x,
        w1_fp4,
        w1_sf,
        w2_fp4,
        w2_sf,
        ids_routes,
        topk_weights,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        output_layout="routes",
    )
    assert compare_to_reference(out_routes, ref_routes).cos >= 0.9985


@pytest.mark.parametrize("intermediate_size", (1024, 2048, 4096))
def test_gpu_split_materialized_clamped_relu2_parity(intermediate_size: int):
    """Split-materialized M32 (packed_m32), M64, and M128 clamped_relu2 parity across M=16..2048."""
    device = require_b12x()
    e, k, n, top_k = _NEMOCHONK_E, _NEMOCHONK_K, intermediate_size, _NEMOCHONK_TOP_K
    torch.manual_seed(200 + n)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    ones = torch.ones(e, dtype=torch.float32, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    overrides = (
        (
            "packed_m32",
            fm.MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=32,
                dynamic_route_mode="grouped",
                packed_m32=True,
            ),
        ),
        (
            "m64",
            fm.MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=64,
                dynamic_route_mode="grouped",
            ),
        ),
        (
            "m128",
            fm.MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=128,
                dynamic_route_mode="grouped",
            ),
        ),
    )

    for num_tokens in (16, 32, 64, 128, 512, 2048):
        x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device)
        logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
        vals, topk_ids = torch.topk(logits, top_k, dim=-1)
        topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        topk_ids = topk_ids.to(torch.int32)

        ref_mistral = _mistral_clamped_relu2_reference(
            x,
            w1_fp4,
            w1_sf,
            w2_fp4,
            w2_sf,
            topk_ids,
            topk_weights,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        ref_mx = (
            moe_reference_w4a8_mx(
                x,
                w1_fp4,
                w1_sf,
                None,
                ones,
                w2_fp4,
                w2_sf,
                None,
                ones,
                topk_ids,
                topk_weights,
                e,
                k,
                n,
                activation=CLAMPED_RELU2,
                relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
            )
            if num_tokens <= 64
            else None
        )

        # Verify default dispatch (M=2048 -> split-materialized M128 on SM121, M64 on SM120).
        out_def, b_def = _run_prepared_clamped_relu2(
            experts=experts,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        assert b_def.implementation == "dynamic"
        if num_tokens == 2048:
            expected_tile_m = (
                128 if torch.cuda.get_device_capability(device) == (12, 1) else 64
            )
            assert b_def.execution_plan.execution.tile_m == expected_tile_m
        m_def = compare_to_reference(out_def, ref_mistral)
        assert m_def.cos >= 0.9985, f"N={n} M={num_tokens} default: {m_def}"

        # Exercise all three split-materialized regimes explicitly on TP2 (N=2048)
        # and at M in (32, 512, 2048) across N in (1024, 4096).
        if n == 2048 or num_tokens in (32, 512, 2048):
            for label, cfg in overrides:
                out, binding = _run_prepared_clamped_relu2(
                    experts=experts,
                    a=x,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    override=cfg,
                )
                assert binding.implementation == "dynamic"
                assert binding.execution_plan.execution.tile_m == cfg.dynamic_tile_m
                m_mis = compare_to_reference(out, ref_mistral)
                assert m_mis.cos >= 0.9985, (
                    f"N={n} M={num_tokens} {label} vs mistral: {m_mis}"
                )
                if ref_mx is not None:
                    m_mx = compare_to_reference(out, ref_mx)
                    assert m_mx.cos >= 0.9995, (
                        f"N={n} M={num_tokens} {label} vs w4a8_mx oracle: {m_mx}"
                    )


def test_gpu_split_materialized_clamped_relu2_non_256_multiple_n():
    """Verify packed_w13_tiles ceil-div on ungated N % 256 == 128 (N=384)."""
    device = require_b12x()
    e, k, n, top_k, num_tokens = 32, _NEMOCHONK_K, 384, _NEMOCHONK_TOP_K, 64
    torch.manual_seed(384)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device)
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)
    ref = _mistral_clamped_relu2_reference(
        x,
        w1_fp4,
        w1_sf,
        w2_fp4,
        w2_sf,
        topk_ids,
        topk_weights,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )
    for tile_m, packed_m32 in ((32, True), (64, False), (128, False)):
        cfg = fm.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            packed_m32=packed_m32,
        )
        out, _ = _run_prepared_clamped_relu2(
            experts=experts,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            override=cfg,
        )
        metrics = compare_to_reference(out, ref)
        assert metrics.cos >= 0.9985, f"N=384 tile_m={tile_m}: {metrics}"


@pytest.mark.parametrize(
    ("num_tokens", "tile_m", "packed_m32"),
    [(128, 32, True), (512, 128, False), (2048, 64, False)],
)
def test_gpu_split_materialized_clamped_relu2_cuda_graph_zero_alloc(
    num_tokens: int,
    tile_m: int,
    packed_m32: bool,
):
    """Split-materialized M32/M64/M128 clamped_relu2 captures and replays with zero allocs."""
    device = require_b12x()
    e, k, n, top_k = _NEMOCHONK_E, _NEMOCHONK_K, 2048, _NEMOCHONK_TOP_K
    torch.manual_seed(500 + num_tokens + tile_m)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device)
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)
    output = torch.empty(num_tokens, k, dtype=torch.bfloat16, device=device)

    cfg = fm.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped",
        packed_m32=packed_m32,
    )
    plan = fm.plan_execution(
        experts=experts,
        capacity=fm.ExecutionCapacity(max_tokens=num_tokens, top_k=top_k),
        routing=fm.RoutingSpec(deterministic_output=False),
        override=cfg,
    )

    def primer(state):
        sc = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        bd = state.bind(
            a=x,
            experts=experts,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"split-graph-m{num_tokens}-tm{tile_m}-pm32{int(packed_m32)}",
                    prepare_call=primer,
                ),
            )
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan.scratch_specs()
        )
        session.freeze()
        binding = fm.bind(
            plan,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        assert binding.implementation == "dynamic"
        assert binding.execution_plan.execution.tile_m == tile_m

        fm.run(binding=binding)
        torch.cuda.synchronize()
        eager_first = output.clone()

        alloc_before = torch.cuda.memory_allocated(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fm.run(binding=binding)
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == alloc_before

        output.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == alloc_before
        assert compare_to_reference(output, eager_first).cos >= 0.9995

        x.copy_(torch.randn_like(x))
        new_logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
        new_vals, new_ids = torch.topk(new_logits, top_k, dim=-1)
        topk_ids.copy_(new_ids.to(torch.int32))
        topk_weights.copy_(
            torch.softmax(new_vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        )
        output.zero_()
        graph.replay()
        torch.cuda.synchronize()
        replayed_second = output.clone()

        fm.run(binding=binding)
        torch.cuda.synchronize()
        eager_second = output.clone()
        assert compare_to_reference(replayed_second, eager_second).cos >= 0.9995
        assert compare_to_reference(replayed_second, eager_first).cos < 0.5


@pytest.mark.parametrize("num_tokens", (1, 4))
def test_gpu_direct_micro_kernel_clamped_relu2_a8_mx(num_tokens: int):
    device = require_b12x()
    e, k, n, top_k = 16, _NEMOCHONK_K, 1024, _NEMOCHONK_TOP_K
    torch.manual_seed(31 + num_tokens)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    ones = torch.ones(e, dtype=torch.float32, device=device)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device) * 3.0
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)

    compiled, grid_x = _impl._get_micro_kernel(
        e,
        num_tokens,
        k,
        n,
        top_k,
        topk_ids_dtype=torch.int32,
        fast_math=False,
        single_token=(num_tokens == 1),
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        device=device,
        quant_mode="w4a8_mx",
    )
    inter = torch.zeros(num_tokens * top_k * n, dtype=torch.float32, device=device)
    out = torch.zeros(num_tokens, k, dtype=torch.bfloat16, device=device)
    bc = torch.zeros(1, dtype=torch.int32, device=device)
    be = torch.zeros(1, dtype=torch.int32, device=device)
    MoEMicroKernelClampedRelu2.launch(
        compiled,
        x=x,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_sf,
        w1_alphas=ones,
        a1_gscale=ones,
        a2_gscale=ones,
        inter_fp32=inter,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_sf,
        w2_alphas=ones,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        out=out,
        barrier_count=bc,
        barrier_epoch=be,
        m=num_tokens,
        grid_x=grid_x,
    )
    torch.cuda.synchronize()
    ref_mx = moe_reference_w4a8_mx(
        x,
        w1_fp4,
        w1_sf,
        None,
        ones,
        w2_fp4,
        w2_sf,
        None,
        ones,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )
    metrics = compare_to_reference(out, ref_mx)
    assert metrics.cos >= 0.9985, f"direct micro a8_mx M={num_tokens}: {metrics}"


@pytest.mark.parametrize("tp_size", (1, 2, 4))
def test_gpu_real_nemochonk_layer5_checkpoint_parity(tp_size: int):
    device = require_b12x()
    gate_w, router_bias, down_proj_w, w1_full, w1_sf_full, w2_full, w2_sf_full = (
        _load_real_nemochonk_layer5(device)
    )
    n_shard = _NEMOCHONK_N_TP1 // tp_size
    w1_fp4 = w1_full[:, :n_shard, :].contiguous()
    w1_sf = w1_sf_full[:, :n_shard, :].contiguous()
    w2_fp4 = w2_full[:, :, : n_shard // 2].contiguous()
    w2_sf = w2_sf_full[:, :, : n_shard // 32].contiguous()

    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    torch.manual_seed(777 + tp_size)
    for num_tokens in (1, 4, 16, 64, 256, 1024):
        hidden_in = torch.randn(num_tokens, 3072, dtype=torch.bfloat16, device=device)
        x = torch.nn.functional.linear(hidden_in, down_proj_w)
        router_logits = torch.nn.functional.linear(hidden_in, gate_w).float()
        probs = torch.sigmoid(router_logits)
        _, topk_ids = torch.topk(probs + router_bias.float(), _NEMOCHONK_TOP_K, dim=-1)
        selected = torch.gather(probs, 1, topk_ids)
        topk_weights = (
            selected
            / selected.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            * _NEMOCHONK_ROUTED_SCALE
        ).float()
        topk_ids = topk_ids.to(torch.int32)

        out, binding = _run_prepared_clamped_relu2(
            experts=experts,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        ref = _mistral_clamped_relu2_reference(
            x,
            w1_fp4,
            w1_sf,
            w2_fp4,
            w2_sf,
            topk_ids,
            topk_weights,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        metrics = compare_to_reference(out, ref)
        expected_impl = _expected_default_clamped_relu2_impl(
            device,
            num_tokens=num_tokens,
            intermediate_size=n_shard,
            num_experts=_NEMOCHONK_E,
            hidden_size=_NEMOCHONK_K,
        )
        assert binding.implementation == expected_impl
        if expected_impl == "micro":
            assert metrics.cos >= 0.9998, (
                f"real L5 TP{tp_size} M={num_tokens}: {metrics}"
            )
        else:
            assert metrics.cos >= 0.9990, (
                f"real L5 TP{tp_size} M={num_tokens}: {metrics}"
            )


def test_gpu_tiny_decode_sparse_clamped_relu2_m5_to_m8_parity():
    """Verify M=5..8 tiny_decode parity on E=512 clamped_relu2 and dynamic fallback on E=64."""
    device = require_b12x()
    e, k, n, top_k = _NEMOCHONK_E, _NEMOCHONK_K, 2048, _NEMOCHONK_TOP_K
    torch.manual_seed(508)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    for num_tokens in (5, 6, 7, 8):
        # Large input scale exercises both x <= 0 masking and tanh clamp saturation.
        x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device) * 3.0
        logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
        vals, topk_ids = torch.topk(logits, top_k, dim=-1)
        topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        topk_ids = topk_ids.to(torch.int32)
        if num_tokens == 8:
            topk_ids[2, :3] = -1
            topk_ids[7, :] = -1

        expected_default = _expected_default_clamped_relu2_impl(
            device,
            num_tokens=num_tokens,
            intermediate_size=n,
            num_experts=e,
            hidden_size=k,
        )
        out_def, binding_def = _run_prepared_clamped_relu2(
            experts=experts,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        assert binding_def.implementation == expected_default
        if num_tokens == 8:
            assert torch.all(out_def[7] == 0)
        ref = _mistral_clamped_relu2_reference(
            x,
            w1_fp4,
            w1_sf,
            w2_fp4,
            w2_sf,
            topk_ids,
            topk_weights,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        if expected_default == "micro":
            out, binding = out_def, binding_def
        else:
            assert compare_to_reference(out_def, ref).cos >= 0.9985, (
                f"E={e} N={n} M={num_tokens} default dynamic"
            )
            out, binding = _run_prepared_clamped_relu2(
                experts=experts,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                override=fm.MoeDecodeConfig(
                    backend="micro",
                    route_planner="internal",
                    max_active_clusters=None,
                ),
            )
            assert binding.implementation == "micro"
            if num_tokens == 8:
                assert torch.all(out[7] == 0)
        metrics = compare_to_reference(out, ref)
        assert metrics.cos >= 0.9995, f"E={e} N={n} M={num_tokens}: {metrics}"

    # Verify cooperative FC2 staging handles partial 128-K tail tiles (n % 128 != 0)
    # for both fc2_kt_per_task == 2 (n=192) and fc2_kt_per_task == 1 (n=352).
    for n_tail in (192, 352):
        torch.manual_seed(600 + n_tail)
        w1_t = torch.randint(
            0, 256, (e, n_tail, k // 2), dtype=torch.uint8, device=device
        )
        w1_sf_t = torch.randint(
            115, 123, (e, n_tail, k // 32), dtype=torch.uint8, device=device
        )
        w2_t = torch.randint(
            0, 256, (e, k, n_tail // 2), dtype=torch.uint8, device=device
        )
        w2_sf_t = torch.randint(
            115, 123, (e, k, n_tail // 32), dtype=torch.uint8, device=device
        )
        experts_t = _prepare_w4a8_clamped_relu2_experts(
            w1_fp4=w1_t,
            w1_sf=w1_sf_t,
            w2_fp4=w2_t,
            w2_sf=w2_sf_t,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        x_t = torch.randn(8, k, dtype=torch.bfloat16, device=device) * 2.5
        logits_t = torch.randn(8, e, dtype=torch.float32, device=device)
        vals_t, ids_t = torch.topk(logits_t, top_k, dim=-1)
        wts_t = torch.softmax(vals_t, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        ids_t = ids_t.to(torch.int32)
        out_t, b_t = _run_prepared_clamped_relu2(
            experts=experts_t,
            a=x_t,
            topk_ids=ids_t,
            topk_weights=wts_t,
        )
        assert b_t.implementation == "micro"
        ref_t = _mistral_clamped_relu2_reference(
            x_t,
            w1_t,
            w1_sf_t,
            w2_t,
            w2_sf_t,
            ids_t,
            wts_t,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        metrics_t = compare_to_reference(out_t, ref_t)
        assert metrics_t.cos >= 0.9995, f"E={e} N={n_tail} M=8: {metrics_t}"

    # Verify smaller expert counts (E < 256) remain on the dynamic backend at M=8,
    # including n % 128 == 64 (ungated clamped_relu2 must not take compact-N64).
    e_small = 64
    for n_small in (1024, 192):
        torch.manual_seed(700 + n_small)
        w1_s = torch.randint(
            0, 256, (e_small, n_small, k // 2), dtype=torch.uint8, device=device
        )
        w1_sf_s = torch.randint(
            115, 123, (e_small, n_small, k // 32), dtype=torch.uint8, device=device
        )
        w2_s = torch.randint(
            0, 256, (e_small, k, n_small // 2), dtype=torch.uint8, device=device
        )
        w2_sf_s = torch.randint(
            115, 123, (e_small, k, n_small // 32), dtype=torch.uint8, device=device
        )
        experts_s = _prepare_w4a8_clamped_relu2_experts(
            w1_fp4=w1_s,
            w1_sf=w1_sf_s,
            w2_fp4=w2_s,
            w2_sf=w2_sf_s,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        x_s = torch.randn(8, k, dtype=torch.bfloat16, device=device)
        logits_s = torch.randn(8, e_small, dtype=torch.float32, device=device)
        vals_s, ids_s = torch.topk(logits_s, top_k, dim=-1)
        wts_s = torch.softmax(vals_s, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        ids_s = ids_s.to(torch.int32)
        out_s, b_s = _run_prepared_clamped_relu2(
            experts=experts_s,
            a=x_s,
            topk_ids=ids_s,
            topk_weights=wts_s,
        )
        assert b_s.implementation == "dynamic"
        ref_s = _mistral_clamped_relu2_reference(
            x_s,
            w1_s,
            w1_sf_s,
            w2_s,
            w2_sf_s,
            ids_s,
            wts_s,
            clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        )
        assert compare_to_reference(out_s, ref_s).cos >= 0.9985


@pytest.mark.parametrize(
    ("num_tokens", "deterministic"),
    [(1, False), (8, False), (16, False), (16, True)],
)
def test_gpu_cuda_graph_capture_and_replay_zero_alloc(
    num_tokens: int, deterministic: bool
):
    device = require_b12x()
    e, k, n, top_k = _NEMOCHONK_E, _NEMOCHONK_K, _NEMOCHONK_N_TP1, _NEMOCHONK_TOP_K
    torch.manual_seed(90 + num_tokens)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    experts = _prepare_w4a8_clamped_relu2_experts(
        w1_fp4=w1_fp4,
        w1_sf=w1_sf,
        w2_fp4=w2_fp4,
        w2_sf=w2_sf,
        clamp_scale=_NEMOCHONK_CLAMP_SCALE,
    )

    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device)
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)
    output = torch.empty(num_tokens, k, dtype=torch.bfloat16, device=device)

    plan = fm.plan_execution(
        experts=experts,
        capacity=fm.ExecutionCapacity(max_tokens=num_tokens, top_k=top_k),
        routing=fm.RoutingSpec(deterministic_output=deterministic),
    )

    def primer(state):
        sc = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        bd = state.bind(
            a=x,
            experts=experts,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"graph-m{num_tokens}-det{int(deterministic)}",
                    prepare_call=primer,
                ),
            )
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan.scratch_specs()
        )
        session.freeze()
        binding = fm.bind(
            plan,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        expected_impl = _expected_default_clamped_relu2_impl(
            device,
            num_tokens=num_tokens,
            intermediate_size=n,
            num_experts=e,
            hidden_size=k,
            deterministic=deterministic,
        )
        assert binding.implementation == expected_impl

        # Warm up once on stream before capturing.
        fm.run(binding=binding)
        torch.cuda.synchronize()
        eager_first = output.clone()

        alloc_before = torch.cuda.memory_allocated(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fm.run(binding=binding)
        torch.cuda.synchronize()
        alloc_after_capture = torch.cuda.memory_allocated(device)
        assert alloc_after_capture == alloc_before

        output.zero_()
        graph.replay()
        torch.cuda.synchronize()
        alloc_after_replay = torch.cuda.memory_allocated(device)
        assert alloc_after_replay == alloc_before
        if deterministic:
            assert torch.equal(output, eager_first)
        else:
            # Non-deterministic BF16 atomic scatter-add across top_k routes and
            # K/N tiles varies by 1-2 BF16 ULPs across scheduling orders.
            assert compare_to_reference(output, eager_first).cos >= 0.9995

        # Mutate inputs in place and verify replayed output tracks mutated inputs.
        x.copy_(torch.randn_like(x))
        new_logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
        new_vals, new_ids = torch.topk(new_logits, top_k, dim=-1)
        topk_ids.copy_(new_ids.to(torch.int32))
        topk_weights.copy_(
            torch.softmax(new_vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
        )
        output.zero_()
        graph.replay()
        torch.cuda.synchronize()
        replayed_second = output.clone()

        fm.run(binding=binding)
        torch.cuda.synchronize()
        eager_second = output.clone()
        if deterministic:
            assert torch.equal(replayed_second, eager_second)
        else:
            assert compare_to_reference(replayed_second, eager_second).cos >= 0.9995
        assert compare_to_reference(replayed_second, eager_first).cos < 0.5


def test_cpu_nvfp4_and_w4a16_references_handle_clamped_relu2():
    """Shared NVFP4/W4A16 reference helpers fail closed without scale and clamp when given one."""
    from b12x.moe._shared.kernels.reference import (
        moe_reference_f32,
        moe_reference_nvfp4,
        moe_reference_w4a16_f32,
        moe_reference_w4a16_fp4_e8m0_k32,
        trace_moe_reference_nvfp4_route,
    )

    e, m, k, n, top_k = 1, 1, 32, 32, 1
    x = torch.full((m, k), 4.0, dtype=torch.bfloat16)
    # Packed FP4 nibble 0x77 -> (6.0, 6.0) so FC1 output is strongly positive.
    w1_fp4 = torch.full((e, n, k // 2), 0x77, dtype=torch.uint8)
    w2_fp4 = torch.full((e, k, n // 2), 0x22, dtype=torch.uint8)
    # Swizzled E4M3 block scales (128x4 blocks): fill with 1.0 in float8_e4m3fn.
    sf_one = torch.ones((128, 4), dtype=torch.float8_e4m3fn).view(torch.uint8)
    w1_sf = sf_one.unsqueeze(0).clone()
    w2_sf = sf_one.unsqueeze(0).clone()
    w1_e8m0 = torch.full((e, n, k // 32), 127, dtype=torch.uint8)
    w2_e8m0 = torch.full((e, k, n // 32), 127, dtype=torch.uint8)
    alphas = torch.ones((e,), dtype=torch.float32)
    gscale = torch.ones((e,), dtype=torch.float32)
    topk_ids = torch.zeros((m, top_k), dtype=torch.int32)
    topk_weights = torch.ones((m, top_k), dtype=torch.float32)

    # All four reference paths must fail closed when relu2_clamp_scale is omitted.
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        trace_moe_reference_nvfp4_route(
            x,
            w1_fp4,
            w1_sf,
            alphas,
            w2_fp4,
            w2_sf,
            alphas,
            gscale,
            gscale,
            topk_ids,
            topk_weights,
            e,
            k,
            n,
            token_idx=0,
            route_idx=0,
            activation=CLAMPED_RELU2,
        )
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        moe_reference_nvfp4(
            x,
            w1_fp4,
            w1_sf,
            alphas,
            w2_fp4,
            w2_sf,
            alphas,
            gscale,
            gscale,
            topk_ids,
            topk_weights,
            e,
            k,
            n,
            activation=CLAMPED_RELU2,
        )
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        moe_reference_f32(
            x,
            w1_fp4,
            w1_sf,
            alphas,
            w2_fp4,
            w2_sf,
            alphas,
            gscale,
            gscale,
            topk_ids,
            topk_weights,
            e,
            k,
            n,
            activation=CLAMPED_RELU2,
        )
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        moe_reference_w4a16_f32(
            x,
            w1_fp4,
            w1_sf,
            alphas,
            w2_fp4,
            w2_sf,
            alphas,
            topk_ids,
            topk_weights,
            e,
            k,
            n,
            activation=CLAMPED_RELU2,
        )
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        moe_reference_w4a16_fp4_e8m0_k32(
            x,
            w1_fp4,
            w1_e8m0,
            alphas,
            w2_fp4,
            w2_e8m0,
            alphas,
            topk_ids,
            topk_weights,
            e,
            k,
            n,
            activation=CLAMPED_RELU2,
        )

    # With a small clamp scale, each reference produces strictly smaller outputs than unclamped relu2.
    unclamped_nvfp4 = moe_reference_nvfp4(
        x,
        w1_fp4,
        w1_sf,
        alphas,
        w2_fp4,
        w2_sf,
        alphas,
        gscale,
        gscale,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="relu2",
    )
    clamped_nvfp4 = moe_reference_nvfp4(
        x,
        w1_fp4,
        w1_sf,
        alphas,
        w2_fp4,
        w2_sf,
        alphas,
        gscale,
        gscale,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=2.0,
    )
    assert (
        clamped_nvfp4.float().abs().max().item()
        < unclamped_nvfp4.float().abs().max().item()
    )

    unclamped_f32 = moe_reference_f32(
        x,
        w1_fp4,
        w1_sf,
        alphas,
        w2_fp4,
        w2_sf,
        alphas,
        gscale,
        gscale,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="relu2",
    )
    clamped_f32 = moe_reference_f32(
        x,
        w1_fp4,
        w1_sf,
        alphas,
        w2_fp4,
        w2_sf,
        alphas,
        gscale,
        gscale,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=2.0,
    )
    assert clamped_f32.abs().max().item() < unclamped_f32.abs().max().item()

    unclamped_w4a16 = moe_reference_w4a16_f32(
        x,
        w1_fp4,
        w1_sf,
        alphas,
        w2_fp4,
        w2_sf,
        alphas,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="relu2",
    )
    clamped_w4a16 = moe_reference_w4a16_f32(
        x,
        w1_fp4,
        w1_sf,
        alphas,
        w2_fp4,
        w2_sf,
        alphas,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=2.0,
    )
    assert clamped_w4a16.abs().max().item() < unclamped_w4a16.abs().max().item()

    unclamped_k32 = moe_reference_w4a16_fp4_e8m0_k32(
        x,
        w1_fp4,
        w1_e8m0,
        alphas,
        w2_fp4,
        w2_e8m0,
        alphas,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="relu2",
    )
    clamped_k32 = moe_reference_w4a16_fp4_e8m0_k32(
        x,
        w1_fp4,
        w1_e8m0,
        alphas,
        w2_fp4,
        w2_e8m0,
        alphas,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation=CLAMPED_RELU2,
        relu2_clamp_scale=2.0,
    )
    assert clamped_k32.abs().max().item() < unclamped_k32.abs().max().item()


def test_cpu_moe_decode_query_validates_relu2_clamp_scale():
    """_validate_query rejects invalid relu2_clamp_scale on direct MoeDecodeQuery instances."""
    from dataclasses import replace

    from b12x.moe.fused_moe._tuning import MoeDecodeQuery, _validate_query
    from b12x.preparation import FrozenMapping

    base = MoeDecodeQuery(
        quant_mode="w4a8",
        quant_modes=("w4a8",),
        source_format="mxfp4_e8m0_k32",
        activation=CLAMPED_RELU2,
        io_dtype="bfloat16",
        num_experts=64,
        hidden_size=768,
        intermediate_size=1024,
        top_k=8,
        num_tokens=16,
        routed_rows=128,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("w4a8_rp",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(),
        relu2_clamp_scale=16.0,
    )
    _validate_query(base, None)
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        _validate_query(replace(base, relu2_clamp_scale=None), None)
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        _validate_query(replace(base, relu2_clamp_scale=-1.0), None)
    with pytest.raises(ValueError, match="relu2_clamp_scale"):
        _validate_query(replace(base, activation="relu2", relu2_clamp_scale=16.0), None)


def test_cpu_dynamic_packed_input_shapes_ungated_n64():
    """Ungated w4a8_mx activations at n % 128 == 64 must not take gated n64_repack sizing."""
    from b12x.moe.fused_moe._impl import _dynamic_packed_input_shapes

    common = dict(
        quant_mode="w4a8_mx",
        source_format="fp4_e8m0_k32",
        state_E=64,
        k=768,
        n=192,
        num_topk=8,
        routed_rows=64,
        dynamic_rows_padded=256,
        dynamic_tile_m=16,
        deterministic_output=False,
        w4a8_repacked=True,
    )
    token_capacity = 8  # routed_rows // num_topk

    for act in (CLAMPED_RELU2, "relu2"):
        packed_shape, scale_shape = _dynamic_packed_input_shapes(
            activation=act, **common
        )
        assert packed_shape[1] == 256, (
            f"{act} packed_input under-allocated: {packed_shape}"
        )
        assert scale_shape[0] == 256, (
            f"{act} packed_input_scale under-allocated: {scale_shape}"
        )

    gated_packed, gated_scale = _dynamic_packed_input_shapes(
        activation="silu", **common
    )
    assert gated_packed[1] == token_capacity
    assert gated_scale[0] == token_capacity


def test_cpu_clamped_relu2_csf_inline_phase2_eligibility_and_sm121_threshold():
    """Verify clamped_relu2 Phase-2 inline CSF eligibility, SM121 M>=24 threshold, and ungated sections=1."""
    from pathlib import Path
    from types import SimpleNamespace

    from b12x.moe.fused_moe._impl import _w4a8_asym_csf_phase2_core_eligible
    from b12x.moe.fused_moe._tuning import (
        MoeDecodeConfig,
        MoeDecodeQuery,
        _csf_default_config,
    )
    from b12x.preparation import FrozenMapping

    for tile_m in (16, 32, 64, 128):
        assert _w4a8_asym_csf_phase2_core_eligible(
            quant_mode="w4a8_mx",
            source_format="fp4_e8m0_k32",
            activation=CLAMPED_RELU2,
            tile_m=tile_m,
            hidden_size=1536,
            intermediate_size=2816,
        )
    assert not _w4a8_asym_csf_phase2_core_eligible(
        quant_mode="w4a8_mx",
        source_format="fp4_e8m0_k32",
        activation=CLAMPED_RELU2,
        tile_m=16,
        hidden_size=1408,  # not divisible by 256
        intermediate_size=2816,
    )
    assert not _w4a8_asym_csf_phase2_core_eligible(
        quant_mode="w4a8_mx",
        source_format="fp4_e8m0_k32",
        activation=CLAMPED_RELU2,
        tile_m=16,
        hidden_size=1536,
        intermediate_size=2848,  # not divisible by 64
    )

    sm120 = SimpleNamespace(compute_capability=(12, 0), sm_count=188)
    sm121 = SimpleNamespace(compute_capability=(12, 1))
    base_cfg = MoeDecodeConfig(
        backend="dynamic",
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
        route_planner="internal",
        max_active_clusters=None,
    )

    def _make_query(num_tokens: int) -> MoeDecodeQuery:
        return MoeDecodeQuery(
            quant_mode="w4a8_mx",
            quant_modes=("w4a8_mx",),
            source_format="fp4_e8m0_k32",
            activation=CLAMPED_RELU2,
            io_dtype="bfloat16",
            num_experts=512,
            hidden_size=1536,
            intermediate_size=2816,
            top_k=10,
            num_tokens=num_tokens,
            routed_rows=num_tokens * 10,
            route_num_experts=None,
            route_logits_dtype=None,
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
            fast_math=False,
            numerical_recipe=None,
            controls=FrozenMapping(
                {"dynamic_w4a8_materialized": True, "dynamic_w4a8_repacked": True}
            ),
            relu2_clamp_scale=16.0,
            csf_inline_scales=True,
        )

    assert not _csf_default_config(_make_query(16), base_cfg, sm121).csf_inline_phase2
    assert _csf_default_config(_make_query(24), base_cfg, sm121).csf_inline_phase2
    assert _csf_default_config(_make_query(1024), base_cfg, sm121).csf_inline_phase2

    # SM120 non-compact clamped_relu2 defaults stay on csf_inline_phase2=False
    # so wide-prefill autotune pruning never locks out False.
    for sm120_tokens in (1024, 3072, 4096):
        sm120_cfg = _csf_default_config(_make_query(sm120_tokens), base_cfg, sm120)
        assert not sm120_cfg.csf_inline_scales
        assert not sm120_cfg.csf_inline_phase2

    # Confirm ungated MoEDynamicKernelBackend computes sections = 1 rather than hardcoded 2.
    kernel_src = (
        Path(__file__).resolve().parents[3]
        / "flashinfer/experimental/b12x/moe/_shared/kernels/dynamic/kernel.py"
    ).read_text(encoding="utf-8")
    assert "sections = 2 if self.is_gated else 1" in kernel_src
    assert "n = w1_rows // 2 if self.is_gated else w1_rows" in kernel_src


@pytest.mark.parametrize(
    ("num_tokens", "tile_m"),
    [
        (24, 16),
        (1024, 128),
    ],
)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
    reason="SM121-only clamped_relu2 Phase-2 inline CSF parity test",
)
def test_gpu_sm121_clamped_relu2_csf_inline_phase2_parity_and_cudagraph(
    num_tokens: int,
    tile_m: int,
):
    """Compare clamped_relu2 CSF csf_inline_phase2=True vs False + CUDA-graph replay on SM121."""
    device = require_b12x()
    e, k, n, top_k = 32, 1536, 1024, 4
    torch.manual_seed(703 + num_tokens + tile_m)
    w1_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(115, 123, (e, n, k // 32), dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(115, 123, (e, k, n // 32), dtype=torch.uint8, device=device)
    ones = torch.ones(e, dtype=torch.float32, device=device)
    scale_scratch = (torch.empty_like(w1_sf), torch.empty_like(w2_sf))

    weight_plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity=CLAMPED_RELU2,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=_NEMOCHONK_CLAMP_SCALE,
        ),
        geometry=fm.MoEGeometry(num_experts=e, hidden_size=k, intermediate_size=n),
        constraints=fm.WeightPlanConstraints(scale_compression="csf"),
    )
    experts = fm.prepare_weights(
        plan=weight_plan,
        weights=fm.PackedWeights(
            w13=w1_fp4.clone(),
            w13_block_scales=w1_sf.clone(),
            w13_global_scales=ones.clone(),
            w2=w2_fp4.clone(),
            w2_block_scales=w2_sf.clone(),
            w2_global_scales=ones.clone(),
        ),
        scale_scratch=scale_scratch,
    )

    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device)
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)

    def _run_mode(phase2: bool):
        out = torch.empty(num_tokens, k, dtype=torch.bfloat16, device=device)
        cfg = fm.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            csf_inline_scales=False,
            csf_inline_phase2=phase2,
        )
        plan = fm.plan_execution(
            experts=experts,
            capacity=fm.ExecutionCapacity(max_tokens=num_tokens, top_k=top_k),
            routing=fm.RoutingSpec(deterministic_output=False),
            override=cfg,
        )

        def primer(state):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch.scratch_specs()
            )
            bd = state.bind(
                a=x,
                experts=experts,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"csf-p2-m{num_tokens}-tm{tile_m}-p2{int(phase2)}",
                        prepare_call=primer,
                    ),
                )
            )
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in plan.scratch_specs()
            )
            session.freeze()
            binding = fm.bind(
                plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=scratch,
                input_scales_static=True,
            )
            assert binding.implementation == "dynamic"
            assert binding.execution_plan.decode_config.csf_inline_phase2 is phase2
            fm.run(binding=binding)
            torch.cuda.synchronize()
            eager = out.clone()
            if not phase2:
                return eager

            alloc_before = torch.cuda.memory_allocated(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fm.run(binding=binding)
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == alloc_before

            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == alloc_before
            replayed_first = out.clone()

            x_saved = x.clone()
            ids_saved = topk_ids.clone()
            w_saved = topk_weights.clone()
            x.copy_(torch.randn_like(x))
            new_logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
            new_vals, new_ids = torch.topk(new_logits, top_k, dim=-1)
            topk_ids.copy_(new_ids.to(torch.int32))
            topk_weights.copy_(
                torch.softmax(new_vals, dim=-1).float() * _NEMOCHONK_ROUTED_SCALE
            )
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            replayed_second = out.clone()
            fm.run(binding=binding)
            torch.cuda.synchronize()
            eager_second = out.clone()
            x.copy_(x_saved)
            topk_ids.copy_(ids_saved)
            topk_weights.copy_(w_saved)
            return eager, replayed_first, replayed_second, eager_second

    ref = _run_mode(False)
    cand, rep1, rep2, eager2 = _run_mode(True)

    assert torch.isfinite(ref).all() and torch.isfinite(cand).all()
    assert ref.abs().max().item() > 0
    diff = (cand.float() - ref.float()).abs()
    max_abs = diff.max().item()
    rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
    cmp_ref = compare_to_reference(cand, ref)
    print(
        f"SM121 M={num_tokens} T={tile_m}: max_abs={max_abs:.6f} rel_l2={rel_l2:.6f} cos={cmp_ref.cos:.6f}"
    )
    assert max_abs == 0.0 or (rel_l2 <= 1e-2 and cmp_ref.cos >= 0.9999)
    assert compare_to_reference(rep1, cand).cos >= 0.9999
    assert compare_to_reference(rep2, eager2).cos >= 0.9999
    assert compare_to_reference(rep2, cand).cos < 0.5
