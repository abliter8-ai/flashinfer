"""Contract and SM121 GPU parity tests for W4A8-MX M128 prefill defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe.fused_moe._impl import SITU, _heuristic_moe_decode_config
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.quantization import mxfp8
from tests.experimental.b12x.conftest import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000 Blackwell",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=160,
    product_name="NVIDIA B300",
)

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _make_query(
    *,
    num_experts: int = 128,
    hidden_size: int = 4096,
    intermediate_size: int = 768,
    num_tokens: int = 1024,
    top_k: int = 8,
    quant_mode: str = "w4a8_mx",
    source_format: str = "fp4_e8m0_k32",
    activation: str = "silu",
    prequantized_input: bool = False,
    deterministic_output: bool = False,
    output_layout: str = "token",
    apply_router_weight_on_input: bool = False,
    csf_inline_scales: bool = False,
    controls: dict | None = None,
    autotune_effort: str = "default",
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format=source_format,
        activation=activation,
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_tokens=num_tokens,
        top_k=top_k,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=False,
        deterministic_output=deterministic_output,
        output_layout=output_layout,
        swiglu_limit=None,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        w13_layout="w13",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
        controls=FrozenMapping(controls or {}),
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "intermediate_size", "top_k", "num_tokens"),
    [
        (128, 4096, 768, 8, 576),
        (128, 4096, 768, 8, 2048),
        (128, 4096, 1536, 8, 1024),
        (256, 4096, 512, 8, 1152),
        (256, 4096, 512, 8, 4096),
        (128, 4096, 352, 8, 576),
        (128, 4096, 384, 8, 1024),
        (128, 4096, 640, 8, 1024),
        (128, 4096, 1024, 8, 1024),
        (128, 4096, 2048, 8, 2048),
        (384, 4096, 512, 8, 2048),
        (512, 4096, 512, 10, 2048),
    ],
)
@pytest.mark.parametrize("activation", ["silu", SITU])
@pytest.mark.parametrize("prequantized_input", [False, True])
@pytest.mark.parametrize("deterministic_output", [False, True])
def test_sm121_non_compact_w4a8_mx_prefill_selects_m128(
    monkeypatch: pytest.MonkeyPatch,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation: str,
    prequantized_input: bool,
    deterministic_output: bool,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_MATERIALIZED", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_WORK_SOURCE", raising=False)

    query = _make_query(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        activation=activation,
        prequantized_input=prequantized_input,
        deterministic_output=deterministic_output,
    )
    cfg = TUNING.default_config(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    validate_moe_decode_config(query, cfg, _SM121)


def test_sm121_non_compact_w4a8_mx_below_12_rows_per_expert_preserves_m16_and_csf_m32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)

    # Non-CSF r/e = 8 (< 12) with H >= 2*I promotes to packed M32 (not M128);
    # narrow-hidden H < I stays on M16.
    q_pm32 = _make_query(
        num_experts=128, intermediate_size=768, num_tokens=128, top_k=8
    )
    cfg_pm32 = TUNING.default_config(q_pm32, _SM121)
    assert cfg_pm32.backend == "dynamic"
    assert cfg_pm32.dynamic_tile_m == 32
    assert cfg_pm32.packed_m32 is True

    q_m16 = _make_query(
        num_experts=128,
        hidden_size=1024,
        intermediate_size=2048,
        num_tokens=128,
        top_k=8,
    )
    cfg_m16 = TUNING.default_config(q_m16, _SM121)
    assert cfg_m16.backend == "dynamic"
    assert cfg_m16.dynamic_tile_m == 16
    assert cfg_m16.packed_m32 is False

    # Non-CSF r/e = 12, 16, 32, and 36 promote to M128 on SM121.
    for tokens in (192, 256, 512, 576):
        q_m128 = _make_query(
            num_experts=128, intermediate_size=768, num_tokens=tokens, top_k=8
        )
        cfg_m128 = TUNING.default_config(q_m128, _SM121)
        assert cfg_m128.backend == "dynamic"
        assert cfg_m128.dynamic_tile_m == 128

    # CSF r/e = 32 (< 36) retains M32 inline-CSF on SM121.
    q_csf_m32 = _make_query(
        num_experts=128,
        intermediate_size=768,
        num_tokens=512,
        top_k=8,
        csf_inline_scales=True,
    )
    cfg_csf_m32 = TUNING.default_config(q_csf_m32, _SM121)
    assert cfg_csf_m32.backend == "dynamic"
    assert cfg_csf_m32.dynamic_tile_m == 32


@pytest.mark.parametrize(
    ("num_tokens", "expected_tile_m"),
    [(1024, 128), (2048, 128), (4096, 32), (8192, 32)],
)
@pytest.mark.parametrize("prequantized_input", [False, True])
def test_sm121_dsv4_tp2_promotes_m128_through_m2048_and_preserves_m32_above(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    expected_tile_m: int,
    prequantized_input: bool,
) -> None:
    """DSV4 TP2 (E=256, I=1024, silu) promotes prefill through M=2048 to M128 (with inline CSF when CSF-weighted), while M>2048 stays M32 (with phase-2 inline CSF at M>=3072)."""
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)
    query = _make_query(
        num_experts=256,
        hidden_size=7168,
        intermediate_size=1024,
        top_k=8,
        num_tokens=num_tokens,
        activation="silu",
        prequantized_input=prequantized_input,
    )
    cfg = TUNING.default_config(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == expected_tile_m
    assert cfg.packed_m32 is False
    assert cfg.split_phase_pdl is False
    validate_moe_decode_config(query, cfg, _SM121)

    q_csf = replace(query, csf_inline_scales=True)
    cfg_csf = TUNING.default_config(q_csf, _SM121)
    assert cfg_csf.backend == "dynamic"
    assert cfg_csf.dynamic_tile_m == expected_tile_m
    if expected_tile_m == 128:
        assert cfg_csf.csf_inline_scales is True
        assert cfg_csf.csf_inline_phase2 is False
    else:
        assert cfg_csf.csf_inline_scales is False
        assert cfg_csf.csf_inline_phase2 is True
    validate_moe_decode_config(q_csf, cfg_csf, _SM121)


@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "intermediate_size", "top_k", "num_tokens"),
    [
        (128, 4096, 320, 8, 256),
        (128, 4096, 320, 8, 1024),
        (128, 4096, 448, 8, 576),
        (256, 4096, 448, 8, 512),
        (384, 5120, 576, 6, 1024),
        (384, 5120, 576, 6, 2048),
        (384, 5120, 576, 6, 4096),
    ],
)
@pytest.mark.parametrize("activation", ["silu", SITU])
@pytest.mark.parametrize("prequantized_input", [False, True])
def test_sm121_compact_n64_w4a8_mx_prefill_selects_m128(
    monkeypatch: pytest.MonkeyPatch,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation: str,
    prequantized_input: bool,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)
    query = _make_query(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        activation=activation,
        prequantized_input=prequantized_input,
    )
    cfg = TUNING.default_config(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    validate_moe_decode_config(query, cfg, _SM121)


def test_sm121_compact_n64_boundaries_below_threshold_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)

    # num_tokens <= 128 stays M16 for both BF16 and prequantized inputs.
    for prequant in (False, True):
        q_small = _make_query(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=320,
            top_k=8,
            num_tokens=128,
            prequantized_input=prequant,
        )
        cfg = TUNING.default_config(q_small, _SM121)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 16

    # num_tokens > 128 with r/e = 6 (< 8) preserves M16 (BF16) and M64 (prequantized),
    # while r/e = 8 promotes non-CSF compact-N64 prefill to M128 on SM121.
    q_bf16_sparse = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        num_tokens=384,
        prequantized_input=False,
    )
    assert TUNING.default_config(q_bf16_sparse, _SM121).dynamic_tile_m == 16

    q_pq_sparse = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        num_tokens=384,
        prequantized_input=True,
    )
    assert TUNING.default_config(q_pq_sparse, _SM121).dynamic_tile_m == 64

    for prequant in (False, True):
        q_re8 = _make_query(
            num_experts=384,
            hidden_size=5120,
            intermediate_size=576,
            top_k=6,
            num_tokens=512,
            prequantized_input=prequant,
        )
        assert TUNING.default_config(q_re8, _SM121).dynamic_tile_m == 128


def test_sm121_exclusions_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_MATERIALIZED", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_WORK_SOURCE", raising=False)

    # w4a8_nvfp4 runs monolithic kernel and stays M64.
    q_nvfp4 = _make_query(
        quant_mode="w4a8_nvfp4",
        source_format="modelopt_nvfp4",
        num_tokens=1024,
    )
    assert TUNING.default_config(q_nvfp4, _SM121).dynamic_tile_m == 64

    # relu2 runs monolithic kernel and stays M64.
    q_relu2 = _make_query(activation="relu2", num_tokens=1024)
    assert TUNING.default_config(q_relu2, _SM121).dynamic_tile_m == 64

    # TrellisMX stays capped at M32.
    q_trellis = _make_query(source_format="trellismx", num_tokens=1024)
    assert TUNING.default_config(q_trellis, _SM121).dynamic_tile_m == 32

    # output_layout="routes" disables materialized intermediate -> stays M64.
    q_routes = _make_query(output_layout="routes", num_tokens=1024)
    assert TUNING.default_config(q_routes, _SM121).dynamic_tile_m == 64

    # apply_router_weight_on_input=True disables shared input -> stays M64 / M16.
    q_arw = _make_query(apply_router_weight_on_input=True, num_tokens=1024)
    assert TUNING.default_config(q_arw, _SM121).dynamic_tile_m == 64
    q_arw_n64 = _make_query(
        intermediate_size=320,
        apply_router_weight_on_input=True,
        num_tokens=1024,
    )
    assert TUNING.default_config(q_arw_n64, _SM121).dynamic_tile_m == 16

    # Explicit query.controls overrides remain authoritative.
    q_ctrl_tile = _make_query(num_tokens=1024, controls={"dynamic_tile_mn": (64, 128)})
    assert TUNING.default_config(q_ctrl_tile, _SM121).dynamic_tile_m == 64

    q_ready_queue = _make_query(
        num_tokens=1024, controls={"dynamic_work_source": "ready_queue"}
    )
    assert TUNING.default_config(q_ready_queue, _SM121).dynamic_tile_m == 64

    # Heuristic depends purely on query.controls (no ambient env-var leakage).
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_MATERIALIZED", "0")
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_SHARE_INPUT", "0")
    assert (
        TUNING.default_config(_make_query(num_tokens=1024), _SM121).dynamic_tile_m
        == 128
    )


def test_sm121_compact_n64_csf_inline_and_autotuner_cta_budget_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)

    # Compact-N64 silu with CSF weights (csf_inline_scales=True) promotes to
    # M128 at T >= 1024 with full inline CSF below 3072 tokens, while keeping
    # M16 + materialized_fc1_cta_budget=(2, 3) and M128 reachable in
    # TUNING.choices.
    q_csf = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        num_tokens=2048,
        activation="silu",
        csf_inline_scales=True,
        autotune_effort="default",
    )
    cfg = TUNING.default_config(q_csf, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.csf_inline_scales is True
    assert cfg.csf_inline_phase2 is False
    validate_moe_decode_config(q_csf, cfg, _SM121)

    choices = tuple(c for _, c in TUNING.choices(q_csf, _SM121))
    assert cfg in choices
    m16_csf_budgets = {
        c.materialized_fc1_cta_budget
        for c in choices
        if c.backend == "dynamic" and c.dynamic_tile_m == 16 and c.csf_inline_scales
    }
    assert m16_csf_budgets == {2, 3}
    assert any(c.backend == "dynamic" and c.dynamic_tile_m == 128 for c in choices)

    # Below T=1024, compact-N64 silu with CSF weights retains the M16 default.
    q_csf_m512 = replace(q_csf, num_tokens=512, routed_rows=512 * 6)
    cfg_m512 = TUNING.default_config(q_csf_m512, _SM121)
    assert cfg_m512.backend == "dynamic"
    assert cfg_m512.dynamic_tile_m == 16
    assert cfg_m512.csf_inline_scales is True

    # At T=4096 with E=384, k=6 (r/e=64 <= 128), SM121 retains M128 + full inline CSF.
    q_csf_m4096 = replace(q_csf, num_tokens=4096, routed_rows=4096 * 6)
    cfg_m4096 = TUNING.default_config(q_csf_m4096, _SM121)
    assert cfg_m4096.backend == "dynamic"
    assert cfg_m4096.dynamic_tile_m == 128
    assert cfg_m4096.csf_inline_scales is True
    assert cfg_m4096.csf_inline_phase2 is False
    assert cfg_m4096 in {c for _, c in TUNING.choices(q_csf_m4096, _SM121)}

    # Above 128 rows/expert at T >= 3072 (E=128, k=8, M=4096 -> r/e=256),
    # SM121 disables full inline CSF and enables phase-2 inline CSF.
    q_csf_high_re = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=320,
        top_k=8,
        num_tokens=4096,
        activation="silu",
        csf_inline_scales=True,
        autotune_effort="default",
    )
    cfg_high_re = TUNING.default_config(q_csf_high_re, _SM121)
    assert cfg_high_re.backend == "dynamic"
    assert cfg_high_re.dynamic_tile_m == 128
    assert cfg_high_re.csf_inline_scales is False
    assert cfg_high_re.csf_inline_phase2 is True
    assert cfg_high_re in {c for _, c in TUNING.choices(q_csf_high_re, _SM121)}

    # Large-prefill W4A8 guard (M >= 512) removes micro backend and sub-quarter
    # max_active_clusters candidates under default effort, while audit effort
    # preserves capability-legal micro and full cluster-cap coverage.
    assert TUNING.candidate_contract_version >= 92
    q_default = replace(q_csf_m512, autotune_effort="default")
    default_choices = tuple(c for _, c in TUNING.choices(q_default, _SM121))
    assert all(c.backend != "micro" for c in default_choices)
    assert all(
        c.max_active_clusters is None or 4 * c.max_active_clusters >= 48
        for c in default_choices
    )
    q_audit = replace(q_csf_m512, autotune_effort="audit")
    audit_choices = tuple(c for _, c in TUNING.choices(q_audit, _SM121))
    assert any(c.backend == "micro" for c in audit_choices)
    assert any(
        c.max_active_clusters is not None and 4 * c.max_active_clusters < 48
        for c in audit_choices
    )
    # Below M=512, large_prefill_w4a8_guard does not exclude micro candidates.
    q_small = replace(
        q_csf, num_tokens=16, routed_rows=16 * 6, autotune_effort="default"
    )
    assert any(c.backend == "micro" for _, c in TUNING.choices(q_small, _SM121))

    # Non-compact W4A8-MX CSF (silu/situ, T=4096 -> r/e=64 <= 128) and
    # compact-N64 situ CSF (T=2048 -> r/e=32 <= 128) select SM121 M128 prefill
    # with full inline CSF, and switch to phase-2 inline CSF above 128 rows/expert
    # at T >= 3072.
    for intermediate_size, activation, num_tokens in (
        (512, "silu", 4096),
        (512, SITU, 4096),
        (576, SITU, 2048),
    ):
        q_m128_csf = _make_query(
            num_experts=384,
            hidden_size=5120,
            intermediate_size=intermediate_size,
            top_k=6,
            num_tokens=num_tokens,
            activation=activation,
            csf_inline_scales=True,
            autotune_effort="default",
        )
        cfg_m128 = TUNING.default_config(q_m128_csf, _SM121)
        assert cfg_m128.backend == "dynamic"
        assert cfg_m128.dynamic_tile_m == 128
        assert cfg_m128.csf_inline_scales is True
        assert cfg_m128.csf_inline_phase2 is False
        validate_moe_decode_config(q_m128_csf, cfg_m128, _SM121)
        m128_choices = tuple(c for _, c in TUNING.choices(q_m128_csf, _SM121))
        assert cfg_m128 in m128_choices

    for intermediate_size, activation in ((512, "silu"), (512, SITU), (576, SITU)):
        q_over_csf = _make_query(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=intermediate_size,
            top_k=8,
            num_tokens=3072,
            activation=activation,
            csf_inline_scales=True,
            autotune_effort="default",
        )
        cfg_over = TUNING.default_config(q_over_csf, _SM121)
        assert cfg_over.backend == "dynamic"
        assert cfg_over.dynamic_tile_m == 128
        assert cfg_over.csf_inline_scales is False
        assert cfg_over.csf_inline_phase2 is True
        validate_moe_decode_config(q_over_csf, cfg_over, _SM121)
        assert cfg_over in {c for _, c in TUNING.choices(q_over_csf, _SM121)}


@pytest.mark.parametrize("device", [_SM120, _SM103, None])
def test_non_sm121_and_deviceless_defaults_are_invariant(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity | None,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_MATERIALIZED", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_WORK_SOURCE", raising=False)

    # Non-compact BF16 prefill stays M64 on SM120, SM103, and device=None.
    q_dense = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=768,
        top_k=8,
        num_tokens=2048,
        prequantized_input=False,
    )
    assert _heuristic_moe_decode_config(q_dense, device).dynamic_tile_m == 64

    # Compact-N64 BF16 prefill stays M16 on SM120, SM103, and device=None.
    q_n64_bf16 = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=320,
        top_k=8,
        num_tokens=1024,
        prequantized_input=False,
    )
    assert _heuristic_moe_decode_config(q_n64_bf16, device).dynamic_tile_m == 16

    # Compact-N64 prequantized at r/e=32 (<48) stays M64 on SM120, SM103, and device=None.
    q_n64_pq = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        num_tokens=2048,
        prequantized_input=True,
    )
    assert _heuristic_moe_decode_config(q_n64_pq, device).dynamic_tile_m == 64


@pytest.mark.parametrize(
    ("intermediate_size", "num_experts", "top_k", "num_tokens", "prequantized_input"),
    [
        (768, 128, 8, 1024, False),
        (768, 128, 8, 1024, True),
        (320, 128, 8, 576, False),
        (576, 384, 6, 2048, True),
    ],
)
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm121_m128_autotuner_reachability_and_no_pruning(
    monkeypatch: pytest.MonkeyPatch,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    num_tokens: int,
    prequantized_input: bool,
    effort: str,
) -> None:
    monkeypatch.delenv("B12X_DYNAMIC_TILE_MN", raising=False)
    query = _make_query(
        num_experts=num_experts,
        hidden_size=4096 if num_experts == 128 else 5120,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        prequantized_input=prequantized_input,
        autotune_effort=effort,
    )
    default_cfg = TUNING.default_config(query, _SM121)
    assert default_cfg.backend == "dynamic"
    assert default_cfg.dynamic_tile_m == 128
    validate_moe_decode_config(query, default_cfg, _SM121)

    choices = tuple(cfg for _, cfg in TUNING.choices(query, _SM121))
    assert default_cfg in choices
    if effort == "off":
        assert choices == (default_cfg,)
    else:
        tiles = {c.dynamic_tile_m for c in choices if c.backend == "dynamic"}
        assert 128 in tiles
        assert 64 in tiles
        if intermediate_size % 128 == 64:
            assert 16 in tiles
        else:
            assert 32 in tiles


def _dequant_fp4_e8m0(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = _E2M1_LUT.to(packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        packed.shape[0], packed.shape[1], packed.shape[2] * 2
    )
    sf = torch.pow(2.0, scales.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return vals * sf


def _fp32_w4a8_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    activation: str,
) -> torch.Tensor:
    M, K = x.shape
    w13_f32 = _dequant_fp4_e8m0(w13, s13)
    w2_f32 = _dequant_fp4_e8m0(w2, s2)
    N = w13_f32.shape[1] // 2
    x_f32 = x.to(torch.float32)
    out = torch.zeros((M, K), dtype=torch.float32, device=x.device)
    for e in range(w13.shape[0]):
        tok_idx, slot_idx = torch.where(topk_ids == e)
        if tok_idx.numel() == 0:
            continue
        xe = x_f32[tok_idx]
        up = xe @ w13_f32[e, :N].t()
        gate = xe @ w13_f32[e, N:].t()
        if activation == SITU:
            mid = (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
                25.0 * torch.tanh(up / 25.0)
            )
        else:
            mid = F.silu(gate) * up
        y = mid @ w2_f32[e].t()
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, slot_idx].unsqueeze(-1))
    return out


def _require_sm121() -> torch.device:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only GPU parity test")
    return device


def _prepare_w4a8_experts(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation: str,
    gen: torch.Generator,
    device: torch.device,
):
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    s13 = torch.randint(
        124,
        129,
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    s2 = torch.randint(
        124,
        129,
        (num_experts, hidden_size, intermediate_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    ones = torch.ones(num_experts, dtype=torch.float32, device=device)
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity=activation, io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=s13.clone(),
            w2_block_scales=s2.clone(),
            w13_global_scales=ones,
            w2_global_scales=ones.clone(),
        ),
    )
    return w13, s13, w2, s2, experts


@pytest.mark.parametrize(
    (
        "num_experts",
        "hidden_size",
        "intermediate_size",
        "num_tokens",
        "top_k",
        "activation",
        "prequant",
        "deterministic",
        "baseline_tile",
    ),
    [
        (8, 512, 256, 128, 4, "silu", False, False, 64),
        (8, 512, 256, 128, 4, SITU, False, False, 64),
        (8, 512, 352, 128, 4, "silu", False, False, 64),
        (8, 512, 256, 128, 4, "silu", True, False, 64),
        (8, 512, 256, 128, 4, "silu", False, True, 64),
        (8, 512, 320, 160, 4, "silu", False, False, 16),
        (8, 512, 320, 160, 4, SITU, False, False, 16),
        (16, 512, 320, 160, 4, "silu", True, False, 64),
    ],
)
def test_sm121_w4a8_mx_m128_default_gpu_parity(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    num_tokens: int,
    top_k: int,
    activation: str,
    prequant: bool,
    deterministic: bool,
    baseline_tile: int,
) -> None:
    """Unmocked default SM121 path selects M128 and matches FP32 reference & baseline tile."""
    device = _require_sm121()
    gen = torch.Generator(device="cpu").manual_seed(
        1210 + intermediate_size + num_tokens
    )

    w13, s13, w2, s2, experts = _prepare_w4a8_experts(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
        gen=gen,
        device=device,
    )

    x_bf16 = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)]
    ).to(device=device, dtype=torch.int32)
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(device=device, dtype=torch.float32)

    a_vals = None
    a_scales = None
    if prequant:
        shapes = mxfp8.dense_rows_storage_shapes(num_tokens, hidden_size)
        a_vals = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
        a_scales = torch.empty(shapes[1], dtype=torch.uint8, device=device)
        smma = torch.empty(shapes[2], dtype=torch.uint8, device=device)
        enc = mxfp8.dense_rows_from_bases(a_vals, a_scales, smma)
        q_plan = mxfp8.plan(
            mxfp8.query_from_call(
                x_bf16, enc.values, enc.scale_rows, enc.scale_mma, min_amax=0.0
            )
        )
        with PreparationSession(device=device, autotune=False, compile_workers=0) as qs:
            qs.prepare(
                (
                    q_plan.request(
                        name="quant",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(
                                x_bf16, enc.values, enc.scale_rows, enc.scale_mma
                            )
                        ),
                    ),
                )
            )
        mxfp8.quantize_dense_rows(x_bf16, a_vals, a_scales, smma, plan=q_plan)

    capacity = fused_moe.ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8" if prequant else "bf16",
    )
    routing = fused_moe.RoutingSpec(deterministic_output=deterministic)

    # Unmocked default path must pick M128 on SM121.
    decl_def = fused_moe.plan_execution(
        experts=experts, capacity=capacity, routing=routing
    )
    def_cfg = TUNING.default_config(decl_def.query, _SM121)
    assert def_cfg.backend == "dynamic"
    assert def_cfg.dynamic_tile_m == 128

    decl_base = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        routing=routing,
        override=replace(def_cfg, dynamic_tile_m=baseline_tile),
    )

    out_def = torch.full(
        (num_tokens, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_base = torch.full(
        (num_tokens, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    box: dict[str, tuple] = {}

    def _bind(tag: str, out: torch.Tensor):
        def _prep(st):
            sc = tuple(
                torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
                for spec in st.scratch.scratch_specs()
            )
            if prequant:
                b = st.bind(
                    a=a_vals,
                    a_scales=a_scales,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    output=out,
                    scratch=sc,
                    input_scales_static=True,
                )
            else:
                b = st.bind(
                    a=x_bf16,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    output=out,
                    scratch=sc,
                    input_scales_static=True,
                )
            box[tag] = (st, b, sc)
            return PreparedCall(run=lambda st=st, b=b: st.run(b), owners=sc)

        return _prep

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                decl_def.request(
                    name="default_m128", prepare_call=_bind("def", out_def)
                ),
                decl_base.request(
                    name="baseline", prepare_call=_bind("base", out_base)
                ),
            )
        )
        sess.freeze()
        assert box["def"][0].config.dynamic_tile_m == 128
        assert box["base"][0].config.dynamic_tile_m == baseline_tile
        box["def"][0].run(box["def"][1])
        box["base"][0].run(box["base"][1])
        torch.cuda.synchronize()

    assert torch.isfinite(out_def).all()
    assert torch.isfinite(out_base).all()

    ref = _fp32_w4a8_reference(
        x_bf16, w13, s13, w2, s2, topk_ids, topk_weights, activation=activation
    )
    cos_def_ref = F.cosine_similarity(
        out_def.float().flatten(), ref.flatten(), dim=0
    ).item()
    cos_def_base = F.cosine_similarity(
        out_def.float().flatten(), out_base.float().flatten(), dim=0
    ).item()
    assert cos_def_ref > 0.99, f"default M128 vs FP32 ref cosine={cos_def_ref:.5f}"
    assert cos_def_base > 0.999, (
        f"default M128 vs baseline M{baseline_tile} cosine={cos_def_base:.5f}"
    )


@pytest.mark.parametrize("intermediate_size", [256, 320])
def test_sm121_w4a8_mx_m128_cudagraph_live_mutation(intermediate_size: int) -> None:
    """Captured SM121 default M128 graph matches eager across live input & routing mutations."""
    device = _require_sm121()
    E, H, I, M, K = 8, 512, intermediate_size, 160, 4
    gen = torch.Generator(device="cpu").manual_seed(7700 + I)

    _, _, _, _, experts = _prepare_w4a8_experts(
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        activation="silu",
        gen=gen,
        device=device,
    )

    x_buf = (torch.randn((M, H), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids_buf = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(M)]).to(
        device=device, dtype=torch.int32
    )
    w_buf = torch.softmax(torch.randn((M, K), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    out_graph = torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=device)
    out_eager = torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=device)

    decl = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=M, top_k=K, input_format="bf16"
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=True),
    )
    box: dict[str, tuple] = {}

    def _prep(st):
        sc = tuple(
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in st.scratch.scratch_specs()
        )
        b_g = st.bind(
            a=x_buf,
            topk_ids=ids_buf,
            topk_weights=w_buf,
            output=out_graph,
            scratch=sc,
            input_scales_static=True,
        )
        b_e = st.bind(
            a=x_buf,
            topk_ids=ids_buf,
            topk_weights=w_buf,
            output=out_eager,
            scratch=sc,
            input_scales_static=True,
        )
        box["all"] = (st, b_g, b_e, sc)
        return PreparedCall(run=lambda: st.run(b_g), owners=sc)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare((decl.request(name="cg_m128", prepare_call=_prep),))
        sess.freeze()
        st, b_g, b_e, _ = box["all"]
        assert st.config.dynamic_tile_m == 128

        # Warmup and capture on a non-default stream.
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            st.run(b_g)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            st.run(b_g)
        stream.synchronize()

        # Mutate inputs and routing twice and verify exact deterministic parity.
        for step in range(2):
            x_buf.copy_(
                (torch.randn((M, H), generator=gen) * (0.2 + 0.1 * step)).to(
                    device=device, dtype=torch.bfloat16
                )
            )
            ids_buf.copy_(
                torch.stack(
                    [torch.randperm(E, generator=gen)[:K] for _ in range(M)]
                ).to(device=device, dtype=torch.int32)
            )
            w_buf.copy_(
                torch.softmax(torch.randn((M, K), generator=gen), dim=-1).to(
                    device=device, dtype=torch.float32
                )
            )
            out_graph.fill_(float("nan"))
            out_eager.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            st.run(b_e)
            torch.cuda.synchronize()
            assert torch.isfinite(out_graph).all()
            torch.testing.assert_close(out_graph, out_eager, rtol=0.0, atol=0.0)


def test_sm121_compact_w4a8_mx_preserves_explicit_external_route_plan() -> None:
    """Exclude grouped M64/M128 on BF16 compact-N64 when external_route_plan is requested."""
    for dev in (_SM121, _SM120, _SM103):
        for effort in ("off", "default", "audit"):
            q_ext = replace(
                _make_query(
                    num_experts=16,
                    hidden_size=4096,
                    intermediate_size=320,
                    top_k=1,
                    num_tokens=256,
                    prequantized_input=False,
                    controls={"dynamic_external_route_plan": True},
                ),
                autotune_effort=effort,
            )
            cfg_ext = TUNING.default_config(q_ext, dev)
            validate_moe_decode_config(q_ext, cfg_ext, dev)
            assert cfg_ext.backend == "dynamic"
            assert cfg_ext.dynamic_tile_m == 16

            # Grouped M64/M128 cannot use external route planning on BF16 compact-N64.
            for bad_tile_m in (64, 128):
                bad_cfg = replace(
                    cfg_ext,
                    dynamic_tile_m=bad_tile_m,
                    route_planner="internal",
                )
                with pytest.raises(ValueError, match="external route planning"):
                    validate_moe_decode_config(q_ext, bad_cfg, dev)

            choices = [
                c[0] if isinstance(c[0], MoeDecodeConfig) else c[1]
                for c in TUNING.choices(q_ext, dev)
            ]
            assert cfg_ext in choices
            dynamic_tiles = {
                c.dynamic_tile_m for c in choices if c.backend == "dynamic"
            }
            assert dynamic_tiles == {16}

    # Without explicit external_route_plan, SM121 still promotes to M128 and admits M64/M128.
    q_default = replace(
        _make_query(
            num_experts=16,
            hidden_size=4096,
            intermediate_size=320,
            top_k=1,
            num_tokens=256,
            prequantized_input=False,
            controls={"dynamic_external_route_plan": False},
        ),
        autotune_effort="default",
    )
    cfg_default = TUNING.default_config(q_default, _SM121)
    assert cfg_default.dynamic_tile_m == 128
    default_choices = [
        c[0] if isinstance(c[0], MoeDecodeConfig) else c[1]
        for c in TUNING.choices(q_default, _SM121)
    ]
    assert {c.dynamic_tile_m for c in default_choices if c.backend == "dynamic"} == {
        16,
        64,
        128,
    }

    # Prequantized M128 supports external route planning, so promotion and M64/M128 remain valid.
    q_prequant = replace(
        _make_query(
            num_experts=16,
            hidden_size=4096,
            intermediate_size=320,
            top_k=1,
            num_tokens=256,
            prequantized_input=True,
            controls={"dynamic_external_route_plan": True},
        ),
        autotune_effort="default",
    )
    cfg_prequant = TUNING.default_config(q_prequant, _SM121)
    validate_moe_decode_config(q_prequant, cfg_prequant, _SM121)
    assert cfg_prequant.dynamic_tile_m == 128
    validate_moe_decode_config(
        q_prequant, replace(cfg_prequant, dynamic_tile_m=64), _SM121
    )
