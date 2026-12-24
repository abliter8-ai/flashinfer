"""CPU contract and SM121 GPU parity tests for clamped_relu2 W4A8-MX SM121 defaults."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe.fused_moe._impl import SITU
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
    sm_count=110,
    product_name="NVIDIA RTX PRO 5000 Blackwell",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA L40S",
)

_E2M1_LUT = (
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
)


def _make_query(
    *,
    num_experts: int = 512,
    hidden_size: int = 768,
    intermediate_size: int = 2048,
    top_k: int = 10,
    num_tokens: int = 1024,
    activation: str = CLAMPED_RELU2,
    quant_mode: str = "w4a8_mx",
    source_format: str = "fp4_e8m0_k32",
    io_dtype: str = "bfloat16",
    output_layout: str = "token",
    prequantized_input: bool = False,
    csf_inline_scales: bool = False,
    apply_router_weight_on_input: bool = False,
    split_fc1_scales: bool = False,
    collect_activation_amax: bool = False,
    deterministic_output: bool = False,
    relu2_clamp_scale: float | None = 16.0,
    controls: dict[str, object] | None = None,
) -> MoeDecodeQuery:
    if activation != CLAMPED_RELU2:
        relu2_clamp_scale = None
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format=source_format,
        activation=activation,
        io_dtype=io_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=collect_activation_amax,
        deterministic_output=deterministic_output,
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
        controls=FrozenMapping(controls or {}),
        output_layout=output_layout,
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
        split_fc1_scales=split_fc1_scales,
        relu2_clamp_scale=relu2_clamp_scale,
    )


def _assert_default_valid_and_reachable(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
) -> MoeDecodeConfig:
    cfg = TUNING.default_config(query, device)
    validate_moe_decode_config(query, cfg, device)
    if device is not None:
        choices = [entry[1] for entry in TUNING.choices(query, device)]
        assert cfg in choices
    return cfg


@pytest.mark.parametrize("intermediate_size", (2048, 4096))
@pytest.mark.parametrize("num_tokens", (1024, 2048, 4096, 8192))
@pytest.mark.parametrize("prequantized_input", (False, True))
def test_sm121_clamped_relu2_prefill_promotes_to_m128(
    intermediate_size: int,
    num_tokens: int,
    prequantized_input: bool,
) -> None:
    query = _make_query(
        num_experts=512,
        hidden_size=768,
        intermediate_size=intermediate_size,
        top_k=10,
        num_tokens=num_tokens,
        prequantized_input=prequantized_input,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    choices = [entry[1] for entry in TUNING.choices(query, _SM121)]
    dynamic_tiles = {
        c.dynamic_tile_m
        for c in choices
        if c.backend == "dynamic" and c.dynamic_tile_m is not None
    }
    expected_tiles = {32, 64, 128} if prequantized_input else {16, 32, 64, 128}
    assert expected_tiles.issubset(dynamic_tiles)


@pytest.mark.parametrize(
    ("num_experts", "top_k", "intermediate_size", "num_tokens", "want_tile_m"),
    [
        # E=128, top_k=8: r/e == 16 stays M16; r/e > 16 promotes to M128.
        (128, 8, 2048, 256, 16),
        (128, 8, 2048, 257, 128),
        (128, 8, 2048, 512, 128),
        (128, 8, 2048, 1024, 128),
        # E=256, top_k=8: r/e == 16 stays M16; r/e > 16 promotes to M128.
        (256, 8, 2048, 512, 16),
        (256, 8, 2048, 513, 128),
        (256, 8, 2048, 1024, 128),
        # Non-128-multiple intermediate sizes (I % 128 == 64) use the > 16 * E
        # threshold rather than the gated compact-N64 >= 8 * E arm.
        (512, 10, 192, 512, 16),
        (512, 10, 192, 1024, 128),
        (512, 10, 320, 512, 16),
        (512, 10, 320, 1024, 128),
        # Minimum eligible intermediate_size (128): H=768 >= 2*I promotes r/e == 16 to packed M32; r/e > 16 promotes to M128.
        (128, 8, 128, 256, 32),
        (128, 8, 128, 512, 128),
    ],
)
def test_sm121_clamped_relu2_routed_rows_threshold_across_shapes(
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    num_tokens: int,
    want_tile_m: int,
) -> None:
    query = _make_query(
        num_experts=num_experts,
        hidden_size=768,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == want_tile_m


@pytest.mark.parametrize(
    ("num_tokens", "prequantized_input", "want_backend", "want_tile_m"),
    [
        (1, False, "micro", None),
        (4, False, "micro", None),
        (8, False, "dynamic", 16),
        (16, False, "dynamic", 16),
        (64, False, "dynamic", 16),
        (128, False, "dynamic", 16),
        (256, False, "dynamic", 16),
        (512, False, "dynamic", 16),
        (1, True, "dynamic", 32),
        (128, True, "dynamic", 32),
        (512, True, "dynamic", 32),
    ],
)
def test_sm121_clamped_relu2_m_le_512_unchanged(
    num_tokens: int,
    prequantized_input: bool,
    want_backend: str,
    want_tile_m: int | None,
) -> None:
    query = _make_query(
        num_experts=512,
        hidden_size=768,
        intermediate_size=2048,
        top_k=10,
        num_tokens=num_tokens,
        prequantized_input=prequantized_input,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == want_backend
    assert cfg.dynamic_tile_m == want_tile_m


@pytest.mark.parametrize("device", (_SM120, _SM103, _SM89, None))
@pytest.mark.parametrize(
    ("num_tokens", "prequantized_input", "want_tile_m"),
    [
        (512, False, 16),
        (1024, False, 32),
        (2048, False, 64),
        (4096, False, 64),
        (8192, False, 64),
        (512, True, 32),
        (1024, True, 32),
        (2048, True, 64),
        (4096, True, 128),
        (8192, True, 128),
    ],
)
def test_non_sm121_and_deviceless_clamped_relu2_defaults_unchanged(
    device: DeviceIdentity | None,
    num_tokens: int,
    prequantized_input: bool,
    want_tile_m: int,
) -> None:
    query = _make_query(
        num_experts=512,
        hidden_size=768,
        intermediate_size=2048,
        top_k=10,
        num_tokens=num_tokens,
        prequantized_input=prequantized_input,
    )
    cfg = TUNING.default_config(query, device)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == want_tile_m


@pytest.mark.parametrize("activation", ("silu", SITU))
def test_sm121_h768_gated_activations_remain_unchanged(activation: str) -> None:
    # _sm121_w4a8_mx_default_config keeps hidden_size >= 1024 for silu/situ.
    q_m1024 = _make_query(
        activation=activation,
        num_experts=512,
        hidden_size=768,
        intermediate_size=2048,
        top_k=10,
        num_tokens=1024,
    )
    cfg_m1024 = _assert_default_valid_and_reachable(q_m1024, _SM121)
    assert cfg_m1024.backend == "dynamic"
    assert cfg_m1024.dynamic_tile_m == 32


@pytest.mark.parametrize(
    ("kwargs", "want_tile_m"),
    [
        # On SM121, 128-aligned clamped_relu2 with CSF scales promotes to M128 at num_tokens >= 1024 (Phase-2 inline CSF).
        (dict(csf_inline_scales=True, num_tokens=1024), 128),
        (dict(csf_inline_scales=True, num_tokens=2048), 128),
        # Hidden size below 768 excluded on both paths.
        (dict(hidden_size=512, num_tokens=1024), 32),
        (dict(hidden_size=512, num_tokens=2048), 64),
        # Intermediate size below 128 excluded on both paths.
        (dict(intermediate_size=96, num_tokens=1024), 32),
        (dict(intermediate_size=96, num_tokens=2048), 64),
        # num_tokens < 128 excluded even when routed_rows > 16 * num_experts.
        (dict(num_experts=32, top_k=10, num_tokens=64), 32),
        (dict(num_experts=16, top_k=10, num_tokens=64), 64),
        # Other exclusions mirror the gated SM121 guard predicate.
        (dict(io_dtype="float16", num_tokens=1024), 32),
        (dict(io_dtype="float16", num_tokens=2048), 64),
        (dict(output_layout="routes", num_tokens=1024), 32),
        (dict(output_layout="routes", num_tokens=2048), 64),
        (dict(apply_router_weight_on_input=True, num_tokens=1024), 32),
        (dict(apply_router_weight_on_input=True, num_tokens=2048), 64),
        (dict(split_fc1_scales=True, num_tokens=1024), 32),
        (dict(split_fc1_scales=True, num_tokens=2048), 64),
        (dict(collect_activation_amax=True, num_tokens=1024), 32),
        (dict(collect_activation_amax=True, num_tokens=2048), 64),
        # Explicit controls remain authoritative.
        (dict(controls={"dynamic_tile_mn": (64, 128)}, num_tokens=1024), 32),
        (dict(controls={"dynamic_tile_mn": (64, 128)}, num_tokens=2048), 64),
        (dict(controls={"dynamic_work_source": "ready_queue"}, num_tokens=1024), 32),
        (dict(controls={"dynamic_work_source": "ready_queue"}, num_tokens=2048), 64),
        (dict(controls={"dynamic_w4a8_materialized": False}, num_tokens=1024), 32),
        (dict(controls={"dynamic_w4a8_materialized": False}, num_tokens=2048), 64),
        (dict(controls={"dynamic_w4a8_repacked": False}, num_tokens=1024), 32),
        (dict(controls={"dynamic_w4a8_repacked": False}, num_tokens=2048), 64),
        (dict(controls={"dynamic_w4a8_share_input": False}, num_tokens=1024), 32),
        (dict(controls={"dynamic_w4a8_share_input": False}, num_tokens=2048), 64),
    ],
)
def test_sm121_clamped_relu2_exclusions_and_overrides(
    kwargs: dict[str, object],
    want_tile_m: int,
) -> None:
    query = _make_query(**kwargs)
    cfg = TUNING.default_config(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == want_tile_m


def _fp32_clamped_relu2_w4a8_reference(
    x_bf16: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_sf: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    clamp_scale: float,
) -> torch.Tensor:
    device = x_bf16.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
    num_experts, intermediate, _ = w1_fp4.shape
    hidden = w2_fp4.shape[1]
    out = torch.zeros((x_bf16.shape[0], hidden), dtype=torch.float32, device=device)

    def _dequant(
        w_u8: torch.Tensor, sf_u8: torch.Tensor, rows: int, cols: int
    ) -> torch.Tensor:
        lo = (w_u8 & 0x0F).to(torch.int64)
        hi = ((w_u8 >> 4) & 0x0F).to(torch.int64)
        vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(rows, cols)
        scales = torch.pow(2.0, sf_u8.to(torch.float32) - 127.0)
        return vals * scales.repeat_interleave(32, dim=-1)

    active = [
        int(e) for e in torch.unique(topk_ids).tolist() if 0 <= int(e) < num_experts
    ]
    x_f32 = x_bf16.float()
    for eid in active:
        route_mask = topk_ids == eid
        token_mask = route_mask.any(dim=1)
        w1 = _dequant(w1_fp4[eid], w1_sf[eid], intermediate, hidden)
        w2 = _dequant(w2_fp4[eid], w2_sf[eid], hidden, intermediate)
        fc1 = F.linear(x_f32[token_mask], w1)
        clamped = (
            (clamp_scale * torch.tanh(fc1 / clamp_scale)).to(torch.bfloat16).float()
        )
        act = torch.relu(clamped).square()
        down = F.linear(act, w2)
        rw = (topk_weights.float() * route_mask.float()).sum(dim=1)[token_mask]
        out[token_mask] += rw.unsqueeze(1) * down
    return out


def _make_routes(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    dist: str,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dist == "uniform":
        logits = torch.randn((num_tokens, num_experts), generator=gen)
    elif dist == "zipf":
        ranks = torch.arange(1, num_experts + 1, dtype=torch.float32)
        logits = torch.randn(
            (num_tokens, num_experts), generator=gen
        ) * 0.5 - 1.2 * torch.log(ranks).unsqueeze(0)
    elif dist == "partial":
        logits = torch.randn((num_tokens, num_experts), generator=gen)
    else:
        raise ValueError(dist)
    vals, ids = torch.topk(logits, top_k, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32)
    ids = ids.to(torch.int32)
    if dist == "partial":
        ids[num_tokens // 2 :] = -1
        weights[num_tokens // 2 :] = 0.0
    return ids.to(device=device), weights.to(device=device)


@pytest.mark.parametrize(
    ("intermediate_size", "prequant"),
    [
        (2048, False),
        (2048, True),
        (4096, False),
    ],
)
def test_sm121_clamped_relu2_m128_default_gpu_parity(
    intermediate_size: int,
    prequant: bool,
) -> None:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only default selection parity test")

    num_experts = 512
    hidden_size = 768
    top_k = 10
    num_tokens = 1024
    clamp_scale = 16.0

    gen = torch.Generator(device="cpu").manual_seed(
        41 + intermediate_size + int(prequant)
    )
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, intermediate_size, hidden_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w1_sf = torch.randint(
        115,
        123,
        (num_experts, intermediate_size, hidden_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2_sf = torch.randint(
        115,
        123,
        (num_experts, hidden_size, intermediate_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    gs = torch.ones((num_experts,), dtype=torch.float32, device=device)

    wp = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A8,
            nonlinearity=CLAMPED_RELU2,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=clamp_scale,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wp,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4.clone(),
            w13_block_scales=w1_sf.clone(),
            w13_global_scales=gs,
            w2=w2_fp4.clone(),
            w2_block_scales=w2_sf.clone(),
            w2_global_scales=gs,
        ),
    )

    x_bf16 = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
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
        bind_in = {"a": a_vals, "a_scales": a_scales}
    else:
        bind_in = {"a": x_bf16}

    ids_buf, w_buf = _make_routes(num_tokens, num_experts, top_k, "uniform", device, 17)
    cap = fused_moe.ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8" if prequant else "bf16",
    )
    base_override = MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton" if prequant else "internal",
        max_active_clusters=None,
        dynamic_tile_m=64,
        dynamic_route_mode="grouped",
    )
    ep_def = fused_moe.plan_execution(experts=experts, capacity=cap)
    ep_base = fused_moe.plan_execution(
        experts=experts, capacity=cap, override=base_override
    )

    out_def = torch.full_like(x_bf16, float("nan"))
    out_base = torch.full_like(x_bf16, float("nan"))
    box: dict[str, tuple] = {}

    def _make_prep(tag: str, out: torch.Tensor):
        def _prep(st):
            sc = tuple(
                torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=device)
                .view(sp.dtype)
                .view(sp.shape)
                if sp.dtype == torch.uint8
                else torch.empty(sp.shape, dtype=sp.dtype, device=device)
                for sp in st.scratch.scratch_specs()
            )
            bd = st.bind(
                **bind_in,
                topk_ids=ids_buf,
                topk_weights=w_buf,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            box[tag] = (st, bd, sc)
            return PreparedCall(run=lambda: st.run(bd), output=out, owners=(sc, bd))

        return _prep

    with PreparationSession(device=device, autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                ep_def.request(name="def", prepare_call=_make_prep("def", out_def)),
                ep_base.request(name="base", prepare_call=_make_prep("base", out_base)),
            )
        )
        sess.freeze()
        st_def, b_def, _ = box["def"]
        st_base, b_base, _ = box["base"]
        assert st_def.config.backend == "dynamic"
        assert st_def.config.dynamic_tile_m == 128
        assert st_def.config.dynamic_route_mode == "grouped"
        assert st_base.config == base_override

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            st_def.run(b_def)
            st_base.run(b_base)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            st_def.run(b_def)
        stream.synchronize()

        for seed_off, dist in enumerate(("uniform", "zipf", "partial")):
            ids, weights = _make_routes(
                num_tokens, num_experts, top_k, dist, device, 200 + seed_off
            )
            ids_buf.copy_(ids)
            w_buf.copy_(weights)
            out_def.fill_(float("nan"))
            out_base.fill_(float("nan"))
            graph.replay()
            st_base.run(b_base)
            torch.cuda.synchronize()

            assert torch.isfinite(out_def).all()
            assert torch.isfinite(out_base).all()
            ref = _fp32_clamped_relu2_w4a8_reference(
                x_bf16,
                w1_fp4,
                w1_sf,
                w2_fp4,
                w2_sf,
                ids,
                weights,
                clamp_scale=clamp_scale,
            )
            live = (ids >= 0).any(dim=-1)
            cos_ref = F.cosine_similarity(
                out_def[live].float().flatten(), ref[live].flatten(), dim=0
            ).item()
            cos_base = F.cosine_similarity(
                out_def[live].float().flatten(), out_base[live].float().flatten(), dim=0
            ).item()
            assert cos_ref > 0.9985, (dist, cos_ref)
            assert cos_base > 0.9995, (dist, cos_base)
            torch.testing.assert_close(
                out_def[live].float(),
                out_base[live].float(),
                rtol=2e-2,
                atol=2e-2,
            )
            torch.testing.assert_close(
                out_def[live].float(),
                ref[live],
                rtol=1.5e-1,
                atol=2e-2,
            )
            if (~live).any():
                assert (out_def[~live] == 0).all()
