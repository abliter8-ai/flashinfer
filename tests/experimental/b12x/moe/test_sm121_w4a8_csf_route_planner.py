"""CPU contract and GB10 SM121 CUDA parity tests for large-M CSF W4A8 route_planner."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe.fused_moe import _impl as impl
from b12x.moe.fused_moe import _tuning as tuning
from b12x.moe.fused_moe._preparation import _query
from b12x.moe.fused_moe.execution import ExecutionCapacity
from b12x.preparation import (
    AutotuneEffort,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from tests.experimental.b12x.conftest import require_b12x

_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="nvidia rtx 5090",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="nvidia b300",
)


def _sm121(sm_count: int = 48) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=sm_count,
        product_name="nvidia gb10",
    )


def _make_query(
    *,
    num_tokens: int = 4096,
    num_experts: int = 128,
    hidden_size: int = 4096,
    intermediate_size: int = 1024,
    top_k: int = 8,
    quant_mode: str = "w4a8_mx",
    source_format: str = "fp4_e8m0_k32",
    activation: str = "silu",
    prequantized_input: bool = True,
    csf_inline_scales: bool = True,
    output_layout: str = "token",
    deterministic_output: bool = False,
    weight_layouts: tuple[str, ...] = ("qmma_repacked",),
    autotune_effort: str = "default",
) -> tuning.MoeDecodeQuery:
    return tuning.MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format=source_format,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype=None,
        activation=activation,
        io_dtype="bfloat16",
        w13_layout="w13",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=deterministic_output,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        weight_layouts=weight_layouts,
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        output_layout=output_layout,
        csf_inline_scales=csf_inline_scales,
        prequantized_input=prequantized_input,
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize("sm_count", [40, 44, 48])
@pytest.mark.parametrize("activation", ["silu", "situ"])
@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "intermediate_size", "top_k", "num_tokens"),
    [
        (128, 2048, 768, 8, 4096),
        (128, 2048, 768, 8, 8192),
        (128, 2048, 768, 8, 16384),
        (128, 4096, 448, 8, 4096),
        (128, 4096, 448, 8, 8192),
        (128, 4096, 1024, 8, 4096),
        (128, 4096, 1024, 8, 8192),
        (256, 7168, 2048, 8, 8192),
        (384, 5120, 576, 6, 4096),
        (384, 5120, 576, 6, 8192),
    ],
)
def test_sm121_csf_w4a8_large_m_defaults_to_triton_route_planner(
    sm_count: int,
    activation: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
) -> None:
    dev = _sm121(sm_count)
    q = _make_query(
        num_tokens=num_tokens,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        activation=activation,
    )
    cfg = tuning.TUNING.default_config(q, dev)
    assert cfg.backend == "dynamic"
    assert cfg.route_planner == "triton"
    tuning.validate_moe_decode_config(q, cfg, dev)

    off_q = replace(q, autotune_effort=AutotuneEffort.OFF)
    off_choices = [c for _, c in tuning.TUNING.choices(off_q, dev)]
    assert off_choices == [cfg]


def test_sm121_csf_w4a8_large_m_default_in_choices_and_internal_reachable() -> None:
    dev = _sm121(48)
    for activation, num_experts, hidden_size, intermediate_size, top_k in (
        ("silu", 128, 4096, 1024, 8),
        ("situ", 384, 5120, 576, 6),
        ("silu", 256, 7168, 2048, 8),
    ):
        is_compact_n64 = intermediate_size % 128 == 64
        for num_tokens in (4096, 8192):
            q = _make_query(
                num_tokens=num_tokens,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                activation=activation,
            )
            default_cfg = tuning.TUNING.default_config(q, dev)
            assert default_cfg.route_planner == "triton"

            default_choices = [c for _, c in tuning.TUNING.choices(q, dev)]
            assert default_cfg in default_choices
            default_planners = {c.route_planner for c in default_choices}
            if is_compact_n64:
                assert {"internal", "triton"} <= default_planners
            else:
                # Non-compact prequantized w4a8_mx applies prequant_triton_lock under
                # effort="default" once default_config selects route_planner="triton".
                assert default_planners == {"triton"}

            audit_choices = [
                c
                for _, c in tuning.TUNING.choices(
                    replace(q, autotune_effort=AutotuneEffort.AUDIT), dev
                )
            ]
            assert default_cfg in audit_choices
            assert {"internal", "triton"} <= {c.route_planner for c in audit_choices}


def test_sm121_csf_w4a8_large_m_boundaries_and_arch_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm121 = _sm121(48)

    # Monolithic M32 on SM121 (E=256, I=1024) stays on route_planner="internal" at M >= 4096.
    q_m32 = _make_query(
        num_tokens=4096,
        num_experts=256,
        hidden_size=7168,
        intermediate_size=1024,
        top_k=8,
    )
    cfg_m32 = tuning.TUNING.default_config(q_m32, sm121)
    assert cfg_m32.dynamic_tile_m == 32
    assert cfg_m32.route_planner == "internal"

    # Non-CSF, CLAMPED_RELU2, non-prequantized, routes output, deterministic output,
    # and routed_rows > 131072 must remain on route_planner="internal" at M >= 4096.
    for kwargs in (
        {"csf_inline_scales": False},
        {"activation": "clamped_relu2"},
        {"prequantized_input": False},
        {"output_layout": "routes"},
        {"deterministic_output": True},
        {"num_tokens": 16385, "top_k": 8},
    ):
        q = _make_query(**kwargs)
        cfg = tuning.TUNING.default_config(q, sm121)
        assert cfg.route_planner == "internal", f"unexpected triton for {kwargs}"

    # NVFP4 dynamic M16 grouped stays on route_planner="internal" on SM121.
    q_nvfp4 = _make_query(
        num_tokens=128,
        num_experts=256,
        hidden_size=7168,
        intermediate_size=2048,
        top_k=8,
        quant_mode="nvfp4",
        source_format="modelopt_nvfp4",
        prequantized_input=False,
        csf_inline_scales=False,
        weight_layouts=(),
    )
    assert tuning.TUNING.default_config(q_nvfp4, sm121).route_planner == "internal"

    # SM120 keeps triton; SM103 and device=None (with no CUDA capability) stay internal.
    q_csf = _make_query(num_tokens=4096)
    assert tuning.TUNING.default_config(q_csf, _SM120).route_planner == "triton"
    assert tuning.TUNING.default_config(q_csf, _SM103).route_planner == "internal"
    monkeypatch.setattr(impl, "_current_compute_capability", lambda: None)
    assert tuning.TUNING.default_config(q_csf, None).route_planner == "internal"


def _make_csf_planes(
    num_experts: int, rows: int, cols: int, seed: int
) -> tuple[fused_moe.CsfBlockPlanes, torch.Tensor]:
    from b12x.loader._csf_blocks import export_csf_blocks

    rng = np.random.default_rng(seed)
    planes = []
    grids = []
    for _ in range(num_experts):
        bases = rng.integers(121, 125, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        logical = bases[:, None] + bits
        positions = np.arange(0, rows * cols, 97, dtype=np.uint32)
        values = rng.integers(119, 126, len(positions), dtype=np.uint32)
        logical.ravel()[positions] = values
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed = torch.from_numpy(
            np.concatenate(
                (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
            )
        )
        exc = torch.from_numpy(positions | (values << 24))
        planes.append(
            export_csf_blocks(fixed, exc, rows=rows, columns=cols, quantization="mxfp4")
        )
        grids.append(logical)
    return fused_moe.CsfBlockPlanes(tuple(planes)), torch.from_numpy(np.stack(grids))


@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_sm121_csf_w4a8_m4096_default_triton_parity_and_cudagraph(
    activation: str,
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only live default parity test")

    from b12x._lib.quant import mxfp8_rows
    from b12x.preparation.device import detect_device
    from b12x.quantization import mxfp8

    num_experts, hidden_size, intermediate_size, top_k, num_tokens = (
        64,
        2048,
        768,
        8,
        4096,
    )
    seed_offset = 0 if activation == "silu" else 100
    gen = torch.Generator(device="cpu").manual_seed(9100 + seed_offset)
    w13 = torch.randint(
        0, 256, (num_experts, 2 * intermediate_size, hidden_size // 2), generator=gen
    ).to(device=device, dtype=torch.uint8)
    w2 = torch.randint(
        0, 256, (num_experts, hidden_size, intermediate_size // 2), generator=gen
    ).to(device=device, dtype=torch.uint8)
    w13_csf, s13_cpu = _make_csf_planes(
        num_experts, 2 * intermediate_size, hidden_size // 32, 9200 + seed_offset
    )
    w2_csf, s2_cpu = _make_csf_planes(
        num_experts, hidden_size, intermediate_size // 32, 9300 + seed_offset
    )
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity=activation,
            io_dtype=torch.bfloat16,
            swiglu_limit=None,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.Mxfp4CsfWeights(
            w13=w13,
            w2=w2,
            w13_scales=w13_csf,
            w2_scales=w2_csf,
            w13_scale_scratch=torch.empty_like(s13_cpu, device=device),
            w2_scale_scratch=torch.empty_like(s2_cpu, device=device),
        ),
    )

    x_bf16 = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    topk_weights = F.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(device=device, dtype=torch.float32)

    sh = mxfp8.dense_rows_storage_shapes(num_tokens, hidden_size)
    a_q = torch.empty(sh[0], dtype=torch.float8_e4m3fn, device=device)
    a_sc = torch.empty(sh[1], dtype=torch.uint8, device=device)
    a_tmp = torch.empty(sh[2], dtype=torch.uint8, device=device)
    mxfp8_rows.quantize_mxfp8_rows_cute(x_bf16, a_q, a_sc, a_tmp)

    cap = ExecutionCapacity(max_tokens=num_tokens, top_k=top_k, input_format="mxfp8")
    q = _query(
        experts,
        cap,
        num_tokens,
        fused_moe.RoutingSpec(),
        FrozenMapping(),
        FrozenMapping(),
    )
    default_cfg = tuning.TUNING.default_config(q, detect_device(device).identity)
    assert default_cfg.backend == "dynamic"
    assert default_cfg.route_planner == "triton"

    def _run_plan(override):
        ep = fused_moe.plan_execution(experts=experts, capacity=cap, override=override)
        out = torch.full(
            (num_tokens, hidden_size),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        sess = PreparationSession(compile_workers=0, autotune=False)
        box: dict[str, object] = {}

        def _prep(st):
            sc = [
                torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
                for spec in st.scratch.scratch_specs()
            ]
            b = st.bind(
                a=a_q,
                a_scales=a_sc,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            box["st"] = st
            box["b"] = b
            box["sc"] = sc
            return PreparedCall(run=lambda: st.run(b))

        sess.prepare((ep.request(name="moe", prepare_call=_prep),))
        out.fill_(float("nan"))
        box["st"].run(box["b"])
        torch.cuda.synchronize()
        eager_out = out.clone()

        out.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            box["st"].run(box["b"])
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_out = out.clone()
        return box["st"].config, eager_out, graph_out

    # Unmocked live default path vs explicit route_planner="internal" baseline.
    def_live_cfg, def_eager, def_graph = _run_plan(None)
    assert def_live_cfg.route_planner == "triton"
    ref_cfg = replace(default_cfg, route_planner="internal")
    ref_live_cfg, ref_eager, _ = _run_plan(ref_cfg)
    assert ref_live_cfg.route_planner == "internal"

    assert torch.isfinite(def_eager).all()
    assert torch.isfinite(def_graph).all()
    assert torch.isfinite(ref_eager).all()

    rel_l2 = (def_eager.float() - ref_eager.float()).norm().item() / max(
        ref_eager.float().norm().item(), 1e-8
    )
    cos = F.cosine_similarity(
        def_eager.float().flatten(), ref_eager.float().flatten(), dim=0
    ).item()
    assert rel_l2 < 5e-3, f"default triton vs internal rel_l2={rel_l2:.3e}"
    assert cos > 0.9999, f"default triton vs internal cos={cos:.6f}"

    graph_rel_l2 = (def_graph.float() - def_eager.float()).norm().item() / max(
        def_eager.float().norm().item(), 1e-8
    )
    assert graph_rel_l2 < 5e-3, f"CUDAGraph vs eager rel_l2={graph_rel_l2:.3e}"
