"""Projection rounding, capacity, aliasing, and captured stream-gate execution."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import hyperconnection_gate as gate
from b12x.preparation import PreparationSession, PreparedCall
from b12x._lib.runtime_control import kernel_resolution_guard
from ..conftest import require_b12x


def operands(rows, hidden=2560, streams=4, rank=320, capacity=None):
    require_b12x()
    torch.manual_seed(2153)
    options = dict(device="cuda", dtype=torch.bfloat16)
    return (
        torch.randn(rows, rank, **options) * 0.125,
        torch.randn(streams * hidden, rank, **options) * 0.125,
        torch.randn(rows, streams * hidden, **options),
        torch.empty(rows, hidden, **options),
        torch.empty(capacity or rows, streams * hidden, **options),
    )


def prepared(session, tensors, config):
    x, w, v, out, workspace = tensors
    plan = gate.plan(
        gate.Query(
            max_rows=x.shape[0],
            hidden_size=out.shape[1],
            streams=v.shape[1] // out.shape[1],
            rank=x.shape[1],
        ),
        override=config,
    )
    session.prepare(
        (
            plan.request(
                name="gate",
                prepare_call=lambda state: PreparedCall(
                    run=lambda: state.run(x, w, v, out, workspace)
                ),
            ),
        )
    )
    return plan


@pytest.mark.parametrize(
    "shape",
    [
        (1, 17, 1, 32),
        (6, 33, 2, 48),
        (48, 64, 8, 32),
        (129, 2560, 4, 320),
        (4096, 2560, 4, 320),
    ],
)
def test_fused_projection_matches_bf16_rounding_and_stream_tails(shape):
    tensors = operands(*shape)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gate.run(x, w, v, out=out, workspace=workspace, plan=plan)
        for scale in (0.01, 0.125, 1, 4):
            x.normal_(std=scale)
            v.normal_(std=scale)
            v[0].zero_()
            reference = gate.reference(x, w, v, streams=shape[2])
            out.fill_(float("nan"))
            workspace.fill_(float("nan"))
            before = torch.cuda.memory_allocated()
            with kernel_resolution_guard("captured hyperconnection gate"):
                graph.replay()
                torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == before
            torch.testing.assert_close(out, reference, rtol=0.008, atol=0.002)
            assert not out[0].count_nonzero()


@pytest.mark.parametrize("implementation", ["torch", "mma", "simt", "tc"])
def test_existing_projection_paths_reuse_the_same_contract(implementation):
    tensors = operands(6)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config(implementation=implementation))
        torch.testing.assert_close(
            out, gate.reference(x, w, v, streams=4), rtol=0.008, atol=0.002
        )
        assert plan.selection.config.implementation == implementation


def test_live_prefix_reuses_compiled_program_and_preserves_workspace_tail():
    x, w, v, out, workspace = tensors = operands(17, capacity=32)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        for rows in (1, 6, 0, 17, 3):
            workspace.fill_(19)
            with kernel_resolution_guard("live gate prefix"):
                gate.run(
                    x[:rows],
                    w,
                    v[:rows],
                    out=out[:rows],
                    workspace=workspace,
                    plan=plan,
                )
            torch.testing.assert_close(
                out[:rows],
                gate.reference(x[:rows], w, v[:rows], streams=4),
                rtol=0.008,
                atol=0.002,
            )
            assert torch.all(workspace == 19)


def test_gate_rejects_aliases_and_mismatched_geometry():
    x, w, v, out, workspace = tensors = operands(6)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        with pytest.raises(ValueError, match="overlap"):
            gate.run(x, w, v, out=out, workspace=v, plan=plan)
        with pytest.raises(ValueError, match="prepared shapes"):
            gate.run(x[:, :16], w, v, out=out, workspace=workspace, plan=plan)
        with pytest.raises(ValueError, match="workspace"):
            gate.run(x, w, v, out=out, workspace=workspace[:3], plan=plan)


def test_complete_gate_tuning_includes_fusion_and_eligible_projection_plans():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    query = gate.Query(max_rows=6, hidden_size=2560, streams=4, rank=320)
    choices = tuple(TUNING.parameter_space(query, None).configurations())
    assert {c["implementation"] for c in choices} == {
        "fused",
        "simt",
        "mma",
        "tc",
        "torch",
    }
    for choice in choices:
        TUNING.validate_config(query, gate.Config(**dict(choice)), None)
    with pytest.raises(ValueError, match="streams"):
        TUNING.validate_query(replace(query, streams=3), None)
    with pytest.raises(ValueError, match="multiple of 16"):
        TUNING.validate_query(replace(query, rank=17), None)
    for field, value in (("hidden_size", 65537), ("max_rows", 2**31), ("rank", 2**31)):
        with pytest.raises(ValueError, match="supported indexing"):
            TUNING.validate_query(replace(query, **{field: value}), None)


def test_other_architectures_retain_existing_projection_candidates():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    device = SimpleNamespace(compute_capability=(10, 3))
    query = gate.Query(max_rows=6, hidden_size=2560, streams=4, rank=320)
    choices = tuple(TUNING.parameter_space(query, device).configurations())
    assert {c["implementation"] for c in choices} == {"simt", "mma", "tc", "torch"}
    assert TUNING.default_config(query, device).implementation != "fused"
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(query, gate.Config(), device)


def test_custom_op_survives_fullgraph_compilation():
    x, w, v, out, workspace = tensors = operands(6)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())

        def run(x, v):
            return gate.run(x, w, v, out=out, workspace=workspace, plan=plan)

        compiled = torch.compile(run, fullgraph=True)
        for _ in range(2):
            x.normal_(std=0.125)
            v.normal_()
            torch.testing.assert_close(
                compiled(x, v),
                gate.reference(x, w, v, streams=4),
                rtol=0.008,
                atol=0.002,
            )


@pytest.mark.parametrize("implementation", ["fused", "simt"])
def test_compilation_does_not_copy_logit_workspace_capacity(implementation):
    tensors = operands(6, capacity=4096)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config(implementation=implementation))

        def run(x, v):
            return gate.run(x, w, v, out=out, workspace=workspace, plan=plan)

        compiled = torch.compile(run, fullgraph=True)
        compiled(x, v)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler:
            compiled(x, v)
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in profiler.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert len(kernels) == (1 if implementation == "fused" else 2), kernels
        if implementation == "fused":
            assert "projection_gate" in kernels[0]


@pytest.mark.parametrize(
    ("query", "expected_cfg"),
    [
        # Decode M=1..2, rank 96..176 (M=1) / 128..176 (M=2), S>=2, S*H>=4096 -> SIMT r=2
        (
            gate.Query(max_rows=1, hidden_size=2560, streams=4, rank=96),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=1, hidden_size=4096, streams=4, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=1, hidden_size=2048, streams=2, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=2, hidden_size=4096, streams=4, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=2, hidden_size=4096, streams=2, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        # Decode M=1..4, high-rank >= 192 -> SIMT r=4 (S>=4 S*H>=4096, or S=2 M<=2 S*H>=4096 / M<=4 S*H>=8192)
        (
            gate.Query(max_rows=1, hidden_size=2560, streams=4, rank=320),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=1, hidden_size=4096, streams=2, rank=256),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=2, hidden_size=2560, streams=8, rank=320),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=4, hidden_size=2560, streams=4, rank=192),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=4, hidden_size=4096, streams=2, rank=256),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        # Small-M low-rank multi-stream decode (M<=4, S>=4, H>=512, R<=64) -> fused 16x16x64 st=2
        (
            gate.Query(max_rows=1, hidden_size=512, streams=4, rank=32),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=1, hidden_size=4096, streams=4, rank=16),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=1, hidden_size=2560, streams=4, rank=64),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=1, hidden_size=2048, streams=8, rank=32),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=4, hidden_size=4096, streams=4, rank=32),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        # M=8..64 wide high-rank (S>=4, S*H>=16384, R>=192, R%32==0) -> TC GEMV + gate mean
        (
            gate.Query(max_rows=8, hidden_size=4096, streams=4, rank=192),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=8, hidden_size=7168, streams=4, rank=256),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=16, hidden_size=2048, streams=8, rank=256),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=32, hidden_size=5120, streams=4, rank=256),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=64, hidden_size=4096, streams=4, rank=320),
            gate.Config(implementation="tc", gate_block=256),
        ),
        # Large-M high-rank S<=2 prefill (M>=512, H>=1024, R>=256) -> fused 64x64x32 st=3
        (
            gate.Query(max_rows=512, hidden_size=4096, streams=1, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=512, hidden_size=2048, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=1024, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=2, rank=320),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=2048, hidden_size=4096, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        # Large-M high-rank S==4 prefill (M>=1024 or M>=512 & S*H>=16384) -> fused 64x32x32 st=3
        (
            gate.Query(max_rows=512, hidden_size=4096, streams=4, rank=256),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=4, rank=256),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=2048, hidden_size=2560, streams=4, rank=320),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=512, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        # Large-M mid-rank prefill (M>=1024, S<=4, H>=2048, 128<=R<256) -> fused 32x64x32 st=2
        (
            gate.Query(max_rows=1024, hidden_size=2048, streams=4, rank=128),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=4, rank=128),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=4096, streams=4, rank=224),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        (
            gate.Query(max_rows=2048, hidden_size=4096, streams=4, rank=128),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        # Unchanged boundaries retain fused 32x32x64 st=3
        (gate.Query(max_rows=1, hidden_size=256, streams=4, rank=32), gate.Config()),
        (gate.Query(max_rows=1, hidden_size=4096, streams=2, rank=64), gate.Config()),
        (gate.Query(max_rows=1, hidden_size=512, streams=4, rank=320), gate.Config()),
        (gate.Query(max_rows=4, hidden_size=2048, streams=2, rank=256), gate.Config()),
        (gate.Query(max_rows=4, hidden_size=2560, streams=4, rank=128), gate.Config()),
        (gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320), gate.Config()),
        (gate.Query(max_rows=8, hidden_size=4096, streams=4, rank=208), gate.Config()),
        (
            gate.Query(max_rows=128, hidden_size=4096, streams=4, rank=256),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=512, hidden_size=2560, streams=4, rank=320),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=8, rank=320),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=1024, streams=4, rank=128),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=4096, streams=4, rank=64),
            gate.Config(),
        ),
    ],
)
def test_sm121_default_config_tunes_decode_and_prefill_and_preserves_non_sm121(
    query, expected_cfg
):
    from b12x.gemm.hyperconnection_gate._tuning import Config, TUNING
    from b12x.preparation import DeviceIdentity

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA SM103")
    sm89 = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA SM89")

    cfg = TUNING.default_config(query, gb10)
    assert cfg == expected_cfg
    TUNING.validate_config(query, cfg, gb10)
    plan = TUNING.eligible_plan(query, gb10)
    choice_cfgs = {c for _, c in plan.candidates}
    assert cfg in choice_cfgs
    assert Config() in choice_cfgs

    for other in (rtx_5090, None):
        assert TUNING.default_config(query, other) == Config()
    for non_fused in (sm103, sm89):
        other_cfg = TUNING.default_config(query, non_fused)
        assert other_cfg.implementation != "fused"
        TUNING.validate_config(query, other_cfg, non_fused)


def test_sm121_hyperconnection_gate_tuning_fuzz_and_defensive_sm_count():
    from b12x.gemm.hyperconnection_gate._tuning import Config, TUNING
    from b12x.preparation import DeviceIdentity

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    bad_sm = SimpleNamespace(compute_capability=(12, 1), sm_count=None)

    for max_rows in (1, 2, 3, 4, 8, 16, 32, 64, 128, 512, 1024, 2048):
        for hidden_size in (256, 512, 1024, 2048, 2560, 4096, 7168):
            for streams in (1, 2, 4, 8):
                for rank in (16, 32, 64, 96, 128, 176, 192, 208, 256, 320):
                    q = gate.Query(
                        max_rows=max_rows,
                        hidden_size=hidden_size,
                        streams=streams,
                        rank=rank,
                    )
                    cfg = TUNING.default_config(q, gb10)
                    TUNING.validate_config(q, cfg, gb10)
                    assert cfg in {c for _, c in TUNING.choices(q, gb10)}
                    assert TUNING.default_config(q, bad_sm) == Config()
                    assert TUNING.default_config(q, rtx_5090) == Config()
                    assert TUNING.default_config(q, None) == Config()


@pytest.mark.parametrize(
    ("rows", "hidden", "streams", "rank", "expected_cfg", "legacy_cfg"),
    [
        (
            1,
            4096,
            4,
            128,
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            1,
            4096,
            2,
            256,
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
            gate.Config(),
        ),
        (
            2,
            4096,
            4,
            128,
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
            gate.Config(),
        ),
        (
            1,
            4096,
            4,
            32,
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
            gate.Config(),
        ),
        (
            16,
            4096,
            4,
            256,
            gate.Config(implementation="tc", gate_block=256),
            gate.Config(),
        ),
        (
            512,
            4096,
            4,
            256,
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
            gate.Config(),
        ),
        (
            1024,
            4096,
            2,
            256,
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            1024,
            4096,
            4,
            128,
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
            gate.Config(),
        ),
    ],
)
def test_sm121_promoted_defaults_match_reference_and_mutated_replay(
    rows, hidden, streams, rank, expected_cfg, legacy_cfg
):
    device = require_b12x()
    is_sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    torch.manual_seed(20261213 + rows + hidden + streams + rank)
    x = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.125
    w = (
        torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    v = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    x2 = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.125
    w2 = (
        torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    v2 = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    out = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    out_legacy = torch.full(
        (rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace = torch.full(
        (rows, streams * hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace_legacy = torch.full(
        (rows, streams * hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    plan_default = gate.plan(query, override=None if is_sm121 else expected_cfg)
    plan_legacy = gate.plan(query, override=legacy_cfg)
    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        captured = {}

        def prep_def(state):
            captured["def"] = lambda: state.run(x, w, v, out, workspace)
            return PreparedCall(run=captured["def"])

        def prep_leg(state):
            captured["leg"] = lambda: state.run(x, w, v, out_legacy, workspace_legacy)
            return PreparedCall(run=captured["leg"])

        with session.prepare(
            (
                plan_default.request(name="hc_def", prepare_call=prep_def),
                plan_legacy.request(name="hc_leg", prepare_call=prep_leg),
            )
        ):
            if is_sm121:
                assert plan_default.selection.config == expected_cfg
            assert plan_legacy.selection.config == legacy_cfg
            session.freeze()
            g_def = torch.cuda.CUDAGraph()
            g_leg = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_def):
                    captured["def"]()
                with torch.cuda.graph(g_leg):
                    captured["leg"]()

                out.fill_(float("nan"))
                out_legacy.fill_(float("nan"))
                workspace.fill_(float("nan"))
                workspace_legacy.fill_(float("nan"))
                g_def.replay()
                g_leg.replay()
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out,
                    gate.reference(x, w, v, streams=streams),
                    rtol=0.008,
                    atol=0.002,
                )
                torch.testing.assert_close(out, out_legacy, rtol=0.008, atol=0.002)

                # Mutate inputs in place and replay the frozen graphs.
                x.copy_(x2)
                w.copy_(w2)
                v.copy_(v2)
                out.fill_(float("nan"))
                out_legacy.fill_(float("nan"))
                workspace.fill_(float("nan"))
                workspace_legacy.fill_(float("nan"))
                g_def.replay()
                g_leg.replay()
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out,
                    gate.reference(x, w, v, streams=streams),
                    rtol=0.008,
                    atol=0.002,
                )
                torch.testing.assert_close(out, out_legacy, rtol=0.008, atol=0.002)
            finally:
                g_def.reset()
                g_leg.reset()


def test_fused_smem_limit_excludes_out_of_resources_tiles():
    from b12x.gemm.hyperconnection_gate._tuning import (
        TUNING,
        _SM120_MAX_SMEM_BYTES,
        _fused_smem_bytes,
    )

    query = gate.Query(max_rows=64, hidden_size=256, streams=8, rank=128)
    for bad_tile_m in (16, 32):
        bad = gate.Config(
            implementation="fused",
            tile_m=bad_tile_m,
            tile_h=64,
            tile_k=64,
            num_stages=3,
        )
        assert _fused_smem_bytes(8, bad_tile_m, 64, 64, 3) > _SM120_MAX_SMEM_BYTES
        with pytest.raises(ValueError, match="shared memory"):
            TUNING.validate_config(query, bad, None)

    for streams in (1, 2, 4, 8):
        q_s = gate.Query(max_rows=64, hidden_size=256, streams=streams, rank=128)
        default_s = TUNING.default_config(q_s, None)
        TUNING.validate_config(q_s, default_s, None)
        all_choices = [cfg for _, cfg in TUNING.choices(q_s, None)]
        assert default_s in all_choices
        for cfg in all_choices:
            TUNING.validate_config(q_s, cfg, None)
            if cfg.implementation == "fused":
                assert (
                    _fused_smem_bytes(
                        streams, cfg.tile_m, cfg.tile_h, cfg.tile_k, cfg.num_stages
                    )
                    <= _SM120_MAX_SMEM_BYTES
                )

    fused_choices = [
        cfg for _, cfg in TUNING.choices(query, None) if cfg.implementation == "fused"
    ]
    assert fused_choices
    # 2-stage and tile_k=32 variants stay within 101,376 B and remain admitted.
    for valid in (
        gate.Config(tile_m=16, tile_h=64, tile_k=64, num_stages=2),
        gate.Config(tile_m=32, tile_h=64, tile_k=64, num_stages=2),
        gate.Config(tile_m=16, tile_h=64, tile_k=32, num_stages=3),
        gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=3),
    ):
        assert valid in fused_choices


def test_tuning_enforces_int32_grid_product_and_canonical_knobs():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")

    # Fused 32x32 default overflows signed int32 grid product (2**20 * 2**11 == 2**31).
    q_fused_overflow = gate.Query(
        max_rows=33_554_432, hidden_size=65_536, streams=1, rank=16
    )
    with pytest.raises(ValueError, match="int32 grid product"):
        TUNING.validate_config(q_fused_overflow, gate.Config(), sm120)
    default_fused = TUNING.default_config(q_fused_overflow, sm120)
    TUNING.validate_config(q_fused_overflow, default_fused, sm120)
    assert default_fused in {cfg for _, cfg in TUNING.choices(q_fused_overflow, sm120)}

    # Separate gate_block=32 overflows signed int32 grid product (2**20 * 2**11 == 2**31).
    q_gate_overflow = gate.Query(
        max_rows=1_048_576, hidden_size=65_536, streams=1, rank=16
    )
    bad_gate = gate.Config(implementation="torch", gate_block=32)
    with pytest.raises(ValueError, match="int32 grid product"):
        TUNING.validate_config(q_gate_overflow, bad_gate, sm120)
    assert bad_gate not in {cfg for _, cfg in TUNING.choices(q_gate_overflow, sm120)}
    good_gate = gate.Config(implementation="torch", gate_block=64)
    TUNING.validate_config(q_gate_overflow, good_gate, sm120)

    # Extreme capacity where no fused tile fits int32 grid product falls back cleanly.
    q_extreme = gate.Query(max_rows=2**30, hidden_size=65_536, streams=8, rank=16)
    default_extreme = TUNING.default_config(q_extreme, sm120)
    assert default_extreme.implementation != "fused"
    TUNING.validate_config(q_extreme, default_extreme, sm120)
    assert default_extreme in {cfg for _, cfg in TUNING.choices(q_extreme, sm120)}

    # Reject non-int types and noncanonical inactive knobs.
    q_small = gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320)
    for bad in (
        gate.Config(tile_m=32.0),  # type: ignore[arg-type]
        gate.Config(implementation="torch", gate_block=True),  # type: ignore[arg-type]
        gate.Config(implementation="fused", gate_block=32),
        gate.Config(implementation="fused", rows_per_tile=4),
        gate.Config(implementation="fused", block_threads=256),
        gate.Config(implementation="torch", tile_m=16),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_config(q_small, bad, sm120)


def test_state_run_and_materialize_guard_device_dispatch_retained_and_reject_0d(
    monkeypatch,
):
    from contextlib import contextmanager

    import b12x.gemm.hyperconnection_gate._preparation as prep

    q = gate.Query(max_rows=4, hidden_size=32, streams=2, rank=16)
    dev = torch.device("cpu")
    events: list[tuple[object, ...]] = []

    @contextmanager
    def spy_cuda_device(target):
        events.append(("enter", target))
        try:
            yield
        finally:
            events.append(("exit", target))

    class FakeCompiledKernel:
        def __init__(self, label):
            self.label = label

        def __getitem__(self, grid):
            def launch(*args):
                events.append(("launch", self.label, grid, args))

            return launch

    monkeypatch.setattr(torch.cuda, "device", spy_cuda_device)

    # 1. 0-D scalar source raises ValueError (not IndexError).
    fused_state = prep.State(
        q, gate.Config(), dev, {"fused": FakeCompiledKernel("fused")}
    )
    scalar = torch.tensor(1.0, dtype=torch.bfloat16)
    weight = torch.empty((64, 16), dtype=torch.bfloat16)
    norm = torch.empty((2, 64), dtype=torch.bfloat16)
    out = torch.empty((2, 32), dtype=torch.bfloat16)
    ws = torch.empty((2, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prepared shapes"):
        fused_state.run(scalar, weight, norm, out, ws)

    # 2. Fused path switches device and launches retained CompiledKernel directly.
    src = torch.empty((2, 16), dtype=torch.bfloat16)
    events.clear()
    fused_state.run(src, weight, norm, out, ws)
    assert len(events) == 3
    assert events[0] == ("enter", dev)
    assert events[2] == ("exit", dev)
    tag, label, grid, args = events[1]
    assert (tag, label, grid) == ("launch", "fused", (1, 1, 1))
    assert args[0] is src
    assert args[1] is weight
    assert args[2] is norm
    assert args[3] is out
    assert args[4:] == (2, 32, 2, 16, 32, 32, 64)

    # 3. Separate path switches device and launches retained gemv + gate CompiledKernel.
    def fake_gemv(s, w, dst):
        events.append(("gemv", tuple(s.shape), tuple(w.shape), tuple(dst.shape)))

    sep_cfg = gate.Config(implementation="simt", gate_block=32)
    sep_state = prep.State(
        q, sep_cfg, dev, {"gemv": fake_gemv, "gate": FakeCompiledKernel("gate")}
    )
    events.clear()
    sep_state.run(src, weight, norm, out, ws)
    assert len(events) == 4
    assert events[0] == ("enter", dev)
    assert events[1] == ("gemv", (2, 16), (64, 16), (2, 64))
    assert events[3] == ("exit", dev)
    tag, label, grid, args = events[2]
    assert (tag, label, grid) == ("launch", "gate", (2, 1, 1))
    assert args[0] is norm
    assert args[1].data_ptr() == ws.data_ptr() and args[1].shape == (2, 64)
    assert args[2] is out
    assert args[3:] == (32, 2, 32)

    # 4. materialize wraps both compile_gate and load_programs in torch.cuda.device(target).
    fake_progs = {"fused": FakeCompiledKernel("fused")}
    monkeypatch.setattr(
        prep,
        "compile_gate",
        lambda qp, cp, ordinal: events.append(("compile", ordinal)) or fake_progs,
    )
    monkeypatch.setattr(
        prep,
        "load_programs",
        lambda progs: events.append(("load", tuple(progs.keys()))),
    )
    monkeypatch.setattr(prep, "attach_programs", lambda obj, progs: obj)
    events.clear()
    p = prep.plan(q)
    state = p._materialize(
        SimpleNamespace(config=gate.Config()), SimpleNamespace(ordinal=3)
    )
    assert state.device == torch.device("cuda", 3)
    assert events == [
        ("enter", torch.device("cuda", 3)),
        ("compile", 3),
        ("load", ("fused",)),
        ("exit", torch.device("cuda", 3)),
    ]


@pytest.mark.parametrize("implementation", ["fused", "simt", "torch"])
def test_retained_triton_kernels_bypass_jit_under_frozen_capture(
    monkeypatch, implementation
):
    from b12x.gemm.hyperconnection_gate import _kernel as gate_kernel
    from b12x.norm.hyperconnection import _kernels as hc_kernels

    device = require_b12x()
    x, w, v, out, workspace = operands(8)
    query = gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320)
    plan = gate.plan(query, override=gate.Config(implementation=implementation))
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        with session.prepare(
            (
                plan.request(
                    name=f"hc_retained_{implementation}",
                    prepare_call=lambda _state: PreparedCall(run=lambda: None),
                ),
            )
        ):
            session.freeze()

            def _forbid_jit(*args, **kwargs):
                raise AssertionError(
                    "hyperconnection_gate must launch retained compiled programs directly"
                )

            monkeypatch.setattr(gate_kernel.projection_gate, "run", _forbid_jit)
            monkeypatch.setattr(hc_kernels._gate_mean_kernel, "run", _forbid_jit)

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    gate.run(x, w, v, out=out, workspace=workspace, plan=plan)
                out.fill_(float("nan"))
                workspace.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    out, gate.reference(x, w, v, streams=4), rtol=0.008, atol=0.002
                )
            finally:
                graph.reset()

            # Dynamic prefix rows also launch retained programs directly without JIT.
            for rows in (1, 5):
                out[:rows].fill_(float("nan"))
                gate.run(
                    x[:rows],
                    w,
                    v[:rows],
                    out=out[:rows],
                    workspace=workspace,
                    plan=plan,
                )
                torch.testing.assert_close(
                    out[:rows],
                    gate.reference(x[:rows], w, v[:rows], streams=4),
                    rtol=0.008,
                    atol=0.002,
                )


def test_all_admitted_8stream_fused_candidates_compile_and_launch():
    from b12x.gemm.hyperconnection_gate._preparation import State, compile_gate
    from b12x.gemm.hyperconnection_gate._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    require_b12x()
    x, w, v, out, workspace = operands(16, hidden=256, streams=8, rank=128)
    device = x.device
    cap = torch.cuda.get_device_capability(device)
    props = torch.cuda.get_device_properties(device)
    dev_id = DeviceIdentity("nvidia", cap, props.multi_processor_count, props.name)
    query = gate.Query(max_rows=32, hidden_size=256, streams=8, rank=128)
    expected = gate.reference(x, w, v, streams=8)

    fused_configs = [
        cfg for _, cfg in TUNING.choices(query, dev_id) if cfg.implementation == "fused"
    ]
    assert fused_configs
    for cfg in fused_configs:
        programs = compile_gate(
            TUNING.encode_query(query), TUNING.encode_config(cfg), device.index
        )
        out.fill_(float("nan"))
        State(query, cfg, device, programs).run(x, w, v, out, workspace)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, expected, rtol=0.008, atol=0.002)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA devices")
@pytest.mark.parametrize("implementation", ["fused", "torch"])
def test_non_current_cuda_device_execution(implementation):
    require_b12x()
    target = torch.device("cuda", 1)
    torch.manual_seed(2154)
    options = dict(device=target, dtype=torch.bfloat16)
    x = torch.randn(8, 320, **options) * 0.125
    w = torch.randn(4 * 2560, 320, **options) * 0.125
    v = torch.randn(8, 4 * 2560, **options)
    out = torch.empty(8, 2560, **options)
    ws = torch.empty(8, 4 * 2560, **options)
    query = gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320)
    plan = gate.plan(query, override=gate.Config(implementation=implementation))
    with torch.cuda.device(0):
        with PreparationSession(
            device=target, autotune=False, prime=False, compile_workers=0
        ) as session:
            with session.prepare(
                (
                    plan.request(
                        name=f"hc_dev1_{implementation}",
                        prepare_call=lambda _state: PreparedCall(run=lambda: None),
                    ),
                )
            ):
                out.fill_(float("nan"))
                gate.run(x, w, v, out=out, workspace=ws, plan=plan)
                torch.cuda.synchronize(target)
                torch.testing.assert_close(
                    out, gate.reference(x, w, v, streams=4), rtol=0.008, atol=0.002
                )
