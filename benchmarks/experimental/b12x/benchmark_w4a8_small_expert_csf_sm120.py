#!/usr/bin/env python3
"""Reproducible SM120 CUDA-graph benchmark for small-expert W4A8-MX CSF scale defaults.

Compares inline CSF scale reconstruction (``csf_inline_scales=True``) against
expanded CSF scales (``csf_inline_scales=False``) for both unamortized calls
(``scales_expanded=False``, timing ``scale_expansion + fused_moe``) and
pre-expanded calls (``scales_expanded=True`` after ``expand_scales(experts)``)
across the canonical ``b12x`` routing mixture (``diffuse``, ``skewed``,
``correlated``) and cold-L2 single-replay ``diffuse`` graphs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
import pathlib
import statistics
import subprocess
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_B12X_COMPAT = _REPO_ROOT / "flashinfer" / "experimental" / "b12x" / "_compat"
for _path in (str(_B12X_COMPAT), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402

from b12x.moe import fused_moe  # noqa: E402
from b12x.moe._shared.kernels.reference import compare_to_reference  # noqa: E402
from b12x.moe.fused_moe._tuning import TUNING  # noqa: E402
from b12x.moe.fused_moe.workloads import ROUTING_MIX, make_routing_ids  # noqa: E402
from b12x.preparation import PreparationSession, PreparedCall  # noqa: E402
from b12x.preparation.device import detect_device  # noqa: E402
from b12x.quantization import mxfp8  # noqa: E402
from benchmarks.experimental.b12x.benchmark_ds4_moe import (  # noqa: E402
    _make_quantized_stack,
)
from benchmarks.experimental.b12x.moe_preparation import (  # noqa: E402
    prepare_csf_32x2_weights,
    prepared_call,
    scratch_for,
)


@dataclass(frozen=True)
class BenchmarkCase:
    group: str
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    prequantized: bool
    num_tokens: int
    expected_inline: bool
    expected_backend: str = "dynamic"
    expected_tile_m: int | None = None

    @property
    def layout_label(self) -> str:
        layout = "compact" if self.intermediate_size % 128 == 64 else "non-compact"
        inp = "MXFP8" if self.prequantized else "BF16"
        return f"{layout} / {inp}"

    @property
    def case_id(self) -> str:
        inp = "mxfp8" if self.prequantized else "bf16"
        return (
            f"{self.group}:E{self.num_experts}_k{self.top_k}_"
            f"H{self.hidden_size}_I{self.intermediate_size}_{inp}_M{self.num_tokens}"
        )


SWITCHED_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase("switched", 64, 8, 2048, 512, False, 384, False, "dynamic", 64),
    BenchmarkCase("switched", 64, 8, 2048, 512, False, 512, False, "dynamic", 64),
    BenchmarkCase("switched", 64, 6, 5120, 768, False, 384, False, "dynamic", 64),
    BenchmarkCase("switched", 64, 6, 5120, 768, False, 512, False, "dynamic", 64),
    BenchmarkCase("switched", 64, 6, 5120, 576, True, 384, False, "dynamic", 64),
    BenchmarkCase("switched", 64, 6, 5120, 576, True, 512, False, "dynamic", 128),
    BenchmarkCase("switched", 64, 6, 5120, 576, True, 1024, False, "dynamic", 128),
    BenchmarkCase("switched", 128, 8, 2048, 512, False, 768, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 8, 2048, 512, False, 1024, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 8, 2048, 512, True, 768, False, "dynamic", 128),
    BenchmarkCase("switched", 128, 8, 2048, 512, True, 1024, False, "dynamic", 128),
    BenchmarkCase("switched", 128, 3, 5120, 768, False, 1536, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 3, 5120, 768, False, 2048, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 3, 5120, 768, True, 1536, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 3, 5120, 768, True, 2048, False, "dynamic", 128),
    BenchmarkCase("switched", 128, 3, 5120, 576, True, 1536, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 3, 5120, 576, True, 2048, False, "dynamic", 128),
    BenchmarkCase("switched", 128, 6, 5120, 576, True, 768, False, "dynamic", 64),
    BenchmarkCase("switched", 128, 6, 5120, 576, True, 1024, False, "dynamic", 128),
    BenchmarkCase("switched", 128, 6, 5120, 576, True, 1536, False, "dynamic", 128),
)

CONTROL_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        "control_scale_bytes", 128, 4, 6144, 768, False, 1280, True, "dynamic", 64
    ),
    BenchmarkCase(
        "control_scale_bytes", 128, 4, 6144, 768, False, 1536, True, "dynamic", 64
    ),
    BenchmarkCase(
        "control_scale_bytes", 128, 4, 6144, 768, False, 2048, True, "dynamic", 64
    ),
    BenchmarkCase(
        "control_large_e", 384, 6, 5120, 768, False, 2560, True, "dynamic", 64
    ),
    BenchmarkCase(
        "control_large_e", 384, 6, 5120, 768, True, 2560, True, "dynamic", 64
    ),
    BenchmarkCase("control_low_occ", 128, 3, 5120, 576, False, 16, True, "micro", None),
    BenchmarkCase(
        "control_low_occ", 128, 3, 5120, 576, False, 128, True, "dynamic", 16
    ),
    BenchmarkCase("control_low_occ", 128, 6, 5120, 576, False, 16, True, "micro", None),
    BenchmarkCase(
        "control_low_occ", 128, 6, 5120, 576, False, 128, True, "dynamic", 16
    ),
    BenchmarkCase(
        "control_low_occ", 128, 3, 5120, 768, False, 128, True, "dynamic", 16
    ),
    BenchmarkCase(
        "control_low_occ", 128, 3, 5120, 768, False, 1024, True, "dynamic", 32
    ),
    BenchmarkCase(
        "control_low_occ", 128, 8, 2048, 512, False, 128, True, "dynamic", 16
    ),
    BenchmarkCase(
        "control_low_occ", 128, 8, 2048, 512, False, 256, True, "dynamic", 32
    ),
)


def _git_rev(*args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _build_csf_experts(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    seed: int,
    device: torch.device,
):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    w13, s13 = _make_quantized_stack(
        num_experts, 2 * intermediate_size, hidden_size, gen=gen, device=device
    )
    w2, s2 = _make_quantized_stack(
        num_experts, hidden_size, intermediate_size, gen=gen, device=device
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    one = torch.ones((), dtype=torch.float32, device=device)
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A8,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        constraints=fused_moe.WeightPlanConstraints(scale_compression="csf"),
    )
    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s13,
        w2_block_scales=s2,
        w13_global_scales=ones,
        w2_global_scales=ones,
        input_scale=one,
        intermediate_scale=one,
        immutable_input_scales=True,
    )
    scale_scratch = (torch.empty_like(s13), torch.empty_like(s2))
    experts = prepare_csf_32x2_weights(
        plan=weight_plan, weights=packed, scale_scratch=scale_scratch
    )
    return experts, scale_scratch


def _prepare_inputs(
    case: BenchmarkCase,
    *,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, tuple[object, ...]]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x_bf16 = (
        torch.randn((case.num_tokens, case.hidden_size), generator=gen) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    if not case.prequantized:
        return {"a": x_bf16}, x_bf16, (x_bf16,)

    shapes = mxfp8.dense_rows_storage_shapes(case.num_tokens, case.hidden_size)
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
        qs.freeze()
        mxfp8.quantize_dense_rows(x_bf16, a_vals, a_scales, smma, plan=q_plan)
        torch.cuda.synchronize()
    return {"a": a_vals, "a_scales": a_scales}, x_bf16, (x_bf16, a_vals, a_scales, smma)


def _time_graph_warm(
    fn,
    *,
    warm_reps: int,
    warm_trials: int,
) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(warm_reps):
            fn()
    torch.cuda.synchronize()

    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    for _ in range(warm_trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        ev1.synchronize()
        samples_us.append((ev0.elapsed_time(ev1) * 1000.0) / warm_reps)
    graph.reset()
    del graph
    torch.cuda.synchronize()
    return statistics.median(samples_us)


def _time_graph_cold(
    fn,
    *,
    flush_buf: torch.Tensor,
    cold_trials: int,
) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    for _ in range(4):
        flush_buf.zero_()
        graph.replay()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    for _ in range(cold_trials):
        flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        ev1.synchronize()
        samples_us.append(ev0.elapsed_time(ev1) * 1000.0)
    graph.reset()
    del graph
    torch.cuda.synchronize()
    return statistics.median(samples_us)


def _measure_case(
    case: BenchmarkCase,
    experts,
    *,
    device: torch.device,
    device_identity,
    flush_buf: torch.Tensor,
    warm_reps: int,
    warm_trials: int,
    cold_trials: int,
    compile_workers: int,
    check_parity: bool,
) -> dict:
    bind_in, x_bf16, _input_owners = _prepare_inputs(
        case, seed=42 + case.num_tokens, device=device
    )
    routing_by_workload = {
        workload: make_routing_ids(
            case.num_tokens,
            case.top_k,
            case.num_experts,
            workload=workload,
            seed=1001 + case.num_tokens + idx * 97,
            device=device,
        )
        for idx, workload in enumerate(ROUTING_MIX)
    }
    ids_buf = routing_by_workload["diffuse"].clone()
    w_buf = (
        torch.softmax(
            torch.arange(case.top_k, dtype=torch.float32, device=device) * 0.125,
            dim=-1,
        )
        .expand(case.num_tokens, -1)
        .contiguous()
    )
    out_def = torch.empty_like(x_bf16)
    out_alt = torch.empty_like(x_bf16)

    cap = fused_moe.ExecutionCapacity(
        max_tokens=case.num_tokens,
        top_k=case.top_k,
        input_format="mxfp8" if case.prequantized else "bf16",
    )
    scale_plan = fused_moe.plan_scale_expansion(
        experts, routes=case.num_tokens * case.top_k
    )
    ep_def = fused_moe.plan_execution(
        experts=experts, capacity=cap, scale_expansion=scale_plan
    )
    default_cfg = TUNING.default_config(ep_def.query, device_identity)
    if default_cfg.csf_inline_scales is not case.expected_inline:
        raise AssertionError(
            f"{case.case_id}: expected default csf_inline_scales={case.expected_inline}, "
            f"got {default_cfg.csf_inline_scales} ({default_cfg})"
        )
    if default_cfg.backend != case.expected_backend:
        raise AssertionError(
            f"{case.case_id}: expected backend={case.expected_backend}, "
            f"got {default_cfg.backend}"
        )
    if (
        case.expected_tile_m is not None
        and default_cfg.dynamic_tile_m != case.expected_tile_m
    ):
        raise AssertionError(
            f"{case.case_id}: expected dynamic_tile_m={case.expected_tile_m}, "
            f"got {default_cfg.dynamic_tile_m}"
        )

    alt_cfg = replace(default_cfg, csf_inline_scales=not default_cfg.csf_inline_scales)
    ep_alt = fused_moe.plan_execution(
        experts=experts,
        capacity=cap,
        override=alt_cfg,
        scale_expansion=scale_plan,
    )

    def _scale_call(state):
        active = torch.empty(case.num_experts, dtype=torch.int32, device=device)
        binding = state.bind(
            ids=ids_buf,
            out13=experts._impl.w1_blockscale,
            out2=experts._impl.w2_blockscale,
            scratch=active,
        )
        return PreparedCall(run=binding.run, owners=(binding, active, experts))

    with PreparationSession(
        device=device, autotune=False, compile_workers=compile_workers
    ) as session:
        session.prepare(
            (
                scale_plan.request(name="scales", prepare_call=_scale_call),
                ep_def.request(
                    name="default",
                    prepare_call=prepared_call(
                        output=out_def,
                        bind=lambda st, sc: st.bind(
                            **bind_in,
                            experts=experts,
                            topk_ids=ids_buf,
                            topk_weights=w_buf,
                            output=out_def,
                            scratch=sc,
                            input_scales_static=True,
                        ),
                    ),
                    dependencies=("scales",),
                ),
                ep_alt.request(
                    name="alt",
                    prepare_call=prepared_call(
                        output=out_alt,
                        bind=lambda st, sc: st.bind(
                            **bind_in,
                            experts=experts,
                            topk_ids=ids_buf,
                            topk_weights=w_buf,
                            output=out_alt,
                            scratch=sc,
                            input_scales_static=True,
                        ),
                    ),
                    dependencies=("scales",),
                ),
            )
        )
        session.freeze()

        ep_inline, ep_expanded = (
            (ep_def, ep_alt) if default_cfg.csf_inline_scales else (ep_alt, ep_def)
        )
        sc_inline = scratch_for(ep_inline)
        sc_exp_total = scratch_for(ep_expanded)
        sc_exp_moe = (
            None if default_cfg.backend == "micro" else scratch_for(ep_expanded)
        )
        b_inline = fused_moe.bind(
            ep_inline,
            scratch=sc_inline,
            **bind_in,
            experts=experts,
            topk_ids=ids_buf,
            topk_weights=w_buf,
            output=out_alt,
            input_scales_static=True,
            scales_expanded=False,
        )
        b_exp_total = fused_moe.bind(
            ep_expanded,
            scratch=sc_exp_total,
            **bind_in,
            experts=experts,
            topk_ids=ids_buf,
            topk_weights=w_buf,
            output=out_def,
            input_scales_static=True,
            scales_expanded=False,
        )
        b_exp_moe = (
            None
            if sc_exp_moe is None
            else fused_moe.bind(
                ep_expanded,
                scratch=sc_exp_moe,
                **bind_in,
                experts=experts,
                topk_ids=ids_buf,
                topk_weights=w_buf,
                output=out_def,
                input_scales_static=True,
                scales_expanded=True,
            )
        )

        parity = None
        if check_parity:
            ids_buf.copy_(routing_by_workload["diffuse"])
            out_alt.fill_(float("nan"))
            out_def.fill_(float("nan"))
            fused_moe.run(binding=b_inline)
            fused_moe.run(binding=b_exp_total)
            torch.cuda.synchronize()
            if not (torch.isfinite(out_alt).all() and torch.isfinite(out_def).all()):
                raise RuntimeError(f"{case.case_id}: nonfinite MoE output")
            if not (torch.count_nonzero(out_alt) and torch.count_nonzero(out_def)):
                raise RuntimeError(f"{case.case_id}: all-zero MoE output")
            metrics = compare_to_reference(out_def, out_alt)
            if metrics.cos < 0.999:
                raise RuntimeError(
                    f"{case.case_id}: expanded vs inline parity failed "
                    f"(cos={metrics.cos:.6f}, max_abs={metrics.max_abs:.6f})"
                )
            parity = {
                "cos": metrics.cos,
                "max_abs": metrics.max_abs,
                "rmse": metrics.rmse,
            }
            if b_exp_moe is not None:
                fused_moe.expand_scales(experts)
                out_def.fill_(float("nan"))
                fused_moe.run(binding=b_exp_moe)
                torch.cuda.synchronize()
                if not torch.isfinite(out_def).all() or not torch.count_nonzero(
                    out_def
                ):
                    raise RuntimeError(
                        f"{case.case_id}: pre-expanded MoE output invalid"
                    )
                moe_metrics = compare_to_reference(out_def, out_alt)
                if moe_metrics.cos < 0.999:
                    raise RuntimeError(
                        f"{case.case_id}: pre-expanded vs inline parity failed "
                        f"(cos={moe_metrics.cos:.6f}, max_abs={moe_metrics.max_abs:.6f})"
                    )

        warm_inline: dict[str, float] = {}
        warm_exp_total: dict[str, float] = {}
        warm_exp_moe: dict[str, float] = {}
        for workload in ROUTING_MIX:
            ids_buf.copy_(routing_by_workload[workload])
            warm_inline[workload] = _time_graph_warm(
                lambda: fused_moe.run(binding=b_inline),
                warm_reps=warm_reps,
                warm_trials=warm_trials,
            )
            warm_exp_total[workload] = _time_graph_warm(
                lambda: fused_moe.run(binding=b_exp_total),
                warm_reps=warm_reps,
                warm_trials=warm_trials,
            )
            if b_exp_moe is not None:
                fused_moe.expand_scales(experts)
                torch.cuda.synchronize()
                warm_exp_moe[workload] = _time_graph_warm(
                    lambda: fused_moe.run(binding=b_exp_moe),
                    warm_reps=warm_reps,
                    warm_trials=warm_trials,
                )

        ids_buf.copy_(routing_by_workload["diffuse"])
        cold_inline_us = _time_graph_cold(
            lambda: fused_moe.run(binding=b_inline),
            flush_buf=flush_buf,
            cold_trials=cold_trials,
        )
        cold_exp_total_us = _time_graph_cold(
            lambda: fused_moe.run(binding=b_exp_total),
            flush_buf=flush_buf,
            cold_trials=cold_trials,
        )

    mix_inline_us = statistics.fmean(warm_inline.values())
    mix_exp_total_us = statistics.fmean(warm_exp_total.values())
    mix_exp_moe_us = statistics.fmean(warm_exp_moe.values()) if warm_exp_moe else None
    tile_label = (
        f"M{default_cfg.dynamic_tile_m}"
        if default_cfg.backend == "dynamic"
        else default_cfg.backend
    )
    return {
        "case": asdict(case),
        "case_id": case.case_id,
        "layout": case.layout_label,
        "tile": tile_label,
        "rows_per_expert": (case.num_tokens * case.top_k) / case.num_experts,
        "default_csf_inline_scales": default_cfg.csf_inline_scales,
        "mix_inline_us": mix_inline_us,
        "mix_exp_total_us": mix_exp_total_us,
        "mix_exp_moe_us": mix_exp_moe_us,
        "total_speedup": mix_inline_us / mix_exp_total_us,
        "moe_only_speedup": (
            None if mix_exp_moe_us is None else mix_inline_us / mix_exp_moe_us
        ),
        "cold_inline_us": cold_inline_us,
        "cold_exp_total_us": cold_exp_total_us,
        "cold_total_speedup": cold_inline_us / cold_exp_total_us,
        "warm_by_workload": {
            "inline": warm_inline,
            "exp_total": warm_exp_total,
            "exp_moe": warm_exp_moe,
        },
        "parity": parity,
    }


def _select_cases(suite: str, case_filter: str | None) -> list[BenchmarkCase]:
    if suite == "switched":
        cases = list(SWITCHED_CASES)
    elif suite == "controls":
        cases = list(CONTROL_CASES)
    else:
        cases = [*SWITCHED_CASES, *CONTROL_CASES]
    if case_filter:
        cases = [c for c in cases if case_filter in c.case_id]
    if not cases:
        raise ValueError(
            f"No benchmark cases matched suite={suite!r}, filter={case_filter!r}"
        )
    return cases


def _format_markdown_row(rec: dict) -> str:
    c = rec["case"]
    shape = f"`{c['num_experts']}, {c['top_k']}, {c['hidden_size']}, {c['intermediate_size']}`"
    r_e = rec["rows_per_expert"]
    r_e_str = f"{int(r_e)}" if float(r_e).is_integer() else f"{r_e:.1f}"
    m_cell = f"`{c['num_tokens']}` (`{r_e_str}`, `{rec['tile']}`)"
    moe_us = (
        f"{rec['mix_exp_moe_us']:.1f}" if rec["mix_exp_moe_us"] is not None else "n/a"
    )
    spd = (
        f"`{rec['total_speedup']:.3f}x` / `{rec['moe_only_speedup']:.3f}x`"
        if rec["moe_only_speedup"] is not None
        else f"`{rec['total_speedup']:.3f}x` / n/a"
    )
    return (
        f"| {shape} | {rec['layout']} | {m_cell} "
        f"| {rec['mix_inline_us']:.1f} | {rec['mix_exp_total_us']:.1f} | {moe_us} "
        f"| {spd} | `{rec['cold_total_speedup']:.3f}x` |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("switched", "controls", "all"),
        default="switched",
        help="Case suite to measure (default: switched).",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional substring filter against case_id.",
    )
    parser.add_argument("--warm-reps", type=int, default=5)
    parser.add_argument("--warm-trials", type=int, default=20)
    parser.add_argument("--cold-trials", type=int, default=20)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--compile-workers", type=int, default=4)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--output-json", type=pathlib.Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved case matrix without touching CUDA.",
    )
    args = parser.parse_args()

    cases = _select_cases(args.suite, args.filter)
    head_sha = _git_rev("rev-parse", "--short", "HEAD")
    base_sha = _git_rev("merge-base", "upstream/main", "HEAD")
    if base_sha == "unknown":
        base_sha = _git_rev("merge-base", "origin/main", "HEAD")
    if base_sha != "unknown":
        base_sha = base_sha[:7]

    if args.dry_run:
        print(f"DRY RUN: {len(cases)} cases (head={head_sha}, base={base_sha})")
        for case in cases:
            print(
                f"  {case.case_id}: {case.layout_label}, "
                f"expected_inline={case.expected_inline}, "
                f"expected={case.expected_backend}/{case.expected_tile_m}"
            )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    from b12x.testing.memory import absorb_small_page_fragments

    absorb_small_page_fragments()

    device = torch.device("cuda", torch.cuda.current_device())
    detected = detect_device(device)
    if detected.identity is None or detected.identity.compute_capability != (12, 0):
        raise SystemExit(
            f"This benchmark measures SM120 defaults; found {detected.identity}."
        )

    print(
        f"Device: {detected.identity.product_name} "
        f"(cc={detected.identity.compute_capability}, "
        f"SMs={detected.identity.sm_count}) | "
        f"base={base_sha} head={head_sha} | suite={args.suite} ({len(cases)} cases)"
    )

    flush_buf = torch.empty(
        (args.flush_mb << 20) // 4, dtype=torch.int32, device=device
    )

    grouped: dict[tuple[int, int, int], list[BenchmarkCase]] = defaultdict(list)
    for case in cases:
        grouped[(case.num_experts, case.hidden_size, case.intermediate_size)].append(
            case
        )

    results_by_id: dict[str, dict] = {}
    for shape_idx, ((e, h, inter), group_cases) in enumerate(grouped.items()):
        print(
            f"\nPreparing MXFP4-CSF weights: E={e}, H={h}, I={inter} "
            f"({len(group_cases)} case(s))...",
            flush=True,
        )
        experts, scale_scratch = _build_csf_experts(
            e, h, inter, seed=7001 + shape_idx * 31, device=device
        )
        for case in group_cases:
            rec = _measure_case(
                case,
                experts,
                device=device,
                device_identity=detected.identity,
                flush_buf=flush_buf,
                warm_reps=args.warm_reps,
                warm_trials=args.warm_trials,
                cold_trials=args.cold_trials,
                compile_workers=args.compile_workers,
                check_parity=not args.skip_parity,
            )
            results_by_id[case.case_id] = rec
            print(_format_markdown_row(rec), flush=True)
        del experts, scale_scratch
        torch.cuda.empty_cache()

    ordered = [results_by_id[c.case_id] for c in cases]
    print("\n### Markdown Summary Table (Speedup = Inline / Expanded)\n")
    print(
        "| Shape (`E, top_k, H, inter`) | Layout / Input | `M` (`r/E`, `tile_m`) "
        "| Mix Inline (`us`) | Mix Exp Total (`us`) | Mix Exp MoE-Only (`us`) "
        "| Inline/Exp Total / MoE-Only | Cold Inline/Exp |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | --- | ---: |")
    for rec in ordered:
        print(_format_markdown_row(rec))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "command": sys.argv,
            "gpu": detected.identity.product_name,
            "compute_capability": list(detected.identity.compute_capability),
            "sm_count": detected.identity.sm_count,
            "base_sha": base_sha,
            "head_sha": head_sha,
            "suite": args.suite,
            "warm_reps": args.warm_reps,
            "warm_trials": args.warm_trials,
            "cold_trials": args.cold_trials,
            "flush_mb": args.flush_mb,
            "results": ordered,
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote JSON results to {args.output_json}")


if __name__ == "__main__":
    main()
