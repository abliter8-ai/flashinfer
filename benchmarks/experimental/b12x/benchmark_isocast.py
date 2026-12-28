# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reproducible SM120/SM121 cold-DRAM latency and accuracy benchmark for b12x.attention.isocast."""

from __future__ import annotations

import argparse
import statistics

import torch
import torch.nn.functional as F

from b12x.attention import isocast
from b12x.attention.isocast._tuning import PAGE_CELLS, PAGE_TOKENS, bytes_per_page
from b12x.attention.isocast.reference import (
    exact_gqa_decode_reference,
    make_rademacher_signs,
)
from b12x.preparation import PreparationSession


def _bench_case(
    *,
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    t_ex: int,
    mode: str,
    warmup: int,
    iters: int,
    device: str = "cuda:0",
) -> tuple[float, float, float, float, float]:
    dev = torch.device(device)
    torch.manual_seed(42)
    far_tokens = num_pages * PAGE_TOKENS
    total_tokens = far_tokens + t_ex

    caps = isocast.Caps(
        device=dev,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_batch=batch,
        max_pages_per_req=num_pages,
        max_exact_tokens=t_ex,
        mode=mode,
        include_pack=True,
    )
    plan = isocast.plan(caps)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        prepared_plan = session.prepare(
            (plan.request(name="bench", prepare_call=plan._benchmark_call),)
        ).plans["bench"]

        signs = make_rademacher_signs(head_dim, device=dev)
        pool = isocast.PagedIsoCastPool.allocate(
            batch * num_pages, num_kv_heads, head_dim, device=dev
        )
        page_table = torch.arange(
            batch * num_pages, device=dev, dtype=torch.int32
        ).reshape(batch, num_pages)

        k_far = (
            torch.randn(
                (batch, num_kv_heads, far_tokens, head_dim),
                device=dev,
                dtype=torch.bfloat16,
            )
            * 0.4
        )
        v_far = (
            torch.randn(
                (batch, num_kv_heads, far_tokens, head_dim),
                device=dev,
                dtype=torch.bfloat16,
            )
            * 0.4
        )
        k_ex_raw = (
            torch.randn(
                (batch, num_kv_heads, t_ex, head_dim), device=dev, dtype=torch.bfloat16
            )
            * 0.4
        )
        v_ex_raw = (
            torch.randn(
                (batch, num_kv_heads, t_ex, head_dim), device=dev, dtype=torch.bfloat16
            )
            * 0.4
        )
        q_tok = (
            torch.randn(
                (batch, num_q_heads, 1, head_dim), device=dev, dtype=torch.bfloat16
            )
            * 0.4
        )

        isocast.bisect_and_pack_paged(
            prepared_plan,
            k_far_raw=k_far,
            v_far_raw=v_far,
            signs=signs,
            pool=pool,
            page_table=page_table,
            out_vref_sum=torch.empty(
                (batch, num_kv_heads), device=dev, dtype=torch.float32
            ),
        )
        k_ex = torch.empty_like(k_ex_raw)
        v_ex = torch.empty_like(v_ex_raw)
        isocast.transform_exact(
            prepared_plan,
            k_in=k_ex_raw,
            v_in=v_ex_raw,
            signs=signs,
            k_out=k_ex,
            v_out=v_ex,
        )

        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in prepared_plan.prepared.state.scratch_specs()
        )
        out = torch.empty(
            (batch, 1, num_q_heads, head_dim), device=dev, dtype=torch.bfloat16
        )
        binding = isocast.bind(
            prepared_plan,
            scratch=scratch,
            q=q_tok,
            k_exact=k_ex,
            v_exact=v_ex,
            pool=pool,
            page_table=page_table,
            num_cells_per_req=torch.full(
                (batch,), num_pages * PAGE_CELLS, device=dev, dtype=torch.int32
            ),
            t_ex_per_req=torch.full((batch,), t_ex, device=dev, dtype=torch.int32),
            max_cells=num_pages * PAGE_CELLS,
            signs=signs,
            output=out,
        )

        isocast.run(binding)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            isocast.run(binding)
        torch.cuda.synchronize(dev)

        # Dense BF16 SDPA baseline (GQA expanded via enable_gqa=True)
        k_all = torch.cat([k_far, k_ex_raw], dim=2).contiguous()
        v_all = torch.cat([v_far, v_ex_raw], dim=2).contiguous()
        ref_out = exact_gqa_decode_reference(q_tok, k_all, v_all)
        cos = F.cosine_similarity(
            out.float().reshape(-1), ref_out.float().reshape(-1), dim=0
        ).item()

        del k_far, v_far, k_ex_raw, v_ex_raw, ref_out
        torch.cuda.empty_cache()

        l2_flush = torch.empty(
            16 * 1024 * 1024, dtype=torch.int32, device=dev
        )  # 64 MiB

        def _time_fn(fn) -> float:
            for _ in range(warmup):
                l2_flush.zero_()
                fn()
            torch.cuda.synchronize(dev)
            times = []
            for _ in range(iters):
                l2_flush.zero_()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize(dev)
                times.append(ev0.elapsed_time(ev1))
            return statistics.median(times)

        iso_ms = _time_fn(graph.replay)
        sdpa_ms = _time_fn(
            lambda: F.scaled_dot_product_attention(q_tok, k_all, v_all, enable_gqa=True)
        )
        bf16_bytes = 2 * num_kv_heads * total_tokens * head_dim * 2
        iso_bytes = num_pages * bytes_per_page(num_kv_heads, head_dim) + (
            2 * num_kv_heads * t_ex * head_dim * 2
        )
        comp_ratio = bf16_bytes / iso_bytes
        lat_red_pct = (sdpa_ms - iso_ms) / sdpa_ms * 100.0 if sdpa_ms > 0 else 0.0
        return iso_ms, sdpa_ms, lat_red_pct, comp_ratio, cos


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark b12x.attention.isocast")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    dev = torch.device(args.device)
    props = torch.cuda.get_device_properties(dev)
    print(
        f"Device: {props.name} (SM{props.major}{props.minor}, "
        f"{props.multi_processor_count} SMs)"
    )
    print(
        f"{'Case':<26} {'B':>3} {'SeqLen':>8} {'IsoCast ms':>11} "
        f"{'SDPA BF16 ms':>13} {'Lat.Red.':>9} {'Comp':>6} {'Cosine':>8}"
    )
    cases = [
        ("gqa32x4-d128-bal", 1, 32, 4, 128, 16, 128, "balanced"),
        ("gqa32x4-d128-bal", 1, 32, 4, 128, 64, 128, "balanced"),
        ("gqa32x4-d128-bal", 1, 32, 4, 128, 256, 128, "balanced"),
        ("gqa32x4-d128-ceil", 1, 32, 4, 128, 256, 128, "ceiling"),
        ("gqa32x4-d128-bal", 8, 32, 4, 128, 16, 128, "balanced"),
        ("gqa32x4-d128-bal", 8, 32, 4, 128, 64, 128, "balanced"),
    ]
    for label, b, hq, hkv, d, pages, t_ex, mode in cases:
        iso_ms, sdpa_ms, red, comp, cos = _bench_case(
            batch=b,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            num_pages=pages,
            t_ex=t_ex,
            mode=mode,
            warmup=args.warmup,
            iters=args.iters,
            device=args.device,
        )
        seqlen = pages * PAGE_TOKENS + t_ex
        print(
            f"{label:<26} {b:>3} {seqlen:>8} {iso_ms:>11.3f} "
            f"{sdpa_ms:>13.3f} {red:>8.1f}% {comp:>5.2f}x {cos:>8.5f}"
        )


if __name__ == "__main__":
    main()
