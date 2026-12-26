#!/usr/bin/env python3
"""Reproducible SM120 CUDA-graph benchmark for ClusterMhcPostYNorm and ClusterMhcAllReducePostYNorm.

Supports two execution modes:
- ``post_y`` (single GPU): measures ``ClusterMhcPostYNorm`` unfused BF16 +
  ``quantize_mxfp8_rows_cute`` vs fused ``emit_mxfp8_dense=True`` (warm and
  cold L2) across ``M`` and ``hidden`` sizes. Running on base ``main`` vs a
  candidate commit isolates vectorized ``st_global_u32`` scale stores and
  in-kernel ``fill_scale_mma_mtail_127``.
- ``tp4_ar`` (live multi-GPU PCIe): measures ``ClusterMhcAllReducePostYNorm``
  across ``cluster_size`` values (e.g. ``cs=4`` vs ``cs=1`` at ``M=1..4``) and
  MXFP8 emission variants (unfused ``emit_mxfp8=False`` +
  ``quantize_mxfp8_rows_cute``, ``emit_mxfp8=True`` row scales, and fused
  ``emit_mxfp8_dense=True`` when supported by the checkout).
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import inspect
import os
import re
import socket
import subprocess
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _git_short_sha(module=None) -> str:
    cwd: str | None = None
    target = module
    if target is None:
        try:
            import b12x as target
        except Exception:
            target = None
    mod_file = getattr(target, "__file__", None)
    if mod_file:
        cwd = os.path.dirname(os.path.realpath(mod_file))
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_int_list(spec: str) -> list[int]:
    return [int(part.strip()) for part in spec.split(",") if part.strip()]


def _bench_single_gpu_graph(
    fn,
    device: torch.device,
    *,
    warm_reps: int = 20,
    warm_trials: int = 25,
    cold_iters: int = 40,
    flush_bytes: int = 256 << 20,
) -> tuple[float, float]:
    for _ in range(5):
        fn()
    torch.cuda.synchronize(device)

    g_single = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_single):
        fn()

    g_batch = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_batch):
        for _ in range(warm_reps):
            fn()
    torch.cuda.synchronize(device)

    for _ in range(4):
        g_batch.replay()
    torch.cuda.synchronize(device)

    warm_us: list[float] = []
    for _ in range(warm_trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g_batch.replay()
        ev1.record()
        ev1.synchronize()
        warm_us.append((ev0.elapsed_time(ev1) * 1000.0) / warm_reps)
    warm_us.sort()

    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.int32, device=device)
    for _ in range(4):
        flush_buf.zero_()
        g_single.replay()
    torch.cuda.synchronize(device)

    cold_us: list[float] = []
    for _ in range(cold_iters):
        flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g_single.replay()
        ev1.record()
        ev1.synchronize()
        cold_us.append(ev0.elapsed_time(ev1) * 1000.0)
    cold_us.sort()

    g_single.reset()
    g_batch.reset()
    return warm_us[len(warm_us) // 2], cold_us[len(cold_us) // 2]


def _run_post_y_mode(args: argparse.Namespace) -> None:
    from b12x._lib.compile_plan import load_programs
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
    from b12x.norm import mhc
    from b12x.norm.mhc import (
        compile_cluster_post_y_norm,
        split_lagged_cluster_size,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    props = torch.cuda.get_device_properties(device)
    print(
        f"# mode=post_y sha={_git_short_sha(mhc)} gpu={props.name!r} "
        f"cc={props.major}.{props.minor} sms={props.multi_processor_count}"
    )
    print(f"# cmd={' '.join(sys.argv)}")
    print(
        "| hidden | M | cs | unfused_warm_us | fused_dense_warm_us | warm_speedup | "
        "unfused_cold_us | fused_dense_cold_us | cold_speedup |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for hidden in args.hidden_list:
        for tokens in args.tokens_list:
            torch.manual_seed(7000 + hidden + tokens)
            x = (
                torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
            ).contiguous()
            residual = (
                torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device)
                * 0.5
            ).contiguous()
            prev_post = torch.rand(
                tokens, 4, dtype=torch.float32, device=device
            ).contiguous()
            prev_comb = torch.softmax(
                torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
            ).contiguous()
            incoming = torch.softmax(
                torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
            ).contiguous()
            norm_weight = (
                torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
            ).contiguous()

            cs = split_lagged_cluster_size(tokens)
            m_tiles = (tokens + 127) // 128
            k_tiles = (hidden // 32 + 3) // 4
            mma_bytes = m_tiles * k_tiles * 512

            out = torch.empty_like(residual)
            y = torch.empty_like(x)
            a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
            a_scales_mma = torch.empty((mma_bytes,), dtype=torch.uint8, device=device)

            unfused_runner = compile_cluster_post_y_norm(
                ordinal,
                hidden,
                False,
                1e-20,
                torch.bfloat16,
                cluster_size=cs,
                emit_mxfp8=False,
            )
            fused_runner = compile_cluster_post_y_norm(
                ordinal,
                hidden,
                False,
                1e-20,
                torch.bfloat16,
                cluster_size=cs,
                emit_mxfp8_dense=True,
                min_amax=1e-4,
            )
            load_programs(unfused_runner)
            load_programs(fused_runner)

            def _run_unfused():
                unfused_runner(
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_weight,
                    out,
                    y,
                )
                quantize_mxfp8_rows_cute(
                    y,
                    a_values,
                    None,
                    a_scales_mma,
                    expected_m=tokens,
                    min_amax=1e-4,
                )

            def _run_fused():
                fused_runner(
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_weight,
                    out,
                    y,
                    a_values=a_values,
                    a_scales_mma=a_scales_mma,
                )

            unfused_warm, unfused_cold = _bench_single_gpu_graph(
                _run_unfused,
                device,
                warm_reps=args.warm_reps,
                warm_trials=args.trials,
                cold_iters=args.cold_iters,
            )
            fused_warm, fused_cold = _bench_single_gpu_graph(
                _run_fused,
                device,
                warm_reps=args.warm_reps,
                warm_trials=args.trials,
                cold_iters=args.cold_iters,
            )
            print(
                f"| {hidden} | {tokens} | {cs} | {unfused_warm:.3f} | {fused_warm:.3f} | "
                f"{unfused_warm / fused_warm:.3f}x | {unfused_cold:.3f} | "
                f"{fused_cold:.3f} | {unfused_cold / fused_cold:.3f}x |"
            )


def _resolve_cluster_ar_spec_version(sl, supports_dense: bool) -> int:
    spec_ver = getattr(sl, "_CLUSTER_AR_POST_Y_NORM_SPEC_VERSION", None)
    if spec_ver is not None:
        return int(spec_ver)
    try:
        src = inspect.getsource(sl.compile_cluster_allreduce_post_y_norm)
        match = re.search(
            r'"norm\.mhc\.cluster_allreduce_post_y_norm",\s*(\d+),',
            src,
        )
        if match is not None:
            return int(match.group(1))
    except Exception:
        pass
    return 10 if supports_dense else 9


def _compile_raw_cluster_ar_runner(
    *,
    ordinal: int,
    hidden: int,
    world_size: int,
    rank: int,
    cluster_size: int,
    transport: str,
    emit_mxfp8: bool,
    emit_mxfp8_dense: bool,
    min_amax: float,
):
    """Compile a single ClusterMhcAllReducePostYNorm spec with an explicit cluster_size."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    from b12x._lib.compile_plan import attach_programs
    from b12x._lib.compiler import (
        KernelCompileSpec,
        compile as b12x_compile,
        run_compiled,
    )
    from b12x._lib.utils.device import (
        cuda_stream_from_int_or_current,
        cuda_stream_to_int,
        current_cuda_stream,
    )
    from b12x._lib.utils.pointers import make_ptr
    from b12x.norm.mhc import _split_lagged as sl

    supports_dense = bool(getattr(sl, "MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE", False))
    if emit_mxfp8_dense and not supports_dense:
        raise RuntimeError(
            "emit_mxfp8_dense is unavailable on this checkout of ClusterMhcAllReducePostYNorm"
        )
    shared_ptr_args = getattr(sl, "_cluster_allreduce_post_y_norm_ptr_args", None)
    scale_align = 4 if supports_dense else 16

    def _build_ptr_args(
        peer_tbl: int,
        sig_tbl: int,
        x_ptr: int,
        add_ptr: int,
        residual_ptr: int,
        prev_post_ptr: int,
        prev_comb_ptr: int,
        incoming_ptr: int,
        norm_weight_ptr: int,
        out_ptr: int,
        y_ptr: int,
        a_values_ptr: int,
        a_scales_ptr: int,
        a_scales_mma_ptr: int,
    ):
        if shared_ptr_args is not None:
            return shared_ptr_args(
                peer_tbl,
                sig_tbl,
                x_ptr,
                add_ptr,
                residual_ptr,
                prev_post_ptr,
                prev_comb_ptr,
                incoming_ptr,
                norm_weight_ptr,
                BFloat16,
                out_ptr,
                y_ptr,
                a_values_ptr,
                a_scales_ptr,
                a_scales_mma_ptr,
            )
        ptrs = (
            make_ptr(
                cutlass.Uint64, int(peer_tbl), cute.AddressSpace.gmem, assumed_align=8
            ),
            make_ptr(
                cutlass.Uint64, int(sig_tbl), cute.AddressSpace.gmem, assumed_align=8
            ),
            make_ptr(BFloat16, x_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, add_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, residual_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, prev_post_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, prev_comb_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, incoming_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                BFloat16, norm_weight_ptr, cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(BFloat16, out_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, y_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, a_values_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Uint8, a_scales_ptr, cute.AddressSpace.gmem, assumed_align=scale_align
            ),
        )
        if supports_dense:
            return (
                *ptrs,
                make_ptr(
                    Uint8,
                    a_scales_mma_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=scale_align,
                ),
            )
        return ptrs

    kernel_kwargs: dict[str, object] = {
        "cluster_size": cluster_size,
        "emit_mxfp8": emit_mxfp8,
        "has_addend": False,
        "device_slot_selection": True,
        "slot_bias": 0,
        "release_dependents": True,
        "use_pdl": True,
        "transport": transport,
    }
    if supports_dense:
        kernel_kwargs.update(
            {
                "emit_mxfp8_dense": emit_mxfp8_dense,
                "min_amax": min_amax,
                "emit_scale_rows": emit_mxfp8 and not emit_mxfp8_dense,
            }
        )
        spec_key: tuple[object, ...] = (
            "bench_raw",
            hidden,
            world_size,
            rank,
            cluster_size,
            emit_mxfp8,
            emit_mxfp8_dense,
            min_amax,
            transport,
        )
    else:
        spec_key = (
            "bench_raw",
            hidden,
            world_size,
            rank,
            cluster_size,
            emit_mxfp8,
            transport,
        )
    kernel = sl.ClusterMhcAllReducePostYNorm(
        hidden, world_size, rank, 1e-20, True, **kernel_kwargs
    )
    fake = _build_ptr_args(16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16)
    spec_ver = _resolve_cluster_ar_spec_version(sl, supports_dense)

    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake,
            Int64(1),
            Int64(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "norm.mhc.cluster_allreduce_post_y_norm", spec_ver, spec_key
            ),
        )

    def run(
        peer_tbl,
        sig_tbl,
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        *,
        shard_packs,
        payload_ready_region_packs,
        a_values=None,
        a_scales=None,
        a_scales_mma=None,
        stream=None,
    ):
        tokens = int(residual.shape[0])
        av_t = a_values if (emit_mxfp8 and a_values is not None) else y
        as_t = (
            a_scales
            if (emit_mxfp8 and not emit_mxfp8_dense and a_scales is not None)
            else y
        )
        am_t = a_scales_mma if (emit_mxfp8_dense and a_scales_mma is not None) else as_t
        launch_stream = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
        run_compiled(
            compiled,
            (
                *_build_ptr_args(
                    peer_tbl,
                    sig_tbl,
                    x.data_ptr(),
                    x.data_ptr(),
                    residual.data_ptr(),
                    prev_post.data_ptr(),
                    prev_comb.data_ptr(),
                    incoming.data_ptr(),
                    norm_weight.data_ptr(),
                    out.data_ptr(),
                    y.data_ptr(),
                    av_t.data_ptr(),
                    as_t.data_ptr(),
                    am_t.data_ptr(),
                ),
                Int64(int(shard_packs)),
                Int64(int(payload_ready_region_packs)),
                Int32(tokens),
                launch_stream,
            ),
        )

    return attach_programs(run, compiled)


def _tp4_ar_worker(
    rank: int,
    world_size: int,
    port: int,
    args: argparse.Namespace,
) -> None:
    from b12x._lib.compile_plan import load_programs
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool
    from b12x.norm.mhc import _split_lagged as sl

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=180),
    )
    pool = None
    try:
        props = torch.cuda.get_device_properties(device)
        sm_count = int(props.multi_processor_count)
        supports_dense = bool(getattr(sl, "MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE", False))
        max_tokens = max(args.tokens_list)
        max_hidden = max(args.hidden_list)
        max_bytes = max(8 * 1024 * 1024, max_tokens * max_hidden * 2)
        pool = PCIeOneshotAllReducePool.from_process_group(
            process_group=dist.group.WORLD,
            device=device,
            max_input_bytes=max_bytes,
            max_size=max_bytes,
        )
        capture_idx = 0
        stream = torch.cuda.Stream(device=device)

        if rank == 0:
            print(
                f"# mode=tp4_ar sha={_git_short_sha(sl)} world_size={world_size} "
                f"gpu={props.name!r} cc={props.major}.{props.minor} sms={sm_count} "
                f"supports_dense={supports_dense}"
            )
            print(f"# cmd={' '.join(sys.argv)}")
            print(
                "| hidden | M | requested_cs | actual_cs | transport | variant | median_us |"
            )
            print("|---:|---:|---:|---:|---|---|---:|")

        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        cs_specs = [c.strip() for c in args.cluster_sizes.split(",") if c.strip()]

        for hidden in args.hidden_list:
            for tokens in args.tokens_list:
                torch.manual_seed(9000 + hidden + tokens + rank * 31)
                x = (
                    torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
                    * 0.5
                ).contiguous()
                residual = (
                    torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device)
                    * 0.5
                ).contiguous()
                prev_post = torch.rand(
                    tokens, 4, dtype=torch.float32, device=device
                ).contiguous()
                prev_comb = torch.softmax(
                    torch.randn(tokens, 4, 4, dtype=torch.float32, device=device),
                    dim=-1,
                ).contiguous()
                incoming = torch.softmax(
                    torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
                ).contiguous()
                norm_weight = (
                    torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
                ).contiguous()

                m_tiles = (tokens + 127) // 128
                k_tiles = (hidden // 32 + 3) // 4
                mma_bytes = m_tiles * k_tiles * 512
                out = torch.empty_like(residual)
                y = torch.empty_like(x)
                a_values = torch.empty(
                    (tokens, hidden), dtype=torch.uint8, device=device
                )
                a_scales = torch.empty(
                    (tokens, hidden // 32), dtype=torch.uint8, device=device
                )
                a_scales_mma = torch.empty(
                    (mma_bytes,), dtype=torch.uint8, device=device
                )

                transport = sl.cluster_allreduce_transport(tokens, world_size)
                row_blocks = sl._cluster_ar_row_blocks(tokens)

                for cs_spec in cs_specs:
                    req_cs = None if cs_spec == "auto" else int(cs_spec)
                    default_cs = sl.cluster_allreduce_cluster_size(tokens)
                    use_raw = (
                        req_cs is not None
                        and args.allow_raw_cluster_size
                        and req_cs > default_cs
                    )
                    if use_raw:
                        actual_cs = req_cs
                        if row_blocks * actual_cs > sm_count:
                            continue
                    else:
                        eff_req = default_cs if req_cs is None else req_cs
                        actual_cs = sl._safe_cluster_allreduce_size(
                            tokens, eff_req, sm_count, hidden=hidden
                        )

                    for variant in variants:
                        if variant == "fused_dense" and not supports_dense:
                            if rank == 0:
                                print(
                                    f"| {hidden} | {tokens} | {cs_spec} | {actual_cs} | "
                                    f"{transport} | {variant} | N/A |"
                                )
                            continue

                        emit_mxfp8 = variant in ("row_scales", "fused_dense")
                        emit_mxfp8_dense = variant == "fused_dense"
                        if use_raw:
                            runner = _compile_raw_cluster_ar_runner(
                                ordinal=rank,
                                hidden=hidden,
                                world_size=world_size,
                                rank=rank,
                                cluster_size=actual_cs,
                                transport=transport,
                                emit_mxfp8=emit_mxfp8,
                                emit_mxfp8_dense=emit_mxfp8_dense,
                                min_amax=1e-4,
                            )
                            load_programs(runner)
                        else:
                            compile_kwargs: dict[str, object] = {
                                "cluster_size": req_cs,
                                "emit_mxfp8": emit_mxfp8,
                                "has_addend": False,
                                "device_slot_selection": True,
                                "slot_bias": 0,
                                "release_dependents": True,
                                "transport": "auto",
                            }
                            if supports_dense:
                                compile_kwargs["emit_mxfp8_dense"] = emit_mxfp8_dense
                                compile_kwargs["min_amax"] = 1e-4
                            runner = sl.compile_cluster_allreduce_post_y_norm(
                                rank,
                                hidden,
                                world_size,
                                rank,
                                1e-20,
                                torch.bfloat16,
                                **compile_kwargs,
                            )
                            load_programs(runner)

                        if variant == "unfused_bf16_plus_quant":
                            # Pre-compile and load quantize_mxfp8_rows_cute before graph capture.
                            quantize_mxfp8_rows_cute(
                                y,
                                a_values,
                                None,
                                a_scales_mma,
                                expected_m=tokens,
                                min_amax=1e-4,
                            )
                            torch.cuda.synchronize(device)

                        channel_id = (
                            f"bench:cluster_mhc_allreduce:{variant}:h{hidden}:m{tokens}"
                            f":cs{actual_cs}:{capture_idx}"
                        )
                        capture_idx += 1
                        dist.barrier()
                        channel_ckpt = pool.checkpoint_channels()
                        graph = torch.cuda.CUDAGraph()
                        try:
                            with pool.capture(stream, channel_id=channel_id) as channel:
                                with torch.cuda.graph(graph, stream=stream):
                                    (
                                        peer_tbl,
                                        sig_tbl,
                                        shard_packs,
                                        region_packs,
                                        _dev_sel,
                                        _bias,
                                    ) = sl.oneshot_channel_sentinel_params(
                                        channel, capturing=True
                                    )
                                    for _ in range(args.warm_reps):
                                        run_kwargs: dict[str, object] = {
                                            "shard_packs": shard_packs,
                                            "payload_ready_region_packs": region_packs,
                                            "stream": stream,
                                        }
                                        if emit_mxfp8:
                                            run_kwargs["a_values"] = a_values
                                        if variant == "row_scales":
                                            run_kwargs["a_scales"] = a_scales
                                        if emit_mxfp8_dense:
                                            run_kwargs["a_scales_mma"] = a_scales_mma
                                        runner(
                                            peer_tbl,
                                            sig_tbl,
                                            x,
                                            residual,
                                            prev_post,
                                            prev_comb,
                                            incoming,
                                            norm_weight,
                                            out,
                                            y,
                                            **run_kwargs,
                                        )
                                        if variant == "unfused_bf16_plus_quant":
                                            quantize_mxfp8_rows_cute(
                                                y,
                                                a_values,
                                                None,
                                                a_scales_mma,
                                                expected_m=tokens,
                                                min_amax=1e-4,
                                            )

                            stream.synchronize()
                            dist.barrier()
                            for _ in range(4):
                                with torch.cuda.stream(stream):
                                    graph.replay()
                            stream.synchronize()
                            dist.barrier()

                            trial_us: list[float] = []
                            for _ in range(args.trials):
                                dist.barrier()
                                ev0 = torch.cuda.Event(enable_timing=True)
                                ev1 = torch.cuda.Event(enable_timing=True)
                                with torch.cuda.stream(stream):
                                    ev0.record(stream)
                                    graph.replay()
                                    ev1.record(stream)
                                ev1.synchronize()
                                local_us = (
                                    ev0.elapsed_time(ev1) * 1000.0
                                ) / args.warm_reps
                                t_max = torch.tensor(
                                    [local_us], dtype=torch.float64, device=device
                                )
                                dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                                trial_us.append(float(t_max.item()))
                            trial_us.sort()
                            median_us = trial_us[len(trial_us) // 2]
                            if rank == 0:
                                print(
                                    f"| {hidden} | {tokens} | {cs_spec} | {actual_cs} | "
                                    f"{transport} | {variant} | {median_us:.3f} |"
                                )
                        finally:
                            stream.synchronize()
                            graph.reset()
                            pool.rollback_channels(channel_ckpt)
    finally:
        if pool is not None:
            pool.close()
        dist.destroy_process_group()


def _run_tp4_ar_mode(args: argparse.Namespace) -> None:
    world_size = args.world_size or torch.cuda.device_count()
    if world_size not in (2, 3, 4, 6, 8):
        raise SystemExit(
            f"tp4_ar mode requires world_size in (2, 3, 4, 6, 8), got {world_size}"
        )
    if torch.cuda.device_count() < world_size:
        raise SystemExit(
            f"Requested world_size={world_size} but only {torch.cuda.device_count()} GPUs visible"
        )
    port = _free_port()
    mp.spawn(
        _tp4_ar_worker,
        args=(world_size, port, args),
        nprocs=world_size,
        join=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible SM120 CUDA-graph benchmark for ClusterMhcPostYNorm and "
            "ClusterMhcAllReducePostYNorm MXFP8 dense scales and cluster sizing."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("post_y", "tp4_ar"),
        default="post_y",
        help="Single-GPU ClusterMhcPostYNorm or live multi-GPU ClusterMhcAllReducePostYNorm.",
    )
    parser.add_argument(
        "--hidden",
        default="5120",
        help="Comma-separated hidden sizes from {4096, 5120, 7168}.",
    )
    parser.add_argument(
        "--tokens",
        default="1,2,3,4,5,8,16,130",
        help="Comma-separated token counts.",
    )
    parser.add_argument(
        "--cluster-sizes",
        default="auto",
        help="Comma-separated cluster sizes for tp4_ar mode (e.g. 'auto' or '4,1').",
    )
    parser.add_argument(
        "--allow-raw-cluster-size",
        action="store_true",
        help=(
            "Compile ClusterMhcAllReducePostYNorm directly when a requested cluster_size "
            "exceeds cluster_allreduce_cluster_size(tokens) (for isolated cs=4 vs cs=1 A/B)."
        ),
    )
    parser.add_argument(
        "--variants",
        default="unfused_bf16_plus_quant,row_scales,fused_dense",
        help="Comma-separated tp4_ar variants.",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=0,
        help="Number of GPUs for tp4_ar mode (0 = all visible CUDA devices).",
    )
    parser.add_argument("--warm-reps", type=int, default=20)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--cold-iters", type=int, default=40)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.hidden_list = _parse_int_list(args.hidden)
    args.tokens_list = _parse_int_list(args.tokens)
    if args.mode == "post_y":
        _run_post_y_mode(args)
    else:
        _run_tp4_ar_mode(args)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
