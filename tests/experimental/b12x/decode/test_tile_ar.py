"""Unit, parity, interoperability, and CUDA-graph tests for 20x256 Lamport tile AllReduce."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
from b12x.decode._tile_ar import (
    TILE_COLS,
    compile_tile_allreduce,
    decode_channel_sentinel_params,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _canonical_bf16_sum_ref(inputs: list[torch.Tensor]) -> torch.Tensor:
    """Exact canonical FP32 sum in rank order 0..W-1 -> BF16 (matching +0.0f init)."""
    acc = torch.zeros_like(inputs[0], dtype=torch.float32)
    for t in inputs:
        acc = acc + t.to(torch.float32)
    return acc.to(torch.bfloat16)


def _require_sm120(min_gpus: int = 1) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < min_gpus
        or torch.cuda.get_device_capability(0)[0] != 12
    ):
        pytest.skip(f"need >= {min_gpus} SM120/SM121 CUDA GPUs")


def test_tile_ar_tp1_bypass_single_gpu():
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    h = 5120
    runner = compile_tile_allreduce(0, h, 1, 0, "bypass", "bf16")
    for m in (1, 4, 12, 16, 32):
        inp = torch.randn((m, h), dtype=torch.bfloat16, device=device)
        # Include exact +0.0 values to ensure lossless copy.
        inp[0, :32] = 0.0
        out = torch.empty_like(inp)
        runner(inp, out)
        torch.cuda.synchronize(device)
        assert torch.equal(out.view(torch.uint16), inp.view(torch.uint16))


def _tile_ar_worker(
    rank: int,
    world_size: int,
    port: int,
    hidden_size: int,
    cases: list[tuple[int, str, str]],
    run_interleave: bool,
    run_graph_100: bool,
    err_queue,
):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=120),
        )
        pg = dist.group.WORLD
        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=pg,
            device=device,
            max_size=8 * 1024 * 1024,
            stream_affine=False,
        )

        # 1. Test every (M, transport_override, wire_mode) case with explicit +0.0 preservation
        #    and cross-rank 0-ULP bit-identity!
        for m, transport_override, wire_mode in cases:
            transport, eff_wire = resolve_tile_ar_transport(
                m,
                world_size,
                wire_mode=wire_mode,
                transport_override=transport_override,
            )
            peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
                decode_channel_sentinel_params(channel, capturing=False)
            )
            num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
                m, hidden_size, shard_packs, two_shot=(transport == "rsag")
            )
            runner = compile_tile_allreduce(
                rank,
                hidden_size,
                world_size,
                rank,
                transport,
                eff_wire,
                device_slot_selection=dev_slot,
                slot_bias=slot_bias,
                num_banks=num_banks,
            )
            gen = torch.Generator(device=device)
            gen.manual_seed(1000 + rank * 97 + m)
            inp = (
                torch.randn(
                    (m, hidden_size), generator=gen, device=device, dtype=torch.float32
                )
                * 0.5
            ).to(torch.bfloat16)
            # Force exact +0.0 across all ranks on first 64 cols & row 0 to test sentinel encoding!
            inp[0, :64] = 0.0
            # Force exact cancellation (+1.0 on rank 0, -1.0 on rank 1, 0 on others) -> +0.0!
            if m >= 1:
                if rank == 0:
                    inp[0, 64:128] = 1.0
                elif rank == 1:
                    inp[0, 64:128] = -1.0
                else:
                    inp[0, 64:128] = 0.0
            out = torch.empty_like(inp)
            runner(
                inp,
                out,
                peer_table_address=peer_tbl,
                signal_table_address=sig_tbl,
                shard_packs=shard_packs,
                region_packs=region_packs,
                bank_stride_packs=bank_stride,
                ag_off_packs=ag_off,
            )
            torch.cuda.synchronize(device)

            # Gather all inputs and outputs to verify exact numerical + cross-rank bit identity.
            all_in = [torch.empty_like(inp) for _ in range(world_size)]
            all_out = [torch.empty_like(out) for _ in range(world_size)]
            dist.all_gather(all_in, inp)
            dist.all_gather(all_out, out)

            # 0-ULP bit-identity across ALL ranks (even in hybrid_mxfp8_ag)!
            ref_bits = all_out[0].view(torch.uint16)
            for r in range(1, world_size):
                assert torch.equal(all_out[r].view(torch.uint16), ref_bits), (
                    f"cross-rank bit mismatch at M={m}, transport={transport}, wire={eff_wire}, rank={r}"
                )

            ref = _canonical_bf16_sum_ref(all_in)
            if eff_wire == "bf16":
                assert torch.equal(out.view(torch.uint16), ref.view(torch.uint16)), (
                    f"BF16 Tile-AR mismatch at M={m}, transport={transport}: "
                    f"max_diff={(out.float() - ref.float()).abs().max().item()}"
                )
                # Explicit +0.0 (0x0000) check — zero -0.0 (0x8000) leakage!
                assert torch.all(out[0, :128].view(torch.uint16) == 0), (
                    f"detected -0.0 leakage on zero outputs at M={m}, transport={transport}"
                )
            else:
                # hybrid_mxfp8_ag: E4M3 quantization noise (~3-6% relative), high cosine!
                cos = torch.nn.functional.cosine_similarity(
                    out.float().reshape(-1), ref.float().reshape(-1), dim=0
                ).item()
                assert cos > 0.996, (
                    f"hybrid_mxfp8_ag cosine too low ({cos:.6f}) at M={m}"
                )
                assert torch.all(out[0, :128].view(torch.uint16) == 0), (
                    f"detected -0.0 leakage in hybrid_mxfp8_ag at M={m}"
                )

        # 2. Interleaved PCIeOneshotAllReduce + TileAllReduceKernel + 100-iter CUDA graph replay!
        if run_interleave or run_graph_100:
            m = 8
            transport, eff_wire = resolve_tile_ar_transport(m, world_size)
            stream = torch.cuda.Stream(device=device)
            inp_tile = torch.empty(
                (m, hidden_size), dtype=torch.bfloat16, device=device
            )
            out_tile = torch.empty_like(inp_tile)
            inp_os = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
            out_os = torch.empty_like(inp_os)

            # Warmup capture mode to latch device_slot_selection consistently across ranks.
            peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
                decode_channel_sentinel_params(channel, capturing=True)
            )
            num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
                m, hidden_size, shard_packs, two_shot=(transport == "rsag")
            )
            runner = compile_tile_allreduce(
                rank,
                hidden_size,
                world_size,
                rank,
                transport,
                eff_wire,
                device_slot_selection=dev_slot,
                slot_bias=slot_bias,
                num_banks=num_banks,
            )
            # Prepare a real PCIeOneshotAllReduce Plan on the SAME channel for interleave!
            plan_os = None
            if run_interleave:
                from dataclasses import replace as _replace
                from b12x.comm.pcie import _oneshot_preparation as one_prep
                from b12x.preparation import FrozenMapping, PreparationSession

                q_os = one_prep.query_from_runtime(
                    channel,
                    surface="OneshotAllReduce.all_reduce",
                    call={"inp": inp_os, "out": out_os},
                )
                q_os = _replace(
                    q_os,
                    call=FrozenMapping({**q_os.call, "threads": 128, "blocks": 8}),
                )
                plan_os = one_prep.plan(q_os, runtime=channel)

                def _prepare_os_call(state, source=inp_os, out=out_os):
                    return one_prep._prepare_plain_call(state, inp=source, out=out)

                with PreparationSession(device=device) as prep_sess:
                    prep_sess.prepare(
                        (
                            plan_os.request(
                                name="tile_ar_interleave",
                                prepare_call=_prepare_os_call,
                            ),
                        )
                    )

            # Warmup once eagerly before graph capture so both kernels are compiled & primed.
            inp_tile.fill_(float(rank + 1))
            inp_os.fill_(float((rank + 1) * 2))
            with torch.cuda.stream(stream):
                runner(
                    inp_tile,
                    out_tile,
                    peer_table_address=peer_tbl,
                    signal_table_address=sig_tbl,
                    shard_packs=shard_packs,
                    region_packs=region_packs,
                    bank_stride_packs=bank_stride,
                    ag_off_packs=ag_off,
                    stream=stream,
                )
                if run_interleave:
                    channel.all_reduce(inp_os, out=out_os, plan=plan_os)
            stream.synchronize()
            dist.barrier()

            # Capture interleaved (Tile-AR -> PCIeOneshotAllReduce -> Tile-AR) into ONE CUDA graph!
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    runner(
                        inp_tile,
                        out_tile,
                        peer_table_address=peer_tbl,
                        signal_table_address=sig_tbl,
                        shard_packs=shard_packs,
                        region_packs=region_packs,
                        bank_stride_packs=bank_stride,
                        ag_off_packs=ag_off,
                        stream=stream,
                    )
                    if run_interleave:
                        channel.all_reduce(inp_os, out=out_os, plan=plan_os)
                    runner(
                        inp_tile,
                        out_tile,
                        peer_table_address=peer_tbl,
                        signal_table_address=sig_tbl,
                        shard_packs=shard_packs,
                        region_packs=region_packs,
                        bank_stride_packs=bank_stride,
                        ag_off_packs=ag_off,
                        stream=stream,
                    )
            stream.synchronize()
            dist.barrier()

            # Replay 100 iterations with varying payloads (zero deadlock, zero bank corruption!).
            n_iters = 100 if run_graph_100 else 16
            rank_sum = world_size * (world_size - 1) // 2
            for it in range(n_iters):
                base = float((it % 17) - 8)
                with torch.cuda.stream(stream):
                    inp_tile.fill_(base + float(rank))
                    inp_os.fill_(base * 0.5 + float(rank))
                    graph.replay()
                stream.synchronize()
                exp_tile = torch.full_like(
                    out_tile, float(world_size) * base + float(rank_sum)
                )
                assert torch.equal(
                    out_tile.view(torch.uint16), exp_tile.view(torch.uint16)
                ), f"CUDA-graph replay {it} Tile-AR mismatch on rank {rank}"
                if run_interleave:
                    exp_os = torch.full_like(
                        out_os, float(world_size) * (base * 0.5) + float(rank_sum)
                    )
                    torch.testing.assert_close(
                        out_os,
                        exp_os,
                        rtol=0,
                        atol=0,
                    )

        channel.close()
        dist.destroy_process_group()
    except BaseException as exc:  # pragma: no cover
        import traceback

        err_queue.put((rank, traceback.format_exc()))
        raise


def _run_multi_gpu_tile_ar(
    world_size: int,
    cases: list[tuple[int, str, str]],
    *,
    hidden_size: int = 5120,
    run_interleave: bool = True,
    run_graph_100: bool = True,
):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"need >= {world_size} visible CUDA GPUs")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    mp.spawn(
        _tile_ar_worker,
        args=(world_size, port, hidden_size, cases, run_interleave, run_graph_100, q),
        nprocs=world_size,
        join=True,
    )
    if not q.empty():
        rank, tb = q.get()
        pytest.fail(f"worker rank {rank} failed:\n{tb}")


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_tile_ar_multi_gpu_modes_and_graph_interleave(world_size: int):
    _require_sm120(world_size)
    cases = [
        (1, "oneshot", "bf16"),
        (4, "oneshot", "bf16"),
        (12, "oneshot", "bf16"),
        (16, "rsag", "bf16"),
        (32, "rsag", "bf16"),
        (64, "rsag", "bf16"),
        (32, "rsag", "hybrid_mxfp8_ag"),
        (64, "rsag", "hybrid_mxfp8_ag"),
    ]
    _run_multi_gpu_tile_ar(
        world_size,
        cases,
        hidden_size=5120,
        run_interleave=True,
        run_graph_100=True,
    )


def test_tile_ar_launcher_rejects_zero_pointers_and_undersized_extents():
    """Standalone TileAllReduceKernel launcher must fail closed before enqueue when ws > 1."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    hidden_size = 5120
    runner = compile_tile_allreduce(
        0,
        hidden_size,
        world_size=2,
        rank=0,
        transport="oneshot",
        wire_mode="bf16",
        num_banks=1,
    )
    inp = torch.zeros((4, hidden_size), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(inp)
    # m == 0 is a clean no-op even with default 0 IPC params.
    runner(inp[:0], out[:0])
    # Default zero peer/signal pointers must be rejected when world_size > 1 and m > 0.
    with pytest.raises(ValueError, match="peer_table_address"):
        runner(inp, out)
    with pytest.raises(ValueError, match="peer_table_address"):
        runner(
            inp,
            out,
            peer_table_address=0x1000,
            signal_table_address=0,
            shard_packs=4096,
            region_packs=4096,
        )
    # Undersized shard_packs (< 4 * 640 = 2560 packs) must be rejected.
    with pytest.raises(ValueError, match="shard_packs"):
        runner(
            inp,
            out,
            peer_table_address=0x1000,
            signal_table_address=0x2000,
            shard_packs=1024,
            region_packs=2048,
        )
    # region_packs < shard_packs must be rejected.
    with pytest.raises(ValueError, match="region_packs"):
        runner(
            inp,
            out,
            peer_table_address=0x1000,
            signal_table_address=0x2000,
            shard_packs=4096,
            region_packs=2048,
        )
