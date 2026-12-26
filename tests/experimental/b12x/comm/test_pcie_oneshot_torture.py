from __future__ import annotations

import ctypes
from contextlib import ExitStack
from dataclasses import replace
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from b12x._lib.runtime_control import kernel_resolution_guard

from b12x.comm.pcie.pcie_oneshot import (
    TP2_PLAIN_REMOTE_PUSH_MAX_BYTES,
    PCIeOneshotAllReducePool,
    _tp2_plain_remote_push_enabled,
)
from b12x.comm.pcie._oneshot_preparation import (
    _prepare_fused_call,
    _prepare_plain_call,
    plan,
    query_from_runtime,
)
from b12x.preparation import CollectiveRequirement, FrozenMapping, PreparationSession
from b12x.comm.pcie._oneshot_cute import (
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
)


pytestmark = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TORTURE") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TORTURE=1 to run PCIe oneshot CUDA torture tests",
)

TORTURE_EAGER_ITERS = int(os.getenv("B12X_PCIE_ONESHOT_TORTURE_EAGER_ITERS", "256"))
TORTURE_GRAPH_REPLAYS = int(os.getenv("B12X_PCIE_ONESHOT_TORTURE_GRAPH_REPLAYS", "256"))
TORTURE_MULTISTREAM_ITERS = int(
    os.getenv("B12X_PCIE_ONESHOT_TORTURE_MULTISTREAM_ITERS", "256")
)
TORTURE_PAYLOAD_ITERS = int(os.getenv("B12X_PCIE_ONESHOT_TORTURE_PAYLOAD_ITERS", "64"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_constant(tensor: torch.Tensor, value: float) -> None:
    expected = torch.full_like(tensor, value)
    torch.testing.assert_close(tensor, expected, rtol=1e-2, atol=1e-2)


def _rank_sum(world_size: int) -> int:
    return world_size * (world_size - 1) // 2


def _tp2_plain_remote_push_active(world_size: int) -> bool:
    return world_size == 2 and _tp2_plain_remote_push_enabled()


def _local_eager_words(
    channel, stream: torch.cuda.Stream, *, offset: int = 0
) -> tuple[int, int]:
    assert channel._ipc is not None
    assert channel._eager_ptrs is not None
    words = (ctypes.c_uint64(), ctypes.c_uint64())
    for word, slot_ptrs in zip(words, channel._eager_ptrs, strict=True):
        channel._ipc.cudaMemcpyAsync(
            ctypes.addressof(word),
            slot_ptrs[channel.rank] + offset,
            ctypes.sizeof(word),
            int(stream.cuda_stream),
        )
    stream.synchronize()
    return words[0].value, words[1].value


def _copy_host_to_device(
    channel, destination: int, source: ctypes.Array, stream: torch.cuda.Stream
) -> None:
    channel._ipc.cudaMemcpyAsync(
        destination,
        ctypes.addressof(source),
        ctypes.sizeof(source),
        int(stream.cuda_stream),
    )


def _read_local_u32(channel, source: int, stream: torch.cuda.Stream) -> int:
    value = ctypes.c_uint32()
    channel._ipc.cudaMemcpyAsync(
        ctypes.addressof(value),
        source,
        ctypes.sizeof(value),
        int(stream.cuda_stream),
    )
    stream.synchronize()
    return value.value


def _prepare_plan(
    prepared: ExitStack,
    channel,
    inp,
    out,
    *,
    plain_ll_threads=None,
    plain_transport=None,
    **fused,
):
    surface = (
        "OneshotAllReduce.all_reduce_fused_add_rms_norm"
        if fused
        else "OneshotAllReduce.all_reduce"
    )
    query = query_from_runtime(channel, surface=surface, call={"inp": inp})
    if plain_ll_threads is not None:
        assert not fused
        query = replace(
            query,
            call=FrozenMapping(
                {
                    **query.call,
                    "transport": "tp2_remote_push",
                    "threads": plain_ll_threads,
                    "blocks": 36,
                }
            ),
        )
    if plain_transport is not None:
        assert not fused
        query = replace(
            query,
            call=FrozenMapping(
                {
                    **query.call,
                    "transport": plain_transport,
                    "threads": 64,
                    "blocks": 2,
                }
            ),
        )
    declaration = plan(query, runtime=channel)
    collective = CollectiveRequirement(
        key=surface, ranks=tuple(range(channel.world_size))
    )
    session = prepared.enter_context(
        PreparationSession(device=inp.device, autotune=False)
    )
    prepare_call = _prepare_fused_call if fused else _prepare_plain_call
    request = declaration.request(
        name=surface,
        collective=collective,
        prepare_call=lambda state: prepare_call(state, inp=inp, out=out, **fused),
    )
    result = session.prepare(
        (request,),
        coordinator=lambda progress: (
            collective.key if progress.ready_collectives else None
        ),
    )
    prepared.enter_context(result)
    return declaration


def _run_eager(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    remote_push = _tp2_plain_remote_push_active(world_size)
    dtypes = (
        (torch.float16, torch.bfloat16)
        if remote_push
        else (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        )
    )
    shapes = (
        tuple((rows, 4096) for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512))
        if remote_push
        else ((8,), (256,), (4096,), (32768,))
    )
    rank_sum = _rank_sum(world_size)

    channel = pool.for_stream(channel_id="eager:default")
    for dtype in dtypes:
        for shape in shapes:
            inp = torch.empty(shape, device=device, dtype=dtype)
            out = torch.empty_like(inp)
            declaration = _prepare_plan(prepared, channel, inp, out)
            for iteration in range(TORTURE_EAGER_ITERS):
                base = float((iteration % 64) * 3)
                inp.fill_(base + rank)
                pool.all_reduce(
                    inp, plan=declaration, out=out, channel_id="eager:default"
                )
                torch.cuda.synchronize(device)
                _assert_constant(out, world_size * base + rank_sum)


def _run_graph_scratch_reuse(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    stream = torch.cuda.Stream(device=device)
    rank_sum = _rank_sum(world_size)
    layers = 17
    shape = (6, 4096) if _tp2_plain_remote_push_active(world_size) else (4096,)
    dtype = torch.bfloat16
    sources = [torch.empty(shape, device=device, dtype=dtype) for _ in range(layers)]
    scratch = torch.empty(shape, device=device, dtype=dtype)
    outs = [torch.empty(shape, device=device, dtype=dtype) for _ in range(layers)]

    def fill_sources(iteration: int) -> None:
        for layer, source in enumerate(sources):
            source.fill_(float((iteration % 32) * 5 + layer) + rank)

    fill_sources(0)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with pool.capture(stream, channel_id="graph:torture") as graph_channel:
        with torch.cuda.stream(stream):
            declaration = _prepare_plan(
                prepared,
                graph_channel,
                scratch,
                outs[0],
                plain_transport=None
                if _tp2_plain_remote_push_active(world_size)
                else "pull",
            )
        with torch.cuda.graph(graph, stream=stream):
            for layer in range(layers):
                scratch.copy_(sources[layer])
                graph_channel.all_reduce(scratch, plan=declaration, out=outs[layer])
    stream.synchronize()

    for iteration in range(TORTURE_GRAPH_REPLAYS):
        with torch.cuda.stream(stream):
            fill_sources(iteration)
            graph.replay()
        stream.synchronize()
        for layer, out in enumerate(outs):
            base = float((iteration % 32) * 5 + layer)
            _assert_constant(out, world_size * base + rank_sum)

    if _tp2_plain_remote_push_active(world_size):
        # The six-row input validates repeated generation publication and
        # alternating graph-slot reuse across multiple collectives per replay.
        return

    # A graph with an odd number of collectives must swap which slot receives
    # the final layer on every replay. Both slots are overwritten by this
    # 17-layer graph, so merely counting changed slots cannot identify the
    # selected parity: the final two layer markers must exchange positions.
    snapshots = [_local_eager_words(graph_channel, stream)]
    expected_words = [
        tuple(int(source.view(torch.uint64)[0].item()) for source in sources[-2:])
    ]
    for iteration in (101, 102):
        with torch.cuda.stream(stream):
            fill_sources(iteration)
            graph.replay()
        stream.synchronize()
        snapshots.append(_local_eager_words(graph_channel, stream))
        expected_words.append(
            tuple(int(source.view(torch.uint64)[0].item()) for source in sources[-2:])
        )
        for layer, out in enumerate(outs):
            base = float((iteration % 32) * 5 + layer)
            _assert_constant(out, world_size * base + rank_sum)

    final_slots = []
    for snapshot, expected in zip(snapshots, expected_words, strict=True):
        assert set(snapshot) == set(expected), (
            f"staging slots {snapshot} do not contain the final layer markers "
            f"{expected}"
        )
        final_slots.append(snapshot.index(expected[-1]))
    assert all(
        final_slots[index] != final_slots[index + 1]
        for index in range(len(final_slots) - 1)
    ), f"odd-collective graph did not alternate final staging slots: {final_slots}"


def _run_multistream(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    channel_a = pool.for_stream(stream_a, channel_id="eager:a")
    channel_b = pool.for_stream(stream_b, channel_id="eager:b")
    rank_sum = _rank_sum(world_size)

    remote_push = _tp2_plain_remote_push_active(world_size)
    shape_a = (1, 4096) if remote_push else (2048,)
    shape_b = (2, 4096) if remote_push else (2048,)
    inp_a = torch.empty(shape_a, device=device, dtype=torch.float16)
    out_a = torch.empty_like(inp_a)
    inp_b = torch.empty(shape_b, device=device, dtype=torch.bfloat16)
    out_b = torch.empty_like(inp_b)

    with torch.cuda.stream(stream_a):
        plan_a = _prepare_plan(prepared, channel_a, inp_a, out_a)
    with torch.cuda.stream(stream_b):
        plan_b = _prepare_plan(prepared, channel_b, inp_b, out_b)

    for iteration in range(TORTURE_MULTISTREAM_ITERS):
        base_a = float(iteration % 64)
        base_b = float(100 + (iteration % 64) * 2)
        with torch.cuda.stream(stream_a):
            inp_a.fill_(base_a + rank)
            pool.all_reduce(inp_a, plan=plan_a, out=out_a, channel_id="eager:a")
        with torch.cuda.stream(stream_b):
            inp_b.fill_(base_b + rank)
            pool.all_reduce(inp_b, plan=plan_b, out=out_b, channel_id="eager:b")
        stream_a.synchronize()
        stream_b.synchronize()
        _assert_constant(out_a, world_size * base_a + rank_sum)
        _assert_constant(out_b, world_size * base_b + rank_sum)


def _run_tp2_mixed_protocol_reuse(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    """Alternate pull, fused, and peer-push protocols on one eager channel."""

    if not _tp2_plain_remote_push_active(world_size):
        return
    channel_id = "eager:default"
    channel = pool.for_stream(channel_id=channel_id)
    rank_sum = _rank_sum(world_size)

    pull_input = torch.full((1, 6144), 11.0 + rank, device=device, dtype=torch.bfloat16)
    pull_output = torch.empty_like(pull_input)
    pull_plan = _prepare_plan(prepared, channel, pull_input, pull_output)
    pool.all_reduce(pull_input, plan=pull_plan, out=pull_output, channel_id=channel_id)
    torch.cuda.synchronize(device)
    _assert_constant(pull_output, world_size * 11.0 + rank_sum)

    fp32_input = torch.full((2048,), 13.0 + rank, device=device, dtype=torch.float32)
    fp32_output = torch.empty_like(fp32_input)
    fp32_plan = _prepare_plan(prepared, channel, fp32_input, fp32_output)
    pool.all_reduce(fp32_input, plan=fp32_plan, out=fp32_output, channel_id=channel_id)
    torch.cuda.synchronize(device)
    _assert_constant(fp32_output, world_size * 13.0 + rank_sum)

    push_input = torch.full((1, 4096), 17.0 + rank, device=device, dtype=torch.bfloat16)
    push_output = torch.empty_like(push_input)
    push_plan = _prepare_plan(prepared, channel, push_input, push_output)
    pool.all_reduce(push_input, plan=push_plan, out=push_output, channel_id=channel_id)
    torch.cuda.synchronize(device)
    _assert_constant(push_output, world_size * 17.0 + rank_sum)

    residual = torch.full_like(push_input, 0.25)
    weight = torch.ones(4096, device=device, dtype=torch.bfloat16)
    fused_out = torch.empty_like(push_input)
    residual_out = torch.empty_like(residual)
    fused_plan = _prepare_plan(
        prepared,
        channel,
        push_input,
        fused_out,
        residual=residual,
        weight=weight,
        residual_out=residual_out,
        epsilon=1e-6,
    )
    pool.all_reduce_fused_add_rms_norm(
        push_input,
        residual,
        weight,
        1e-6,
        plan=fused_plan,
        out=fused_out,
        residual_out=residual_out,
        channel_id=channel_id,
    )
    torch.cuda.synchronize(device)

    push_input.fill_(23.0 + rank)
    pool.all_reduce(push_input, plan=push_plan, out=push_output, channel_id=channel_id)
    torch.cuda.synchronize(device)
    _assert_constant(push_output, world_size * 23.0 + rank_sum)

    state = channel._ext._state(channel._ptr)
    assert state.plain_remote_push_region_packs > 0
    offset = state.plain_remote_push_region_packs * 16
    assert _local_eager_words(
        channel, torch.cuda.current_stream(device), offset=offset
    ) == (0, 0)


def _run_tp2_payload_patterns(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    """Exercise peer-push publication with zeros and lane-varying payloads."""

    if not _tp2_plain_remote_push_active(world_size):
        return
    elements = 4 * 4096
    lane = torch.arange(elements, device=device, dtype=torch.float32)
    output = torch.empty((4, 4096), device=device, dtype=torch.bfloat16)
    for iteration in range(TORTURE_PAYLOAD_ITERS):
        patterns = []
        for source_rank in range(world_size):
            pattern = (((lane * (source_rank + 3) + iteration * 11) % 257) - 128) / 16
            pattern[(lane.to(torch.int64) + iteration + source_rank) % 19 == 0] = 0.0
            pattern[(lane.to(torch.int64) + iteration + source_rank) % 23 == 0] = -0.0
            patterns.append(pattern.to(torch.bfloat16).view(4, 4096))
        inp = patterns[rank]
        expected = patterns[0] + patterns[1]
        if iteration == 0:
            channel = pool.for_stream(channel_id="eager:default")
            declaration = _prepare_plan(prepared, channel, inp, output)
        pool.all_reduce(inp, plan=declaration, out=output, channel_id="eager:default")
        torch.cuda.synchronize(device)
        assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


def _run_tp2_graph_payload_patterns(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    """Validate every qualified graph geometry with arbitrary payload bits."""

    if not _tp2_plain_remote_push_active(world_size):
        return
    tensor_specs = tuple(
        (rows, dtype)
        for dtype in (torch.bfloat16, torch.float16)
        for rows in (1, 2, 4, 6, 8, 16, 24, 32, 512)
    )
    lanes = [
        torch.arange(rows * 4096, device=device, dtype=torch.float32)
        for rows, _ in tensor_specs
    ]
    sources = [
        torch.empty((rows, 4096), device=device, dtype=dtype)
        for rows, dtype in tensor_specs
    ]
    scratches = [torch.empty_like(source) for source in sources]
    outputs = [torch.empty_like(source) for source in sources]
    stream = torch.cuda.Stream(device=device)

    graph = torch.cuda.CUDAGraph()
    for source in sources:
        source.zero_()
    with pool.capture(stream, channel_id="graph:payload") as graph_channel:
        with torch.cuda.stream(stream):
            declarations = [
                _prepare_plan(prepared, graph_channel, scratch, output)
                for scratch, output in zip(scratches, outputs, strict=True)
            ]
        with torch.cuda.graph(graph, stream=stream):
            for source, scratch, output, declaration in zip(
                sources, scratches, outputs, declarations, strict=True
            ):
                scratch.copy_(source)
                graph_channel.all_reduce(scratch, plan=declaration, out=output)
    stream.synchronize()

    for iteration in range(TORTURE_PAYLOAD_ITERS):
        expected_outputs = []
        for shape_index, (lane, source) in enumerate(zip(lanes, sources, strict=True)):
            patterns = []
            for source_rank in range(world_size):
                pattern = (
                    ((lane * (source_rank + 3) + iteration * 11 + shape_index) % 257)
                    - 128
                ) / 16
                lane_index = lane.to(torch.int64)
                pattern[
                    (lane_index + iteration + source_rank + shape_index) % 19 == 0
                ] = 0.0
                pattern[
                    (lane_index + iteration + source_rank + shape_index) % 23 == 0
                ] = -0.0
                pattern[0] = 0.0
                pattern[1] = -0.0
                patterns.append(pattern.to(source.dtype).view_as(source))
            source.copy_(patterns[rank])
            expected_outputs.append(patterns[0] + patterns[1])
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        for output, expected in zip(outputs, expected_outputs, strict=True):
            assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


def _run_tp2_graph_weak_contiguous_storage(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    """Validate graph peer-push over a dense, non-contiguous logical view."""

    source = torch.empty((4096, 4), device=device, dtype=torch.bfloat16).transpose(0, 1)
    scratch = torch.empty_like(source)
    output = torch.empty_like(source)
    assert not source.is_contiguous()
    assert source.untyped_storage().nbytes() == source.numel() * source.element_size()

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with pool.capture(stream, channel_id="graph:weak-contiguous") as graph_channel:
        with torch.cuda.stream(stream):
            declaration = _prepare_plan(prepared, graph_channel, scratch, output)
        with torch.cuda.graph(graph, stream=stream):
            scratch.copy_(source)
            graph_channel.all_reduce(scratch, plan=declaration, out=output)
    stream.synchronize()

    lane = torch.arange(source.numel(), device=device, dtype=torch.float32).view_as(
        source
    )
    for iteration in range(4):
        patterns = tuple(
            (((lane + 7 * source_rank + 3 * iteration) % 127) - 63)
            .div(8)
            .to(source.dtype)
            for source_rank in range(world_size)
        )
        source.copy_(patterns[rank])
        expected = patterns[0] + patterns[1]
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(output, expected)


def _run_tp2_graph_generation_wrap(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
    world_size: int,
    prepared: ExitStack,
) -> None:
    """Replay the peer-push kernel across uint32 generation wraparound."""

    if not _tp2_plain_remote_push_active(world_size):
        return
    source = torch.empty((4, 4096), device=device, dtype=torch.bfloat16)
    scratch = torch.empty_like(source)
    output = torch.empty_like(source)
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()

    with pool.capture(stream, channel_id="graph:wrap") as graph_channel:
        with torch.cuda.stream(stream):
            declaration = _prepare_plan(prepared, graph_channel, scratch, output)
        with torch.cuda.graph(graph, stream=stream):
            scratch.copy_(source)
            graph_channel.all_reduce(scratch, plan=declaration, out=output)
    stream.synchronize()

    backend_state = graph_channel._ext._state(graph_channel._ptr)
    start_generation = 0xFFFFFFFC
    selected_slot = (start_generation + backend_state.slot_bias) & 1
    size_packs = source.numel() * source.element_size() // 16
    record_words = size_packs * 8
    record_offset = backend_state.plain_remote_push_region_packs * 16

    for slot in range(2):
        # A slot is reused every two generations. Before generation g, its
        # retained marker is g; the other slot most recently published g + 1.
        retained_generation = (
            start_generation if slot == selected_slot else start_generation + 1
        ) & 0xFFFFFFFF
        records = (ctypes.c_uint32 * record_words)()
        for record in range(size_packs):
            base = record * 8
            for lane in (1, 3, 5, 7):
                records[base + lane] = retained_generation
        _copy_host_to_device(
            graph_channel,
            graph_channel._eager_ptrs[slot][rank] + record_offset,
            records,
            stream,
        )

    control = (ctypes.c_uint32 * 2)(start_generation, 0)
    assert _PLAIN_GRAPH_ARRIVED_OFFSET == _PLAIN_GRAPH_EPOCH_OFFSET + 4
    _copy_host_to_device(
        graph_channel,
        graph_channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
        control,
        stream,
    )
    stream.synchronize()
    dist.barrier()

    lane = torch.arange(source.numel(), device=device, dtype=torch.float32)
    for iteration in range(4):
        patterns = []
        for source_rank in range(world_size):
            pattern = (((lane + 3 * source_rank + 5 * iteration) % 127) - 63) / 8
            pattern[0] = 0.0
            pattern[1] = -0.0
            patterns.append(pattern.to(source.dtype).view_as(source))
        source.copy_(patterns[rank])
        expected = patterns[0] + patterns[1]
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(output.view(torch.int16), expected.view(torch.int16))

    assert (
        _read_local_u32(
            graph_channel,
            graph_channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
            stream,
        )
        == 2
    )


def _graph_payload_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["B12X_PCIE_TP2_PLAIN_REMOTE_PUSH"] = "1"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=TP2_PLAIN_REMOTE_PUSH_MAX_BYTES,
        max_concurrent_channels=2,
    )
    prepared = ExitStack()
    try:
        pool.prepare_channels(("graph:payload", "graph:weak-contiguous", "graph:wrap"))
        _run_tp2_graph_payload_patterns(pool, device, rank, world_size, prepared)
        dist.barrier()
        _run_tp2_graph_weak_contiguous_storage(pool, device, rank, world_size, prepared)
        dist.barrier()
        _run_tp2_graph_generation_wrap(pool, device, rank, world_size, prepared)
        torch.cuda.synchronize(device)
    finally:
        prepared.close()
        pool.close()
        dist.destroy_process_group()


def _worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=(
            TP2_PLAIN_REMOTE_PUSH_MAX_BYTES
            if _tp2_plain_remote_push_active(world_size)
            else 1 << 20
        ),
        max_concurrent_channels=2,
    )
    prepared = ExitStack()
    try:
        pool.prepare_channels(
            (
                "eager:default",
                "eager:a",
                "eager:b",
                "graph:torture",
            )
        )
        _run_eager(pool, device, rank, world_size, prepared)
        dist.barrier()
        _run_tp2_mixed_protocol_reuse(pool, device, rank, world_size, prepared)
        dist.barrier()
        _run_tp2_payload_patterns(pool, device, rank, world_size, prepared)
        dist.barrier()
        _run_graph_scratch_reuse(pool, device, rank, world_size, prepared)
        dist.barrier()
        _run_multistream(pool, device, rank, world_size, prepared)
        torch.cuda.synchronize(device)
    finally:
        prepared.close()
        pool.close()
        dist.destroy_process_group()


def test_pcie_oneshot_eager_graph_and_multistream_torture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    available = torch.cuda.device_count()
    requested = int(os.getenv("B12X_PCIE_ONESHOT_TORTURE_WORLD_SIZE", "2"))
    if requested not in (2, 3, 4, 6, 8, 10):
        pytest.skip("PCIe oneshot only supports world sizes 2, 3, 4, 6, 8, and 10")
    if available < requested:
        pytest.skip(f"need {requested} CUDA devices, found {available}")
    mp.spawn(_worker, args=(requested, _free_port()), nprocs=requested, join=True)


def test_tp2_graph_peer_push_preserves_payload_bits(monkeypatch: pytest.MonkeyPatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if torch.cuda.device_count() < 2:
        pytest.skip("TP2 graph peer-push requires two CUDA devices")
    monkeypatch.setenv("B12X_PCIE_TP2_PLAIN_REMOTE_PUSH", "1")
    mp.spawn(_graph_payload_worker, args=(2, _free_port()), nprocs=2, join=True)


def _concurrent_simple_graph_worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=TP2_PLAIN_REMOTE_PUSH_MAX_BYTES,
        max_concurrent_channels=2,
    )
    prepared = ExitStack()
    captures = []
    try:
        channel_ids = ("graph:simple-bf16", "graph:simple-fp16")
        pool.prepare_channels(channel_ids)
        specs = (((8, 2560), torch.bfloat16), ((4, 4096), torch.float16))
        for channel_id, (shape, dtype) in zip(channel_ids, specs, strict=True):
            source = torch.zeros(shape, device=device, dtype=dtype)
            output = torch.empty_like(source)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            with pool.capture(stream, channel_id=channel_id) as channel:
                query = query_from_runtime(
                    channel, surface="OneshotAllReduce.all_reduce", call={"inp": source}
                )
                assert query.call["transport"] == "tp2_remote_push_simple"
                with torch.cuda.stream(stream):
                    declaration = _prepare_plan(prepared, channel, source, output)
                with torch.cuda.graph(graph, stream=stream):
                    channel.all_reduce(source, plan=declaration, out=output)
                assert channel._ext._state(channel._ptr).device_slot_selection
            stream.synchronize()
            captures.append((stream, graph, source, output, channel))

        for iteration in range(TORTURE_PAYLOAD_ITERS):
            expectations = []
            for channel_index, (_, _, source, output, _) in enumerate(captures):
                lane = torch.arange(source.numel(), device=device, dtype=torch.float32)
                patterns = [
                    (
                        (
                            (
                                lane * (source_rank + 3)
                                + iteration * 11
                                + channel_index * 7
                            )
                            % 127
                            - 63
                        )
                        / 16
                    )
                    .to(source.dtype)
                    .view_as(source)
                    for source_rank in range(world_size)
                ]
                source.copy_(patterns[rank])
                output.fill_(float("nan"))
                expectations.append((patterns[rank], patterns[0] + patterns[1]))
            for stream, graph, _, _, _ in captures:
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    graph.replay()
            for stream, _, _, _, _ in captures:
                stream.synchronize()
            for (_, _, source, output, _), (original, expected) in zip(
                captures, expectations, strict=True
            ):
                assert torch.equal(source.view(torch.int16), original.view(torch.int16))
                assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
    finally:
        prepared.close()
        pool.close()
        dist.destroy_process_group()


def test_tp2_concurrent_simple_graphs(monkeypatch: pytest.MonkeyPatch):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("TP2 concurrent Simple graphs require two CUDA devices")
    monkeypatch.setenv("B12X_PCIE_TP2_PLAIN_REMOTE_PUSH", "1")
    mp.spawn(
        _concurrent_simple_graph_worker, args=(2, _free_port()), nprocs=2, join=True
    )


def _concurrent_tagged_graph_worker(rank, world_size, port, transports):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=2048 * 16,
        max_concurrent_channels=2,
    )
    prepared = ExitStack()
    captures = []
    try:
        channel_ids = ("graph:tagged-a", "graph:tagged-b")
        pool.prepare_channels(channel_ids)
        for index, (channel_id, transport) in enumerate(zip(channel_ids, transports)):
            source = torch.zeros(
                (1025 if index == 0 else 37) * 8,
                device=device,
                dtype=torch.bfloat16 if index == 0 else torch.float16,
            )
            output = torch.empty_like(source)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            with pool.capture(stream, channel_id=channel_id) as channel:
                with torch.cuda.stream(stream):
                    declaration = _prepare_plan(
                        prepared, channel, source, output, plain_transport=transport
                    )
                with torch.cuda.graph(graph, stream=stream):
                    channel.all_reduce(source, plan=declaration, out=output)
            stream.synchronize()
            epoch = _read_local_u32(
                channel, channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET, stream
            )
            captures.append((stream, graph, source, output, channel, epoch))

        for peer in range(world_size):
            regions = [
                pointer
                for _, _, _, _, channel, _ in captures
                for pointer in (
                    channel.signal_ptrs[peer],
                    channel._eager_ptrs[0][peer],
                    channel._eager_ptrs[1][peer],
                )
            ]
            assert len(set(regions)) == len(regions)
        counts = [0, 0]
        with kernel_resolution_guard("concurrent multi-rank tagged graph replay"):
            for iteration in range(TORTURE_PAYLOAD_ITERS):
                markers = [4 * (iteration % 8) + 16 * index for index in range(2)]
                for index, (_, _, source, output, _, _) in enumerate(captures):
                    source.fill_(markers[index] + rank + 1)
                    output.fill_(float("nan"))
                for stream, _, _, _, _, _ in captures:
                    stream.wait_stream(torch.cuda.current_stream(device))
                before = torch.cuda.memory_stats(device)
                for index, (stream, graph, _, _, _, _) in enumerate(captures):
                    repetitions = 2 if index == iteration % 2 else 1
                    with torch.cuda.stream(stream):
                        for _ in range(repetitions):
                            graph.replay()
                    counts[index] += repetitions
                for stream, _, _, _, _, _ in captures:
                    stream.synchronize()
                after = torch.cuda.memory_stats(device)
                for key in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert before[key] == after[key]
                for index, (stream, _, source, output, channel, epoch) in enumerate(
                    captures
                ):
                    assert torch.all(source == markers[index] + rank + 1).item()
                    expected = (
                        world_size * markers[index] + world_size * (world_size + 1) // 2
                    )
                    assert torch.all(output == expected).item()
                    assert (
                        _read_local_u32(
                            channel,
                            channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
                            stream,
                        )
                        == epoch + counts[index]
                    )
    finally:
        for stream, graph, _, _, _, _ in captures:
            stream.synchronize()
            graph.reset()
        prepared.close()
        pool.close()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "transports",
    (
        ("remote_push_ll", "remote_push_ll"),
        ("remote_push_simple", "remote_push_simple"),
        ("remote_push_ll", "remote_push_simple"),
    ),
)
def test_tp4_concurrent_tagged_graphs(transports):
    if torch.cuda.device_count() < 4:
        pytest.skip("TP4 concurrent tagged graphs require four CUDA devices")
    if not all(
        torch.cuda.can_device_access_peer(a, b)
        for a in range(4)
        for b in range(4)
        if a != b
    ):
        pytest.skip("TP4 concurrent tagged graphs require full peer access")
    mp.spawn(
        _concurrent_tagged_graph_worker,
        args=(4, _free_port(), transports),
        nprocs=4,
        join=True,
    )


def _simple_to_ll_tag_collision_worker(
    rank, world_size, port, dtype_name, delayed_rank
):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    capacity_bytes = 7 * 2560 * 2
    pool = PCIeOneshotAllReducePool(
        rank=rank,
        world_size=world_size,
        device=device,
        exchange_group=dist.group.WORLD,
        eager_buffer_bytes=capacity_bytes,
        max_size=capacity_bytes,
        rank_data_bytes=capacity_bytes,
        single_channel=True,
    )
    stream = torch.cuda.Stream(device=device)
    prepared = ExitStack()
    graphs, inputs, outputs = [], [], []
    try:
        for rows, transport in ((7, "tp2_remote_push_simple"), (1, "tp2_remote_push")):
            source = torch.full(
                (rows, 2560), rank + 1, device=device, dtype=getattr(torch, dtype_name)
            )
            output = torch.empty_like(source)
            stream.wait_stream(torch.cuda.current_stream(device))
            with pool.capture(stream) as channel:
                query = query_from_runtime(
                    channel, surface="OneshotAllReduce.all_reduce", call={"inp": source}
                )
                assert query.call["transport"] == transport
                with torch.cuda.stream(stream):
                    declaration = _prepare_plan(prepared, channel, source, output)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    channel.all_reduce(source, plan=declaration, out=output)
            stream.synchronize()
            graphs.append(graph)
            inputs.append(source)
            outputs.append(output)
        state = channel._ext._state(channel._ptr)
        zeros = (ctypes.c_uint32 * (2 * capacity_bytes // 4))()
        for slot in range(2):
            _copy_host_to_device(
                channel,
                channel._eager_ptrs[slot][rank]
                + state.plain_remote_push_region_packs * 16,
                zeros,
                stream,
            )
        control = (ctypes.c_uint32 * 2)(0, 0)
        _copy_host_to_device(
            channel,
            channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
            control,
            stream,
        )
        pattern = torch.tensor(
            [0x3F803F80, 4, 0x40004000, 4], device=device, dtype=torch.int32
        )
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            inputs[0].view(torch.int32).reshape(-1, 4).copy_(pattern)
        stream.synchronize()
        dist.barrier()
        for graph in (graphs[0], graphs[1]):
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            dist.barrier()
        with torch.cuda.stream(stream):
            outputs[1].fill_(float("nan"))
            if rank == delayed_rank:
                torch.cuda._sleep(20_000_000)
            graphs[1].replay()
        stream.synchronize()
        mismatches = int((outputs[1] != 3).sum().item())
        results = [None] * world_size
        dist.all_gather_object(results, mismatches)
        assert results == [0, 0], results
        assert torch.equal(inputs[1], torch.full_like(inputs[1], rank + 1))
    finally:
        for graph in graphs:
            graph.reset()
        prepared.close()
        pool.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("delayed_rank", [0, 1])
def test_tp2_simple_to_ll_rejects_payload_tag_collision(
    dtype_name, delayed_rank, monkeypatch
):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("TP2 protocol transition requires two CUDA devices")
    monkeypatch.setenv("B12X_PCIE_TP2_PLAIN_REMOTE_PUSH", "1")
    mp.spawn(
        _simple_to_ll_tag_collision_worker,
        args=(2, _free_port(), dtype_name, delayed_rank),
        nprocs=2,
        join=True,
    )


def _shape_growth_wrap_worker(
    rank: int,
    world_size: int,
    port: int,
    dtype_name: str,
    retained_tag: int,
    hidden_size: int,
    in_place: bool,
    growth_rows: int = 4,
    ll_threads: int | None = None,
) -> None:
    import b12x

    os.environ["B12X_PCIE_TP2_PLAIN_REMOTE_PUSH"] = "1"
    os.environ["B12X_PCIE_TP2_REMOTE_PUSH"] = "1" if retained_tag else "0"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    capacity_bytes = growth_rows * hidden_size * 2
    pool = PCIeOneshotAllReducePool(
        rank=rank,
        world_size=world_size,
        device=device,
        exchange_group=dist.group.WORLD,
        eager_buffer_bytes=capacity_bytes,
        max_size=capacity_bytes,
        rank_data_bytes=capacity_bytes,
        single_channel=True,
    )
    stream = torch.cuda.Stream(device=device)
    graphs, inputs, outputs = [], [], []
    prepared = ExitStack()
    try:
        for rows in (1, growth_rows):
            source = torch.full(
                (rows, hidden_size),
                float(rank + 1),
                device=device,
                dtype=getattr(torch, dtype_name),
            )
            output = source if in_place else torch.empty_like(source)
            stream.wait_stream(torch.cuda.current_stream(device))
            with pool.capture(stream) as channel:
                with torch.cuda.stream(stream):
                    declaration = _prepare_plan(
                        prepared,
                        channel,
                        source,
                        output,
                        plain_ll_threads=ll_threads,
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    channel.all_reduce(source, plan=declaration, out=output)
            stream.synchronize()
            graphs.append(graph)
            inputs.append(source)
            outputs.append(output)

        state = channel._ext._state(channel._ptr)
        records = (ctypes.c_uint32 * (capacity_bytes // 16 * 8))()
        for record in range(capacity_bytes // 16):
            for lane in (1, 3, 5, 7):
                records[record * 8 + lane] = retained_tag
        for slot in range(2):
            _copy_host_to_device(
                channel,
                channel._eager_ptrs[slot][rank]
                + state.plain_remote_push_region_packs * 16,
                records,
                stream,
            )
        control = (ctypes.c_uint32 * 2)(0xFFFFFFFC, 0)
        _copy_host_to_device(
            channel,
            channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
            control,
            stream,
        )
        stream.synchronize()
        dist.barrier()
        with kernel_resolution_guard("TP2 shape growth across epoch rollover"):
            with torch.cuda.stream(stream):
                inputs[0].fill_(rank + 1)
                graphs[0].replay()
                inputs[0].fill_(rank + 1)
                graphs[0].replay()
            stream.synchronize()
            assert torch.all(outputs[0] == 3)
            assert (
                _read_local_u32(
                    channel,
                    channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
                    stream,
                )
                == 0
            )
            dist.barrier()
            address = outputs[1].data_ptr()
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.stream(stream):
                inputs[1].fill_(rank + 1)
                # Force the receiver to observe stale tail records before its
                # peer publishes the larger shape after rollover.
                if rank == 1:
                    torch.cuda._sleep(20_000_000)
                graphs[1].replay()
            stream.synchronize()
            assert outputs[1].data_ptr() == address
            assert torch.cuda.memory_allocated(device) == allocated
            mismatches = int((outputs[1] != 3).sum().item())
            results = [None] * world_size
            dist.all_gather_object(results, mismatches)
            assert results == [0, 0], results
    finally:
        for graph in graphs:
            graph.reset()
        prepared.close()
        pool.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("hidden_size", [2560, 4096])
@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("retained_tag", [0, 2])
def test_tp2_graph_rollover_clears_unused_shape_capacity(
    dtype_name, retained_tag, hidden_size, in_place
):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("TP2 graph peer-push requires two CUDA devices")
    mp.spawn(
        _shape_growth_wrap_worker,
        args=(2, _free_port(), dtype_name, retained_tag, hidden_size, in_place),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("retained_tag", [0, 2])
def test_tp2_graph_in_place_multiwave_rollover(dtype_name, retained_tag):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("TP2 graph peer-push requires two CUDA devices")
    mp.spawn(
        _shape_growth_wrap_worker,
        args=(2, _free_port(), dtype_name, retained_tag, 2560, True, 15),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("in_place", [False, True])
def test_tp2_graph_ll_multiwave_rollover(dtype_name, in_place):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("TP2 graph peer-push requires two CUDA devices")
    mp.spawn(
        _shape_growth_wrap_worker,
        args=(2, _free_port(), dtype_name, 2, 2560, in_place, 8, 128),
        nprocs=2,
        join=True,
    )


def _prepared_plain_worker(rank: int, world_size: int, port: int) -> None:
    from b12x.comm.pcie._oneshot_preparation import (
        _prepare_plain_call,
        plan,
        query_from_runtime,
    )
    from b12x.preparation import CollectiveRequirement, PreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=4096 * 2560 * 4,
        max_size=4096 * 2560 * 4,
        max_concurrent_channels=1,
    )
    streams = []
    try:
        pool.prepare_channels(
            tuple(
                f"prepared:{dtype}:{elements}"
                for dtype in (torch.float16, torch.bfloat16, torch.float32)
                for elements in (8, 4096, 32768, 4096 * 2560)
            )
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for elements in (8, 4096, 32768, 4096 * 2560):
                stream = torch.cuda.Stream(device=device)
                streams.append(stream)
                with torch.cuda.stream(stream):
                    inp = torch.full(
                        (elements,), float(rank), dtype=dtype, device=device
                    )
                    out = torch.empty_like(inp)
                    channel_id = f"prepared:{dtype}:{elements}"
                    channel = pool.for_stream(channel_id=channel_id)
                    query = query_from_runtime(
                        channel,
                        surface="OneshotAllReducePool.all_reduce",
                        call={"inp": inp},
                    )
                    declaration = plan(query, runtime=channel)
                    collective = CollectiveRequirement(
                        key=channel_id, ranks=tuple(range(world_size))
                    )
                    with PreparationSession(device=device, autotune=False) as session:
                        request = declaration.request(
                            name=channel_id,
                            collective=collective,
                            prepare_call=lambda state: _prepare_plain_call(
                                state, inp=inp, out=out
                            ),
                        )
                        result = session.prepare(
                            (request,),
                            coordinator=lambda progress: (
                                collective.key if progress.ready_collectives else None
                            ),
                        )
                        with result:
                            for iteration in range(16):
                                inp.fill_(rank + iteration)
                                pool.all_reduce(
                                    inp,
                                    plan=declaration,
                                    out=out,
                                    channel_id=channel_id,
                                )
                                torch.cuda.synchronize(device)
                                _assert_constant(
                                    out, _rank_sum(world_size) + world_size * iteration
                                )
                            graph = torch.cuda.CUDAGraph()
                            with pool.capture(channel_id=channel_id):
                                with torch.cuda.graph(graph):
                                    pool.all_reduce(
                                        inp,
                                        plan=declaration,
                                        out=out,
                                        channel_id=channel_id,
                                    )
                            with kernel_resolution_guard(
                                "prepared TP3 plain all-reduce replay"
                            ):
                                for iteration in range(16):
                                    inp.fill_(rank - iteration)
                                    out.fill_(float("nan"))
                                    graph.replay()
                                    torch.cuda.synchronize(device)
                                    _assert_constant(
                                        out,
                                        _rank_sum(world_size) - world_size * iteration,
                                    )
                    dist.barrier()
    finally:
        pool.close()
        dist.destroy_process_group()


def test_pcie_oneshot_prepared_plain_eager_and_graph():
    world_size = int(os.getenv("B12X_PCIE_ONESHOT_TORTURE_WORLD_SIZE", "2"))
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA devices")
    mp.spawn(
        _prepared_plain_worker,
        args=(world_size, _free_port()),
        nprocs=world_size,
        join=True,
    )


def _tagged_signed_values(inp, rank, iteration):
    generator = torch.Generator().manual_seed(7100 + rank * 101 + iteration)
    values = torch.randn(inp.numel(), generator=generator)
    mode = iteration % 4
    if mode == 1:
        values *= torch.finfo(inp.dtype).tiny
    elif mode == 2:
        values.zero_()
        values[1::2] = -0.0
    elif mode == 3:
        tiny = torch.finfo(inp.dtype).tiny
        values[:8] = torch.tensor(
            [
                float("nan") if rank == 0 else 1.0,
                float("inf") if rank == 0 else -1.0,
                -float("inf") if rank == 0 else 1.0,
                float("inf") if rank % 2 else -float("inf"),
                torch.finfo(inp.dtype).max * (-1 if rank % 2 else 1),
                tiny / 2,
                -tiny / 2,
                -0.0,
            ]
        )
    return values.to(device=inp.device, dtype=inp.dtype)


def _tagged_multirank_worker(
    rank, world_size, port, dtype_name, in_place, compare_pull=False
):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    capacity = 2048 * 16
    pool = PCIeOneshotAllReducePool(
        rank=rank,
        world_size=world_size,
        device=device,
        exchange_group=dist.group.WORLD,
        eager_buffer_bytes=capacity,
        max_size=capacity,
        single_channel=True,
    )
    stream = torch.cuda.Stream(device=device)
    prepared = ExitStack()
    graphs, inputs, outputs = [], [], []
    pull_graphs, pull_inputs, pull_outputs = [], [], []
    try:
        # One-pack and non-world-divisible multiwave payloads exercise source addressing.
        for transport, packs in (
            ("remote_push_simple", 1025),
            ("remote_push_ll", 1),
            ("remote_push_ll", 1025),
            ("remote_push_simple", 37),
            ("remote_push_simple", 2048),
        ):
            inp = torch.full(
                (packs * 8,), rank + 1, device=device, dtype=getattr(torch, dtype_name)
            )
            out = inp if in_place else torch.empty_like(inp)
            stream.wait_stream(torch.cuda.current_stream(device))
            with pool.capture(stream) as channel:
                with torch.cuda.stream(stream):
                    declaration = _prepare_plan(
                        prepared, channel, inp, out, plain_transport=transport
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    channel.all_reduce(inp, plan=declaration, out=out)
            stream.synchronize()
            graphs.append(graph)
            inputs.append(inp)
            outputs.append(out)
            if compare_pull:
                reference_input = inp.clone()
                reference_output = (
                    reference_input if in_place else torch.empty_like(inp)
                )
                stream.wait_stream(torch.cuda.current_stream(device))
                with pool.capture(stream) as channel:
                    with torch.cuda.stream(stream):
                        reference_plan = _prepare_plan(
                            prepared,
                            channel,
                            reference_input,
                            reference_output,
                            plain_transport="pull",
                        )
                    reference_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(reference_graph, stream=stream):
                        channel.all_reduce(
                            reference_input, plan=reference_plan, out=reference_output
                        )
                stream.synchronize()
                pull_graphs.append(reference_graph)
                pull_inputs.append(reference_input)
                pull_outputs.append(reference_output)
        state = channel._ext._state(channel._ptr)
        assert state.plain_remote_push_region_packs > 0
        buffers = (*inputs, *outputs, *pull_inputs, *pull_outputs)
        pointers = tuple(t.data_ptr() for t in buffers)
        with kernel_resolution_guard("multi-rank tagged structural replay"):
            for repeat in range(8):
                for index in range(len(graphs)):
                    with torch.cuda.stream(stream):
                        if compare_pull:
                            values = _tagged_signed_values(inputs[index], rank, repeat)
                            inputs[index].copy_(values)
                            pull_inputs[index].copy_(values)
                        else:
                            inputs[index].fill_((rank + 1) * (1 + repeat % 2))
                        if rank == world_size - 1:
                            torch.cuda._sleep(1_000_000)
                        allocated = torch.cuda.memory_stats(device)[
                            "allocation.all.allocated"
                        ]
                        graphs[index].replay()
                        if compare_pull:
                            pull_graphs[index].replay()
                    stream.synchronize()
                    assert (
                        torch.cuda.memory_stats(device)["allocation.all.allocated"]
                        == allocated
                    )
                    if compare_pull:
                        # Numerical equality treats signed zeros equally and matches NaN locations.
                        torch.testing.assert_close(
                            outputs[index],
                            pull_outputs[index],
                            rtol=0,
                            atol=0,
                            equal_nan=True,
                        )
                    else:
                        assert torch.all(
                            outputs[index]
                            == world_size * (world_size + 1) // 2 * (1 + repeat % 2)
                        )
                    assert tuple(t.data_ptr() for t in buffers) == pointers
            for last in (0, 2):
                # Poison unused capacity in both slots before each protocol's rollover.
                records = (ctypes.c_uint32 * (capacity * 2 * (world_size - 1) // 4))()
                for word in range(len(records)):
                    records[word] = 2
                for slot in range(2):
                    _copy_host_to_device(
                        channel,
                        channel._eager_ptrs[slot][rank]
                        + state.plain_remote_push_region_packs * 16,
                        records,
                        stream,
                    )
                control = (ctypes.c_uint32 * 2)(0xFFFFFFFD, 0)
                _copy_host_to_device(
                    channel,
                    channel.signal_ptrs[rank] + _PLAIN_GRAPH_EPOCH_OFFSET,
                    control,
                    stream,
                )
                stream.synchronize()
                dist.barrier()
                for iteration, index in enumerate((last, 2, 0), start=8 + last):
                    with torch.cuda.stream(stream):
                        if compare_pull:
                            values = _tagged_signed_values(
                                inputs[index], rank, iteration
                            )
                            inputs[index].copy_(values)
                            pull_inputs[index].copy_(values)
                        else:
                            inputs[index].fill_(rank + 1)
                        if rank == world_size - 1:
                            torch.cuda._sleep(1_000_000)
                        graphs[index].replay()
                        if compare_pull:
                            pull_graphs[index].replay()
                    stream.synchronize()
                    if compare_pull:
                        torch.testing.assert_close(
                            outputs[index],
                            pull_outputs[index],
                            rtol=0,
                            atol=0,
                            equal_nan=True,
                        )
                    else:
                        assert torch.all(
                            outputs[index] == world_size * (world_size + 1) // 2
                        )
    finally:
        for graph in (*graphs, *pull_graphs):
            graph.reset()
        prepared.close()
        pool.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("dtype_name", ("float16", "bfloat16"))
@pytest.mark.parametrize("in_place", (False, True))
def test_tagged_multirank_positive_exact_graphs(world_size, dtype_name, in_place):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA devices")
    if not all(
        torch.cuda.can_device_access_peer(src, dst)
        for src in range(world_size)
        for dst in range(world_size)
        if src != dst
    ):
        pytest.skip("requires a complete directed peer-access topology")
    mp.spawn(
        _tagged_multirank_worker,
        args=(world_size, _free_port(), dtype_name, in_place),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("world_size", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("dtype_name", ("float16", "bfloat16"))
@pytest.mark.parametrize("in_place", (False, True))
def test_tagged_multirank_matches_pull_signed_inputs(world_size, dtype_name, in_place):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA devices")
    if not all(
        torch.cuda.can_device_access_peer(src, dst)
        for src in range(world_size)
        for dst in range(world_size)
        if src != dst
    ):
        pytest.skip("requires a complete directed peer-access topology")
    mp.spawn(
        _tagged_multirank_worker,
        args=(world_size, _free_port(), dtype_name, in_place, True),
        nprocs=world_size,
        join=True,
    )


def _opt_out_tagged_storage_gpu_worker(rank: int, world_size: int, port: int) -> None:
    from b12x.comm.pcie import AllReduce

    for env_name in (
        "B12X_PCIE_ONESHOT_PUSH",
        "B12X_PCIE_TP2_REMOTE_PUSH",
        "B12X_PCIE_TP2_PLAIN_REMOTE_PUSH",
        "B12X_PCIE_TP4_REMOTE_PUSH",
        "B12X_PCIE_TP8_OWNER_REDUCE",
    ):
        os.environ.pop(env_name, None)

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    capacity = 1 << 20  # 1 MiB eager buffer
    ar_on = None
    ar_off = None
    try:
        stream = torch.cuda.Stream(device=device)
        ar_on = AllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            eager_buffer_bytes=capacity,
            max_size=capacity,
            single_channel=True,
            include_tagged_storage=True,
        )
        assert ar_on.include_tagged_storage is True
        with ar_on.capture(stream):
            ch_on = ar_on.prepared_channel_for_stream(stream)
            slab_on = sum(buf.nbytes for buf in ch_on._owned_buffers)
        ar_on.close()
        ar_on = None
        dist.barrier()

        ar_off = AllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            eager_buffer_bytes=capacity,
            max_size=capacity,
            single_channel=True,
            include_tagged_storage=False,
        )
        assert ar_off.include_tagged_storage is False
        with ar_off.capture(stream):
            ch_off = ar_off.prepared_channel_for_stream(stream)
            slab_off = sum(buf.nbytes for buf in ch_off._owned_buffers)
            native = ch_off._ext._state(ch_off._ptr)
            assert native.plain_remote_push_region_packs == 0
            assert native.plain_payload_ready_region_packs > 0
        assert slab_on - slab_off == 4 * (world_size - 1) * capacity

        inp = torch.full(
            (4, 1024), float(rank + 1), device=device, dtype=torch.bfloat16
        )
        out = torch.empty_like(inp)

        # Public plan() must exclude tagged transports while preserving pull and
        # payload-ready Lamport transports on live GPUs.
        live_plan = ar_off.plan(inp, stream=stream)
        assert not (
            {
                "remote_push_ll",
                "remote_push_simple",
                "tp2_remote_push",
                "tp2_remote_push_simple",
            }
            & set(live_plan.query.alternatives)
        )
        assert {"pull", "remote_push_full", "remote_push_rsag"}.issubset(
            set(live_plan.query.alternatives)
        )

        # Low-level plan() must fail closed on tagged transports before capture.
        base_query = query_from_runtime(
            ch_off, surface="OneshotAllReduce.all_reduce", call={"inp": inp}
        )
        forged_tagged = replace(
            base_query,
            call=FrozenMapping(
                {
                    **base_query.call,
                    "transport": "remote_push_ll",
                    "remote_push_region_packs": 1024,
                }
            ),
        )
        with pytest.raises(ValueError, match="include_tagged_storage=True"):
            plan(forged_tagged, runtime=ch_off)

        # Verify CUDA-graph capture & replay across pull + payload-ready Lamport
        # transports (remote_push_full, remote_push_rsag) with bit-exact parity.
        expected_val = float(world_size * (world_size + 1) // 2)
        for transport in ("pull", "remote_push_full", "remote_push_rsag"):
            out.zero_()
            stream.wait_stream(torch.cuda.current_stream(device))
            with ExitStack() as stack:
                graph = torch.cuda.CUDAGraph()
                stack.callback(graph.reset)
                with ar_off.capture(stream):
                    channel = ar_off.prepared_channel_for_stream(stream)
                    with torch.cuda.stream(stream):
                        declaration = _prepare_plan(
                            stack, channel, inp, out, plain_transport=transport
                        )
                    with torch.cuda.graph(graph, stream=stream):
                        ar_off.all_reduce(inp, plan=declaration, out=out, stream=stream)
                for step in range(4):
                    with torch.cuda.stream(stream):
                        inp.fill_(float((rank + 1) * (step + 1)))
                        graph.replay()
                    stream.synchronize()
                    torch.testing.assert_close(
                        out,
                        torch.full_like(out, expected_val * (step + 1)),
                        rtol=0,
                        atol=0,
                    )
        ar_off.close()
        ar_off = None
        dist.barrier()

        # Verify cross-rank mismatch fails closed cleanly via collective contract.
        with pytest.raises(RuntimeError):
            AllReduce.from_exchange_group(
                exchange_group=dist.group.WORLD,
                device=device,
                eager_buffer_bytes=capacity,
                max_size=capacity,
                single_channel=True,
                include_tagged_storage=(rank != 0),
            )
        dist.barrier()

        # Verify single-rank invalid type fails closed collectively without deadlock.
        with pytest.raises(RuntimeError, match="argument validation"):
            AllReduce.from_exchange_group(
                exchange_group=dist.group.WORLD,
                device=device,
                eager_buffer_bytes=capacity,
                max_size=capacity,
                single_channel=True,
                include_tagged_storage=(0 if rank == 0 else False),  # type: ignore[arg-type]
            )
        dist.barrier()
    finally:
        if ar_on is not None:
            ar_on.close()
        if ar_off is not None:
            ar_off.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", (2, 3))
def test_include_tagged_storage_false_multi_gpu_vram_and_parity(
    world_size: int,
) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA devices")
    if not all(
        torch.cuda.can_device_access_peer(src, dst)
        for src in range(world_size)
        for dst in range(world_size)
        if src != dst
    ):
        pytest.skip("requires full directed peer access")
    mp.spawn(
        _opt_out_tagged_storage_gpu_worker,
        args=(world_size, _free_port()),
        nprocs=world_size,
        join=True,
    )
