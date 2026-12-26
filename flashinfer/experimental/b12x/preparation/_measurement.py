"""Representative activation-producing races owned by preparation."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import statistics
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

from b12x._lib.compile_plan import (
    ProgramKey,
    forbid_lowering,
    observe_programs,
    record_program,
)
from .types import _prime, _close_all, call_scope

# Surviving candidates complete three scored rounds within the leader margin.
SURVIVOR_ROUNDS = 3
ELIMINATION_MARGIN = 1.10
DEFAULT_SAMPLES = 2
ROUND_BUDGET_US = 256.0
# Each cold sample triggers a full-L2 DRAM sweep before the timed call.
# Bounding adaptive cold replays to at most this many samples per round keeps
# fast micro-kernel races from firing dozens of redundant L2 flushes while
# preserving multi-sample round averaging.
COLD_ROUND_MAX_SAMPLES = 8
# Two-sided 99% Student-t critical values, rounded upward, at five planned looks.
COLLECTIVE_MAX_ROUNDS = 15
_COLLECTIVE_T_CRITICAL = {3: 9.925, 6: 4.033, 9: 3.356, 12: 3.106, 15: 2.977}


def effective_collective_rounds(rounds: int) -> int:
    """Clamp requested measurement rounds to the collective adaptive budget."""
    return min(rounds, COLLECTIVE_MAX_ROUNDS)


def rounds_for_race(rounds: int, *, collective: bool) -> int:
    """Return the planned measurement rounds for a local or collective race."""
    return effective_collective_rounds(rounds) if collective else rounds


def _collective_pair_separated(values):
    count = len(values[0])
    critical = _COLLECTIVE_T_CRITICAL.get(count)
    if critical is None:
        return False
    differences = [right - left for left, right in zip(*values, strict=True)]
    mean = statistics.fmean(differences)
    radius = critical * math.sqrt(statistics.variance(differences) / count)
    median_difference = statistics.median(values[1]) - statistics.median(values[0])
    return abs(mean) > radius and mean * median_difference > 0


def capture_benchmark_call(call, *, repetitions=1):
    """Explicitly capture the timed operation, retaining live sample producers."""
    import torch

    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("benchmark repetitions must be a positive integer")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            for _ in range(2):
                _prime(call)
        stream.synchronize()
        context = (
            nullcontext() if call.capture_context is None else call.capture_context()
        )
        with context, call_scope(), torch.cuda.graph(graph, stream=stream):
            for _ in range(repetitions):
                call.invoke()
    except BaseException:
        try:
            graph.reset()
            with call_scope():
                if call.restore is not None:
                    call.restore()
        finally:
            if call.close is not None:
                call.close()
        raise

    def close():
        try:
            graph.reset()
        finally:
            if call.close is not None:
                call.close()

    return replace(
        call,
        run=graph.replay,
        owners=(call, graph, stream),
        close=close,
        capture_safe=True,
        benchmark_repetitions=repetitions,
    )


class _ParentCompilations:
    """Scoped actual-compilation counters and program keys, not launch tracing."""

    def __init__(self, *, cache_only):
        self.cache_only = cache_only
        self.cute = self.triton = 0

    def __enter__(self):
        from triton import knobs
        from b12x._lib import compiler

        self.compiler, self.knobs = compiler, knobs
        self.before = int(compiler.compile_cache_info()["compile_misses"])
        self.original_compile = compiler._call_cute_compile
        self.previous_listener = knobs.compilation.listener
        self.observation = observe_programs()
        self.programs = self.observation.__enter__()

        def listener(*args, **kwargs):
            metadata = kwargs.get("metadata", args[1] if len(args) > 1 else {})
            record_program(
                ProgramKey("triton", metadata["hash"], metadata.get("name", ""))
            )
            if not kwargs.get("cache_hit", args[4] if len(args) > 4 else False):
                self.triton += 1
            if self.previous_listener is not None:
                self.previous_listener(*args, **kwargs)

        def reject_compile(*_args, **_kwargs):
            name = getattr(_kwargs.get("compile_spec"), "kernel_id", "unknown")
            raise RuntimeError(
                f"no-compilation phase encountered an unplanned CuTe program: {name} {_kwargs.get('cache_key')}"
            )

        knobs.compilation.listener = listener
        if self.cache_only:
            compiler._call_cute_compile = reject_compile
        return self

    def check(self):
        self.cute = (
            int(self.compiler.compile_cache_info()["compile_misses"]) - self.before
        )
        if self.cache_only and (self.cute or self.triton):
            raise RuntimeError(
                f"no-compilation phase compiled CuTe={self.cute}, Triton={self.triton}"
            )

    def __exit__(self, kind, value, traceback):
        self.cute = (
            int(self.compiler.compile_cache_info()["compile_misses"]) - self.before
        )
        self.knobs.compilation.listener = self.previous_listener
        if self.cache_only:
            self.compiler._call_cute_compile = self.original_compile
        self.observation.__exit__(kind, value, traceback)


@contextmanager
def no_compilation():
    """Permit already-built object loads, but no new CuTe/Triton compilation."""
    with _ParentCompilations(cache_only=True) as observed, forbid_lowering():
        yield observed
        observed.check()


class _StreamGate:
    """Hold queued device work until the host finishes submitting a sample."""

    def __init__(self):
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            raise RuntimeError(
                "stream-gated autotuning requires CUDA_LAUNCH_BLOCKING to be disabled"
            )
        from cuda.bindings import driver

        self.driver = driver
        self.pointer = self._check(
            driver.cuMemHostAlloc(4, driver.CU_MEMHOSTALLOC_DEVICEMAP)
        )
        try:
            self.device_pointer = self._check(
                driver.cuMemHostGetDevicePointer(self.pointer, 0)
            )
            self.flag = ctypes.c_uint32.from_address(int(self.pointer))
            self.flag.value = 0
        except BaseException:
            driver.cuMemFreeHost(self.pointer)
            raise
        self.sequence = 0
        self.streams = {}

    def _check(self, result):
        status, *values = result
        if status != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA autotuning stream gate failed: {status}")
        return values[0] if values else None

    @contextmanager
    def hold(self, stream):
        self.streams[stream.cuda_stream] = stream
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        target = self.sequence
        self._check(
            self.driver.cuStreamWaitValue32(
                stream.cuda_stream,
                self.device_pointer,
                target,
                int(self.driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ),
            )
        )
        try:
            yield
        finally:
            # A later release must also satisfy an earlier, still queued wait.
            self.flag.value = target

    def close(self):
        if self.pointer is None:
            return
        self.flag.value = self.sequence
        for stream in self.streams.values():
            stream.synchronize()
        self._check(self.driver.cuMemFreeHost(self.pointer))
        self.pointer = None
        self.streams.clear()


@contextmanager
def _collection_paused():
    """Keep automatic garbage collection out of a gated sample.

    A collection can finalize an unreferenced CuTe module, whose
    ``cudaLibraryUnload`` waits for queued device work. Work behind the stream
    gate waits for this thread to release it, so neither would proceed.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class _TimedCall:
    def __init__(
        self,
        call,
        eviction,
        samples,
        gate,
        *,
        repetitions=1,
    ):
        import torch

        self.repetitions = repetitions
        self.call, self.eviction = call, eviction
        self.gate = gate
        self.producers = call.benchmark_producers or (call.produce,)
        self.events = tuple(
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(samples * len(self.producers))
        )
        for pair in self.events:
            for event in pair:
                event.record()

    def prepare_sample(self, index):
        from .types import call_scope

        with call_scope():
            if index is not None and self.eviction is not None:
                self.eviction()
            if self.call.reset is not None:
                self.call.reset()
            self.producers[0 if index is None else index % len(self.producers)]()

    def enqueue_sample(self, index, stream):
        from .types import call_scope

        with call_scope():
            if index is None:
                self.call.invoke()
            else:
                start, end = self.events[index]
                start.record(stream)
                self.call.invoke()
                end.record(stream)

    def replay(self, *, align=False):
        import torch

        stream = torch.cuda.current_stream()
        if align:
            self.prepare_sample(None)
            self.enqueue_sample(None, stream)
        for index in range(len(self.events)):
            self.prepare_sample(index)
            with _collection_paused(), self.gate.hold(stream):
                self.enqueue_sample(index, stream)

    def samples(self):
        return tuple(
            start.elapsed_time(end) * 1000.0 / self.repetitions
            for start, end in self.events
        )

    def close(self):
        self.call = self.eviction = self.gate = None
        self.events = ()
        self.producers = ()


@dataclass
class PreparedRace:
    timers: tuple[_TimedCall, ...]
    eviction: object
    sample_count: int
    completed_rounds: int = 0
    planned_rounds: int = 0
    active_count: int = 0
    latest_round_us: tuple[float, ...] = ()
    gate: object = None
    collective_gate: object = None
    _closed: bool = field(default=False, init=False)

    def close(self):
        if self._closed:
            return
        self._closed = True
        closers = [] if self.collective_gate is None else [self.collective_gate.close]
        if self.gate is not None:
            closers.append(self.gate.close)
        closers.extend(timer.close for timer in self.timers)
        _close_all(closers)


@dataclass(frozen=True)
class RaceMeasurements:
    latencies_us: tuple[float, ...]
    overlapped_samples: int
    scoring_start_round: int = 0


_L2_FLUSH_MIN_BYTES = 32 << 20
_L2_FLUSH_HEADROOM_BYTES = 64 << 20


def _is_cuda_oom(error: BaseException) -> bool:
    import torch

    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    generic_oom = getattr(torch, "OutOfMemoryError", None)
    if (
        cuda_oom is not None
        and cuda_oom is not generic_oom
        and isinstance(error, cuda_oom)
    ):
        return True
    if (generic_oom is not None and isinstance(error, generic_oom)) or isinstance(
        error, RuntimeError
    ):
        text = str(error).lower()
        return (
            ("out of memory" in text and "cuda" in text)
            or "cuda_error_out_of_memory" in text
            or "cudaerrormemoryallocation" in text
        )
    return False


def _l2_flush_fn(device: object, *, enabled: bool):
    if not enabled:
        return None
    import torch

    properties = torch.cuda.get_device_properties(device)
    flush_bytes = max(2 * int(properties.L2_cache_size), _L2_FLUSH_MIN_BYTES)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
    except Exception:
        free_bytes = None
    if (
        free_bytes is not None
        and int(free_bytes) < flush_bytes + _L2_FLUSH_HEADROOM_BYTES
        and torch.cuda.is_available()
        and torch.cuda.is_initialized()
    ):
        torch.cuda.empty_cache()
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_bytes = None
    if (
        free_bytes is not None
        and int(free_bytes) < flush_bytes + _L2_FLUSH_HEADROOM_BYTES
    ):
        flush_bytes = max(
            _L2_FLUSH_MIN_BYTES,
            min(flush_bytes, int(free_bytes) - _L2_FLUSH_HEADROOM_BYTES),
        )
    buffer = reduction = None
    for attempt in range(2):
        try:
            buffer = torch.ones(
                (flush_bytes + 3) // 4,
                dtype=torch.float32,
                device=device,
            )
            reduction = torch.empty((), dtype=torch.float32, device=device)
            break
        except Exception as error:
            if attempt == 0 and _is_cuda_oom(error):
                buffer = reduction = None
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                continue
            raise

    def flush() -> None:
        torch.sum(buffer, dim=0, out=reduction)

    return flush


def prepare_race_steps(
    calls,
    *,
    device_ordinal,
    samples=DEFAULT_SAMPLES,
    primed=False,
    eviction=None,
    cache_policy="cold",
    repetitions=1,
):
    """Prepare event pairs for asynchronous calls on the current CUDA stream."""
    import torch

    if cache_policy not in ("cold", "warm"):
        raise ValueError("cache_policy must be cold or warm")
    if not calls or type(samples) is not int or samples <= 0:
        raise ValueError("a race requires candidates and positive samples")
    if any(call.produce is None for call in calls):
        raise ValueError("candidate races require an activation-producing context")
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("benchmark repetitions must be a positive integer")
    workload_counts = {len(call.benchmark_producers) or 1 for call in calls}
    if len(workload_counts) != 1:
        raise ValueError(
            "candidate races require the same workload count for every candidate"
        )
    sample_count = samples * workload_counts.pop()
    timers = []
    gate = None
    completed = False
    try:
        with torch.cuda.device(device_ordinal), no_compilation():
            if eviction is None:
                eviction = _l2_flush_fn(
                    torch.device("cuda", device_ordinal), enabled=cache_policy == "cold"
                )
            try:
                if eviction is not None:
                    eviction()
                if not primed:
                    for call in calls:
                        _prime(call)
            finally:
                torch.cuda.current_stream(device_ordinal).synchronize()
            gate = _StreamGate()
        yield
        for call in calls:
            with torch.cuda.device(device_ordinal), no_compilation():
                timers.append(
                    _TimedCall(
                        call,
                        eviction,
                        samples,
                        gate,
                        repetitions=repetitions,
                    )
                )
            yield
        completed = True
        return PreparedRace(tuple(timers), eviction, sample_count, gate=gate)
    finally:
        if not completed:
            PreparedRace(tuple(timers), None, sample_count, gate=gate).close()


def _replay_timers(timers, *, device_ordinal, sample_count=0, compilation_active=None):
    import torch

    overlaps = 0
    with torch.cuda.device(device_ordinal), no_compilation():
        try:
            for timer in timers:
                if compilation_active is not None and compilation_active():
                    overlaps += sample_count
                timer.replay()
        finally:
            torch.cuda.current_stream(device_ordinal).synchronize()
    return overlaps


def measure_race_steps(
    prepared,
    *,
    device_ordinal,
    rounds=7,
    compilation_active=None,
    eliminate=False,
    champion=False,
    sample_observer=None,
    adaptive_repeats=True,
    adaptive_collective_pair=False,
    sample_exchange=None,
    launch_exchange=None,
    score_fns=None,
):
    """Balanced comparison; cancellation discards this generator's result.

    With ``eliminate`` and more than three requested rounds, candidates outside
    the leader margin stop being timed during a three-round screen. A minimum
    score with fewer scored rounds than its peers triggers one fresh confirmation
    of the entire batch without elimination, within the remaining round budget.
    Confirmation replaces screening scores. ``champion`` exempts timer 0 from
    screening elimination. Smaller budgets and races without elimination time
    every timer in every round.
    """
    if type(rounds) is not int or rounds <= 0:
        raise ValueError("race rounds must be positive")
    if score_fns is not None:
        score_fns = tuple(score_fns)
        if len(score_fns) != len(prepared.timers):
            raise ValueError("score_fns length must match candidate timer count")
    requested_rounds = rounds
    if adaptive_collective_pair:
        if score_fns is not None:
            raise ValueError("score_fns is not supported with adaptive_collective_pair")
        if len(prepared.timers) != 2 or sample_exchange is None:
            raise ValueError(
                "adaptive collective measurement requires a coordinated pair"
            )
        rounds = effective_collective_rounds(rounds)
        eliminate = False
    elif eliminate:
        eliminate = rounds > SURVIVOR_ROUNDS
        rounds = min(rounds, SURVIVOR_ROUNDS)
    prepared.planned_rounds = rounds
    prepared.active_count = len(prepared.timers)
    if launch_exchange is not None:
        prepared.collective_gate = _StreamGate()
    values = [[] for _ in prepared.timers]
    active = list(range(len(prepared.timers)))
    overlaps = 0
    repeats = [1] * len(prepared.timers)
    scoring_start_round = 0
    turn = 0
    while turn < prepared.planned_rounds:
        phase_turn = turn - scoring_start_round
        order = list(active)
        if phase_turn % 2:
            order.reverse()
        offset = (phase_turn // 2) % len(order)
        order = order[offset:] + order[:offset]
        totals = [0.0] * len(prepared.timers)
        repetition = 0
        while repetition < max(repeats[index] for index in order):
            indices = tuple(
                index
                for index in (order if repetition % 2 == 0 else reversed(order))
                if repetition < repeats[index]
            )
            if launch_exchange is None:
                overlaps += _replay_timers(
                    tuple(prepared.timers[index] for index in indices),
                    device_ordinal=device_ordinal,
                    sample_count=prepared.sample_count,
                    compilation_active=compilation_active,
                )
                sample_groups = tuple(
                    prepared.timers[index].samples() for index in indices
                )
                if sample_exchange is not None:
                    sample_groups = yield from sample_exchange(
                        indices, turn, repetition, sample_groups
                    )
                scored_batches = ((indices, sample_groups),)
            else:
                import torch

                scored_batches = []
                with torch.cuda.device(device_ordinal), no_compilation():
                    stream = torch.cuda.current_stream(device_ordinal)
                    for index in indices:
                        candidate_indices = (index,)
                        timer = prepared.timers[index]
                        # Bound the work behind a closed gate. An untimed collective
                        # absorbs rank-release skew before the sample's start event.
                        for sample in range(len(timer.events)):
                            timer.prepare_sample(None)
                            with (
                                _collection_paused(),
                                prepared.collective_gate.hold(stream),
                            ):
                                timer.enqueue_sample(None, stream)
                                timer.prepare_sample(sample)
                                timer.enqueue_sample(sample, stream)
                                yield from launch_exchange(
                                    candidate_indices, turn, repetition, sample
                                )
                            stream.synchronize()
                        sample_groups = (prepared.timers[index].samples(),)
                        if sample_exchange is not None:
                            sample_groups = yield from sample_exchange(
                                candidate_indices, turn, repetition, sample_groups
                            )
                        scored_batches.append((candidate_indices, sample_groups))
            for scored_indices, sample_groups in scored_batches:
                for index, samples in zip(scored_indices, sample_groups, strict=True):
                    if sample_observer is not None:
                        sample_observer(index, turn, repetition, samples)
                    latency = statistics.fmean(samples)
                    if not math.isfinite(latency) or latency <= 0:
                        raise RuntimeError("candidate race produced an invalid latency")
                    totals[index] += latency
                    if adaptive_repeats and phase_turn == 0 and repetition == 0:
                        # The first scored replay also sizes the remaining work.
                        target_repeats = max(
                            1,
                            math.ceil(
                                ROUND_BUDGET_US
                                / (
                                    prepared.sample_count
                                    * latency
                                    * prepared.timers[index].repetitions
                                )
                            ),
                        )
                        if prepared.eviction is not None:
                            target_repeats = min(
                                target_repeats,
                                max(
                                    1,
                                    COLD_ROUND_MAX_SAMPLES // prepared.sample_count,
                                ),
                            )
                        repeats[index] = target_repeats
            repetition += 1
            yield
        for index in order:
            values[index].append(totals[index] / repeats[index])
        # Timers that sat out this round report no latency, so a reader of the
        # round feed does not mistake a stale entry for a fresh measurement.
        timed = frozenset(order)
        prepared.latest_round_us = tuple(
            series[-1] if index in timed else math.nan
            for index, series in enumerate(values)
        )
        prepared.completed_rounds = turn + 1
        if adaptive_collective_pair and _collective_pair_separated(values):
            break
        if eliminate:
            best = [
                min(series) if score_fns is None else score_fns[index](min(series))
                for index, series in enumerate(values)
            ]
            leader = min(best[index] for index in active)
            # A timer outside the leader's margin stops being re-timed and keeps
            # the median of the rounds it completed; the champion at position 0
            # is re-timed against every batch.
            active = [
                index
                for index in active
                if best[index] <= ELIMINATION_MARGIN * leader
                or (champion and index == 0)
            ]
            prepared.active_count = len(active)
        turn += 1
        if eliminate and turn == prepared.planned_rounds:
            scores = [
                statistics.median(series)
                if score_fns is None
                else score_fns[index](statistics.median(series))
                for index, series in enumerate(values)
            ]
            minimum = min(scores)
            most_rounds = max(len(series) for series in values)
            if any(
                score == minimum and len(series) < most_rounds
                for score, series in zip(scores, values, strict=True)
            ):
                scoring_start_round = turn
                prepared.planned_rounds += min(SURVIVOR_ROUNDS, requested_rounds - turn)
                values = [[] for _ in prepared.timers]
                active = list(range(len(prepared.timers)))
                repeats = [1] * len(prepared.timers)
                prepared.active_count = len(active)
                eliminate = False
    latencies = tuple(statistics.median(series) for series in values)
    if any(not math.isfinite(value) or value <= 0 for value in latencies):
        raise RuntimeError("candidate race produced an invalid latency")
    return RaceMeasurements(latencies, overlaps, scoring_start_round)


def _consume(steps):
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


def _prepare_race(
    calls, *, device_ordinal, samples=DEFAULT_SAMPLES, primed=False, cache_policy="cold"
):
    return _consume(
        prepare_race_steps(
            calls,
            device_ordinal=device_ordinal,
            samples=samples,
            primed=primed,
            cache_policy=cache_policy,
        )
    )


def _measure_race(prepared, *, device_ordinal, rounds=7, compilation_active=None):
    return _consume(
        measure_race_steps(
            prepared,
            device_ordinal=device_ordinal,
            rounds=rounds,
            compilation_active=compilation_active,
        )
    )
