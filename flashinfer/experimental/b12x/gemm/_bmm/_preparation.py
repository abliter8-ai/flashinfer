"""Declarative preparation for native rowwise-MXFP8 BMM."""

from __future__ import annotations

from dataclasses import dataclass
import weakref

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall
from ._tuning import BmmConfig, BmmQuery, TUNING


def _compile_query_payload(query: BmmQuery) -> dict[str, object]:
    return {
        name: value
        for name, value in TUNING.encode_query(query).items()
        if name != "autotune_effort"
    }


@program_cache(scope="preparation")
def compile_bmm(query_payload, config_payload, device_ordinal):
    """Resolve the exact production launch used by a prepared BMM."""
    from b12x.gemm._shared import mxfp8_bmm as kernels

    query = BmmQuery(**dict(query_payload), autotune_effort="default")
    config = BmmConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    return kernels._compile(
        b_major=kernels._coerce_b_major(query.b_major),
        groups=query.batch,
        m=query.max_rows,
        n=query.out_features,
        k=query.in_features,
        device=torch.device("cuda", device_ordinal),
        schedule=config.schedule,
    )


class _BmmBenchmarkFixture:
    __slots__ = ("__weakref__", "seed_lhs", "lhs", "b_values", "b_scales", "out")

    def __init__(
        self,
        seed_lhs: torch.Tensor,
        lhs: torch.Tensor,
        b_values: torch.Tensor,
        b_scales: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        self.seed_lhs = seed_lhs
        self.lhs = lhs
        self.b_values = b_values
        self.b_scales = b_scales
        self.out = out


@dataclass(frozen=True)
class _BmmExecutionState:
    query: BmmQuery
    config: BmmConfig
    launch: object
    device: torch.device

    @property
    def __b12x_dependencies__(self):
        return (self.launch,)

    def run(self, lhs, rhs, out, *, b_major, sf_axis, stream=None):
        from b12x.gemm._shared import mxfp8_bmm as kernels

        if b_major != self.query.b_major or sf_axis != self.query.sf_axis:
            raise ValueError("BMM layout differs from the prepared plan")
        if lhs.device != self.device:
            raise ValueError("BMM operands differ from the prepared device")
        if int(lhs.shape[1]) != self.query.max_rows:
            raise ValueError("BMM plan requires its exact planned M")
        return kernels._run_prepared(
            lhs,
            *kernels._rhs_tensors(rhs),
            out,
            b_major=b_major,
            sf_axis=sf_axis,
            launch=self.launch,
            stream=stream,
        )


def plan(query: BmmQuery, *, invocation=FrozenMapping(), override=None) -> Plan:
    if not isinstance(query, BmmQuery):
        raise TypeError("BMM plan requires BmmQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("BMM invocation semantics belong in BmmQuery")
    compile_query = _compile_query_payload(query)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.gemm._bmm._preparation:compile_bmm",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del config, device
        return MemoryRequirements()

    def materialize(selection, device):
        config = selection.config
        launch = compile_bmm(
            compile_query,
            TUNING.encode_config(config),
            device.ordinal,
        )
        load_programs(launch)
        return _BmmExecutionState(
            query,
            config,
            launch,
            torch.device("cuda", device.ordinal),
        )

    shared_fixtures: weakref.WeakValueDictionary[torch.device, _BmmBenchmarkFixture] = (
        weakref.WeakValueDictionary()
    )

    def benchmark_call(state: _BmmExecutionState) -> PreparedCall:
        device = state.device
        fixture: _BmmBenchmarkFixture | None = shared_fixtures.get(device)
        if fixture is None:
            gen = torch.Generator(device=device).manual_seed(0)
            seed_lhs = torch.randn(
                (query.batch, query.max_rows, query.in_features),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            lhs = seed_lhs.clone()
            if query.b_major == "n":
                vals_shape = (query.batch, query.in_features, query.out_features)
                scales_shape = (
                    query.batch,
                    query.in_features,
                    query.out_features // 32,
                )
            else:
                vals_shape = (query.batch, query.out_features, query.in_features)
                scales_shape = (
                    query.batch,
                    query.out_features,
                    query.in_features // 32,
                )
            b_values = (
                torch.randn(
                    vals_shape, dtype=torch.float32, device=device, generator=gen
                )
                * 0.5
            ).to(torch.float8_e4m3fn)
            b_scales = torch.randint(
                122,
                130,
                scales_shape,
                dtype=torch.uint8,
                device=device,
                generator=gen,
            ).view(torch.float8_e8m0fnu)
            out = torch.empty(
                (query.batch, query.max_rows, query.out_features),
                dtype=torch.bfloat16,
                device=device,
            )
            fixture = _BmmBenchmarkFixture(seed_lhs, lhs, b_values, b_scales, out)
            shared_fixtures[device] = fixture
        out = fixture.out

        def _run():
            current = fixture
            assert current is not None
            return state.run(
                current.lhs,
                (current.b_values, current.b_scales),
                current.out,
                b_major=query.b_major,
                sf_axis=query.sf_axis,
            )

        def _produce():
            current = fixture
            assert current is not None
            current.lhs.copy_(current.seed_lhs)

        def _close() -> None:
            nonlocal fixture
            fixture = None

        return PreparedCall(
            run=_run,
            output=out,
            produce=_produce,
            close=_close,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _benchmark_call=benchmark_call,
    )
