"""Metadata-only compilation and retained Mamba scan launches."""

from dataclasses import dataclass, replace

import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._tuning import CHUNK_TOKENS, MambaQuery, TUNING


def _compile_query_payload(query: MambaQuery) -> FrozenMapping:
    payload = TUNING.encode_query(query)
    payload.pop("autotune_effort", None)
    return FrozenMapping(payload)


@dataclass(frozen=True)
class _State:
    query: MambaQuery
    device: torch.device
    program: object

    @property
    def required_workspace(self):
        from ._chunked import workspace_elements

        return (
            workspace_elements(self.query) * 4
            if self.query.max_tokens >= CHUNK_TOKENS
            else 0
        )

    def run(
        self,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        state,
        cu_seqlens,
        initial_state_indices,
        final_state_indices,
        state_is_fresh,
        num_seqs,
        num_tokens,
        *,
        out,
        workspace=None,
    ):
        from .api import query_from_call, _overlap, _validate_aliases
        from ._kernel import launch

        tensors = (
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            state,
            cu_seqlens,
            initial_state_indices,
            final_state_indices,
            state_is_fresh,
            num_seqs,
            num_tokens,
        )
        query = query_from_call(*tensors, out=out, dt_softplus=self.query.dt_softplus)
        if (
            replace(query, autotune_effort=self.query.autotune_effort) != self.query
            or x.device != self.device
        ):
            raise ValueError(
                "Mamba operands must preserve the prepared capacities, dtypes, and strides"
            )
        operands = (*tensors, out)
        _validate_aliases(operands)
        if self.required_workspace:
            if (
                workspace is None
                or workspace.device != self.device
                or workspace.dtype != torch.uint8
                or not workspace.is_contiguous()
                or workspace.numel() < self.required_workspace
                or workspace.data_ptr() % 4
            ):
                raise ValueError(
                    f"Mamba requires {self.required_workspace} bytes of aligned caller-owned CUDA scratch"
                )
            if any(_overlap(workspace, t) for t in operands):
                raise ValueError("Mamba scratch must not alias operands")
            operands = (*operands, workspace)
        launch(self.program, query, operands)
        return out


def _mamba_pdl_context_key(payload, config_payload, ordinal):
    del payload, config_payload
    return sm120_consumer_pdl_enabled(
        ordinal, env_var="B12X_MAMBA_SSD_PDL", default=True
    )


@program_cache(scope="preparation", context_key=_mamba_pdl_context_key)
def compile_pipeline(payload, config_payload, ordinal):
    from ._kernel import compile_scan
    from ._chunked import compile_chunked

    compile_payload = {
        key: value for key, value in dict(payload).items() if key != "autotune_effort"
    }
    query = MambaQuery(**compile_payload, autotune_effort="default")
    geometry = tuple(sorted(compile_payload.items()))
    program = (
        compile_chunked(geometry, tuple(sorted(config_payload.items())), ordinal)
        if query.max_tokens >= CHUNK_TOKENS
        else compile_scan(geometry, ordinal)
    )
    return attach_programs(
        _State(query, torch.device("cuda", ordinal), program), program.raw
    )


def plan(query: MambaQuery, *, device, invocation=FrozenMapping(), override=None):
    """Declare a scan; PreparationSession owns compilation and warmup."""
    if invocation:
        raise ValueError("Mamba invocation is fully described by MambaQuery")

    def jobs(config, detected):
        del detected
        return (
            CompileJob.create(
                "b12x.sequence.mamba_ssd._preparation:compile_pipeline",
                _compile_query_payload(query),
                FrozenMapping(TUNING.encode_config(config)),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        state = compile_pipeline(
            _compile_query_payload(query),
            FrozenMapping(TUNING.encode_config(selection.config)),
            detected.ordinal,
        )
        load_programs(state)
        return state

    def memory(config, detected):
        del config
        from ._chunked import workspace_elements

        return MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="workspace",
                    shape=(workspace_elements(query) * 4,),
                    dtype=torch.uint8,
                    device=torch.device("cuda", detected.ordinal),
                ),
            )
            if query.max_tokens >= CHUNK_TOKENS
            else ()
        )

    return Plan(
        contract=TUNING,
        query=query,
        override=override,
        _device=device,
        shared=True,
        _compile_jobs=jobs,
        _memory_requirements=memory,
        _materialize=materialize,
    )
