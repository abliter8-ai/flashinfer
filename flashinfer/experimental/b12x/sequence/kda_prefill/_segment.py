"""Planned distributed segment-parallel KDA prefill (summarize + finalize).

Each rank owns a contiguous segment of tokens (up to ``max_tokens``) for all
heads and executes:

1. ``segment_summarize``: runs prologue, prepare, transfer matrix ``A``
   (``summary_mode=2``, initial slot 1 = I -> final slot 2) and local state ``B``
   + tentative outputs + token-128 convergence probe (``summary_mode=4``,
   initial slot 0 = 0 -> final slot 3, probe slot ``2 + 3 * max_seqs``).
2. Caller exchanges ``(A_r, B_r)`` across ranks and computes each rank's
   incoming state ``S_in`` into slot ``2 + 2 * max_seqs`` (slot 4 for
   ``max_seqs == 1``).
3. ``segment_finalize``: reuses the prepared tiles already in ``scratch`` and
   runs ``summary_mode=5`` (initial slot 4 -> final slot 4), exiting early at
   token 128 when the state matches the tentative probe bit-for-bit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import threading

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.device_constants import allocate_constant, copy_to_device_constant
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    ParameterSpace,
    PersistentMemory,
    Plan,
    TuningContract,
    current_plan,
    current_prepared_state,
)
from b12x.preparation.types import (
    _owned_tensor_nbytes,
    plan_from_handle,
    require_prepared,
)
import math
from .._shared.delta_prefill.contract import materialize_layout

_LOG2E = 1.0 / math.log(2.0)
from .._shared.delta_prefill.workspace import (
    BACKEND,
    CHUNK_TOKENS,
    STAGE_CHOICES,
    WORKSPACE_RECORD_BYTES,
    validate_shared_memory,
)
from . import _impl
from ._ops import (
    _check_fake_scalars,
    _validate_fake_kda_operands,
    _validate_fake_plan,
)
from ._tuning import (
    _SM121_L2_STATE_BYTES_MAX,
    KdaPrefillConfig,
    KdaPrefillQuery,
    _validate_integer_fields,
    tiles_capacity,
)

__b12x_source_dependencies__ = (
    "b12x.sequence.kda_prefill._impl",
    "b12x.sequence.kda_prefill._tuning",
    "b12x.sequence._shared.delta_prefill._cute_kernels",
)

_SEGMENT_V_SPLIT_CHOICES = (16, 32, 64, 128)
_SEGMENT_WINDOW_CANDIDATES = (32, 40, 64)
_SM121_L2_CAPACITY_BYTES = 24 << 20
_PARAMETER_FIELDS = frozenset(("a_log_dtype", "dt_bias_dtype", "state_indices_dtype"))

_SEGMENT_INPUTS = (
    "q",
    "k",
    "v",
    "raw_g",
    "raw_beta",
    "A_log",
    "dt_bias",
    "cu_seqlens",
    "checkpoint_state_indices",
    "checkpoint_offsets",
    "num_seqs",
    "num_tokens",
)


def _base_segment_window(query: KdaPrefillQuery) -> int:
    total = tiles_capacity(query.max_tokens, query.max_seqs)
    return min(total, max(int(query.max_seqs), 32))


def _default_segment_window(query: KdaPrefillQuery, device) -> int:
    total = tiles_capacity(query.max_tokens, query.max_seqs)
    base_window = _base_segment_window(query)
    if device is not None and device.compute_capability == (12, 1):
        # Segment prefill allocates a linear workspace across all tiles so
        # segment_finalize can reuse prepared records, so widening window_tiles
        # to the full segment adds no scratch memory. On SM121 (24 MiB L2),
        # once either the FP32 recurrent state exceeds 4 MiB or one 32-tile
        # window already exceeds 24 MiB L2, multi-window streaming cannot keep
        # prepared tiles and state L2-resident and adds cross-window state
        # traffic plus side-stream event overhead.
        state_bytes = query.max_seqs * query.heads * query.head_dim * query.head_dim * 4
        base_window_bytes = base_window * query.heads * WORKSPACE_RECORD_BYTES
        if (
            state_bytes > _SM121_L2_STATE_BYTES_MAX
            or base_window_bytes > _SM121_L2_CAPACITY_BYTES
        ):
            return total
    return base_window


def _segment_default_v_split(device) -> int:
    if device is not None and device.compute_capability == (12, 1):
        # With stages=2 and a dedicated value staging buffer
        # (reuse_value_buffer=False), v_split=32 fits 3 CTAs/SM in SM121 99 KiB
        # shared memory and launches 4*max_seqs*heads CTAs instead of
        # 2*max_seqs*heads (2 CTAs/SM at v_split=64).
        return 32
    return 64


def _segment_default_config(query: KdaPrefillQuery, device) -> KdaPrefillConfig:
    return KdaPrefillConfig(
        backend=BACKEND,
        v_split=_segment_default_v_split(device),
        k_split=1,
        stages=2,
        window_tiles=_default_segment_window(query, device),
    )


def _segment_validate_query(query: KdaPrefillQuery, device) -> None:
    from ._tuning import _validate_query

    _validate_query(query, device)
    if query.null_state_index != 0:
        raise ValueError("KDA segment prefill requires null_state_index == 0")
    min_slots = 2 + 4 * query.max_seqs
    if query.max_state_slots < min_slots:
        raise ValueError(
            f"KDA segment prefill requires at least {min_slots} pool slots, got {query.max_state_slots}"
        )


def _segment_validate_config(
    query: KdaPrefillQuery, config: KdaPrefillConfig, device
) -> None:
    del device
    if config.backend != BACKEND:
        raise ValueError(f"unsupported KDA segment backend {config.backend!r}")
    _validate_integer_fields(config)
    if config.v_split not in _SEGMENT_V_SPLIT_CHOICES:
        raise ValueError(
            f"unsupported KDA segment v_split {config.v_split!r}; expected {_SEGMENT_V_SPLIT_CHOICES}"
        )
    if config.k_split != 1:
        raise ValueError("KDA segment prefill requires k_split == 1")
    if config.stages not in STAGE_CHOICES:
        raise ValueError(f"unsupported KDA segment stages {config.stages!r}")
    full_window = tiles_capacity(query.max_tokens, query.max_seqs)
    if config.window_tiles < query.max_seqs or config.window_tiles > full_window:
        raise ValueError(
            f"KDA segment prefill requires window_tiles in {query.max_seqs}..{full_window}, "
            f"got {config.window_tiles}"
        )
    max_seq_tiles = -(-query.max_tokens // CHUNK_TOKENS)
    validate_shared_memory(
        config.v_split,
        config.k_split,
        config.stages,
        full_window,
        max_sequence_tiles=max_seq_tiles,
        summary_mode=5,
        reuse_value_buffer=False,
    )


def _segment_tuning_parameters(query: KdaPrefillQuery, device):
    full_window = tiles_capacity(query.max_tokens, query.max_seqs)
    min_window = int(query.max_seqs)
    base_window = _base_segment_window(query)
    default_window = _default_segment_window(query, device)
    windows = tuple(
        dict.fromkeys(
            [default_window, base_window]
            + [w for w in _SEGMENT_WINDOW_CANDIDATES if min_window <= w <= full_window]
            + [full_window]
        )
    )
    return ParameterSpace.create(
        SEGMENT_TUNING.knobs,
        values={"window_tiles": windows},
        autotune_effort=query.autotune_effort,
    )


_KEY_FIELDS = frozenset(KdaPrefillQuery.__dataclass_fields__) - {"max_state_slots"}


def _encode_query(query: KdaPrefillQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


SEGMENT_TUNING = TuningContract(
    component_id="sequence.kda_prefill.segment",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset(
        {"backend", "v_split", "k_split", "stages", "window_tiles"}
    ),
    encode_query=_encode_query,
    encode_config=KdaPrefillConfig.to_dict,
    decode_config=KdaPrefillConfig.from_config,
    validate_query=_segment_validate_query,
    validate_config=_segment_validate_config,
    default_config=_segment_default_config,
    knobs=(
        Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(
            name="v_split",
            values=_SEGMENT_V_SPLIT_CHOICES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="k_split", values=(1,), binding=ParameterBinding.COMPILE),
        Knob(name="stages", values=STAGE_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="window_tiles", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=2,
    parameters=_segment_tuning_parameters,
)


def _materialize_segment_layout(
    caps: _impl.Caps, config: KdaPrefillConfig
) -> _impl._Layout:
    max_seq_tiles = -(-caps.max_tokens // CHUNK_TOKENS)
    return materialize_layout(
        caps,
        layout_type=_impl._Layout,
        v_split=config.v_split,
        k_split=1,
        stages=config.stages,
        window_tiles=int(config.window_tiles),
        workspace_windows=1,
        max_sequence_tiles=max_seq_tiles,
        linear_workspace=True,
    )


def _full_segment_layout(layout: _impl._Layout) -> _impl._Layout:
    """View the same linear scratch offsets as a single full-segment window."""
    if layout.max_windows == 1:
        return layout
    return replace(layout, window_tiles=layout.caps.tiles_capacity, max_windows=1)


@program_cache(scope="preparation")
def compile_segment(
    query_dict: Mapping[str, object],
    config_dict: Mapping[str, object],
    device_ordinal: int,
) -> tuple:
    from .._shared.delta_prefill._cute_kernels import (
        _compile_prepare,
        _compile_prologue,
        _compile_recurrence,
    )
    from .._shared.delta_prefill.preparation import _metadata_binding

    query = KdaPrefillQuery(**dict(query_dict))
    config = KdaPrefillConfig.from_config(FrozenMapping(config_dict))
    caps = _impl.Caps(
        device=torch.device("cuda", device_ordinal),
        max_tokens=query.max_tokens,
        max_seqs=query.max_seqs,
        max_state_slots=max(query.max_state_slots, 2 + 4 * query.max_seqs),
        heads=query.heads,
        head_dim=query.head_dim,
        model_dtype=getattr(torch, query.model_dtype),
        state_dtype=getattr(torch, query.state_dtype),
        qk_l2norm=query.qk_l2norm,
        checkpoint_export=query.checkpoint_export,
        null_state_index=query.null_state_index,
        chunk_tokens=CHUNK_TOKENS,
    )
    layout = _materialize_segment_layout(caps, config)
    full_layout = _full_segment_layout(layout)
    meta = _metadata_binding(layout, query)
    meta_full = _metadata_binding(full_layout, query)
    return (
        _compile_prologue(meta)[1],
        _compile_prepare(meta)[1],
        _compile_recurrence(meta_full, 2)[1],
        _compile_recurrence(meta, 4)[1],
        _compile_recurrence(meta_full, 5)[1],
    )


@dataclass(frozen=True)
class _SegmentState:
    query: KdaPrefillQuery
    layout: _impl._Layout
    full_layout: _impl._Layout
    programs: tuple
    resources: object | None
    submit_lock: threading.Lock
    parameter_dtypes: tuple
    zero_indices: torch.Tensor
    identity_indices: torch.Tensor
    transfer_indices: torch.Tensor
    local_indices: torch.Tensor
    output_indices: torch.Tensor
    no_checkpoint_indices: torch.Tensor
    no_checkpoint_offsets: torch.Tensor

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _make_binding(
        self,
        *,
        layout,
        plan,
        scratch,
        pool,
        output,
        initial_state_indices,
        final_state_indices,
        checkpoint_state_indices,
        checkpoint_offsets,
        **inputs,
    ):
        binding = _impl._bind(
            layout,
            _plan=plan,
            scratch=scratch,
            recurrent_state=pool,
            output=output,
            initial_state_indices=initial_state_indices,
            final_state_indices=final_state_indices,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_offsets=checkpoint_offsets,
            **inputs,
        )
        actual = (
            binding.A_log.dtype,
            binding.dt_bias.dtype,
            binding.initial_state_indices.dtype,
        )
        if actual != self.parameter_dtypes:
            raise ValueError(
                "KDA segment parameter/index dtypes differ from preparation"
            )
        return binding

    def summarize(
        self,
        *,
        plan,
        inputs: dict[str, torch.Tensor],
        scratch: torch.Tensor,
        pool: torch.Tensor,
        output: torch.Tensor,
        lower_bound: float,
        scale: float | None,
        eps: float,
    ) -> None:
        lower_bound_v, scale_v, eps_v = _impl._check_run_scalars(
            lower_bound, scale, eps
        )
        prologue, prepare, transfer_prog, local_prog, _ = self.programs
        ckpt_idx = inputs["checkpoint_state_indices"]
        ckpt_off = inputs["checkpoint_offsets"]
        base = {
            k: v
            for k, v in inputs.items()
            if k not in ("checkpoint_state_indices", "checkpoint_offsets")
        }
        seq_capacity = min(
            max(int(inputs["cu_seqlens"].numel()) - 1, 0),
            self.layout.caps.max_seqs,
        )
        transfer_binding = self._make_binding(
            layout=self.full_layout,
            plan=plan,
            scratch=scratch,
            pool=pool,
            output=output,
            initial_state_indices=self.identity_indices[:seq_capacity],
            final_state_indices=self.transfer_indices[:seq_capacity],
            checkpoint_state_indices=self.no_checkpoint_indices[:seq_capacity],
            checkpoint_offsets=self.no_checkpoint_offsets[:seq_capacity],
            **base,
        )
        local_binding = self._make_binding(
            layout=self.layout,
            plan=plan,
            scratch=scratch,
            pool=pool,
            output=output,
            initial_state_indices=self.zero_indices[:seq_capacity],
            final_state_indices=self.local_indices[:seq_capacity],
            checkpoint_state_indices=ckpt_idx,
            checkpoint_offsets=ckpt_off,
            **base,
        )
        gate_scale = lower_bound_v * _LOG2E
        launched = self.layout.max_windows
        device = output.device
        if launched == 1:
            with torch.cuda.device(device):
                prologue(local_binding)
                prepare(local_binding, scale_v, gate_scale, eps_v, 0)
                transfer_prog(transfer_binding, 0)
                local_prog(local_binding, 0)
            return
        assert self.resources is not None
        with self.submit_lock, torch.cuda.device(device):
            main = torch.cuda.current_stream(device)
            side = self.resources.stream
            events = self.resources.events
            fork = events[2 * launched]
            prologue(local_binding)
            fork.record(main)
            side.wait_event(fork)
            for window in range(launched):
                with torch.cuda.stream(side):
                    if window >= 2:
                        side.wait_event(events[launched + window - 2])
                    prepare(local_binding, scale_v, gate_scale, eps_v, window)
                    events[window].record(side)
                main.wait_event(events[window])
                local_prog(local_binding, window)
                events[launched + window].record(main)
            main.wait_event(events[launched - 1])
            transfer_prog(transfer_binding, 0)

    def finalize(
        self,
        *,
        plan,
        inputs: dict[str, torch.Tensor],
        scratch: torch.Tensor,
        pool: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        _, _, _, _, correct_prog = self.programs
        ckpt_idx = inputs["checkpoint_state_indices"]
        ckpt_off = inputs["checkpoint_offsets"]
        base = {
            k: v
            for k, v in inputs.items()
            if k not in ("checkpoint_state_indices", "checkpoint_offsets")
        }
        seq_capacity = min(
            max(int(inputs["cu_seqlens"].numel()) - 1, 0),
            self.layout.caps.max_seqs,
        )
        output_binding = self._make_binding(
            layout=self.full_layout,
            plan=plan,
            scratch=scratch,
            pool=pool,
            output=output,
            initial_state_indices=self.output_indices[:seq_capacity],
            final_state_indices=self.output_indices[:seq_capacity],
            checkpoint_state_indices=ckpt_idx,
            checkpoint_offsets=ckpt_off,
            **base,
        )
        with torch.cuda.device(output.device):
            correct_prog(output_binding, 0)


def segment_plan(
    caps: _impl.Caps,
    *,
    invocation: Mapping[str, object],
    override: KdaPrefillConfig | None = None,
) -> Plan:
    """Declare a planned distributed segment-parallel KDA recurrence."""
    if not isinstance(caps, _impl.Caps):
        raise TypeError("caps must be kda_prefill.Caps")
    if caps.null_state_index != 0:
        raise ValueError("KDA segment prefill requires null_state_index == 0")
    min_slots = 2 + 4 * caps.max_seqs
    if caps.max_state_slots < min_slots:
        raise ValueError(f"KDA segment prefill requires max_state_slots >= {min_slots}")
    inv = FrozenMapping(invocation)
    if set(inv) - _PARAMETER_FIELDS:
        raise ValueError("unknown delta-prefill invocation metadata")
    query = _impl._query(caps, inv)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.sequence.kda_prefill._segment:compile_segment",
                FrozenMapping(replace(query, autotune_effort="default").to_dict()),
                FrozenMapping(SEGMENT_TUNING.encode_config(config)),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        layout = _materialize_segment_layout(caps, config)
        idx_dtype = getattr(torch, query.state_indices_dtype)
        m = caps.max_seqs
        required = m * (6 * idx_dtype.itemsize + torch.int32.itemsize)
        state = current_prepared_state()
        resident = (
            _owned_tensor_nbytes(
                (
                    state.zero_indices,
                    state.identity_indices,
                    state.transfer_indices,
                    state.local_indices,
                    state.output_indices,
                    state.no_checkpoint_indices,
                    state.no_checkpoint_offsets,
                )
            )
            if isinstance(state, _SegmentState)
            else 0
        )
        return MemoryRequirements(
            scratch=layout.scratch_specs(),
            persistent=(
                PersistentMemory(
                    (current_plan(), "kda-segment-indices"), required, resident
                ),
            ),
        )

    def materialize(selection, device):
        from .._shared.delta_prefill._cute_kernels import _SideResources

        ordinal = getattr(device, "ordinal", None)
        if ordinal is None:
            raise RuntimeError("KDA segment prefill requires a CUDA device")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError(f"invalid KDA segment CUDA ordinal {ordinal!r}")
        if caps.device.index is not None and ordinal != caps.device.index:
            raise ValueError(
                f"KDA segment CUDA ordinal {ordinal} does not match plan device {caps.device}"
            )
        cuda_device = torch.device("cuda", ordinal)

        layout = _materialize_segment_layout(caps, selection.config)
        full_layout = _full_segment_layout(layout)
        idx_dtype = getattr(torch, query.state_indices_dtype)
        m = caps.max_seqs
        arange = torch.arange(m, dtype=idx_dtype, device="cpu")
        with torch.cuda.device(cuda_device):
            programs = compile_segment(
                FrozenMapping(replace(query, autotune_effort="default").to_dict()),
                FrozenMapping(SEGMENT_TUNING.encode_config(selection.config)),
                ordinal,
            )
            load_programs(programs)
            if layout.max_windows > 1:
                needed = 2 * int(layout.max_windows) + 1
                needed_out = int(layout.max_windows)
                current = torch.cuda.current_stream(cuda_device)
                events = []
                for _ in range(needed):
                    event = torch.cuda.Event()
                    event.record(current)
                    events.append(event)
                out_events = []
                for _ in range(needed_out):
                    event = torch.cuda.Event()
                    event.record(current)
                    out_events.append(event)
                resources = _SideResources(
                    stream=torch.cuda.Stream(device=cuda_device),
                    events=events,
                    out_stream=torch.cuda.Stream(device=cuda_device),
                    out_events=out_events,
                )
            else:
                resources = None
            zero_indices = allocate_constant(
                (m,), dtype=idx_dtype, device=cuda_device
            ).zero_()
            identity_indices = allocate_constant(
                (m,), dtype=idx_dtype, device=cuda_device
            ).fill_(1)
            transfer_indices = copy_to_device_constant(
                (2 + arange).to(idx_dtype), cuda_device
            )
            local_indices = copy_to_device_constant(
                (2 + m + arange).to(idx_dtype), cuda_device
            )
            output_indices = copy_to_device_constant(
                (2 + 2 * m + arange).to(idx_dtype), cuda_device
            )
            no_checkpoint_indices = allocate_constant(
                (m,), dtype=idx_dtype, device=cuda_device
            ).zero_()
            no_checkpoint_offsets = allocate_constant(
                (m,), dtype=torch.int32, device=cuda_device
            ).zero_()
        return _SegmentState(
            query=query,
            layout=layout,
            full_layout=full_layout,
            programs=programs,
            resources=resources,
            submit_lock=threading.Lock(),
            parameter_dtypes=(
                getattr(torch, query.a_log_dtype),
                getattr(torch, query.dt_bias_dtype),
                idx_dtype,
            ),
            zero_indices=zero_indices,
            identity_indices=identity_indices,
            transfer_indices=transfer_indices,
            local_indices=local_indices,
            output_indices=output_indices,
            no_checkpoint_indices=no_checkpoint_indices,
            no_checkpoint_offsets=no_checkpoint_offsets,
        )

    return Plan(
        contract=SEGMENT_TUNING,
        query=query,
        invocation=inv,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


@torch.library.custom_op(
    "b12x::kda_segment_summarize",
    mutates_args=("scratch", "pool", "output"),
)
def _segment_summarize_op(
    inputs: list[torch.Tensor],
    scratch: torch.Tensor,
    pool: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    lower_bound: float,
    scale: float | None,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.kda_prefill.segment", output.device)
    state.summarize(
        plan=plan,
        inputs=dict(zip(_SEGMENT_INPUTS, inputs, strict=True)),
        scratch=scratch,
        pool=pool,
        output=output,
        lower_bound=lower_bound,
        scale=scale,
        eps=eps,
    )


@_segment_summarize_op.register_fake
def _fake_segment_summarize(
    inputs, scratch, pool, output, plan_handle, lower_bound, scale, eps
):
    _check_fake_scalars(lower_bound, scale, eps)
    plan = _validate_fake_plan(
        plan_handle, expected_component="sequence.kda_prefill.segment"
    )
    _validate_fake_kda_operands(
        plan,
        input_names=_SEGMENT_INPUTS,
        inputs=inputs,
        scratch=scratch,
        recurrent_state=pool,
        output=output,
        state_name="pool",
        require_state_indices=False,
    )
    return None


@torch.library.custom_op(
    "b12x::kda_segment_finalize",
    mutates_args=("scratch", "pool", "output"),
)
def _segment_finalize_op(
    inputs: list[torch.Tensor],
    scratch: torch.Tensor,
    pool: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.kda_prefill.segment", output.device)
    state.finalize(
        plan=plan,
        inputs=dict(zip(_SEGMENT_INPUTS, inputs, strict=True)),
        scratch=scratch,
        pool=pool,
        output=output,
    )


@_segment_finalize_op.register_fake
def _fake_segment_finalize(inputs, scratch, pool, output, plan_handle):
    plan = _validate_fake_plan(
        plan_handle, expected_component="sequence.kda_prefill.segment"
    )
    _validate_fake_kda_operands(
        plan,
        input_names=_SEGMENT_INPUTS,
        inputs=inputs,
        scratch=scratch,
        recurrent_state=pool,
        output=output,
        state_name="pool",
        require_state_indices=False,
    )
    return None


def segment_summarize(
    plan: Plan,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    scratch: torch.Tensor,
    pool: torch.Tensor,
    output: torch.Tensor,
    lower_bound: float,
    scale: float | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run segment-parallel prologue, prepare, transfer (A), and local (B) passes.

    Caller-owned ``pool`` reserves ``2 + 4 * max_seqs`` slots: slot ``0`` is the
    null/zero slot, slot ``1`` must be initialized by the caller to per-head
    identity matrices (used as the transfer-matrix initial state), slots
    ``2..2 + max_seqs - 1`` receive transfer matrices ``A``, slots
    ``2 + max_seqs..2 + 2 * max_seqs - 1`` receive local summaries ``B``, slots
    ``2 + 2 * max_seqs..2 + 3 * max_seqs - 1`` hold incoming states ``S_in`` for
    :func:`segment_finalize`, and slots ``2 + 3 * max_seqs..2 + 4 * max_seqs - 1``
    hold convergence probes. Live sequence capacity ``cu_seqlens.numel() - 1`` may
    be any integer in ``1..caps.max_seqs``.
    """
    if not isinstance(plan, Plan):
        raise TypeError("plan must be a Plan")
    _impl._reject_bool_scalars(lower_bound, scale, eps)
    _segment_summarize_op(
        [
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            cu_seqlens,
            checkpoint_state_indices,
            checkpoint_offsets,
            num_seqs,
            num_tokens,
        ],
        scratch,
        pool,
        output,
        plan.handle,
        lower_bound,
        scale,
        eps,
    )
    return output


def segment_finalize(
    plan: Plan,
    *,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    scratch: torch.Tensor,
    pool: torch.Tensor,
    output: torch.Tensor,
    q: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run segment-parallel finalize pass using prepared ``scratch`` and ``pool``.

    Expects incoming states ``S_in`` in ``pool`` slots
    ``2 + 2 * max_seqs + seq`` for each live sequence ``0..seq_capacity - 1``
    where ``seq_capacity = cu_seqlens.numel() - 1`` is in ``1..caps.max_seqs``.
    When ``q`` or ``k`` is omitted, ``v`` is passed as a read-only placeholder.
    """
    if not isinstance(plan, Plan):
        raise TypeError("plan must be a Plan")
    q_buf = v if q is None else q
    k_buf = v if k is None else k
    _segment_finalize_op(
        [
            q_buf,
            k_buf,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            cu_seqlens,
            checkpoint_state_indices,
            checkpoint_offsets,
            num_seqs,
            num_tokens,
        ],
        scratch,
        pool,
        output,
        plan.handle,
    )
    return output


__all__ = [
    "SEGMENT_TUNING",
    "segment_finalize",
    "segment_plan",
    "segment_summarize",
]
