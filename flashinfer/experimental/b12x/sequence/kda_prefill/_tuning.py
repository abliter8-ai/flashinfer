"""Configuration contract for chunked KDA prefill."""

from __future__ import annotations

from dataclasses import dataclass, field

from b12x.preparation._efficiency import (
    capture_autotune_effort,
    powers_of_two,
)

from b12x.preparation import Knob, ParameterBinding, ParameterSpace, TuningContract
from .._shared.delta_prefill.config import (
    PrefillConfig,
    sm120_prefill_geometry,
    validate_metadata_query,
)
from .._shared.delta_prefill.workspace import (
    BACKEND,
    CHUNK_TOKENS,
    K_SPLIT_CHOICES,
    STAGE_CHOICES,
    V_SPLIT_CHOICES,
    SM121_WINDOW_BYTES_BUDGET,
    WINDOW_BYTES_BUDGET,
    WORKSPACE_RECORD_BYTES,
    WorkspaceRecord,
    default_window_tiles,
    tiles_capacity,
    validate_shared_memory,
)


@dataclass(frozen=True, kw_only=True)
class KdaPrefillQuery:
    heads: int
    head_dim: int
    model_dtype: str
    state_dtype: str
    qk_l2norm: bool
    checkpoint_export: bool
    max_tokens: int
    max_seqs: int
    max_state_slots: int = 1
    null_state_index: int | None = None
    a_log_dtype: str = "float32"
    dt_bias_dtype: str = "float32"
    state_indices_dtype: str = "int32"
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def to_dict(self) -> dict[str, object]:
        return {
            "heads": int(self.heads),
            "head_dim": int(self.head_dim),
            "model_dtype": str(self.model_dtype),
            "state_dtype": str(self.state_dtype),
            "qk_l2norm": bool(self.qk_l2norm),
            "checkpoint_export": bool(self.checkpoint_export),
            "max_tokens": int(self.max_tokens),
            "max_seqs": int(self.max_seqs),
            "max_state_slots": self.max_state_slots,
            "null_state_index": self.null_state_index,
            "a_log_dtype": self.a_log_dtype,
            "dt_bias_dtype": self.dt_bias_dtype,
            "state_indices_dtype": self.state_indices_dtype,
            "autotune_effort": self.autotune_effort,
        }


class KdaPrefillConfig(PrefillConfig):
    """Launch configuration for lower-bounded KDA prefill."""


_SM121_SMALL_STATE_BYTES_MAX = 1 << 20
_SM121_SMALL_WINDOW_BYTES_BUDGET = 3 << 20
_SM121_L2_STATE_BYTES_MAX = 4 << 20
_SM121_LARGE_WINDOW_BYTES_BUDGET = 112 << 20
_SM121_MIN_TOKENS_PER_SEQ_MULTI_WAVE = 128
_SM121_MIN_TOKENS_PER_SEQ_UNDERFILL = 1024
_SM121_MIN_OVERLAP_WINDOWS = 8


def _device_sm_count(device) -> int | None:
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        return None
    return sm_count


def _window_bytes_budget(query: KdaPrefillQuery, device) -> int:
    if getattr(device, "compute_capability", None) == (12, 1):
        # Each sequence head holds a 128x128 FP32 recurrent state (64 KiB).
        # GB10 (SM121, 48 SMs, 24 MiB L2) spans three window-budget regimes:
        # 1. state <= 1 MiB (max_seqs * heads <= 16) with recurrence CTAs
        #    (2 * max_seqs * heads) occupying at most two-thirds of the SMs and
        #    a plan that already spans multiple windows under the 9 MiB budget:
        #    a 3 MiB per-window budget (~6 MiB double-buffered ring) shrinks
        #    pipeline fill/drain tails, overlaps prepare on the idle SMs, keeps
        #    both ring slots plus active inputs and state L2-resident, and cuts
        #    workspace scratch by ~3x without splitting single-window plans.
        # 2. state <= 4 MiB (max_seqs * heads <= 64): two 9 MiB pipeline windows
        #    fit alongside the recurrent state in L2 (total <= 22 MiB).
        # 3. state > 4 MiB (max_seqs * heads > 64): recurrent state spills L2
        #    across window boundaries; a 112 MiB window budget (~224 MiB
        #    double-buffered scratch max) amortizes state DRAM traffic across
        #    65-260 tiles on GB10's 273 GB/s LPDDR5X bus.
        state_bytes = query.max_seqs * query.heads * query.head_dim * query.head_dim * 4
        sm_count = _device_sm_count(device)
        if (
            state_bytes <= _SM121_SMALL_STATE_BYTES_MAX
            and sm_count is not None
            and 2 * query.max_seqs * query.heads <= (sm_count * 2) // 3
            and tiles_capacity(query.max_tokens, query.max_seqs)
            > default_window_tiles(
                query.heads,
                query.max_tokens,
                query.max_seqs,
                window_bytes_budget=SM121_WINDOW_BYTES_BUDGET,
            )
        ):
            return _SM121_SMALL_WINDOW_BYTES_BUDGET
        if state_bytes <= _SM121_L2_STATE_BYTES_MAX:
            return SM121_WINDOW_BYTES_BUDGET
        return _SM121_LARGE_WINDOW_BYTES_BUDGET
    return WINDOW_BYTES_BUDGET


def _sm121_prefill_geometry(
    query: KdaPrefillQuery,
    device,
    *,
    window_tiles: int,
    window_bytes_budget: int,
) -> tuple[int, int]:
    """Return ``(v_split, stages)`` for SM121 KDA prefill."""
    sm_count = _device_sm_count(device)
    if sm_count is None:
        return 64, 3

    seq_heads = query.max_seqs * query.heads
    state_bytes = seq_heads * query.head_dim * query.head_dim * 4
    if state_bytes > _SM121_L2_STATE_BYTES_MAX:
        # Above 4 MiB recurrent state, SM121 uses the 112 MiB window budget
        # where prepared tiles spill L2; stages=3 hides LPDDR5X latency.
        return 64, 3

    v64_ctas = 2 * seq_heads
    v32_ctas = 4 * seq_heads

    # KDA keeps a dedicated value staging buffer (reuse_value_buffer=False).
    # Against SM121's 99 KiB per-SM shared-memory budget:
    # - v_split=64, stages=3 (~50.6 KiB) fits 1 CTA/SM,
    # - v_split=64, stages=2 (~34.5 KiB) fits 2 CTAs/SM,
    # - v_split=32, stages=2 (~31.4 KiB) fits 3 CTAs/SM.
    if (
        v64_ctas > sm_count
        and v32_ctas <= 3 * sm_count
        and query.max_tokens >= _SM121_MIN_TOKENS_PER_SEQ_MULTI_WAVE * query.max_seqs
    ):
        # v_split=64 overflows one 1-CTA/SM wave and is load-imbalanced at
        # 2 CTAs/SM (up to 128 V-rows/SM); v_split=32, stages=2 packs all
        # 4*max_seqs*heads CTAs into one 3-CTA/SM wave (at most 96 V-rows/SM).
        return 32, 2

    if (
        v32_ctas > 3 * sm_count
        and query.max_tokens >= _SM121_MIN_TOKENS_PER_SEQ_MULTI_WAVE * query.max_seqs
    ):
        # v_split=32 exceeds one 3-CTA/SM wave; v_split=64, stages=2 doubles
        # residency to 2 CTAs/SM while <= 9 MiB windows stay L2-resident.
        return 64, 2

    if (
        v32_ctas <= sm_count
        and query.max_tokens >= _SM121_MIN_TOKENS_PER_SEQ_UNDERFILL * query.max_seqs
    ):
        # v_split=64 leaves at least half the SMs idle; v_split=32 doubles SM
        # utilization within one wave while preserving 3 pipeline stages.
        return 32, 3

    num_windows = -(-tiles_capacity(query.max_tokens, query.max_seqs) // window_tiles)
    if (
        window_bytes_budget == _SM121_SMALL_WINDOW_BYTES_BUDGET
        and v64_ctas > sm_count // 2
        and num_windows >= _SM121_MIN_OVERLAP_WINDOWS
    ):
        # In the 3 MiB multi-window regime when recurrence occupies more than
        # half of the SMs, stages=2 leaves SMEM headroom for side-stream
        # prepare CTAs to co-schedule alongside recurrence.
        return 64, 2

    return 64, 3


def _default_config(query: KdaPrefillQuery, device) -> KdaPrefillConfig:
    window_bytes_budget = _window_bytes_budget(query, device)
    window_tiles = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=window_bytes_budget,
    )
    compute_capability = getattr(device, "compute_capability", None)
    if compute_capability == (12, 0):
        v_split, stages = sm120_prefill_geometry(query, device, is_gdn=False)
    elif compute_capability == (12, 1):
        v_split, stages = _sm121_prefill_geometry(
            query,
            device,
            window_tiles=window_tiles,
            window_bytes_budget=window_bytes_budget,
        )
    else:
        v_split, stages = 64, 3
    return KdaPrefillConfig(
        backend=BACKEND,
        v_split=v_split,
        k_split=1,
        stages=stages,
        window_tiles=window_tiles,
    )


def _validate_query(query: KdaPrefillQuery, device) -> None:
    del device
    if not isinstance(query, KdaPrefillQuery):
        raise TypeError("query must be KdaPrefillQuery")
    validate_metadata_query(query)
    if query.head_dim != 128:
        raise ValueError(
            f"sequence.kda_prefill requires head_dim 128, got {query.head_dim}"
        )
    if query.model_dtype != "bfloat16" or query.state_dtype != "float32":
        raise ValueError(
            "sequence.kda_prefill requires bfloat16 activations and float32 "
            f"state, got {query.model_dtype}/{query.state_dtype}"
        )


def _validate_integer_fields(config: KdaPrefillConfig) -> None:
    for name in ("v_split", "k_split", "stages", "window_tiles"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")


def _validate_config(query: KdaPrefillQuery, config: KdaPrefillConfig, device) -> None:
    del query, device
    if config.backend != BACKEND:
        raise ValueError(f"unsupported sequence.kda_prefill backend {config.backend!r}")
    _validate_integer_fields(config)
    if config.v_split not in V_SPLIT_CHOICES:
        raise ValueError(
            f"unsupported sequence.kda_prefill v_split {config.v_split!r}; expected one of {V_SPLIT_CHOICES}"
        )
    if config.k_split not in K_SPLIT_CHOICES:
        raise ValueError(
            f"unsupported sequence.kda_prefill k_split {config.k_split!r}; expected one of {K_SPLIT_CHOICES}"
        )
    if config.stages not in STAGE_CHOICES:
        raise ValueError(
            f"unsupported sequence.kda_prefill stages {config.stages!r}; expected one of {STAGE_CHOICES}"
        )
    if 2 * config.v_split * config.k_split + 32 > 1024:
        raise ValueError(
            "sequence.kda_prefill v_split x k_split exceeds the thread limit"
        )
    if config.window_tiles < 1:
        raise ValueError("sequence.kda_prefill window_tiles must be a positive integer")
    validate_shared_memory(
        config.v_split,
        config.k_split,
        config.stages,
        config.window_tiles,
        reuse_value_buffer=False,
    )


def _tuning_parameters(query: KdaPrefillQuery, device):
    capacity = tiles_capacity(query.max_tokens, query.max_seqs)
    windows = powers_of_two(capacity) | {
        capacity,
        default_window_tiles(query.heads, query.max_tokens, query.max_seqs),
        default_window_tiles(
            query.heads,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=SM121_WINDOW_BYTES_BUDGET,
        ),
        default_window_tiles(
            query.heads,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=_window_bytes_budget(query, device),
        ),
    }
    return ParameterSpace.create(
        TUNING.knobs,
        values={"window_tiles": range(1, capacity + 1)},
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(lambda p: p["window_tiles"] in windows,),
    )


# The state slot count sizes the caller's pool; it does not change which
# configuration is fastest, so it stays out of the selection key.
_KEY_FIELDS = frozenset(KdaPrefillQuery.__dataclass_fields__) - {"max_state_slots"}


def _encode_query(query: KdaPrefillQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


TUNING = TuningContract(
    component_id="sequence.kda_prefill",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset(
        {"backend", "v_split", "k_split", "stages", "window_tiles"}
    ),
    encode_query=_encode_query,
    encode_config=KdaPrefillConfig.to_dict,
    decode_config=KdaPrefillConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="v_split", values=V_SPLIT_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="k_split", values=K_SPLIT_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="stages", values=STAGE_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="window_tiles", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=4,
    parameters=_tuning_parameters,
)

__all__ = [
    "BACKEND",
    "CHUNK_TOKENS",
    "K_SPLIT_CHOICES",
    "KdaPrefillConfig",
    "KdaPrefillQuery",
    "STAGE_CHOICES",
    "V_SPLIT_CHOICES",
    "WINDOW_BYTES_BUDGET",
    "WORKSPACE_RECORD_BYTES",
    "WorkspaceRecord",
    "default_window_tiles",
    "tiles_capacity",
    "TUNING",
]
