"""Workspace layout, SMEM budgeting, and tuning contract for GDP prefill."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    TuningContract,
)

from .._shared.delta_prefill.workspace import (
    SM12X_SHARED_MEMORY_LIMIT,
    tiles_capacity,
)

BACKEND = "cutedsl"
KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 64
CHUNK_TOKENS = 16
MAX_HOUSEHOLDER = 4
V_SPLIT_CHOICES = (16, 32, 64)
STAGE_CHOICES = (2, 3, 4)

# Single-window L2 workspace budget: 72 MiB covers 2048 tokens at 24 heads
# (128 tiles x 24 heads x 21.25 KiB = 63.75 MiB) in one window on SM120's
# 96 MiB L2; 8 MiB keeps prepared records resident inside SM121's 24 MiB L2
# alongside streaming Q/K/V/output and FP32 recurrent state.
SM120_WINDOW_BYTES_BUDGET = 72 << 20
SM121_WINDOW_BYTES_BUDGET = 8 << 20


def _align(value: int, multiple: int) -> int:
    return -(-int(value) // int(multiple)) * int(multiple)


@dataclass(frozen=True)
class RecordLayout:
    """Byte offsets of one prepared ``(tile, head)`` record for ``num_householder``."""

    num_householder: int
    tri_blocks: int
    q_hat: int
    k_hat: int
    inv: int
    mqk: int
    beta: int
    lam_sub: int
    lam_r_sub: int
    lam_tok: int
    lambda_c: int
    head_bytes: int
    record_bytes: int

    @classmethod
    def for_householder(cls, num_householder: int) -> "RecordLayout":
        h = int(num_householder)
        if not 1 <= h <= MAX_HOUSEHOLDER:
            raise ValueError(
                f"num_householder must be in 1..{MAX_HOUSEHOLDER}, got {h}"
            )
        tri = h * (h + 1) // 2
        q_hat = 0
        k_hat = q_hat + 4096
        inv = k_hat + 4096 * h
        mqk = inv + 512 * tri
        beta = mqk + 512 * h
        lam_sub = beta + 64 * h
        lam_r_sub = lam_sub + 64 * h
        lam_tok = lam_r_sub + 64 * h
        lambda_c = lam_tok + 64
        head_bytes = _align(lambda_c + 4, 128)
        return cls(
            num_householder=h,
            tri_blocks=tri,
            q_hat=q_hat,
            k_hat=k_hat,
            inv=inv,
            mqk=mqk,
            beta=beta,
            lam_sub=lam_sub,
            lam_r_sub=lam_r_sub,
            lam_tok=lam_tok,
            lambda_c=lambda_c,
            head_bytes=head_bytes,
            record_bytes=head_bytes,
        )

    def stage_bytes(self, v_split: int) -> int:
        v_bytes = self.num_householder * 32 * int(v_split)
        return _align(self.head_bytes + v_bytes, 128)


def recurrence_shared_bytes(
    num_householder: int,
    v_split: int,
    stages: int,
    window_tiles: int,
) -> int:
    """Shared-memory footprint of the GDP prefill recurrence CTA."""
    rec = RecordLayout.for_householder(num_householder)
    cursor = _align(4 * (int(window_tiles) + 1), 128)
    cursor += int(stages) * rec.stage_bytes(v_split)
    cursor = _align(cursor, 8) + 16 * int(stages)
    return cursor


def validate_shared_memory(
    num_householder: int,
    v_split: int,
    stages: int,
    window_tiles: int,
) -> None:
    required = recurrence_shared_bytes(num_householder, v_split, stages, window_tiles)
    if required > SM12X_SHARED_MEMORY_LIMIT:
        raise ValueError(
            f"GDP prefill recurrence requires {required} shared-memory bytes; "
            f"SM12x permits {SM12X_SHARED_MEMORY_LIMIT}"
        )


def default_window_tiles(
    heads: int,
    num_householder: int,
    max_tokens: int,
    max_seqs: int,
    *,
    window_bytes_budget: int = SM120_WINDOW_BYTES_BUDGET,
) -> int:
    rec = RecordLayout.for_householder(num_householder)
    per_tile = int(heads) * rec.record_bytes
    cap = tiles_capacity(max_tokens, max_seqs)
    return max(1, min(cap, int(window_bytes_budget) // per_tile))


@dataclass(frozen=True, kw_only=True)
class GdpPrefillQuery:
    heads: int
    num_householder: int
    max_tokens: int
    max_seqs: int
    max_state_slots: int = 1
    qk_l2norm: bool = True
    fused_gate: bool = True
    checkpoint_export: bool = False
    null_state_index: int | None = None
    a_dtype: str = "bfloat16"
    b_dtype: str = "bfloat16"
    a_log_dtype: str = "float32"
    dt_bias_dtype: str = "float32"
    state_indices_dtype: str = "int32"

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, kw_only=True)
class GdpPrefillConfig:
    backend: str = BACKEND
    v_split: int = 16
    stages: int = 2
    window_tiles: int = 128

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "GdpPrefillConfig":
        expected = {"backend", "v_split", "stages", "window_tiles"}
        if set(payload) != expected:
            raise ValueError(
                "GDP prefill configs require exactly backend, v_split, stages, window_tiles"
            )
        backend = payload["backend"]
        if not isinstance(backend, str):
            raise TypeError("GDP prefill backend must be a string")
        values = {}
        for name in ("v_split", "stages", "window_tiles"):
            val = payload[name]
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"GDP prefill {name} must be an integer")
            values[name] = int(val)
        return cls(backend=backend, **values)

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "v_split": int(self.v_split),
            "stages": int(self.stages),
            "window_tiles": int(self.window_tiles),
        }


def _default_config(
    query: GdpPrefillQuery,
    device: DeviceIdentity | None,
) -> GdpPrefillConfig:
    budget = (
        SM121_WINDOW_BYTES_BUDGET
        if device is not None and device.compute_capability == (12, 1)
        else SM120_WINDOW_BYTES_BUDGET
    )
    window_tiles = default_window_tiles(
        query.heads,
        query.num_householder,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=budget,
    )
    sm_count = getattr(device, "sm_count", 0) or 0
    is_sm120 = device is not None and getattr(device, "compute_capability", None) == (
        12,
        0,
    )
    # V = 64 on SM120: use v_split=16 (4 CTAs/head) when the 4-way split fits in
    # one SM wave, doubling low-batch SM utilization while keeping H=3 recurrence
    # SMEM below 48 KiB (2 CTAs/SM). Larger grids and non-SM120 devices keep
    # v_split=32 to limit duplicate prepared-tile L2/DRAM traffic.
    v_split = (
        16
        if is_sm120
        and sm_count > 0
        and query.max_seqs * query.heads * (VALUE_HEAD_DIM // 16) <= sm_count
        else 32
    )
    stages = 2
    return GdpPrefillConfig(
        backend=BACKEND,
        v_split=v_split,
        stages=stages,
        window_tiles=window_tiles,
    )


def _validate_query(query: GdpPrefillQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, GdpPrefillQuery):
        raise TypeError("query must be GdpPrefillQuery")
    for name in (
        "heads",
        "num_householder",
        "max_tokens",
        "max_seqs",
        "max_state_slots",
    ):
        val = getattr(query, name)
        if type(val) is not int or val <= 0:
            raise ValueError(f"GDP prefill {name} must be a positive integer")
    if query.num_householder > MAX_HOUSEHOLDER:
        raise ValueError(
            f"GDP prefill supports num_householder in 1..{MAX_HOUSEHOLDER}, got {query.num_householder}"
        )
    if query.max_seqs > 4096:
        raise ValueError("GDP prefill max_seqs must be at most 4096")
    for flag in ("qk_l2norm", "fused_gate", "checkpoint_export"):
        if type(getattr(query, flag)) is not bool:
            raise TypeError(f"GDP prefill {flag} must be boolean")
    if query.fused_gate:
        for name in ("a_dtype", "b_dtype", "a_log_dtype", "dt_bias_dtype"):
            if getattr(query, name) not in ("bfloat16", "float32"):
                raise ValueError(f"GDP prefill {name} must be bfloat16 or float32")
    else:
        for name in ("a_dtype", "b_dtype"):
            if getattr(query, name) != "float32":
                raise ValueError(
                    f"GDP prefill with fused_gate=False requires float32 {name}"
                )
    if query.state_indices_dtype not in ("int32", "int64"):
        raise ValueError("GDP prefill state_indices_dtype must be int32 or int64")
    if query.null_state_index is not None and (
        type(query.null_state_index) is not int
        or not -(1 << 63) <= query.null_state_index < (1 << 63)
    ):
        raise ValueError("GDP prefill null_state_index must fit signed int64")


def _validate_config(
    query: GdpPrefillQuery,
    config: GdpPrefillConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, GdpPrefillConfig):
        raise TypeError("config must be GdpPrefillConfig")
    if config.backend != BACKEND:
        raise ValueError(f"unsupported GDP prefill backend {config.backend!r}")
    if config.v_split not in V_SPLIT_CHOICES:
        raise ValueError(
            f"GDP prefill v_split must be one of {V_SPLIT_CHOICES}, got {config.v_split}"
        )
    if config.stages not in STAGE_CHOICES:
        raise ValueError(
            f"GDP prefill stages must be one of {STAGE_CHOICES}, got {config.stages}"
        )
    if isinstance(config.window_tiles, bool) or config.window_tiles < 1:
        raise ValueError("GDP prefill window_tiles must be positive")
    validate_shared_memory(
        query.num_householder, config.v_split, config.stages, config.window_tiles
    )


def _window_tiles_candidates(
    query: GdpPrefillQuery,
    device: DeviceIdentity | None,
) -> tuple[int, ...]:
    capacity = tiles_capacity(query.max_tokens, query.max_seqs)
    default = _default_config(query, device)
    # Bracket single-window, half-capacity, quarter-capacity, and the SM121
    # (8 MiB) and SM120 (72 MiB) L2-budget windows. Caps.__post_init__ already
    # bounds prologue SMEM (tiles_capacity <= 6253), so recurrence SMEM fits
    # for all Caps-created queries; the filter below is defense-in-depth for
    # direct TuningContract callers that construct GdpPrefillQuery directly.
    # Because default.window_tiles always equals either the SM121 or SM120
    # budget window, the deduplicated ladder has at most five candidates.
    candidates = {
        capacity,
        -(-capacity // 2),
        -(-capacity // 4),
        default.window_tiles,
        default_window_tiles(
            query.heads,
            query.num_householder,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=SM121_WINDOW_BYTES_BUDGET,
        ),
        default_window_tiles(
            query.heads,
            query.num_householder,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=SM120_WINDOW_BYTES_BUDGET,
        ),
    }
    legal = tuple(
        sorted(
            window
            for window in candidates
            if 1 <= window <= capacity
            and recurrence_shared_bytes(
                query.num_householder,
                min(V_SPLIT_CHOICES),
                2,
                window,
            )
            <= SM12X_SHARED_MEMORY_LIMIT
        )
    )
    return legal or (default.window_tiles,)


def _tuning_parameters(query: GdpPrefillQuery, device: DeviceIdentity | None):
    return {
        "backend": (BACKEND,),
        "v_split": V_SPLIT_CHOICES,
        "stages": (2, 3),
        "window_tiles": _window_tiles_candidates(query, device),
    }


_KEY_FIELDS = frozenset(GdpPrefillQuery.__dataclass_fields__) - {"max_state_slots"}


def _encode_query(query: GdpPrefillQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


TUNING = TuningContract(
    component_id="sequence.gdp_prefill",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset({"backend", "v_split", "stages", "window_tiles"}),
    encode_query=_encode_query,
    encode_config=GdpPrefillConfig.to_dict,
    decode_config=GdpPrefillConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="v_split", values=V_SPLIT_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="stages", values=STAGE_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="window_tiles", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=3,
    parameters=_tuning_parameters,
)

__all__ = [
    "BACKEND",
    "CHUNK_TOKENS",
    "GdpPrefillConfig",
    "GdpPrefillQuery",
    "KEY_HEAD_DIM",
    "MAX_HOUSEHOLDER",
    "RecordLayout",
    "SM120_WINDOW_BYTES_BUDGET",
    "SM121_WINDOW_BYTES_BUDGET",
    "SM12X_SHARED_MEMORY_LIMIT",
    "STAGE_CHOICES",
    "TUNING",
    "VALUE_HEAD_DIM",
    "V_SPLIT_CHOICES",
    "default_window_tiles",
    "recurrence_shared_bytes",
    "tiles_capacity",
    "validate_shared_memory",
]
