# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tuning contract and configuration space for standalone paged NVFP4 prefill."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

from .._shared._relative_constants import SMEM_LIMIT
from .._shared.nvfp4_geometry import PREFILL_HEAD_DIMS, vo_tile_width

KV_FORMATS = ("nvfp4_4o6k", "nvfp4_4o6kv")
PAGE_SIZES = (64, 128)
SINK_LAYOUTS = ("head", "row")
STAGE_CHOICES = (2, 3, 4)
SMEM_HEADROOM_BYTES = 2048
_SM121_CAPABILITY = (12, 1)
MSA_BLOCK_TOKENS = 128
MSA_TOPK = 16


@dataclass(frozen=True, kw_only=True)
class PagedNVFP4Query:
    """Geometry and feature contract for one paged NVFP4 prefill family."""

    kv_format: str
    num_q_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    max_batch: int
    max_q_per_req: int
    window_left: int
    causal: bool
    has_sinks: bool
    sink_layout: str = "head"
    has_factored_relative_bias: bool = False
    msa_block_sparse: bool = False
    caller_owned_placeholders: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_total_q(self) -> int:
        return self.max_batch * self.max_q_per_req


@dataclass(frozen=True, kw_only=True)
class PagedNVFP4Config:
    """Prefill stage ring and split-KV knobs."""

    stage_rows: int = 32
    num_stages: int = 4
    split_kv: bool = False
    work_slots: int = 0
    partial_rows_capacity: int = 0

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "PagedNVFP4Config":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"paged_nvfp4 config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _window_allows_split(query: PagedNVFP4Query) -> bool:
    return (
        query.window_left < 0
        or (query.window_left + query.max_q_per_req) > query.page_size
    )


def resolve_split_kv_config(
    query: PagedNVFP4Query,
    sm_count: int,
) -> tuple[bool, int, int]:
    """Return ``(split_kv, work_slots, partial_rows_capacity)`` for SM wave fill."""
    if sm_count <= 0 or query.msa_block_sparse or not _window_allows_split(query):
        return False, 0, 0
    from ._prefill_kernel import prefill_grid_geometry

    _, q_tokens_per_cta, grid_y = prefill_grid_geometry(
        query.group_size,
        query.num_kv_heads,
        head_dim_qk=query.head_dim_qk,
        head_dim_vo=query.head_dim_vo,
    )
    max_q_tiles = query.max_batch * (
        (query.max_q_per_req + q_tokens_per_cta - 1) // q_tokens_per_cta
    )
    grid_y *= query.head_dim_vo // vo_tile_width(query.head_dim_qk, query.head_dim_vo)
    target_ctas = int(sm_count) * 2
    wave_slots = max(target_ctas // grid_y, 1)
    if max_q_tiles >= wave_slots:
        return False, 0, 0
    partial_rows_capacity = max(query.max_total_q, wave_slots * q_tokens_per_cta)
    return True, int(wave_slots), int(partial_rows_capacity)


def default_stage_rows(head_dim_qk: int, head_dim_vo: int) -> int:
    return 16 if max(head_dim_qk, head_dim_vo) >= 256 else 32


def _stage_bytes(query: PagedNVFP4Query, stage_rows: int, num_stages: int) -> int:
    # Swizzled E4M3 K + V stages (1 byte/elem each) dequantized once by producer warps.
    tile_vo = vo_tile_width(query.head_dim_qk, query.head_dim_vo)
    return num_stages * stage_rows * (query.head_dim_qk + tile_vo)


def validate_query(query: PagedNVFP4Query) -> None:
    if not isinstance(query, PagedNVFP4Query):
        raise TypeError("query must be PagedNVFP4Query")
    if query.kv_format not in KV_FORMATS:
        raise ValueError(
            f"kv_format must be one of {KV_FORMATS}, got {query.kv_format!r}"
        )
    if (query.head_dim_qk, query.head_dim_vo) not in PREFILL_HEAD_DIMS:
        raise ValueError(f"head dims must be one of {PREFILL_HEAD_DIMS}")
    if query.page_size not in PAGE_SIZES:
        raise ValueError(f"page_size must be one of {PAGE_SIZES}")
    if not query.causal:
        raise ValueError("paged_nvfp4 prefill currently supports causal=True only")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if query.max_batch <= 0 or query.max_q_per_req <= 0:
        raise ValueError("max_batch and max_q_per_req must be positive")
    if query.window_left < -1:
        raise ValueError("window_left must be -1 or nonnegative")
    if query.sink_layout not in SINK_LAYOUTS:
        raise ValueError(f"sink_layout must be one of {SINK_LAYOUTS}")
    if query.sink_layout == "row" and not query.has_sinks:
        raise ValueError("sink_layout='row' requires has_sinks=True")
    if query.msa_block_sparse:
        if query.kv_format != "nvfp4_4o6k":
            raise ValueError(
                "msa_block_sparse currently supports kv_format='nvfp4_4o6k' only"
            )
        if (query.head_dim_qk, query.head_dim_vo) != (128, 128):
            raise ValueError("msa_block_sparse requires head_dim=(128, 128)")
        if query.page_size != 128:
            raise ValueError("msa_block_sparse requires page_size=128")
        if not query.causal:
            raise ValueError("msa_block_sparse requires causal=True")
        if query.window_left != -1:
            raise ValueError("msa_block_sparse does not support window_left >= 0")
        if query.has_sinks:
            raise ValueError("msa_block_sparse does not support attention sinks")
        if query.has_factored_relative_bias:
            raise ValueError("msa_block_sparse does not support factored relative bias")
        from ._prefill_kernel import prefill_grid_geometry

        _, q_tokens_per_cta, _ = prefill_grid_geometry(
            query.group_size, query.num_kv_heads
        )
        if q_tokens_per_cta > 32:
            raise ValueError(
                "msa_block_sparse requires group_size divisible by 4 "
                f"(q_tokens_per_cta <= 32, got {q_tokens_per_cta})"
            )


def _is_sm121(device: DeviceIdentity | None) -> bool:
    if device is None:
        return False
    identity = getattr(device, "identity", device)
    return getattr(identity, "compute_capability", None) == _SM121_CAPABILITY


def _device_sm_count(device: DeviceIdentity | None) -> int:
    if device is None:
        return 0
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", 0)
    return int(sm_count or 0)


def default_config(
    query: PagedNVFP4Query, device: DeviceIdentity | None = None
) -> PagedNVFP4Config:
    stage_rows = default_stage_rows(query.head_dim_qk, query.head_dim_vo)
    sm_count = _device_sm_count(device)
    split_kv, work_slots, partial_rows_capacity = resolve_split_kv_config(
        query, sm_count
    )
    # On SM121 (GB10), 3 pipeline stages (24,672 B SMEM/CTA vs 32,896 B for 4
    # stages) outperforms 4 stages for non-relative-bias prefill and extend,
    # and for D=256 split-KV factored relative bias (eliminating the 32-64 B
    # per-thread register spills emitted at 4 stages), except when combined
    # with row-layout attention sinks and a sliding window (where 4 stages
    # compiles without the 56 B/thread stack spill emitted at 3 stages).
    use_three_stages = _is_sm121(device) and (
        not query.has_factored_relative_bias
        or (
            split_kv
            and (query.head_dim_qk, query.head_dim_vo) == (256, 256)
            and not (
                query.has_sinks
                and query.sink_layout == "row"
                and query.window_left >= 0
            )
        )
    )
    stages = 3 if use_three_stages else 4
    while (
        stages > 2
        and _stage_bytes(query, stage_rows, stages) + SMEM_HEADROOM_BYTES > SMEM_LIMIT
    ):
        stages -= 1
    return PagedNVFP4Config(
        stage_rows=stage_rows,
        num_stages=stages,
        split_kv=split_kv,
        work_slots=work_slots,
        partial_rows_capacity=partial_rows_capacity,
    )


def validate_config(
    query: PagedNVFP4Query, config: PagedNVFP4Config, device=None
) -> None:
    del device
    if not isinstance(config, PagedNVFP4Config):
        raise TypeError("config must be PagedNVFP4Config")
    expected_stage_rows = default_stage_rows(query.head_dim_qk, query.head_dim_vo)
    if (
        config.stage_rows != expected_stage_rows
        or query.page_size % config.stage_rows != 0
    ):
        raise ValueError(
            f"paged_nvfp4 prefill requires stage_rows == {expected_stage_rows} dividing page_size"
        )
    if (
        config.num_stages not in STAGE_CHOICES
        or _stage_bytes(query, config.stage_rows, config.num_stages)
        + SMEM_HEADROOM_BYTES
        > SMEM_LIMIT
    ):
        raise ValueError("stage ring exceeds shared memory limit")
    if not isinstance(config.split_kv, bool):
        raise TypeError("split_kv must be bool")
    if config.split_kv:
        if query.msa_block_sparse:
            raise ValueError(
                "paged_nvfp4 MSA block-sparse prefill does not support split_kv"
            )
        if not _window_allows_split(query):
            raise ValueError(
                "paged_nvfp4 sliding window does not span multiple pages for split_kv"
            )
        from ._prefill_kernel import prefill_grid_geometry

        _, q_tokens_per_cta, _ = prefill_grid_geometry(
            query.group_size,
            query.num_kv_heads,
            head_dim_qk=query.head_dim_qk,
            head_dim_vo=query.head_dim_vo,
        )
        min_work_slots = query.max_batch * (
            (query.max_q_per_req + q_tokens_per_cta - 1) // q_tokens_per_cta
        )
        if config.work_slots < min_work_slots:
            raise ValueError(
                f"split-KV work_slots={config.work_slots} < min_work_slots={min_work_slots}"
            )
        if config.partial_rows_capacity < query.max_total_q:
            raise ValueError(
                f"split-KV partial_rows_capacity={config.partial_rows_capacity} < max_total_q={query.max_total_q}"
            )
    elif config.work_slots != 0 or config.partial_rows_capacity != 0:
        raise ValueError(
            "non-split paged_nvfp4 config must set work_slots=0 and partial_rows_capacity=0"
        )


def _validate_query(query, device):
    del device
    validate_query(query)


def _parameters(query: PagedNVFP4Query, device):
    stage_rows = default_stage_rows(query.head_dim_qk, query.head_dim_vo)
    split_eligible = resolve_split_kv_config(query, _device_sm_count(device))[0]
    return ParameterSpace.create(
        TUNING.knobs,
        values={"num_stages": STAGE_CHOICES},
        predicates=(
            lambda p: (
                _stage_bytes(query, stage_rows, p["num_stages"]) + SMEM_HEADROOM_BYTES
                <= SMEM_LIMIT
            ),
            lambda p: not p["split_kv"] or split_eligible,
        ),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query: PagedNVFP4Query, device, choice):
    base = default_config(query, device)
    split_kv = choice.get("split_kv", base.split_kv)
    if not isinstance(split_kv, bool):
        raise TypeError("split_kv must be bool")
    if split_kv and not base.split_kv:
        raise ValueError("split_kv is not eligible for this query and device")
    work_slots = base.work_slots if split_kv else 0
    partial_rows_capacity = base.partial_rows_capacity if split_kv else 0
    return PagedNVFP4Config(
        stage_rows=base.stage_rows,
        num_stages=choice.get("num_stages", base.num_stages),
        split_kv=split_kv,
        work_slots=work_slots,
        partial_rows_capacity=partial_rows_capacity,
    )


TUNING = TuningContract(
    component_id="attention.paged_nvfp4",
    query_schema_version=5,
    config_schema_version=3,
    query_fields=frozenset(f.name for f in fields(PagedNVFP4Query)),
    config_fields=frozenset(f.name for f in fields(PagedNVFP4Config)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: PagedNVFP4Config(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="num_stages", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="split_kv", values=(False, True), binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=3,
    parameters=_parameters,
    materialize=_materialize,
)
