"""Configuration contract for sparse MLA planning."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
import math

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
    powers_of_two,
)

from .._shared.mla.decode_policy import (
    DSV4_H8_MAX_CHUNKS,
    MLA_CAND_WINDOW,
    dsv4_h16_auto,
    dsv4_spark_short_gather_num_splits,
    wave_balanced_num_splits,
)
from .._shared.mla.traits import ModelType, ScaleFormat

_DEFAULT_SPLIT_LADDER_LIMIT = 5
_DEFAULT_DSV4_SPLIT_LADDER_LIMIT = 4
# Upper token-row bound for racing split-KV decode inside non-decode GLM_NSA
# attention modes; larger prefill batches saturate SM120/SM121 waves with
# multi-group prefill and would otherwise require multi-gigabyte split scratch.
_EXTEND_DECODE_MAX_ROWS = 256


@dataclass(frozen=True, kw_only=True)
class SparseMlaQuery:
    mode: str
    dtype: str
    kv_dtype: str
    num_q_heads: int
    qk_head_dim: int
    v_head_dim: int
    max_q_rows: int
    max_width: int
    page_size: int
    model_type: int | None
    head_major_output: bool
    scale_format: int
    cache_record_bytes: int
    fp8_rope: bool
    latent_scale_per_token: bool
    has_attention_sink: bool
    cache_layout: str
    operation: str
    slot_dtype: str | None
    prefill_mg_enabled: bool
    max_extra_width: int = 0
    max_batch: int = 0
    max_kv_rows: int = 0
    max_page_table_width: int = 0
    max_chunks_per_row: int = 0
    max_q_chunks: int = 0
    physical_block_size: int = 0
    physical_record_width: int = 0
    num_cache_blocks: int = 0
    max_physical_records: int = 0
    tp_size: int = 0
    use_cuda_graph: bool = False
    budget_max_splits: int | None = None
    budget_max_partial_rows: int | None = None
    pool_size: int = 0
    pool_topk: int = 0
    forced_num_splits_env: int | None = None
    dsv4_h16_native_env: bool | None = None
    glm_h8_native_env: bool | None = None
    autotune_effort: AutotuneEffort = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort)
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["autotune_effort"] = self.autotune_effort.value
        return payload


# Pool-sizing fields size the caller cache storage and do not affect decode
# kernel selection, so they stay out of the selection key.
_POOL_FIELDS = frozenset(
    {
        "num_cache_blocks",
        "max_page_table_width",
        "max_physical_records",
    }
)
_KEY_FIELDS = frozenset(SparseMlaQuery.__dataclass_fields__) - _POOL_FIELDS


def _encode_query(query: SparseMlaQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


@dataclass(frozen=True, kw_only=True)
class SparseMlaConfig:
    """Prepared split-count, DSV4 head-tile, and GLM_NSA prefill_mg selection.

    Explicit decode pins (``override=SparseMlaConfig(...)``) on DSV4 shapes
    where H16 is structurally legal (``ModelType.DSV4``, ``num_q_heads % 16 == 0``,
    and ``num_chunks <= 130``) must specify both ``num_splits`` and
    ``dsv4_heads_per_block`` (``8`` or ``16``). When ``use_prefill_mg=True``,
    the single-pass multi-group prefill kernel runs with no split-KV workspace,
    so ``num_splits`` and ``dsv4_heads_per_block`` must both be ``None``.
    Non-attention operations require ``num_splits=None``,
    ``dsv4_heads_per_block=None``, and ``use_prefill_mg=False``.
    """

    num_splits: int | None = None
    dsv4_heads_per_block: int | None = None
    use_prefill_mg: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "num_splits": self.num_splits,
            "dsv4_heads_per_block": self.dsv4_heads_per_block,
            "use_prefill_mg": self.use_prefill_mg,
        }

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "SparseMlaConfig":
        if set(payload) != {
            "num_splits",
            "dsv4_heads_per_block",
            "use_prefill_mg",
        }:
            raise ValueError(
                "sparse MLA configs require exact num_splits, "
                "dsv4_heads_per_block, and use_prefill_mg fields"
            )
        num_splits = payload["num_splits"]
        if num_splits is not None and type(num_splits) is not int:
            raise TypeError("sparse MLA num_splits must be an integer or None")
        dsv4_hpb = payload["dsv4_heads_per_block"]
        if dsv4_hpb is not None and type(dsv4_hpb) is not int:
            raise TypeError(
                "sparse MLA dsv4_heads_per_block must be an integer or None"
            )
        use_prefill_mg = payload["use_prefill_mg"]
        if type(use_prefill_mg) is not bool:
            raise TypeError("sparse MLA use_prefill_mg must be a bool")
        return cls(
            num_splits=num_splits,
            dsv4_heads_per_block=dsv4_hpb,
            use_prefill_mg=use_prefill_mg,
        )


def _is_attention_operation(query: SparseMlaQuery) -> bool:
    return query.operation in ("attention", "dual_attention")


def _is_decode_attention(query: SparseMlaQuery) -> bool:
    return _is_attention_operation(query) and query.mode == "decode"


def _is_non_decode_attention(query: SparseMlaQuery) -> bool:
    return _is_attention_operation(query) and query.mode in (
        "extend",
        "verify",
        "draft_extend",
    )


def _num_chunks(query: SparseMlaQuery) -> int:
    main_chunks = (
        max(0, int(query.max_width)) + MLA_CAND_WINDOW - 1
    ) // MLA_CAND_WINDOW
    extra_chunks = (
        max(0, int(query.max_extra_width)) + MLA_CAND_WINDOW - 1
    ) // MLA_CAND_WINDOW
    return max(1, main_chunks + extra_chunks)


def _split_capacity(query: SparseMlaQuery) -> int:
    capacity = _num_chunks(query)
    if int(query.max_chunks_per_row) > 0:
        capacity = min(capacity, int(query.max_chunks_per_row))
    return max(1, capacity)


def _resolved_model_type(query: SparseMlaQuery) -> int:
    if query.model_type is not None:
        return int(query.model_type)
    if int(query.qk_head_dim) == 512:
        return int(ModelType.DSV4)
    if int(query.qk_head_dim) == 576:
        return int(ModelType.GLM_NSA)
    return -1


def _dsv4_h16_eligible(query: SparseMlaQuery) -> bool:
    return (
        _is_decode_attention(query)
        and _resolved_model_type(query) == int(ModelType.DSV4)
        and int(query.num_q_heads) > 0
        and int(query.num_q_heads) % 16 == 0
        and _num_chunks(query) <= DSV4_H8_MAX_CHUNKS
    )


def _supports_glm_prefill_mg(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> bool:
    """Return whether a GLM_NSA FP8 query legally supports paired-group prefill_mg."""
    return (
        _is_attention_operation(query)
        and query.mode in ("decode", "extend", "verify", "draft_extend")
        and _resolved_model_type(query) == int(ModelType.GLM_NSA)
        and bool(query.prefill_mg_enabled)
        and query.dtype == "bfloat16"
        and query.kv_dtype == "uint8"
        and int(query.qk_head_dim) == 576
        and int(query.v_head_dim) == 512
        and int(query.scale_format) == int(ScaleFormat.ARBITRARY_FP32)
        and int(query.num_q_heads) > 0
        and int(query.num_q_heads) % 32 == 0
        and int(query.max_q_rows) > 0
        and int(query.max_width) > 0
        and (query.operation != "dual_attention" or int(query.max_extra_width) > 0)
        and device is not None
        and device.compute_capability >= (12, 0)
    )


def _decode_prefill_mg_eligible(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> bool:
    return (
        _is_decode_attention(query)
        and query.forced_num_splits_env is None
        and _supports_glm_prefill_mg(query, device)
    )


def _extend_decode_eligible(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> bool:
    # B12X_MLA_SM120_NUM_SPLITS is decode-only (_query_from_caps ignores it on
    # non-decode modes); callers pin non-decode splits via override=SparseMlaConfig(...).
    return (
        _is_non_decode_attention(query)
        and int(query.max_q_rows) <= _EXTEND_DECODE_MAX_ROWS
        and _supports_glm_prefill_mg(query, device)
    )


def _heuristic_num_splits(
    query: SparseMlaQuery,
    device: DeviceIdentity | None,
    *,
    dsv4_heads_per_block: int | None,
) -> int:
    capacity = _split_capacity(query)
    if query.forced_num_splits_env is not None:
        return min(max(1, int(query.forced_num_splits_env)), capacity)

    rows = max(1, int(query.max_q_rows))
    heads = max(1, int(query.num_q_heads))
    num_chunks = _num_chunks(query)
    sm_count = None if device is None else int(device.sm_count)
    model_type = _resolved_model_type(query)

    if model_type == int(ModelType.DSV4):
        if dsv4_heads_per_block == 16:
            hpb = 16
            native_dsv4_h16 = True
        elif dsv4_heads_per_block == 8:
            hpb = 8
            native_dsv4_h16 = False
        else:
            native_dsv4_h8 = heads % 8 == 0 and num_chunks <= DSV4_H8_MAX_CHUNKS
            hpb = 8 if native_dsv4_h8 else 16
            native_dsv4_h16 = False
        preferred = dsv4_spark_short_gather_num_splits(
            rows=rows,
            heads=heads,
            num_chunks=num_chunks,
            sm_count=sm_count,
            native_dsv4_h16=native_dsv4_h16,
        )
    elif model_type == int(ModelType.DSV41):
        hpb = 16 if heads % 16 == 0 else 8
        preferred = None
    else:
        hpb = 16
        preferred = None

    h_blocks = (heads + hpb - 1) // hpb
    if preferred is not None:
        splits = max(1, int(preferred))
    elif sm_count is not None and sm_count > 0:
        splits = wave_balanced_num_splits(
            num_chunks=num_chunks,
            per_token_head=rows * h_blocks,
            sm_count=sm_count,
        )
    else:
        splits = 1
    return min(splits, capacity)


def _default_config(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> SparseMlaConfig:
    if _is_non_decode_attention(query):
        return SparseMlaConfig(
            num_splits=None,
            dsv4_heads_per_block=None,
            use_prefill_mg=bool(query.prefill_mg_enabled),
        )
    if not _is_decode_attention(query):
        return SparseMlaConfig(
            num_splits=None, dsv4_heads_per_block=None, use_prefill_mg=False
        )
    sm_count = None if device is None else int(device.sm_count)
    if _dsv4_h16_eligible(query):
        if query.dsv4_h16_native_env is not None:
            use_h16 = bool(query.dsv4_h16_native_env)
        else:
            h8_splits = _heuristic_num_splits(query, device, dsv4_heads_per_block=8)
            use_h16 = dsv4_h16_auto(
                rows=max(1, int(query.max_q_rows)),
                heads=max(1, int(query.num_q_heads)),
                num_chunks=_num_chunks(query),
                h8_num_splits=h8_splits,
                sm_count=sm_count,
            )
        dsv4_hpb: int | None = 16 if use_h16 else 8
    else:
        dsv4_hpb = None
    splits = _heuristic_num_splits(query, device, dsv4_heads_per_block=dsv4_hpb)
    return SparseMlaConfig(
        num_splits=splits, dsv4_heads_per_block=dsv4_hpb, use_prefill_mg=False
    )


def _validate_query(query: SparseMlaQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, SparseMlaQuery):
        raise TypeError("query must be SparseMlaQuery")
    if type(query.max_chunks_per_row) is not int or query.max_chunks_per_row < 0:
        raise ValueError("sparse MLA max_chunks_per_row must be a non-negative integer")
    if type(query.max_extra_width) is not int or query.max_extra_width < 0:
        raise ValueError("sparse MLA max_extra_width must be a non-negative integer")
    if query.operation == "dual_attention":
        if query.max_extra_width <= 0:
            raise ValueError(
                "sparse MLA dual_attention requires positive max_extra_width"
            )
    elif query.max_extra_width != 0:
        raise ValueError(
            "sparse MLA max_extra_width must be 0 unless operation is dual_attention"
        )
    if query.forced_num_splits_env is not None and (
        type(query.forced_num_splits_env) is not int or query.forced_num_splits_env <= 0
    ):
        raise ValueError(
            "sparse MLA forced_num_splits_env must be a positive integer or None"
        )
    if query.dsv4_h16_native_env is not None and (
        type(query.dsv4_h16_native_env) is not bool
    ):
        raise ValueError("sparse MLA dsv4_h16_native_env must be a bool or None")
    if query.glm_h8_native_env is not None and (
        type(query.glm_h8_native_env) is not bool
    ):
        raise ValueError("sparse MLA glm_h8_native_env must be a bool or None")
    if _is_decode_attention(query):
        if (
            int(query.num_q_heads) <= 0
            or int(query.max_q_rows) <= 0
            or int(query.max_width) <= 0
        ):
            raise ValueError(
                "sparse MLA decode requires positive num_q_heads, max_q_rows, "
                "and max_width"
            )


def _validate_config(
    query: SparseMlaQuery,
    config: SparseMlaConfig,
    device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, SparseMlaConfig):
        raise TypeError("config must be SparseMlaConfig")
    if type(config.use_prefill_mg) is not bool:
        raise ValueError("sparse MLA use_prefill_mg must be a bool")
    if not _is_decode_attention(query) and not _is_non_decode_attention(query):
        if (
            config.num_splits is not None
            or config.dsv4_heads_per_block is not None
            or config.use_prefill_mg
        ):
            raise ValueError(
                "non-decode sparse MLA operations require num_splits=None, "
                "dsv4_heads_per_block=None, and use_prefill_mg=False"
            )
        return
    if _is_non_decode_attention(query):
        if _extend_decode_eligible(query, device):
            if config.use_prefill_mg:
                if (
                    config.num_splits is not None
                    or config.dsv4_heads_per_block is not None
                ):
                    raise ValueError(
                        "sparse MLA prefill_mg requires num_splits=None and "
                        "dsv4_heads_per_block=None"
                    )
                return
            if type(config.num_splits) is not int or config.num_splits <= 0:
                raise ValueError(
                    "sparse MLA decode-kernel extend requires a positive integer "
                    "num_splits"
                )
            capacity = _split_capacity(query)
            if config.num_splits > capacity:
                raise ValueError(
                    f"sparse MLA decode num_splits {config.num_splits} exceeds "
                    f"capacity {capacity}"
                )
            if config.dsv4_heads_per_block is not None:
                raise ValueError(
                    "dsv4_heads_per_block is only supported for DSV4 decode shapes "
                    "where H16 is structurally legal"
                )
            return
        expected_mg = bool(query.prefill_mg_enabled)
        if (
            config.num_splits is not None
            or config.dsv4_heads_per_block is not None
            or config.use_prefill_mg != expected_mg
        ):
            raise ValueError(
                "non-decode sparse MLA operations require num_splits=None, "
                f"dsv4_heads_per_block=None, and use_prefill_mg={expected_mg}"
            )
        return
    if config.use_prefill_mg:
        if not _decode_prefill_mg_eligible(query, device):
            raise ValueError(
                "use_prefill_mg=True on decode requires SM120+ GLM_NSA "
                "(ScaleFormat.ARBITRARY_FP32) with num_q_heads % 32 == 0, "
                "prefill_mg_enabled=True, and no forced_num_splits_env"
            )
        if config.num_splits is not None or config.dsv4_heads_per_block is not None:
            raise ValueError(
                "sparse MLA prefill_mg requires num_splits=None and "
                "dsv4_heads_per_block=None"
            )
        return
    if type(config.num_splits) is not int or config.num_splits <= 0:
        raise ValueError("sparse MLA decode num_splits must be a positive integer")
    capacity = _split_capacity(query)
    if config.num_splits > capacity:
        raise ValueError(
            f"sparse MLA decode num_splits {config.num_splits} exceeds "
            f"capacity {capacity}"
        )
    if _dsv4_h16_eligible(query):
        if type(
            config.dsv4_heads_per_block
        ) is not int or config.dsv4_heads_per_block not in (8, 16):
            raise ValueError(
                "DSV4 H16-eligible sparse MLA decode requires "
                "dsv4_heads_per_block in (8, 16)"
            )
    elif config.dsv4_heads_per_block is not None:
        raise ValueError(
            "dsv4_heads_per_block is only supported for DSV4 decode shapes "
            "where H16 is structurally legal"
        )


def _split_ladder(capacity: int, *, anchor: int, limit: int) -> frozenset[int]:
    """Return a compact, deduplicated split ladder (<= limit) anchored at the heuristic."""
    capacity = max(1, int(capacity))
    anchor = max(1, min(int(anchor), capacity))
    limit = max(1, int(limit))
    pows = sorted(powers_of_two(capacity))
    chosen = {anchor}
    if len(chosen) < limit:
        chosen.add(1)
    if len(chosen) < limit:
        chosen.add(pows[-1])
    if len(chosen) < limit:
        log_anchor = math.log2(anchor)
        remaining = sorted(
            (value for value in pows if value not in chosen),
            key=lambda value: (abs(math.log2(value) - log_anchor), -value),
        )
        for value in remaining:
            if len(chosen) >= limit:
                break
            chosen.add(value)
    return frozenset(chosen)


def _equivalence_key(
    query: SparseMlaQuery,
    _device: DeviceIdentity | None,
    config: SparseMlaConfig,
) -> tuple[object, ...]:
    del query
    if config.use_prefill_mg:
        return (True, None, None)
    return (False, config.num_splits, config.dsv4_heads_per_block)


def _prefill_mg_split_constraint(choice: Mapping[str, object]) -> bool:
    return (
        (choice["num_splits"] is None)
        if choice["use_prefill_mg"]
        else (choice["num_splits"] is not None)
    )


def _prefill_mg_only(choice: Mapping[str, object]) -> bool:
    return bool(choice["use_prefill_mg"])


def _prefill_mg_or_allowed_splits(
    allowed_splits: frozenset[int],
) -> Callable[[Mapping[str, object]], bool]:
    def _predicate(choice: Mapping[str, object]) -> bool:
        return bool(choice["use_prefill_mg"]) or choice["num_splits"] in allowed_splits

    return _predicate


def _tuning_parameters(
    query: SparseMlaQuery, device: DeviceIdentity | None
) -> ParameterSpace:
    if _is_non_decode_attention(query):
        if not _extend_decode_eligible(query, device):
            return ParameterSpace.create(
                TUNING.knobs,
                values={
                    "num_splits": (None,),
                    "dsv4_heads_per_block": (None,),
                    "use_prefill_mg": (bool(query.prefill_mg_enabled),),
                },
                autotune_effort=query.autotune_effort,
            )
        capacity = _split_capacity(query)
        assert device is not None
        mg_ctas = int(query.max_q_rows) * (int(query.num_q_heads) // 32)
        if mg_ctas < 2 * int(device.sm_count):
            anchor = _heuristic_num_splits(query, device, dsv4_heads_per_block=None)
            allowed_splits = _split_ladder(
                capacity, anchor=anchor, limit=_DEFAULT_SPLIT_LADDER_LIMIT
            )
            eff_pred = _prefill_mg_or_allowed_splits(allowed_splits)
        else:
            eff_pred = _prefill_mg_only

        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "num_splits": (None, *range(1, capacity + 1)),
                "dsv4_heads_per_block": (None,),
                "use_prefill_mg": (False, True),
            },
            predicates=(_prefill_mg_split_constraint,),
            efficiency_predicates=(eff_pred,),
            autotune_effort=query.autotune_effort,
        )
    if not _is_decode_attention(query):
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "num_splits": (None,),
                "dsv4_heads_per_block": (None,),
                "use_prefill_mg": (False,),
            },
            autotune_effort=query.autotune_effort,
        )

    capacity = _split_capacity(query)
    pinned_splits = (
        min(max(1, int(query.forced_num_splits_env)), capacity)
        if query.forced_num_splits_env is not None
        else None
    )
    h16_eligible = _dsv4_h16_eligible(query)
    if h16_eligible:
        if query.dsv4_h16_native_env is not None:
            hpb_values: tuple[int | None, ...] = (
                16 if query.dsv4_h16_native_env else 8,
            )
        else:
            hpb_values = (8, 16)
    else:
        hpb_values = (None,)

    if pinned_splits is not None:
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "num_splits": (pinned_splits,),
                "dsv4_heads_per_block": hpb_values,
                "use_prefill_mg": (False,),
            },
            autotune_effort=query.autotune_effort,
        )

    if len(hpb_values) == 2:
        default_cfg = _default_config(query, device)
        anchor_h8 = (
            default_cfg.num_splits
            if default_cfg.dsv4_heads_per_block == 8
            and default_cfg.num_splits is not None
            else _heuristic_num_splits(query, device, dsv4_heads_per_block=8)
        )
        anchor_h16 = (
            default_cfg.num_splits
            if default_cfg.dsv4_heads_per_block == 16
            and default_cfg.num_splits is not None
            else _heuristic_num_splits(query, device, dsv4_heads_per_block=16)
        )
        allowed_by_hpb = {
            8: _split_ladder(
                capacity, anchor=anchor_h8, limit=_DEFAULT_DSV4_SPLIT_LADDER_LIMIT
            ),
            16: _split_ladder(
                capacity, anchor=anchor_h16, limit=_DEFAULT_DSV4_SPLIT_LADDER_LIMIT
            ),
        }
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "num_splits": range(1, capacity + 1),
                "dsv4_heads_per_block": hpb_values,
                "use_prefill_mg": (False,),
            },
            autotune_effort=query.autotune_effort,
            efficiency_predicates=(
                lambda p, by_hpb=allowed_by_hpb: p["num_splits"]
                in by_hpb[p["dsv4_heads_per_block"]],
            ),
        )

    anchor = _default_config(query, device).num_splits
    assert anchor is not None
    allowed_splits = _split_ladder(
        capacity, anchor=anchor, limit=_DEFAULT_SPLIT_LADDER_LIMIT
    )
    if _decode_prefill_mg_eligible(query, device):
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "num_splits": (None, *range(1, capacity + 1)),
                "dsv4_heads_per_block": hpb_values,
                "use_prefill_mg": (False, True),
            },
            predicates=(_prefill_mg_split_constraint,),
            efficiency_predicates=(_prefill_mg_or_allowed_splits(allowed_splits),),
            autotune_effort=query.autotune_effort,
        )

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "num_splits": range(1, capacity + 1),
            "dsv4_heads_per_block": hpb_values,
            "use_prefill_mg": (False,),
        },
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(
            lambda p, splits=allowed_splits: p["num_splits"] in splits,
        ),
    )


TUNING = TuningContract(
    component_id="attention.sparse_mla",
    query_schema_version=24,
    config_schema_version=24,
    candidate_contract_version=6,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset({"num_splits", "dsv4_heads_per_block", "use_prefill_mg"}),
    encode_query=_encode_query,
    encode_config=SparseMlaConfig.to_dict,
    decode_config=SparseMlaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="num_splits", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="dsv4_heads_per_block",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="use_prefill_mg", values=None, binding=ParameterBinding.COMPILE),
    ),
    parameters=_tuning_parameters,
    equivalence_key=_equivalence_key,
)


__all__ = ["SparseMlaConfig", "SparseMlaQuery", "TUNING"]
