"""Typed tuning contract for Qwen grouped-selector sparse GQA."""

from __future__ import annotations

from dataclasses import dataclass, field

from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)

from ..paged._controls import FP8_DIRECT_KV_WARPS, use_selected_forward_fp8
from ._sparse_gqa_cute_config import (
    BLOCK_N as _QWEN_CUTE_BLOCK_N,
    MIN_SELECTION_WIDTH as _QWEN_CUTE_MIN_SELECTION_WIDTH,
    NUM_SPLITS as _QWEN_CUTE_NUM_SPLITS,
    is_qwen_geometry,
    split_row_limit,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)


@dataclass(frozen=True, kw_only=True)
class QsaQuery:
    q_dtype: str
    kv_dtype: str
    q_heads: int
    kv_heads: int
    head_dim: int
    index_heads: int
    index_kv_heads: int
    index_head_dim: int
    index_rotary_dim: int
    main_page_size: int
    max_batch: int
    max_q_rows: int
    max_seq_len: int
    max_speculative_tokens: int
    compress_ratio: int
    budget: int
    position_axes: int
    mrope_interleaved: bool
    max_raw_state_slots: int
    num_main_cache_pages: int
    num_compressed_cache_pages: int
    compressed_page_size: int
    mrope_sections: tuple[int, int, int] | None
    rms_norm_eps: float
    abi: FrozenMapping
    dcp_size: int = 1
    dcp_rank: int = 0
    cp_kv_cache_interleave_size: int = 1
    attention_splits: int = 0
    score_workspace_bytes: int | None = None
    selected_forward_fp8: bool = False
    autotune_effort: AutotuneEffort = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(self, "abi", FrozenMapping(self.abi))
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "q_dtype": self.q_dtype,
            "kv_dtype": self.kv_dtype,
            "q_heads": self.q_heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "index_heads": self.index_heads,
            "index_kv_heads": self.index_kv_heads,
            "index_head_dim": self.index_head_dim,
            "index_rotary_dim": self.index_rotary_dim,
            "main_page_size": self.main_page_size,
            "max_batch": self.max_batch,
            "max_q_rows": self.max_q_rows,
            "max_seq_len": self.max_seq_len,
            "max_speculative_tokens": self.max_speculative_tokens,
            "compress_ratio": self.compress_ratio,
            "budget": self.budget,
            "position_axes": self.position_axes,
            "mrope_interleaved": self.mrope_interleaved,
            "max_raw_state_slots": self.max_raw_state_slots,
            "num_main_cache_pages": self.num_main_cache_pages,
            "num_compressed_cache_pages": self.num_compressed_cache_pages,
            "compressed_page_size": self.compressed_page_size,
            "mrope_sections": self.mrope_sections,
            "rms_norm_eps": self.rms_norm_eps,
            "dcp_size": self.dcp_size,
            "dcp_rank": self.dcp_rank,
            "cp_kv_cache_interleave_size": self.cp_kv_cache_interleave_size,
            "attention_splits": self.attention_splits,
            "score_workspace_bytes": self.score_workspace_bytes,
            "selected_forward_fp8": self.selected_forward_fp8,
            "abi": self.abi,
            "autotune_effort": self.autotune_effort.value,
        }

    def program_payload(self) -> dict[str, object]:
        payload = self.to_dict()
        payload.pop("autotune_effort")
        return payload


@dataclass(frozen=True, kw_only=True)
class QsaConfig:
    backend: str
    sparse_gqa_direct_kv_warps: int = 2
    sparse_gqa_split_cta_cap: int = 0

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "QsaConfig":
        if set(payload) != {
            "backend",
            "sparse_gqa_direct_kv_warps",
            "sparse_gqa_split_cta_cap",
        }:
            raise ValueError(
                "QSA configs require exactly backend, sparse_gqa_direct_kv_warps, "
                "and sparse_gqa_split_cta_cap"
            )
        backend = payload["backend"]
        if not isinstance(backend, str):
            raise TypeError("QSA backend must be a string")
        direct_kv_warps = payload["sparse_gqa_direct_kv_warps"]
        if not isinstance(direct_kv_warps, int) or isinstance(direct_kv_warps, bool):
            raise TypeError("QSA sparse_gqa_direct_kv_warps must be an integer")
        split_cta_cap = payload["sparse_gqa_split_cta_cap"]
        if not isinstance(split_cta_cap, int) or isinstance(split_cta_cap, bool):
            raise TypeError("QSA sparse_gqa_split_cta_cap must be an integer")
        return cls(
            backend=backend,
            sparse_gqa_direct_kv_warps=direct_kv_warps,
            sparse_gqa_split_cta_cap=split_cta_cap,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "sparse_gqa_direct_kv_warps": self.sparse_gqa_direct_kv_warps,
            "sparse_gqa_split_cta_cap": self.sparse_gqa_split_cta_cap,
        }


_DIRECT_4WARP_CAPABILITIES = frozenset({(12, 0), (12, 1)})
_DIRECT_4WARP_KV_DTYPES = frozenset({"bfloat16", "float8_e4m3fn"})


def _active_sm_count(device: DeviceIdentity | None) -> int | None:
    sm_count = getattr(device, "sm_count", None)
    if isinstance(sm_count, int) and not isinstance(sm_count, bool) and sm_count > 0:
        return sm_count
    return None


def _force_direct_4warps(
    query: QsaQuery,
    device: DeviceIdentity | None,
) -> bool:
    return (
        getattr(device, "compute_capability", None) in _DIRECT_4WARP_CAPABILITIES
        and not query.selected_forward_fp8
        and query.attention_splits == 0
        and query.kv_dtype in _DIRECT_4WARP_KV_DTYPES
        and query.q_heads // query.kv_heads <= 16
        and query.max_q_rows > split_row_limit(query.kv_heads)
    )


def _default_config(
    query: QsaQuery,
    device: DeviceIdentity | None,
) -> QsaConfig:
    # On SM121, capping rows * kv_heads * splits <= 2 * sm_count (two waves of
    # active SMs) for small decode/verify batches (max_q_rows <= 4) eliminates
    # 32/64-way oversplitting and FP32 partial-merge overhead across kv_heads=1/2/4
    # without underfilling odd 3-row batches, while max_q_rows > 4 retains the
    # 256-CTA cap. Non-SM121 devices keep 0 (uncapped) as their conservative
    # default while autotuning races SM-relative caps.
    #
    # On SM120/SM121 BF16/FP8 direct sparse-GQA prefill (attention_splits == 0 and
    # max_q_rows > split_row_limit(kv_heads)) with qk_warps == 1 (q_heads //
    # kv_heads <= 16), 4 KV warps widen tile_n from 32 to 64 while aliasing K/V
    # shared memory below 48 KiB (preserving 2 CTAs/SM residency), parallelizing
    # QK^T across all 4 N-warps, and avoiding the 2-warp direct-prefill quality
    # regression observed in full serving. Wider GQA ratios (q_heads // kv_heads
    # > 16, qk_warps == 2) exceed 48 KiB SMEM at 4 warps, and NVFP4 KV already
    # reaches 2 CTAs/SM with unaliased K/V shared memory at 2 warps, so both
    # remain at 2 warps.
    is_sm121 = getattr(device, "compute_capability", None) == (12, 1)
    if is_sm121:
        sm_count = _active_sm_count(device)
        split_cta_cap = (
            (2 * sm_count if sm_count is not None else 0)
            if query.max_q_rows <= 4
            else 256
        )
    else:
        split_cta_cap = 0
    direct_kv_warps = 4 if _force_direct_4warps(query, device) else 2
    if query.selected_forward_fp8:
        direct_kv_warps = FP8_DIRECT_KV_WARPS
    return QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=direct_kv_warps,
        sparse_gqa_split_cta_cap=split_cta_cap,
    )


def _validate_attention_splits(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("QSA attention_splits must be an integer")
    if value not in (0, 1, 2, 4, 8, 16, 32, 64):
        raise ValueError("QSA attention_splits must be 0 or a power of two up to 64")


def _validate_score_workspace_bytes(value: int | None) -> None:
    if value is None:
        return
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("QSA score_workspace_bytes must be an integer or None")
    if value <= 0:
        raise ValueError("QSA score_workspace_bytes must be positive")


def _validate_query(
    query: QsaQuery,
    _device: DeviceIdentity | None,
) -> None:
    _validate_attention_splits(query.attention_splits)
    _validate_score_workspace_bytes(query.score_workspace_bytes)
    if query.q_dtype != "bfloat16":
        raise ValueError("QSA requires BF16 queries")
    if query.kv_dtype not in ("bfloat16", "float8_e4m3fn", "nvfp4_4o6k", "nvfp4_4o6kv"):
        raise ValueError(
            "QSA requires BF16, FP8 E4M3, nvfp4_4o6k, or nvfp4_4o6kv KV storage"
        )
    selection_width = int(query.budget) + int(query.compress_ratio) - 1
    if not is_qwen_geometry(
        q_heads=int(query.q_heads),
        kv_heads=int(query.kv_heads),
        head_dim=int(query.head_dim),
        selection_width=selection_width,
        block_n=_QWEN_CUTE_BLOCK_N,
        splits=_QWEN_CUTE_NUM_SPLITS,
    ):
        raise ValueError(
            "QSA requires the native CuTe sparse-GQA geometry: positive "
            "q_heads divisible by kv_heads, head_dim=256, and "
            f"selection_width>={_QWEN_CUTE_MIN_SELECTION_WIDTH}"
        )
    if not isinstance(query.selected_forward_fp8, bool):
        raise ValueError("QSA selected_forward_fp8 must be a bool")
    if query.selected_forward_fp8 and (
        query.dcp_size != 1
        or not use_selected_forward_fp8(
            fp8_kv=query.kv_dtype == "float8_e4m3fn",
            head_dim=query.head_dim,
            q_heads=query.q_heads,
            kv_heads=query.kv_heads,
            enabled=True,
        )
    ):
        raise ValueError(
            "QSA selected_forward_fp8 requires FP8 E4M3 KV, head_dim=256, "
            "at most 16 query heads per KV head, and dcp_size=1"
        )
    if query.head_dim != 256 or query.index_head_dim != 128:
        raise ValueError("unsupported QSA head dimensions")
    if query.index_heads <= 0 or query.index_kv_heads != 1:
        raise ValueError("unsupported QSA index-head layout")
    if query.index_rotary_dim <= 0 or query.index_rotary_dim > query.index_head_dim:
        raise ValueError("unsupported QSA index rotary dimension")
    if (
        min(
            query.main_page_size,
            query.max_batch,
            query.max_q_rows,
            query.max_seq_len,
            query.compress_ratio,
            query.max_raw_state_slots,
            query.num_main_cache_pages,
            query.num_compressed_cache_pages,
            query.compressed_page_size,
        )
        <= 0
    ):
        raise ValueError("QSA profile geometry must be positive")
    if query.max_q_rows < query.max_batch:
        raise ValueError("QSA max_q_rows must cover max_batch")
    if query.max_speculative_tokens < 0:
        raise ValueError("QSA speculative-token capacity must be nonnegative")
    from ._dcp import validate_geometry

    validate_geometry(
        size=query.dcp_size,
        rank=query.dcp_rank,
        token_interleave=query.cp_kv_cache_interleave_size,
        compress_ratio=query.compress_ratio,
    )
    if query.position_axes not in (1, 3):
        raise ValueError("QSA position_axes must be 1 or 3")
    if query.position_axes == 1 and query.mrope_interleaved:
        raise ValueError("scalar-position QSA cannot use interleaved M-RoPE")
    if query.mrope_sections is not None and (
        len(query.mrope_sections) != 3
        or any(
            type(section) is not int or section <= 0 for section in query.mrope_sections
        )
    ):
        raise ValueError("QSA M-RoPE sections must contain three positive integers")
    operands = query.abi.get("operands")
    expected_ranks = {
        "request_ids": 1,
        "rope_positions": 2,
        "index_query": 3,
        "raw_index_key": 2,
        "main_k_cache": 4,
        "main_v_cache": 4,
        "main_block_table": 2,
        "compressed_k_cache": 3,
        "compressed_block_table": 2,
        "raw_k_ring": 3,
        "raw_logical_positions": 2,
        "raw_rope_positions": 3,
        "raw_interval_start_positions": 1,
        "raw_state_slot_ids": 1,
        "index_q_norm_weight": 1,
        "index_k_norm_weight": 1,
        "rope_cos": 2,
        "rope_sin": 2,
    }
    kv_is_nvfp4 = query.kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv")
    if kv_is_nvfp4:
        expected_ranks["main_k_scales"] = 4
        expected_ranks["main_v_scales"] = 4
    if not isinstance(operands, FrozenMapping) or set(operands) != set(expected_ranks):
        raise ValueError("QSA query requires complete normalized ABI metadata")
    for name, rank in expected_ranks.items():
        descriptor = operands[name]
        if (
            not isinstance(descriptor, FrozenMapping)
            or set(descriptor) != {"dtype", "strides"}
            or not isinstance(descriptor["dtype"], str)
            or len(tuple(descriptor["strides"])) != rank
            or any(
                type(stride) is not int or stride <= 0
                for stride in descriptor["strides"]
            )
        ):
            raise ValueError(f"QSA {name} ABI metadata is invalid")
    expected_dtypes = {
        "request_ids": ("int32", "int64"),
        "rope_positions": ("int64",),
        "index_query": ("bfloat16",),
        "raw_index_key": ("bfloat16",),
        "main_k_cache": ("uint8",) if kv_is_nvfp4 else (query.kv_dtype,),
        "main_v_cache": ("uint8",) if kv_is_nvfp4 else (query.kv_dtype,),
        "main_block_table": ("int32",),
        "compressed_k_cache": (query.q_dtype,),
        "compressed_block_table": ("int32",),
        "raw_k_ring": ("bfloat16",),
        "raw_logical_positions": ("int64",),
        "raw_rope_positions": ("int64",),
        "raw_interval_start_positions": ("int64",),
        "raw_state_slot_ids": ("int32", "int64"),
        "index_q_norm_weight": ("bfloat16", "float32"),
        "index_k_norm_weight": ("bfloat16", "float32"),
        "rope_cos": ("bfloat16", "float32"),
        "rope_sin": ("bfloat16", "float32"),
    }
    if kv_is_nvfp4:
        expected_dtypes["main_k_scales"] = ("uint8", "float8_e4m3fn")
        expected_dtypes["main_v_scales"] = ("uint8", "float8_e4m3fn")
    for name, dtypes in expected_dtypes.items():
        if operands[name]["dtype"] not in dtypes:
            raise ValueError(f"QSA {name} ABI dtype is unsupported")
    if not isinstance(query.rms_norm_eps, float) or not query.rms_norm_eps > 0:
        raise ValueError("QSA RMS normalization epsilon must be positive")


def _validate_config(
    _query: QsaQuery,
    config: QsaConfig,
    _device: DeviceIdentity | None,
) -> None:
    if config.backend != "cutedsl":
        raise ValueError(f"unsupported QSA backend {config.backend!r}")
    if (
        not isinstance(config.sparse_gqa_direct_kv_warps, int)
        or isinstance(config.sparse_gqa_direct_kv_warps, bool)
        or config.sparse_gqa_direct_kv_warps not in (1, 2, 4)
    ):
        raise ValueError("QSA sparse_gqa_direct_kv_warps must be 1, 2, or 4")
    if (
        not isinstance(config.sparse_gqa_split_cta_cap, int)
        or isinstance(config.sparse_gqa_split_cta_cap, bool)
        or config.sparse_gqa_split_cta_cap < 0
    ):
        raise ValueError("QSA sparse_gqa_split_cta_cap must be a non-negative integer")


# The cache page counts size the caller's pools; they do not change which
# configuration is fastest, so they stay out of the selection key.
_KEY_FIELDS = frozenset(QsaQuery.__dataclass_fields__) - {
    "num_main_cache_pages",
    "num_compressed_cache_pages",
}


def _encode_query(query: QsaQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


def _distinct_split_caps(
    query: QsaQuery,
    default_cap: int,
    sm_count: int,
) -> tuple[int, ...]:
    from ._contract import _qwen_row_splits

    max_split_rows = min(query.max_q_rows, split_row_limit(query.kv_heads))
    two_wave = 2 * sm_count
    four_wave = 4 * sm_count
    ordered_caps = (
        (default_cap, 0, two_wave, four_wave)
        if default_cap in (0, two_wave, four_wave)
        else (default_cap, 0, four_wave)
    )
    seen_schedules: set[tuple[int, ...]] = set()
    distinct: list[int] = []
    for cap in ordered_caps:
        schedule = tuple(
            _qwen_row_splits(rows, query.kv_heads, split_cta_cap=cap)
            for rows in range(1, max_split_rows + 1)
        )
        if schedule in seen_schedules:
            continue
        seen_schedules.add(schedule)
        distinct.append(cap)
    return tuple(sorted(distinct))


def _parameters(query: QsaQuery, device: DeviceIdentity | None) -> ParameterSpace:
    default_cap = _default_config(query, device).sparse_gqa_split_cta_cap
    sm_count = _active_sm_count(device)
    if query.attention_splits == 0 and sm_count is not None:
        cap_values = _distinct_split_caps(query, default_cap, sm_count)
    else:
        cap_values = (default_cap,)
    values = {"sparse_gqa_split_cta_cap": cap_values}
    if query.selected_forward_fp8:
        values["sparse_gqa_direct_kv_warps"] = (FP8_DIRECT_KV_WARPS,)
    predicates = (
        (lambda choice: choice["sparse_gqa_direct_kv_warps"] == 4,)
        if _force_direct_4warps(query, device)
        else ()
    )
    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        autotune_effort=query.autotune_effort,
        predicates=predicates,
    )


TUNING = TuningContract(
    component_id="attention.qsa",
    query_schema_version=25,
    config_schema_version=23,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset(QsaConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=QsaConfig.to_dict,
    decode_config=QsaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=("cutedsl",), binding=ParameterBinding.COMPILE),
        Knob(
            name="sparse_gqa_direct_kv_warps",
            values=(1, 2, 4),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="sparse_gqa_split_cta_cap",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_parameters,
    candidate_contract_version=10,
)


__all__ = ["QsaConfig", "QsaQuery", "TUNING"]
