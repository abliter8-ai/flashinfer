"""Tunable W4A16 configuration contract for prepared expert-parallel MoE."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from itertools import product

from b12x._lib.quant.block_codec import BLOCK_CODECS, block_codec
from b12x.moe._shared.kernels.activations import (
    moe_activation_w1_rows,
    normalize_moe_activation,
)
from b12x.moe._shared.trellis_codebooks import trellis_planner_weight_bits
from b12x.preparation import (
    AutotuneEffort,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

_ALLOWED_BLOCK_SIZES: tuple[int, ...] = (8, 16, 32, 48, 64)
_ROUTED_SIZE_TARGET_FILL = 0.9
_ALLOWED_PIPELINE_STAGES: tuple[int, ...] = (2, 3, 4, 5)
_DIRECT_TOPK_WEIGHT_LAYOUTS = frozenset({"packed", "iq2_xs", "iq2_xxs", "q8_0"})
_WEIGHT_LAYOUTS = frozenset(
    {"packed", "modelopt", "trellis_t256", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
)
_COMPACT_BLOCK_LAYOUTS = (*BLOCK_CODECS, "nrv1", "nrv2")
_NRV2_ROWS_SCALE_FORMAT = "nrv2_r128"
_NRV2_ROWS_SLOT_BYTES = 128
_SCALE_FORMATS = {
    "e4m3_k16": "e4m3_k16",
    "e8m0_k32": "e8m0_k32",
    "e4m3_k32": "e4m3_k32",
    "iq2_xs": "iq2_xs",
    "iq2_xxs": "iq2_xxs",
    "q8_0": "q8_0",
    "nrv1_g128": "nrv1_g128",
    **{f"nrv2_g{g}": f"nrv2_g{g}" for g in (16, 32, 64, 128)},
    _NRV2_ROWS_SCALE_FORMAT: _NRV2_ROWS_SCALE_FORMAT,
}
_TRELLIS_DECODE_TABLES = frozenset({"auto", "compact", "full"})
_W4A16_MOE_TILES: tuple[tuple[int, int], ...] = (
    (128, 64),
    (64, 128),
    (128, 128),
    (64, 256),
)
_DEFAULT_CANONICAL_TILES: frozenset[tuple[int, int, int, int]] = frozenset(
    {
        (128, 64, 128, 64),
        (64, 128, 64, 128),
        (128, 128, 128, 128),
        (128, 128, 64, 256),
        (64, 256, 64, 256),
    }
)
_SMALL_BATCH_TILE_CONFIGS = (
    (128, 128, 256),
    (64, 128, 128),
    (128, 64, 128),
)
_LARGE_BATCH_TILE_CONFIGS = (
    (64, 256, 256),
    (64, 128, 128),
    (128, 64, 128),
)
_K32_FALLBACK_TILE_CONFIGS = ((32, 256, 128),)
_DEFAULT_MAX_SHARED_MEM = 101_376
_WIDE_MAX_SHARED_MEM = 232_448


def _device_max_shared_mem(device: DeviceIdentity | None) -> int:
    if device is None:
        return _DEFAULT_MAX_SHARED_MEM
    if int(device.compute_capability[0]) < 12:
        return _WIDE_MAX_SHARED_MEM
    return _DEFAULT_MAX_SHARED_MEM


_DEVICE_MAX_REG_BYTES = 256 * 1024
_DEFAULT_STAGES = 4

# Pure-Python copy of the static register table in w4a16/kernel/config.py so
# _tuning.py stays importable without cutlass or CUDA initialization.
_W4A16_REGS_SM121 = {
    (256, 1, 8, 8, True): 118,
    (256, 1, 16, 4, True): 118,
    (256, 1, 16, 8, True): 118,
    (256, 1, 32, 2, True): 118,
    (128, 1, 4, 8, True): 118,
    (128, 1, 8, 4, True): 120,
    (128, 1, 16, 2, True): 128,
    (256, 1, 8, 8, False): 158,
    (256, 1, 16, 4, False): 255,
    (128, 1, 4, 8, False): 154,
    (128, 1, 8, 4, False): 143,
    (128, 1, 16, 2, False): 160,
    (128, 2, 16, 2, False): 220,
    (128, 3, 16, 2, False): 255,
    (128, 4, 16, 2, False): 255,
    (256, 2, 16, 4, False): 212,
    (128, 2, 4, 8, False): 215,
    (128, 2, 8, 4, False): 214,
    (256, 2, 8, 8, False): 175,
    (256, 3, 16, 4, False): 249,
    (256, 3, 8, 8, False): 255,
    (128, 3, 4, 8, False): 249,
    (128, 3, 8, 4, False): 250,
    (256, 4, 16, 4, False): 255,
    (256, 4, 8, 8, False): 255,
    (128, 4, 4, 8, False): 255,
    (128, 4, 8, 4, False): 255,
}


def _covering_count(total: int, quantum: int) -> int:
    return (int(total) + int(quantum) - 1) // int(quantum)


def _normalize_scale_format(scale_format: str) -> str:
    try:
        return _SCALE_FORMATS[str(scale_format).lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported W4A16 scale_format {scale_format!r}") from exc


def _scale_group_size(scale_format: str) -> int:
    scale_format = _normalize_scale_format(scale_format)
    if scale_format in (_NRV2_ROWS_SCALE_FORMAT, "nrv1_g128"):
        return 128
    if scale_format.startswith("nrv2_g"):
        return int(scale_format.removeprefix("nrv2_g"))
    return 32 if scale_format in ("e8m0_k32", "e4m3_k32") else 16


def _select_route_block_size_m(m: int, topk: int, num_experts: int) -> int:
    avg_routes_per_expert = (int(m) * int(topk)) / int(num_experts)
    for routed_size in _ALLOWED_BLOCK_SIZES:
        if avg_routes_per_expert < _ROUTED_SIZE_TARGET_FILL * routed_size:
            return routed_size
    return _ALLOWED_BLOCK_SIZES[-1]


def _nrv2_tile_supported(tile_k: int, tile_n: int) -> bool:
    return (int(tile_k), int(tile_n)) in ((128, 64), (128, 128), (64, 256))


def _small_m_double_occupancy_active(
    *,
    weight_layout: str,
    scale_format: str,
    uses_m_block_8: bool,
    small_m_occupancy: int,
) -> bool:
    norm_scale = _normalize_scale_format(scale_format)
    supported_layout = (weight_layout == "packed" and norm_scale == "e4m3_k16") or (
        weight_layout == "trellis_t256" and norm_scale == "e4m3_k32"
    )
    return bool(uses_m_block_8 and supported_layout and int(small_m_occupancy) == 2)


def _resolve_pipeline_stages(
    *,
    weight_layout: str,
    tile_n: int,
    tile_k: int,
    uses_m_block_8: bool,
    pipeline_stages: int | None,
    scale_format: str,
    small_m_occupancy: int,
) -> int:
    if pipeline_stages is not None:
        return int(pipeline_stages)
    if weight_layout == "nrv1" and tile_n == 128 and tile_k == 128:
        return 3
    if weight_layout in _COMPACT_BLOCK_LAYOUTS and tile_n == 128 and tile_k == 128:
        return 2
    if (
        weight_layout in _COMPACT_BLOCK_LAYOUTS
        and uses_m_block_8
        and tile_n == 64
        and tile_k == 128
    ):
        return 3
    if _small_m_double_occupancy_active(
        weight_layout=weight_layout,
        scale_format=scale_format,
        uses_m_block_8=uses_m_block_8,
        small_m_occupancy=small_m_occupancy,
    ):
        return 3
    return _DEFAULT_STAGES


def _reduction_shared_bytes(tile_n: int, tile_k: int, uses_m_block_8: bool) -> int:
    reduction_rows = int(tile_k) // 64
    if reduction_rows == 0:
        return 0
    vectors = (7 if uses_m_block_8 else 8) + (8 if reduction_rows == 2 else 0)
    return (int(tile_n) // 2) * vectors * 16


def _shared_memory_footprint(
    *,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    scale_format: str,
    weight_layout: str,
    weight_bits: int,
    uses_m_block_8: bool,
    pipeline_stages: int | None,
    small_m_occupancy: int,
    problem_k: int = 0,
) -> int:
    cta_m = int(cta_m_blocks) * 16
    cta_n = int(tile_n)
    cta_k = int(tile_k)
    stages = _resolve_pipeline_stages(
        weight_layout=weight_layout,
        tile_n=cta_n,
        tile_k=cta_k,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        scale_format=scale_format,
        small_m_occupancy=small_m_occupancy,
    )
    activation_rows = (
        8
        if uses_m_block_8 and (stages == 3 or weight_layout in ("nrv1", "nrv2"))
        else cta_m
    )
    sh_block_meta_size = activation_rows * 16
    sh_a_size = stages * (activation_rows * cta_k) * 2
    sh_b_size = stages * (cta_k * cta_n * int(weight_bits) // 8)
    norm_scale = _normalize_scale_format(scale_format)
    if weight_layout == "nrv1":
        groups = _covering_count(cta_k, _scale_group_size(norm_scale))
        sh_b_size = stages * (cta_k * cta_n // 8 + groups * cta_n)
    elif weight_layout == "nrv2":
        if norm_scale == _NRV2_ROWS_SCALE_FORMAT:
            scale_groups = max(int(problem_k), cta_k) // 128
            sh_b_size = 2 * _NRV2_ROWS_SLOT_BYTES * cta_n + cta_n * scale_groups
        else:
            groups = _covering_count(cta_k, _scale_group_size(norm_scale))
            sh_b_size = stages * (cta_k * cta_n // 4 + groups * cta_n)
    elif weight_layout in BLOCK_CODECS:
        codec = block_codec(weight_layout)
        stage_bytes = (
            cta_k * cta_n // codec.pack_factor
            + _covering_count(cta_k, codec.block_weights) * cta_n * 2
            + cta_k // 32 * cta_n * (codec.subscale_bytes // 8)
        )
        sh_b_size = stages * stage_bytes
    sh_red_size = cta_m * (cta_n + 8) * 2
    sh_bias_size = cta_n * 2
    tmp_size = max(
        max(sh_b_size, sh_red_size), min(sh_b_size, sh_red_size) + sh_bias_size
    )
    sh_s_size = 0
    if weight_layout not in _COMPACT_BLOCK_LAYOUTS:
        sh_s_size = (
            _covering_count(cta_k, _scale_group_size(norm_scale)) * cta_n * 2 * stages
        )
    lut_size = (
        block_codec(weight_layout).lut_bytes(selectors=True)
        if weight_layout in BLOCK_CODECS
        else 0
    )
    gemm_size = tmp_size + sh_a_size + sh_s_size + sh_block_meta_size
    route_rows = 8 if uses_m_block_8 else cta_m
    gemm_size = max(
        gemm_size,
        route_rows * 16 + _reduction_shared_bytes(cta_n, cta_k, uses_m_block_8),
    )
    return gemm_size + lut_size


def _candidate_tile_fits(
    *,
    problem_n: int,
    problem_k: int,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    cta_threads: int,
    max_shared_mem: int,
    scale_format: str,
    weight_layout: str,
    weight_bits: int,
    allow_logical_tail: bool = False,
    allow_qualified_fc2_tile: bool = False,
    allow_k32_tile: bool = False,
    uses_m_block_8: bool = False,
    pipeline_stages: int | None = None,
    small_m_occupancy: int = 1,
) -> bool:
    if int(tile_k) == -1 or int(tile_n) == -1 or int(cta_threads) == -1:
        return False
    if weight_layout in _COMPACT_BLOCK_LAYOUTS and int(tile_k) > 128:
        return False
    if weight_layout in ("nrv1", "nrv2") and not _nrv2_tile_supported(tile_k, tile_n):
        return False
    norm_scale = _normalize_scale_format(scale_format)
    scale_group_size = _scale_group_size(norm_scale)
    exact_n = int(problem_n) % int(tile_n) == 0
    exact_k = int(problem_k) % int(tile_k) == 0
    exact_scale_k = int(problem_k) % scale_group_size == 0
    if not allow_logical_tail:
        if not exact_n or not exact_k:
            return False
        if not exact_scale_k or (
            int(tile_k) % scale_group_size != 0
            and weight_layout not in ("nrv1", "nrv2")
        ):
            return False
    elif (
        norm_scale != "e8m0_k32"
        or int(problem_n) % 16 != 0
        or int(problem_k) % 8 != 0
        or int(tile_n) % 16 != 0
        or int(tile_k) % scale_group_size != 0
    ):
        return False
    wide_n_fc2_tile = (
        allow_qualified_fc2_tile
        and int(tile_k) == 32
        and int(tile_n) == 512
        and int(cta_threads) == 256
    )
    k32_tile = (
        allow_k32_tile
        and weight_layout == "packed"
        and norm_scale == "e4m3_k16"
        and int(tile_k) == 32
        and int(problem_k) % 64 == 32
        and int(tile_n) == 2 * int(cta_threads)
    )
    if (
        int(tile_n) < 64
        or int(cta_threads) < 128
        or (int(tile_k) < 64 and not (wide_n_fc2_tile or k32_tile))
    ):
        return False
    smem_bytes = _shared_memory_footprint(
        cta_m_blocks=cta_m_blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        scale_format=norm_scale,
        weight_layout=weight_layout,
        weight_bits=weight_bits,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        small_m_occupancy=small_m_occupancy,
        problem_k=problem_k,
    )
    return smem_bytes <= int(max_shared_mem)


def _num_regs(
    *,
    cta_threads: int,
    cta_m_blocks: int,
    cta_n_blocks: int,
    cta_k_blocks: int,
    uses_m_block_8: bool,
    weight_layout: str,
    pipeline_stages: int | None = None,
) -> int:
    key = (
        int(cta_threads),
        int(cta_m_blocks),
        int(cta_n_blocks),
        int(cta_k_blocks),
        bool(uses_m_block_8),
    )
    if weight_layout in ("nrv1", "nrv2"):
        if key == (256, 1, 8, 8, True) and (
            pipeline_stages in (None, 2)
            or (weight_layout == "nrv1" and pipeline_stages == 3)
        ):
            return 128
        if key == (128, 1, 4, 8, True) and pipeline_stages in (None, 2, 3, 4, 5):
            return 128
        return 255
    if weight_layout in _COMPACT_BLOCK_LAYOUTS:
        if uses_m_block_8 and (
            cta_threads == 256 or (cta_n_blocks == 4 and cta_k_blocks == 8)
        ):
            return 128
        return 255
    return _W4A16_REGS_SM121[key]


def _determine_blocks_per_sm(
    *,
    problem_m: int,
    problem_n: int,
    top_k: int,
    cta_threads: int,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    uses_m_block_8: bool,
    sms: int,
    max_shared_mem: int,
    scale_format: str,
    weight_layout: str,
    weight_bits: int,
    small_m_occupancy: int,
    problem_k: int = 0,
) -> int:
    num_regs = _num_regs(
        cta_threads=cta_threads,
        cta_m_blocks=cta_m_blocks,
        cta_n_blocks=tile_n // 16,
        cta_k_blocks=tile_k // 16,
        uses_m_block_8=uses_m_block_8,
        weight_layout=weight_layout,
        pipeline_stages=None,
    )
    register_bytes = max(num_regs, 1) * int(cta_threads) * 4
    smem_bytes = _shared_memory_footprint(
        cta_m_blocks=cta_m_blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        scale_format=scale_format,
        weight_layout=weight_layout,
        weight_bits=weight_bits,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=None,
        small_m_occupancy=small_m_occupancy,
        problem_k=problem_k,
    )
    blocks_per_sm_limit = min(
        _DEVICE_MAX_REG_BYTES // register_bytes,
        int(max_shared_mem) // (smem_bytes + 1536),
    )
    norm_scale = _normalize_scale_format(scale_format)
    if uses_m_block_8 and weight_layout == "modelopt" and norm_scale == "e8m0_k32":
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 2), 1)
    elif uses_m_block_8 and weight_layout not in _COMPACT_BLOCK_LAYOUTS:
        blocks_per_sm_limit = (
            min(blocks_per_sm_limit, 2)
            if _small_m_double_occupancy_active(
                weight_layout=weight_layout,
                scale_format=norm_scale,
                uses_m_block_8=uses_m_block_8,
                small_m_occupancy=small_m_occupancy,
            )
            else 1
        )
    elif uses_m_block_8:
        block_limit = 4 if tile_n == 64 and tile_k == 128 else 2
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, block_limit), 1)
    elif cta_m_blocks == 1:
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 4), 1)
    else:
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 2), 1)

    work_cta_count = (int(problem_n) // int(tile_n)) * int(problem_m) * int(top_k) * 4
    if (
        not (weight_layout in _COMPACT_BLOCK_LAYOUTS and uses_m_block_8)
        and work_cta_count < int(sms) * blocks_per_sm_limit
    ):
        blocks_per_sm_limit = max(work_cta_count // int(sms), 1)
    return int(blocks_per_sm_limit)


def _select_tile_config(
    *,
    problem_m: int,
    problem_n: int,
    problem_k: int,
    top_k: int,
    moe_block_size: int,
    sms: int,
    max_shared_mem: int,
    required_cta_threads: int | None = None,
    scale_format: str,
    weight_layout: str,
    weight_bits: int,
    allow_logical_tail: bool,
    small_m_occupancy: int,
) -> tuple[int, int, int, int] | None:
    cta_m_blocks = _covering_count(moe_block_size, 16)
    uses_m_block_8 = moe_block_size == 8
    configs = (
        _LARGE_BATCH_TILE_CONFIGS if cta_m_blocks > 1 else _SMALL_BATCH_TILE_CONFIGS
    )
    candidates = tuple((config, False) for config in configs)
    if (
        weight_layout == "packed"
        and not allow_logical_tail
        and int(problem_k) % 64 == 32
    ):
        candidates += tuple((config, True) for config in _K32_FALLBACK_TILE_CONFIGS)
    best_occupancy = 0
    best_tile_config: tuple[int, int, int, int] | None = None
    for (tile_k, tile_n, cta_threads), k32_fallback in candidates:
        if required_cta_threads is not None and int(cta_threads) != int(
            required_cta_threads
        ):
            continue
        if not _candidate_tile_fits(
            problem_n=problem_n,
            problem_k=problem_k,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=cta_threads,
            max_shared_mem=int(max_shared_mem) - 512,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_logical_tail,
            allow_k32_tile=k32_fallback,
            uses_m_block_8=uses_m_block_8,
            small_m_occupancy=small_m_occupancy,
        ):
            continue
        occupancy_problem_n = (
            _covering_count(int(problem_n), int(tile_n)) * int(tile_n)
            if allow_logical_tail
            else int(problem_n)
        )
        blocks_per_sm_limit = _determine_blocks_per_sm(
            problem_m=problem_m,
            problem_n=occupancy_problem_n,
            top_k=top_k,
            cta_threads=cta_threads,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            uses_m_block_8=uses_m_block_8,
            sms=sms,
            max_shared_mem=max_shared_mem,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            small_m_occupancy=small_m_occupancy,
            problem_k=problem_k,
        )
        occupancy = blocks_per_sm_limit * (
            cta_threads if weight_layout in _COMPACT_BLOCK_LAYOUTS else 1
        )
        if occupancy > best_occupancy:
            best_occupancy = occupancy
            best_tile_config = (tile_k, tile_n, cta_threads, blocks_per_sm_limit)
    return best_tile_config


@dataclass(frozen=True, kw_only=True)
class EpMoeQuery:
    max_tokens: int
    num_tokens: int
    top_k: int
    num_experts: int
    local_num_experts: int
    hidden_size: int
    intermediate_size: int
    activation: str
    apply_router_weight_on_input: bool
    swiglu_limit: float | None
    swiglu_alpha: float
    swiglu_beta: float
    route_ids_dtype: str
    fast_math: bool
    reserve_sms: int = 0
    weight_layout: str = "packed"
    scale_format: str = "e4m3_k16"
    w13_layout: str = "w13"
    trellis_bits: int | float | None = None
    trellis_tile_config: tuple[int, int, int, int] | None = None
    trellis_pair_kinds: tuple[str, ...] | None = None
    intermediate_hadamard: bool = False
    trellis_decode_table: str = "auto"
    small_m_occupancy_env: int | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)


@dataclass(frozen=True, kw_only=True)
class EpMoeConfig:
    """Prepared launch configuration for replicated-input W4A16 EP MoE."""

    backend: str = "w4a16"
    route_mode: str = "packed"
    block_size_m: int | None = None
    tile_config: tuple[int, int, int, int] | None = None
    pipeline_stages: int | None = None
    small_m_occupancy: int = 1
    packed_schedule: str = "fused"

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "EpMoeConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"ep_moe config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        tiles = payload["tile_config"]
        if tiles is not None:
            if not isinstance(tiles, (tuple, list)) or len(tiles) != 4:
                raise ValueError("tile_config must be a 4-tuple of integers or None")
            if any(type(v) is not int for v in tiles):
                raise ValueError("tile_config entries must be integers")
            tiles = tuple(int(v) for v in tiles)
        return cls(
            backend=payload["backend"],
            route_mode=payload["route_mode"],
            block_size_m=payload["block_size_m"],
            tile_config=tiles,
            pipeline_stages=payload["pipeline_stages"],
            small_m_occupancy=payload["small_m_occupancy"],
            packed_schedule=payload["packed_schedule"],
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _direct_topk_routes_for_fields(
    num_tokens: int,
    route_ids_dtype: str,
    weight_layout: str | None,
) -> bool:
    return (
        int(num_tokens) <= 8
        and route_ids_dtype in {"int32", "int64"}
        and (weight_layout or "packed") in _DIRECT_TOPK_WEIGHT_LAYOUTS
    )


def _direct_topk_routes_supported(query: EpMoeQuery) -> bool:
    return _direct_topk_routes_for_fields(
        query.num_tokens, query.route_ids_dtype, query.weight_layout
    )


def _weight_bits_for_query(query: EpMoeQuery) -> int:
    if query.weight_layout == "trellis_t256":
        return trellis_planner_weight_bits(
            3 if query.trellis_bits is None else query.trellis_bits
        )
    return 4


def _allow_native_logical_tail(query: EpMoeQuery) -> bool:
    return (
        query.weight_layout == "modelopt"
        and _normalize_scale_format(query.scale_format) == "e8m0_k32"
        and (
            int(query.intermediate_size) % 128 != 0 or int(query.hidden_size) % 128 != 0
        )
    )


def _fc1_problem_n(query: EpMoeQuery) -> int:
    if (
        query.weight_layout == "trellis_t256"
        and query.w13_layout == "trellis_t256_proj"
    ):
        return int(query.intermediate_size)
    return moe_activation_w1_rows(query.activation, int(query.intermediate_size))


def _trellis_coupled_layout(query: EpMoeQuery) -> bool:
    return query.weight_layout == "trellis_t256" and (
        bool(query.intermediate_hadamard) or bool(query.trellis_pair_kinds)
    )


def _small_m_occupancy_2_layout_supported(query: EpMoeQuery) -> bool:
    norm_scale = _normalize_scale_format(query.scale_format)
    if query.weight_layout == "packed" and norm_scale == "e4m3_k16":
        return True
    if (
        query.weight_layout == "trellis_t256"
        and norm_scale == "e4m3_k32"
        and not query.intermediate_hadamard
        and not query.trellis_pair_kinds
        and query.trellis_decode_table != "full"
    ):
        return True
    return False


def _split_packed_schedule_supported(query: EpMoeQuery) -> bool:
    activation = normalize_moe_activation(query.activation)
    norm_scale = _normalize_scale_format(query.scale_format)
    if (
        query.weight_layout == "packed"
        and norm_scale == "e8m0_k32"
        and activation in {"silu", "situ", "swigluoai_uninterleave"}
    ):
        return True
    if (
        query.weight_layout in {"nrv1", "nrv2"}
        and activation == "relu2"
        and int(query.num_tokens) * int(query.top_k) <= 65535
    ):
        return True
    return False


def _resolve_block_size_m(query: EpMoeQuery, block_size_m: int | None) -> int:
    if block_size_m is not None:
        return int(block_size_m)
    return _select_route_block_size_m(query.num_tokens, query.top_k, query.num_experts)


def _resolve_default_tile_config(
    query: EpMoeQuery,
    device: DeviceIdentity | None,
    *,
    block_size_m: int,
    small_m_occupancy: int,
) -> tuple[int, int, int, int] | None:
    if query.trellis_tile_config is not None:
        return tuple(int(v) for v in query.trellis_tile_config)
    sms = int(device.sm_count) if device is not None and device.sm_count > 0 else 120
    max_shared_mem = _device_max_shared_mem(device)
    fc1_cols = _fc1_problem_n(query)
    routed_rows = int(query.num_tokens) * int(query.top_k)
    weight_bits = _weight_bits_for_query(query)
    allow_tail = _allow_native_logical_tail(query)
    fc1 = _select_tile_config(
        problem_m=query.num_tokens,
        problem_n=fc1_cols,
        problem_k=query.hidden_size,
        top_k=query.top_k,
        moe_block_size=block_size_m,
        sms=sms,
        max_shared_mem=max_shared_mem,
        scale_format=query.scale_format,
        weight_layout=query.weight_layout,
        weight_bits=weight_bits,
        allow_logical_tail=allow_tail,
        small_m_occupancy=small_m_occupancy,
    )
    fc2 = _select_tile_config(
        problem_m=routed_rows,
        problem_n=query.hidden_size,
        problem_k=query.intermediate_size,
        top_k=1,
        moe_block_size=block_size_m,
        sms=sms,
        max_shared_mem=max_shared_mem,
        scale_format=query.scale_format,
        weight_layout=query.weight_layout,
        weight_bits=weight_bits,
        allow_logical_tail=allow_tail,
        small_m_occupancy=small_m_occupancy,
    )
    if fc1 is None or fc2 is None:
        return None
    if fc1[2] != fc2[2]:
        common = min(fc1[2], fc2[2])
        fc1 = _select_tile_config(
            problem_m=query.num_tokens,
            problem_n=fc1_cols,
            problem_k=query.hidden_size,
            top_k=query.top_k,
            moe_block_size=block_size_m,
            sms=sms,
            max_shared_mem=max_shared_mem,
            required_cta_threads=common,
            scale_format=query.scale_format,
            weight_layout=query.weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_tail,
            small_m_occupancy=small_m_occupancy,
        )
        fc2 = _select_tile_config(
            problem_m=routed_rows,
            problem_n=query.hidden_size,
            problem_k=query.intermediate_size,
            top_k=1,
            moe_block_size=block_size_m,
            sms=sms,
            max_shared_mem=max_shared_mem,
            required_cta_threads=common,
            scale_format=query.scale_format,
            weight_layout=query.weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_tail,
            small_m_occupancy=small_m_occupancy,
        )
        if fc1 is None or fc2 is None or fc1[2] != fc2[2]:
            return None
    fc1_tile_k, fc1_tile_n, fc1_cta_threads = fc1[0], fc1[1], fc1[2]
    fc2_tile_k, fc2_tile_n = fc2[0], fc2[1]
    # Mirror w4a16/kernel/fused_launch.py packed small-M FC2 wide-N override.
    if (
        query.weight_layout == "packed"
        and int(block_size_m) == 8
        and int(query.num_tokens) <= 8
        and int(query.hidden_size) % 256 == 0
        and fc2_tile_n == 128
        and fc1_cta_threads == 256
    ):
        wide_fc2_tile_k = 64
        if _candidate_tile_fits(
            problem_n=query.hidden_size,
            problem_k=query.intermediate_size,
            cta_m_blocks=_covering_count(block_size_m, 16),
            tile_n=256,
            tile_k=wide_fc2_tile_k,
            cta_threads=256,
            max_shared_mem=int(max_shared_mem) - 512,
            scale_format=query.scale_format,
            weight_layout=query.weight_layout,
            weight_bits=weight_bits,
            small_m_occupancy=small_m_occupancy,
        ):
            fc2_tile_n = 256
            fc2_tile_k = wide_fc2_tile_k
    return (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n)


def _tiles_fit_query(
    query: EpMoeQuery,
    *,
    tiles: tuple[int, int, int, int],
    block_size_m: int,
    pipeline_stages: int | None,
    small_m_occupancy: int,
    max_shared_mem: int = _DEFAULT_MAX_SHARED_MEM,
) -> bool:
    fc1_k, fc1_n, fc2_k, fc2_n = tiles
    fc1_threads = (fc1_n * fc1_k) // 64
    fc2_threads = (fc2_n * fc2_k) // 64
    if fc1_threads != fc2_threads:
        return False
    cta_m_blocks = _covering_count(block_size_m, 16)
    weight_bits = _weight_bits_for_query(query)
    allow_tail = _allow_native_logical_tail(query)
    fc1_problem_n = _fc1_problem_n(query)
    for is_fc2, prob_n, prob_k, tk, tn in (
        (False, fc1_problem_n, query.hidden_size, fc1_k, fc1_n),
        (True, query.hidden_size, query.intermediate_size, fc2_k, fc2_n),
    ):
        if not _candidate_tile_fits(
            problem_n=prob_n,
            problem_k=prob_k,
            cta_m_blocks=cta_m_blocks,
            tile_n=tn,
            tile_k=tk,
            cta_threads=fc1_threads,
            max_shared_mem=int(max_shared_mem) - 512,
            scale_format=query.scale_format,
            weight_layout=query.weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_tail,
            allow_qualified_fc2_tile=is_fc2,
            allow_k32_tile=is_fc2,
            uses_m_block_8=block_size_m == 8,
            pipeline_stages=pipeline_stages,
            small_m_occupancy=small_m_occupancy,
        ):
            return False
    return True


_W13_LAYOUTS = frozenset({"w13", "w31", "packed", "trellis_t256_proj"})


def _validate_query(query: EpMoeQuery, device: DeviceIdentity | None) -> None:
    del device
    if not isinstance(query, EpMoeQuery):
        raise TypeError("query must be EpMoeQuery")
    if not isinstance(query.autotune_effort, str) or query.autotune_effort not in {
        "off",
        "default",
        "audit",
    }:
        raise ValueError("autotune_effort must be canonical off, default, or audit")
    AutotuneEffort(query.autotune_effort)
    if query.max_tokens <= 0 or query.num_tokens <= 0:
        raise ValueError("max_tokens and num_tokens must be positive")
    if query.num_tokens > query.max_tokens:
        raise ValueError("num_tokens cannot exceed max_tokens")
    if query.top_k <= 0 or query.num_experts <= 0 or query.local_num_experts <= 0:
        raise ValueError("top_k, num_experts, and local_num_experts must be positive")
    if query.top_k > query.num_experts:
        raise ValueError("top_k cannot exceed num_experts")
    if query.local_num_experts > query.num_experts:
        raise ValueError("local_num_experts cannot exceed num_experts")
    if query.hidden_size <= 0 or query.intermediate_size <= 0:
        raise ValueError("hidden_size and intermediate_size must be positive")
    if (
        isinstance(query.reserve_sms, bool)
        or not isinstance(query.reserve_sms, int)
        or query.reserve_sms < 0
    ):
        raise ValueError("reserve_sms must be a non-negative integer")
    if query.route_ids_dtype not in {"int32", "int64"}:
        raise ValueError("route_ids_dtype must be int32 or int64")
    if query.weight_layout not in _WEIGHT_LAYOUTS:
        raise ValueError(f"unsupported W4A16 weight_layout {query.weight_layout!r}")
    if (
        not isinstance(query.scale_format, str)
        or query.scale_format not in _SCALE_FORMATS
    ):
        raise ValueError(
            f"scale_format must be a canonical W4A16 scale format, got {query.scale_format!r}"
        )
    if not isinstance(query.w13_layout, str) or query.w13_layout not in _W13_LAYOUTS:
        raise ValueError(f"unsupported W4A16 w13_layout {query.w13_layout!r}")
    if not isinstance(query.activation, str):
        raise TypeError("activation must be a string")
    activation = normalize_moe_activation(query.activation)
    if query.activation != activation:
        raise ValueError(
            f"activation must be canonical {activation!r}, got {query.activation!r}"
        )
    if activation == "clamped_relu2":
        raise ValueError("W4A16 does not support activation=clamped_relu2")
    if query.trellis_decode_table not in _TRELLIS_DECODE_TABLES:
        raise ValueError("trellis_decode_table must be auto, compact, or full")
    if query.small_m_occupancy_env is not None and (
        type(query.small_m_occupancy_env) is not int
        or query.small_m_occupancy_env not in (1, 2)
    ):
        raise ValueError("small_m_occupancy_env must be None, 1, or 2")
    if query.trellis_tile_config is not None and (
        not isinstance(query.trellis_tile_config, tuple)
        or len(query.trellis_tile_config) != 4
        or any(type(v) is not int or v <= 0 for v in query.trellis_tile_config)
    ):
        raise ValueError("trellis_tile_config must be a 4-tuple of positive integers")


def default_config(
    query: EpMoeQuery, device: DeviceIdentity | None = None
) -> EpMoeConfig:
    del device
    route_mode = "direct" if _direct_topk_routes_supported(query) else "packed"
    default_bsm = _select_route_block_size_m(
        query.num_tokens, query.top_k, query.num_experts
    )
    default_occ = 1
    if (
        query.weight_layout != "trellis_t256"
        and query.small_m_occupancy_env == 2
        and default_bsm == 8
        and _small_m_occupancy_2_layout_supported(query)
    ):
        default_occ = 2
    return EpMoeConfig(
        backend="w4a16",
        route_mode=route_mode,
        block_size_m=None,
        tile_config=None,
        pipeline_stages=None,
        small_m_occupancy=default_occ,
        packed_schedule="fused",
    )


def validate_config(
    query: EpMoeQuery,
    config: EpMoeConfig,
    device: DeviceIdentity | None = None,
) -> None:
    if not isinstance(config, EpMoeConfig):
        raise TypeError("config must be EpMoeConfig")
    if config.backend != "w4a16":
        raise ValueError(f"unsupported moe.ep_moe backend {config.backend!r}")
    if config.route_mode not in ("direct", "packed"):
        raise ValueError(f"unsupported ep_moe route_mode {config.route_mode!r}")
    if config.route_mode == "direct" and not _direct_topk_routes_supported(query):
        raise ValueError(
            "direct route_mode requires num_tokens <= 8 and a supported weight_layout"
        )
    if config.packed_schedule not in ("fused", "split"):
        raise ValueError(
            f"unsupported ep_moe packed_schedule {config.packed_schedule!r}"
        )
    if config.packed_schedule == "split":
        if config.route_mode != "packed":
            raise ValueError("packed_schedule=split requires route_mode=packed")
        if not _split_packed_schedule_supported(query):
            raise ValueError(
                "packed_schedule=split requires packed BF16 gated MXFP4 "
                "(e8m0_k32) or ungated NRV1/NRV2 ReLU2 weights"
            )
    if config.block_size_m is not None and (
        type(config.block_size_m) is not int
        or config.block_size_m not in _ALLOWED_BLOCK_SIZES
    ):
        raise ValueError(
            f"block_size_m must be None or one of {_ALLOWED_BLOCK_SIZES}, "
            f"got {config.block_size_m!r}"
        )
    default_bsm = _select_route_block_size_m(
        query.num_tokens, query.top_k, query.num_experts
    )
    if config.route_mode == "direct" and config.block_size_m not in (
        None,
        8,
        default_bsm,
    ):
        raise ValueError(
            "direct route_mode requires block_size_m=None, 8, or the default route block"
        )
    if config.pipeline_stages is not None and (
        type(config.pipeline_stages) is not int
        or config.pipeline_stages not in _ALLOWED_PIPELINE_STAGES
    ):
        raise ValueError(
            f"pipeline_stages must be None or one of {_ALLOWED_PIPELINE_STAGES}, "
            f"got {config.pipeline_stages!r}"
        )
    if type(config.small_m_occupancy) is not int or config.small_m_occupancy not in (
        1,
        2,
    ):
        raise ValueError("small_m_occupancy must be 1 or 2")
    resolved_bsm = _resolve_block_size_m(query, config.block_size_m)
    if config.small_m_occupancy == 2:
        if resolved_bsm != 8:
            raise ValueError("small_m_occupancy=2 requires an M8 route block")
        if not _small_m_occupancy_2_layout_supported(query):
            raise ValueError(
                "small_m_occupancy=2 requires packed NVFP4 (e4m3_k16) or "
                "uniform trellis_t256 (e4m3_k32) without full decode tables"
            )
        if config.pipeline_stages is not None and config.pipeline_stages > 3:
            raise ValueError("small_m_occupancy=2 requires at most 3 pipeline stages")

    max_shared_mem = _device_max_shared_mem(device)
    coupled_trellis = _trellis_coupled_layout(query)
    if config.tile_config is not None:
        tiles = config.tile_config
        if (
            not isinstance(tiles, tuple)
            or len(tiles) != 4
            or any(type(v) is not int for v in tiles)
        ):
            raise ValueError("tile_config must be a 4-tuple of integers")
        if coupled_trellis:
            if (
                query.trellis_tile_config is not None
                and tiles != query.trellis_tile_config
            ):
                raise ValueError(
                    "tile_config cannot override a coupled trellis_tile_config"
                )
            if query.trellis_tile_config is None:
                raise ValueError(
                    "explicit tile_config is not supported for coupled trellis_t256 layouts"
                )
        if tiles != query.trellis_tile_config and (
            tiles[:2] not in _W4A16_MOE_TILES or tiles[2:] not in _W4A16_MOE_TILES
        ):
            raise ValueError(f"unsupported W4A16 tile_config {tiles!r}")
        if tiles[0] * tiles[1] != tiles[2] * tiles[3]:
            raise ValueError("fused W4A16 FC1/FC2 thread counts must match")
        if not _tiles_fit_query(
            query,
            tiles=tiles,
            block_size_m=resolved_bsm,
            pipeline_stages=config.pipeline_stages,
            small_m_occupancy=config.small_m_occupancy,
            max_shared_mem=max_shared_mem,
        ):
            raise ValueError(
                "W4A16 tile_config/pipeline_stages exceeds geometry or SMEM limits"
            )
    else:
        resolved_tile = _resolve_default_tile_config(
            query,
            device,
            block_size_m=resolved_bsm,
            small_m_occupancy=config.small_m_occupancy,
        )
        if resolved_tile is None:
            raise ValueError(
                "no valid W4A16 tile config fits this ep_moe geometry at "
                f"block_size_m={resolved_bsm}"
            )
        if not _tiles_fit_query(
            query,
            tiles=resolved_tile,
            block_size_m=resolved_bsm,
            pipeline_stages=config.pipeline_stages,
            small_m_occupancy=config.small_m_occupancy,
            max_shared_mem=max_shared_mem,
        ):
            raise ValueError(
                "heuristic W4A16 tile with requested pipeline_stages exceeds SMEM limits"
            )


def _equivalence_key(
    query: EpMoeQuery,
    device: DeviceIdentity | None,
    config: EpMoeConfig,
) -> tuple[object, ...]:
    resolved_bsm = _resolve_block_size_m(query, config.block_size_m)
    effective_occ = (
        config.small_m_occupancy
        if (resolved_bsm == 8 and _small_m_occupancy_2_layout_supported(query))
        else 1
    )
    resolved_tile = (
        config.tile_config
        if config.tile_config is not None
        else _resolve_default_tile_config(
            query,
            device,
            block_size_m=resolved_bsm,
            small_m_occupancy=effective_occ,
        )
    )
    if resolved_tile is not None:
        fc1_k, fc1_n, fc2_k, fc2_n = resolved_tile
        fc1_stages = _resolve_pipeline_stages(
            weight_layout=query.weight_layout,
            tile_n=fc1_n,
            tile_k=fc1_k,
            uses_m_block_8=resolved_bsm == 8,
            pipeline_stages=config.pipeline_stages,
            scale_format=query.scale_format,
            small_m_occupancy=effective_occ,
        )
        fc2_stages = _resolve_pipeline_stages(
            weight_layout=query.weight_layout,
            tile_n=fc2_n,
            tile_k=fc2_k,
            uses_m_block_8=resolved_bsm == 8,
            pipeline_stages=config.pipeline_stages,
            scale_format=query.scale_format,
            small_m_occupancy=effective_occ,
        )
        resolved_stages: tuple[int, int] | int | None = (fc1_stages, fc2_stages)
    else:
        resolved_stages = config.pipeline_stages
    packed_schedule = (
        config.packed_schedule if config.route_mode == "packed" else "fused"
    )
    return (
        config.backend,
        config.route_mode,
        resolved_bsm,
        resolved_tile,
        resolved_stages,
        effective_occ,
        packed_schedule,
    )


def _legal_tile_pairs(
    query: EpMoeQuery,
) -> tuple[tuple[int, int, int, int] | None, ...]:
    if _trellis_coupled_layout(query):
        return (None,)
    if query.weight_layout in ("nrv1", "nrv2"):
        base_tiles = tuple(
            t for t in _W4A16_MOE_TILES if _nrv2_tile_supported(t[0], t[1])
        )
    else:
        base_tiles = _W4A16_MOE_TILES
    pairs = tuple(
        a + b for a, b in product(base_tiles, repeat=2) if a[0] * a[1] == b[0] * b[1]
    )
    return (None, *pairs)


def _default_block_band(default_bsm: int) -> frozenset[int | None]:
    idx = _ALLOWED_BLOCK_SIZES.index(default_bsm)
    band = {
        _ALLOWED_BLOCK_SIZES[i]
        for i in range(max(0, idx - 1), min(len(_ALLOWED_BLOCK_SIZES), idx + 2))
    }
    return frozenset({None, *band})


def _parameters(query: EpMoeQuery, device: DeviceIdentity | None) -> ParameterSpace:
    default = default_config(query, device)
    default_bsm = _select_route_block_size_m(
        query.num_tokens, query.top_k, query.num_experts
    )
    route_modes = (
        ("direct", "packed") if _direct_topk_routes_supported(query) else ("packed",)
    )
    occ_supported = _small_m_occupancy_2_layout_supported(query)
    env_occ = (
        query.small_m_occupancy_env if query.weight_layout != "trellis_t256" else None
    )
    if env_occ == 1:
        occ_values: tuple[int, ...] = (1,)
    elif occ_supported:
        occ_values = (1, 2)
    else:
        occ_values = (1,)
    packed_schedules = (
        ("fused", "split") if _split_packed_schedule_supported(query) else ("fused",)
    )
    tile_values = _legal_tile_pairs(query)
    default_blocks = _default_block_band(default_bsm)
    default_occ = default.small_m_occupancy

    def _default_efficiency(p: Mapping[str, object]) -> bool:
        route_mode = p["route_mode"]
        block_size_m = p["block_size_m"]
        tile_config = p["tile_config"]
        pipeline_stages = p["pipeline_stages"]
        occ = p["small_m_occupancy"]
        packed_schedule = p["packed_schedule"]

        if (
            route_mode == default.route_mode
            and block_size_m == default.block_size_m
            and tile_config == default.tile_config
            and pipeline_stages == default.pipeline_stages
            and occ == default.small_m_occupancy
            and packed_schedule == default.packed_schedule
        ):
            return True

        if (
            query.num_tokens == 1
            and default.route_mode == "direct"
            and route_mode != "direct"
        ):
            return False

        if route_mode == "packed" and block_size_m not in default_blocks:
            return False

        is_primary_block = (
            route_mode == "direct"
            or block_size_m is None
            or block_size_m == default_bsm
        )

        # Split packed schedule races cleanly on the primary packed anchor.
        if packed_schedule == "split":
            return bool(
                is_primary_block
                and tile_config is None
                and pipeline_stages is None
                and occ == default_occ
            )

        # Canonical tile sweep on the primary block/pipeline/occupancy anchor.
        if tile_config is not None:
            return bool(
                is_primary_block
                and tile_config in _DEFAULT_CANONICAL_TILES
                and pipeline_stages is None
                and occ == default_occ
            )

        # Heuristic-tile candidates: race route_mode, neighbor block sizes,
        # small_m_occupancy (at M8), and 3/4-stage pipeline depths on the
        # primary block (or 2/3-stage when small_m_occupancy=2).
        if pipeline_stages is not None:
            if not is_primary_block:
                return False
            if occ == 2:
                return pipeline_stages in (2, 3)
            return pipeline_stages in (3, 4)

        return True

    predicates = ()
    if env_occ == 2 and occ_supported:
        predicates = (
            lambda p: (
                _resolve_block_size_m(query, p["block_size_m"]) != 8
                or p["small_m_occupancy"] == 2
            ),
        )

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": ("w4a16",),
            "route_mode": route_modes,
            "block_size_m": (None, *_ALLOWED_BLOCK_SIZES),
            "tile_config": tile_values,
            "pipeline_stages": (None, *_ALLOWED_PIPELINE_STAGES),
            "small_m_occupancy": occ_values,
            "packed_schedule": packed_schedules,
        },
        predicates=predicates,
        efficiency_predicates=(_default_efficiency,),
        autotune_effort=query.autotune_effort,
    )


def _materialize(
    query: EpMoeQuery, device: DeviceIdentity | None, choice
) -> EpMoeConfig:
    base = default_config(query, device)
    return EpMoeConfig(**{**base.to_dict(), **dict(choice)})


TUNING: TuningContract[EpMoeQuery, EpMoeConfig] = TuningContract(
    component_id="moe.ep_moe",
    query_schema_version=23,
    config_schema_version=23,
    candidate_contract_version=2,
    query_fields=frozenset(f.name for f in fields(EpMoeQuery)),
    config_fields=frozenset(f.name for f in fields(EpMoeConfig)),
    encode_query=asdict,
    encode_config=EpMoeConfig.to_dict,
    decode_config=EpMoeConfig.from_config,
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="backend", values=("w4a16",), binding=ParameterBinding.COMPILE),
        Knob(
            name="route_mode",
            values=("direct", "packed"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="block_size_m",
            values=(None, *_ALLOWED_BLOCK_SIZES),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"route_mode": "packed"}),
            otherwise=None,
        ),
        Knob(
            name="tile_config",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="pipeline_stages",
            values=(None, *_ALLOWED_PIPELINE_STAGES),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="small_m_occupancy",
            values=(1, 2),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="packed_schedule",
            values=("fused", "split"),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"route_mode": "packed"}),
            otherwise="fused",
        ),
    ),
    parameters=_parameters,
    materialize=_materialize,
    equivalence_key=_equivalence_key,
)

__all__ = ["TUNING", "EpMoeConfig", "EpMoeQuery"]
