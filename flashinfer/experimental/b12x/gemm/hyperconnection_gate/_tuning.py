"""Legal fused tiles and existing projection implementations for stream gating."""

from dataclasses import asdict, dataclass, fields

from b12x.preparation import Knob, ParameterBinding, ParameterSpace, TuningContract
from ..bf16_gemv._tuning import GemvConfig, GemvQuery, TUNING as GEMV_TUNING


@dataclass(frozen=True, kw_only=True)
class Query:
    max_rows: int
    hidden_size: int
    streams: int
    rank: int


@dataclass(frozen=True, kw_only=True)
class Config:
    implementation: str = "fused"
    tile_m: int = 32
    tile_h: int = 32
    tile_k: int = 64
    num_warps: int = 4
    num_stages: int = 3
    rows_per_tile: int = 8
    block_threads: int = 128
    gate_block: int = 256


def projection_query(query):
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        output_dtype="bfloat16",
        max_rows=query.max_rows,
        in_features=query.rank,
        out_features=query.streams * query.hidden_size,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_contiguous=True,
        output_aligned=True,
    )


def projection_config(config):
    return GemvConfig(
        backend=config.implementation,
        rows_per_tile=config.rows_per_tile,
        block_threads=config.block_threads,
    )


def validate_query(query, device):
    if not isinstance(query, Query):
        raise TypeError("hyperconnection gate query must be Query")
    if any(type(v) is not int or v <= 0 for v in asdict(query).values()):
        raise ValueError("hyperconnection gate dimensions must be positive integers")
    if query.streams not in (1, 2, 4, 8):
        raise ValueError("hyperconnection gate supports 1, 2, 4, or 8 streams")
    if query.rank % 16:
        raise ValueError("hyperconnection gate rank must be a multiple of 16")
    if query.hidden_size > 65536 or query.max_rows >= 2**31 or query.rank >= 2**31:
        raise ValueError(
            "hyperconnection gate hidden width, rank, or row capacity exceeds supported indexing"
        )


_SM120_MAX_SMEM_BYTES = 101_376
_CUDA_MAX_GRID_Y = 65_535
_TRITON_MAX_GRID_PRODUCT = 2**31 - 1


def _valid_gate_blocks(hidden_size: int) -> tuple[int, ...]:
    covering = 1 << (hidden_size - 1).bit_length()
    return tuple(
        sorted(
            {
                256,
                *(
                    1 << e
                    for e in range(covering.bit_length())
                    if 1 << e >= min(32, covering)
                ),
            }
        )
    )


def _fused_smem_bytes(
    streams: int, tile_m: int, tile_h: int, tile_k: int, num_stages: int
) -> int:
    """Shared memory bytes for pipelined BF16 source and weight tiles."""
    return (tile_m + streams * tile_h) * tile_k * 2 * (num_stages - 1)


def _grid_supported(
    query: Query,
    implementation: str,
    tile_m: int,
    tile_h: int,
    gate_block: int,
) -> bool:
    if implementation == "fused":
        grid_x = (query.max_rows + tile_m - 1) // tile_m
        grid_y = (query.hidden_size + tile_h - 1) // tile_h
    else:
        grid_x = query.max_rows
        grid_y = (query.hidden_size + gate_block - 1) // gate_block
    return (
        grid_x <= _TRITON_MAX_GRID_PRODUCT
        and grid_y <= _CUDA_MAX_GRID_Y
        and grid_x * grid_y <= _TRITON_MAX_GRID_PRODUCT
    )


def _fused_tile_supported(
    query: Query, tile_m: int, tile_h: int, tile_k: int, num_stages: int
) -> bool:
    return (
        tile_m * tile_h * query.streams <= 16384
        and _fused_smem_bytes(query.streams, tile_m, tile_h, tile_k, num_stages)
        <= _SM120_MAX_SMEM_BYTES
        and _grid_supported(query, "fused", tile_m, tile_h, 256)
    )


def _select_gate_block(query: Query, preferred: int = 256) -> int:
    blocks = _valid_gate_blocks(query.hidden_size)
    if preferred in blocks and _grid_supported(query, "torch", 32, 32, preferred):
        return preferred
    for block in blocks:
        if _grid_supported(query, "torch", 32, 32, block):
            return block
    raise ValueError("hyperconnection gate launch grid exceeds int32 grid product")


def _fused_supported(device):
    return device is None or device.compute_capability in ((12, 0), (12, 1))


def validate_config(query, config, device):
    if not isinstance(config, Config):
        raise TypeError("hyperconnection gate config must be Config")
    if type(config.implementation) is not str:
        raise ValueError("hyperconnection gate implementation must be a string")
    if any(
        type(value) is not int
        for value in (
            config.tile_m,
            config.tile_h,
            config.tile_k,
            config.num_warps,
            config.num_stages,
            config.rows_per_tile,
            config.block_threads,
            config.gate_block,
        )
    ):
        raise ValueError("hyperconnection gate configuration knobs must be integers")
    if config.implementation == "fused":
        if not _fused_supported(device):
            raise ValueError("fused hyperconnection gate requires SM120 or SM121")
        if (
            config.rows_per_tile != 8
            or config.block_threads != 128
            or config.gate_block != 256
        ):
            raise ValueError(
                "fused hyperconnection gate requires canonical inactive projection knobs"
            )
        if config.tile_m not in (16, 32, 64) or config.tile_h not in (16, 32, 64):
            raise ValueError("hyperconnection gate tile sizes must be 16, 32, or 64")
        if config.tile_k not in (32, 64) or config.num_warps != 4:
            raise ValueError("unsupported hyperconnection gate K tile or warp count")
        if config.num_stages not in (2, 3):
            raise ValueError("hyperconnection gate stages must be 2 or 3")
        if config.tile_m * config.tile_h * query.streams > 16384:
            raise ValueError("fused tile exceeds the supported accumulator footprint")
        if (
            _fused_smem_bytes(
                query.streams,
                config.tile_m,
                config.tile_h,
                config.tile_k,
                config.num_stages,
            )
            > _SM120_MAX_SMEM_BYTES
        ):
            raise ValueError("fused tile exceeds SM120/SM121 shared memory limit")
    else:
        GEMV_TUNING.validate_config(
            projection_query(query), projection_config(config), device
        )
        if (
            config.tile_m != 32
            or config.tile_h != 32
            or config.tile_k != 64
            or config.num_warps != 4
            or config.num_stages != 3
        ):
            raise ValueError(
                "separate hyperconnection gate requires canonical inactive fused tile knobs"
            )
    if config.gate_block not in _valid_gate_blocks(query.hidden_size):
        raise ValueError("gate block is outside the hidden partition range")
    if not _grid_supported(
        query, config.implementation, config.tile_m, config.tile_h, config.gate_block
    ):
        raise ValueError("hyperconnection gate launch grid exceeds int32 grid product")


def parameters(query, device):
    projection_space = GEMV_TUNING.parameter_space(projection_query(query), device)
    backends = tuple(
        dict.fromkeys(c["backend"] for c in projection_space.configurations())
    )
    blocks = _valid_gate_blocks(query.hidden_size)
    fused_allowed = _fused_supported(device) and any(
        _fused_tile_supported(query, tile_m, tile_h, tile_k, num_stages)
        for tile_m in (16, 32, 64)
        for tile_h in (16, 32, 64)
        for tile_k in (32, 64)
        for num_stages in (2, 3)
    )
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "implementation": ("fused", *backends) if fused_allowed else backends,
            "gate_block": blocks,
        },
        predicates=(
            lambda c: (
                (
                    c["gate_block"] == 256
                    and _fused_tile_supported(
                        query, c["tile_m"], c["tile_h"], c["tile_k"], c["num_stages"]
                    )
                )
                if c["implementation"] == "fused"
                else _grid_supported(
                    query,
                    c["implementation"],
                    c["tile_m"],
                    c["tile_h"],
                    c["gate_block"],
                )
            ),
        ),
    )


def _device_sm_count(device) -> int | None:
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        return None
    return sm_count


def _finalize_default_config(query: Query, device, candidate: Config) -> Config:
    if candidate.implementation == "fused":
        if _fused_tile_supported(
            query,
            candidate.tile_m,
            candidate.tile_h,
            candidate.tile_k,
            candidate.num_stages,
        ):
            return candidate
        for tile_m, tile_h in ((64, 64), (64, 32), (32, 64), (32, 32), (16, 16)):
            if _fused_tile_supported(query, tile_m, tile_h, 32, 2):
                return Config(tile_m=tile_m, tile_h=tile_h, tile_k=32, num_stages=2)
        existing = GEMV_TUNING.default_config(projection_query(query), device)
        return Config(
            implementation=existing.backend,
            rows_per_tile=existing.rows_per_tile,
            block_threads=existing.block_threads,
            gate_block=_select_gate_block(query),
        )
    if _grid_supported(
        query,
        candidate.implementation,
        candidate.tile_m,
        candidate.tile_h,
        candidate.gate_block,
    ):
        return candidate
    return Config(
        implementation=candidate.implementation,
        rows_per_tile=candidate.rows_per_tile,
        block_threads=candidate.block_threads,
        gate_block=_select_gate_block(query, candidate.gate_block),
    )


def default_config(query, device):
    return _finalize_default_config(query, device, _raw_default_config(query, device))


def _raw_default_config(query, device):
    if _fused_supported(device):
        sm_count = _device_sm_count(device)
        if (
            getattr(device, "compute_capability", None) == (12, 1)
            and sm_count is not None
        ):
            out_features = query.streams * query.hidden_size
            # On SM121 (GB10), small-M high-rank decode wastes most of the fused
            # tile_m=32 MMA tile; SIMT GEMV + gate mean reads the weight matrix
            # with higher effective bandwidth while keeping logits in L2. For
            # M <= 2 and 96..176 rank, 2-row/CTA doubles CTA parallelism across
            # GB10's 48 SMs relative to 4-row/CTA.
            if (
                query.streams >= 2
                and out_features >= 4096
                and (
                    (query.max_rows == 1 and query.rank >= 96)
                    or (query.max_rows == 2 and query.rank >= 128)
                )
            ):
                return Config(
                    implementation="simt",
                    rows_per_tile=2 if query.rank < 192 else 4,
                    block_threads=128,
                    gate_block=256,
                )
            if (
                query.max_rows <= 4
                and query.rank >= 192
                and (
                    (query.streams >= 4 and out_features >= 4096)
                    or (query.streams == 2 and out_features >= 8192)
                )
            ):
                return Config(
                    implementation="simt",
                    rows_per_tile=4,
                    block_threads=128,
                    gate_block=256,
                )
            # For small-M low-rank multi-stream decode (M <= 4, S >= 4, R <= 64),
            # 16x16x64 2-stage fused tiles cut wasted M lanes and accumulator
            # footprint while doubling hidden-dimension CTA parallelism.
            if (
                query.max_rows <= 4
                and query.streams >= 4
                and query.hidden_size >= 512
                and query.rank <= 64
            ):
                return Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2)
            # For M=8..64 wide high-rank shapes (S >= 4, S*H >= 16384, R >= 192,
            # R % 32 == 0), the separate BF16 TensorCore GEMV + gate mean path
            # streams the >= 6 MiB weight matrix closer to LPDDR5X peak bandwidth
            # than the fused Triton projection.
            if (
                8 <= query.max_rows <= 64
                and query.streams >= 4
                and out_features >= 16384
                and query.rank >= 192
                and query.rank % 32 == 0
            ):
                return Config(implementation="tc", gate_block=256)
            # For large-M high-rank prefill with <= 2 streams, 64x64x32 fits the
            # accumulator without spilling (64 * 64 * streams <= 8192) and halves
            # redundant source loads across hidden tiles.
            if (
                query.max_rows >= 512
                and query.streams <= 2
                and query.hidden_size >= 1024
                and query.rank >= 256
            ):
                return Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3)
            # For large-M high-rank prefill with <= 4 streams, tile_m=64 doubles
            # weight reuse across rows while tile_k=32 keeps 3-stage SMEM compact
            # without spilling the accumulator (64 * 32 * streams <= 8192).
            if (
                query.streams <= 4
                and query.rank >= 256
                and (
                    query.max_rows >= 1024
                    or (
                        query.streams == 4
                        and query.max_rows >= 512
                        and out_features >= 16384
                    )
                )
            ):
                return Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3)
            # For large-M mid-rank prefill (M >= 1024, 128 <= R < 256, S <= 4),
            # 32x64x32 2-stage tiles halve hidden-tile count and source reloads
            # while keeping SMEM compact (32 * 64 * streams <= 8192).
            if (
                query.max_rows >= 1024
                and query.streams <= 4
                and query.hidden_size >= 2048
                and 128 <= query.rank < 256
            ):
                return Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2)
        return Config()
    existing = GEMV_TUNING.default_config(projection_query(query), device)
    return Config(
        implementation=existing.backend,
        rows_per_tile=existing.rows_per_tile,
        block_threads=existing.block_threads,
    )


TUNING = TuningContract(
    component_id="gemm.hyperconnection_gate",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(Query)),
    config_fields=frozenset(f.name for f in fields(Config)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda p: Config(**dict(p)),
    validate_query=validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="implementation", values=None),
        *(
            Knob(
                name=name,
                values=values,
                when={"implementation": "fused"},
                otherwise=default,
            )
            for name, values, default in (
                ("tile_m", (16, 32, 64), 32),
                ("tile_h", (16, 32, 64), 32),
                ("tile_k", (32, 64), 64),
                ("num_warps", (4,), 4),
                ("num_stages", (2, 3), 3),
            )
        ),
        Knob(
            name="rows_per_tile",
            values=(1, 2, 4, 8),
            when={"implementation": "simt"},
            otherwise=8,
        ),
        Knob(
            name="block_threads",
            values=(128, 256),
            when={"implementation": "simt"},
            otherwise=128,
        ),
        Knob(name="gate_block", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=2,
    parameters=parameters,
    materialize=lambda q, d, c: Config(**dict(c)),
)
