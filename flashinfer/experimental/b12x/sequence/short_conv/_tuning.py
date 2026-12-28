"""Packed-request convolution geometry and tunable launch configurations."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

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
)

OPERANDS = (
    "x",
    "conv_weight",
    "query_start_loc",
    "state_slot_ids",
    "state_is_fresh",
    "num_accepted_tokens",
    "request_is_prefill",
    "num_seqs",
    "num_tokens",
    "conv_state",
    "out",
    "gathered_state",
    "request_ids",
    "conv_bias",
)
SCALAR_COUNTS = frozenset(("num_seqs", "num_tokens"))

_CUDA_MAX_GRID_YZ = 65_535
_CUTE_SPEC_MAX_SMEM_BYTES = 48 * 1024
_BLOCK_C_VALUES = (32, 64, 128, 256)
_TOKEN_BLOCK_VALUES = (1, 4, 8, 16, 32, 64)
_TRITON_WARPS = (1, 2, 4, 8)
_MAX_TILED_ELEMENTS = 8_192
_MAX_TILED_ELEMENTS_PER_THREAD = 64
_VALID_MODES = frozenset(("decode", "prefill", "mixed"))
_VALID_DTYPES = frozenset(("bfloat16", "float32"))
_VALID_EFFORTS = frozenset(("off", "default", "audit"))
_DECODE_TRITON_DEFAULT_PAIRS = frozenset(
    ((64, 2), (128, 2), (128, 4), (256, 4), (256, 8))
)
_TINY_UNTILED_DEFAULT_PAIRS = frozenset(((64, 2), (128, 4), (256, 4)))


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"short convolution {name} must be an integer")
    return value


def _require_canonical_str(name: str, value: object, allowed: frozenset[str]) -> str:
    if type(value) is not str or value not in allowed:
        raise ValueError(
            f"short convolution {name} must be one of {sorted(allowed)}, got {value!r}"
        )
    return value


@dataclass(frozen=True, kw_only=True)
class ShortConvQuery:
    mode: str
    channels: int
    kernel_size: int
    dilation: int
    max_tokens: int
    max_seqs: int
    max_state_slots: int
    max_speculative_tokens: int
    round_before_silu: bool = True
    bias_dtype: str | None = None
    weight_dtype: str = "bfloat16"
    state_strides: tuple[int, int, int] | None = None
    input_row_stride: int | None = None
    input_alignments: tuple[int, ...] = tuple(
        4 if name in SCALAR_COUNTS else 16 for name in OPERANDS
    )
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if (
            self.bias_dtype is not None
            and (
                type(self.bias_dtype) is not str or self.bias_dtype not in _VALID_DTYPES
            )
        ) or type(self.round_before_silu) is not bool:
            raise ValueError(
                "short convolution requires BF16/FP32 bias and a boolean rounding contract"
            )
        if type(self.weight_dtype) is not str or self.weight_dtype not in _VALID_DTYPES:
            raise ValueError("short convolution weights require BF16 or FP32")
        if type(self.mode) is not str or self.mode not in _VALID_MODES:
            raise ValueError("short convolution mode must be decode, prefill, or mixed")
        if any(
            type(value) is not int or not 0 < value < 2**31
            for value in (
                self.channels,
                self.kernel_size,
                self.dilation,
                self.max_tokens,
                self.max_seqs,
                self.max_state_slots,
            )
        ):
            raise ValueError(
                "short convolution dimensions must be positive Int32 integers"
            )
        if self.kernel_size < 2:
            raise ValueError("short convolution requires at least two taps")
        if (
            type(self.max_speculative_tokens) is not int
            or self.max_speculative_tokens < 0
        ):
            raise ValueError(
                "short convolution speculative capacity must be nonnegative"
            )
        if (
            self.mode == "decode"
            and self.max_speculative_tokens > 0
            and self.max_seqs >= 2**31 - 1
        ):
            raise ValueError(
                "speculative decode max_seqs + 1 exceeds CUDA grid.x capacity"
            )
        input_stride = (
            self.channels if self.input_row_stride is None else self.input_row_stride
        )
        if type(input_stride) is not int or input_stride < self.channels:
            raise ValueError(
                "short convolution input rows must have a nonoverlapping positive stride"
            )
        if input_stride * self.max_tokens >= 2**63:
            raise ValueError(
                "short convolution input exceeds the Int64 indexing domain"
            )
        object.__setattr__(self, "input_row_stride", input_stride)
        capacity = self.state_capacity
        if capacity >= 2**31:
            raise ValueError(
                "short convolution history exceeds the Int32 indexing domain"
            )
        strides = (
            (self.channels * capacity, capacity, 1)
            if self.state_strides is None
            else tuple(self.state_strides)
        )
        if len(strides) != 3 or any(type(s) is not int or s <= 0 for s in strides):
            raise ValueError(
                "short convolution history requires three positive strides"
            )
        if strides[1:] != (capacity, 1) or strides[0] < self.channels * capacity:
            raise ValueError(
                "short convolution history must be dense within nonoverlapping slots"
            )
        if strides[0] * self.max_state_slots >= 2**63:
            raise ValueError("short convolution pool exceeds the Int64 indexing domain")
        alignments = tuple(self.input_alignments)
        if len(alignments) != len(OPERANDS) or any(
            type(a) is not int or a not in (1, 2, 4, 8, 16) for a in alignments
        ):
            raise ValueError("short convolution requires every operand's alignment")
        object.__setattr__(self, "state_strides", strides)
        object.__setattr__(self, "input_alignments", alignments)

    @property
    def state_length(self):
        return self.dilation * (self.kernel_size - 1)

    @property
    def state_capacity(self):
        return self.state_length + self.max_speculative_tokens


@dataclass(frozen=True, kw_only=True)
class ShortConvConfig:
    backend: str = "triton"
    block_c: int = 128
    token_block: int = 1
    num_warps: int = 4

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "ShortConvConfig":
        expected = {"backend", "block_c", "token_block", "num_warps"}
        if set(payload) != expected:
            raise ValueError(
                "short convolution configs require backend, block_c, "
                "token_block, and num_warps"
            )
        backend = payload["backend"]
        if type(backend) is not str:
            raise TypeError("short convolution backend must be a string")
        return cls(
            backend=backend,
            block_c=_require_int("block_c", payload["block_c"]),
            token_block=_require_int("token_block", payload["token_block"]),
            num_warps=_require_int("num_warps", payload["num_warps"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "block_c": self.block_c,
            "token_block": self.token_block,
            "num_warps": self.num_warps,
        }


def cute_speculative_legal(query: ShortConvQuery, block_c: int) -> bool:
    return (
        query.mode == "decode"
        and query.max_speculative_tokens > 0
        and query.max_seqs <= _CUDA_MAX_GRID_YZ
        and _cdiv(query.channels, block_c) <= _CUDA_MAX_GRID_YZ
        and query.state_capacity * block_c * 2 <= _CUTE_SPEC_MAX_SMEM_BYTES
    )


def _default_block_c(query: ShortConvQuery) -> int:
    return 128 if _cdiv(query.channels, 128) <= _CUDA_MAX_GRID_YZ else 256


def _default_token_block(query: ShortConvQuery) -> int:
    return 32 if query.mode != "decode" and query.max_tokens >= 256 else 1


def default_config(
    query: ShortConvQuery,
    device: DeviceIdentity | None = None,
) -> ShortConvConfig:
    del device
    if cute_speculative_legal(query, 32):
        return ShortConvConfig(
            backend="cute",
            block_c=32,
            token_block=1,
            num_warps=0,
        )
    return ShortConvConfig(
        backend="triton",
        block_c=_default_block_c(query),
        token_block=_default_token_block(query),
        num_warps=4,
    )


def _encode_query(query: ShortConvQuery) -> dict[str, object]:
    return {item.name: getattr(query, item.name) for item in fields(ShortConvQuery)}


def _validate_query(
    query: ShortConvQuery,
    device: DeviceIdentity | None,
) -> None:
    del device
    if not isinstance(query, ShortConvQuery):
        raise TypeError("query must be ShortConvQuery")
    _require_canonical_str("mode", query.mode, _VALID_MODES)
    _require_canonical_str("weight_dtype", query.weight_dtype, _VALID_DTYPES)
    if query.bias_dtype is not None:
        _require_canonical_str("bias_dtype", query.bias_dtype, _VALID_DTYPES)
    _require_canonical_str("autotune_effort", query.autotune_effort, _VALID_EFFORTS)
    if _cdiv(query.channels, max(_BLOCK_C_VALUES)) > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            "short convolution channels exceed the maximum CUDA channel grid"
        )


def _validate_config(
    query: ShortConvQuery,
    config: ShortConvConfig,
    device: DeviceIdentity | None,
) -> None:
    del device
    if not isinstance(config, ShortConvConfig):
        raise TypeError("config must be ShortConvConfig")
    if type(config.backend) is not str:
        raise TypeError("short convolution backend must be a string")
    _require_int("block_c", config.block_c)
    _require_int("token_block", config.token_block)
    _require_int("num_warps", config.num_warps)
    if config.block_c not in _BLOCK_C_VALUES:
        raise ValueError(
            f"short convolution block_c must be one of {_BLOCK_C_VALUES}, "
            f"got {config.block_c}"
        )
    if config.token_block not in _TOKEN_BLOCK_VALUES:
        raise ValueError(
            f"short convolution token_block must be one of {_TOKEN_BLOCK_VALUES}, "
            f"got {config.token_block}"
        )
    if config.backend == "cute":
        if query.mode != "decode" or query.max_speculative_tokens <= 0:
            raise ValueError(
                "CuTe short convolution requires decode mode with speculative tokens"
            )
        if config.token_block != 1:
            raise ValueError("CuTe short convolution requires token_block=1")
        if config.num_warps != 0:
            raise ValueError("CuTe short convolution cannot carry Triton num_warps")
        if not cute_speculative_legal(query, config.block_c):
            raise ValueError(
                "CuTe short convolution exceeds shared-memory or grid limits"
            )
        return
    if config.backend != "triton":
        raise ValueError(f"unsupported sequence.short_conv backend {config.backend!r}")
    if config.num_warps not in _TRITON_WARPS:
        raise ValueError(
            f"short convolution Triton num_warps must be one of {_TRITON_WARPS}, "
            f"got {config.num_warps}"
        )
    if _cdiv(query.channels, config.block_c) > _CUDA_MAX_GRID_YZ:
        raise ValueError("short convolution channel grid exceeds CUDA grid.y capacity")
    if query.mode == "decode":
        if config.token_block != 1:
            raise ValueError("decode short convolution requires token_block=1")
    elif config.token_block > 1:
        tile_elements = config.token_block * config.block_c
        if (
            tile_elements > _MAX_TILED_ELEMENTS
            or tile_elements > _MAX_TILED_ELEMENTS_PER_THREAD * 32 * config.num_warps
        ):
            raise ValueError(
                "tiled short convolution exceeds the maximum per-program or "
                "per-thread element footprint"
            )


def _default_token_blocks(max_tokens: int) -> frozenset[int]:
    if max_tokens >= 256:
        return frozenset((16, 32))
    if max_tokens >= 64:
        return frozenset((1, 16, 32))
    if max_tokens >= 16:
        return frozenset((1, 8, 16))
    if max_tokens >= 8:
        return frozenset((1, 4, 8))
    if max_tokens >= 4:
        return frozenset((1, 4))
    return frozenset((1,))


def _equivalence_key(
    query: ShortConvQuery,
    device: DeviceIdentity | None,
    config: ShortConvConfig,
) -> tuple[object, ...]:
    del query, device
    return (
        config.backend,
        config.block_c,
        config.token_block,
        0 if config.backend == "cute" else config.num_warps,
    )


def _device_sm_count(device: DeviceIdentity | None) -> int | None:
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if type(sm_count) is not int or sm_count <= 0:
        return None
    return sm_count


def _tuning_parameters(
    query: ShortConvQuery,
    device: DeviceIdentity | None,
) -> ParameterSpace:
    default = default_config(query, device)
    default_payload = default.to_dict()
    is_spec_decode = query.mode == "decode" and query.max_speculative_tokens > 0
    default_tbs = _default_token_blocks(query.max_tokens)
    sm_count = _device_sm_count(device)
    active_sms = sm_count if sm_count is not None else 48
    min_wide_tiled_ctas = 4 * active_sms

    def _is_legal(choice) -> bool:
        backend = choice["backend"]
        block_c = choice["block_c"]
        token_block = choice["token_block"]
        if backend == "cute":
            return token_block == 1 and cute_speculative_legal(query, block_c)
        if _cdiv(query.channels, block_c) > _CUDA_MAX_GRID_YZ:
            return False
        if query.mode == "decode":
            return token_block == 1
        if token_block == 1:
            return True
        tile_elements = token_block * block_c
        return (
            tile_elements <= _MAX_TILED_ELEMENTS
            and tile_elements
            <= _MAX_TILED_ELEMENTS_PER_THREAD * 32 * choice["num_warps"]
        )

    def _is_default_candidate(choice) -> bool:
        if (
            choice["backend"] == default_payload["backend"]
            and choice["block_c"] == default_payload["block_c"]
            and choice["token_block"] == default_payload["token_block"]
            and choice["num_warps"] == default_payload["num_warps"]
        ):
            return True
        block_c = choice["block_c"]
        token_block = choice["token_block"]
        num_warps = choice["num_warps"]
        if is_spec_decode:
            if default.backend == "cute":
                # CuTe block_c=32 uses warp-only sync without CTA barriers and
                # avoids cold-DRAM regressions from larger multi-warp tiles;
                # wider CuTe block_c values and Triton remain reachable in audit.
                return False
            if (block_c, num_warps) not in _DECODE_TRITON_DEFAULT_PAIRS:
                return False
            return (
                block_c < 256
                or _cdiv(query.channels, block_c) * query.max_seqs >= active_sms
            )
        if query.mode == "decode":
            if (block_c, num_warps) not in _DECODE_TRITON_DEFAULT_PAIRS:
                return False
            return (
                block_c < 256
                or _cdiv(query.channels, block_c) * query.max_tokens >= active_sms
            )
        if token_block not in default_tbs:
            return False
        if token_block == 1:
            if query.max_tokens >= 4:
                return (block_c, num_warps) == (default.block_c, default.num_warps)
            return (block_c, num_warps) in _TINY_UNTILED_DEFAULT_PAIRS
        if block_c == 128:
            return num_warps == 4
        if block_c == 256:
            tiled_ctas = _cdiv(query.channels, block_c) * _cdiv(
                query.max_tokens, token_block
            )
            if tiled_ctas < min_wide_tiled_ctas:
                return False
            return num_warps == (4 if token_block <= 8 else 8)
        return False

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": ("triton", "cute") if is_spec_decode else ("triton",),
            "block_c": _BLOCK_C_VALUES,
            "token_block": (1,) if query.mode == "decode" else _TOKEN_BLOCK_VALUES,
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_is_default_candidate,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="sequence.short_conv",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(item.name for item in fields(ShortConvQuery)),
    config_fields=frozenset(item.name for item in fields(ShortConvConfig)),
    encode_query=_encode_query,
    encode_config=ShortConvConfig.to_dict,
    decode_config=ShortConvConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=default_config,
    candidate_contract_version=2,
    knobs=(
        Knob(
            name="backend",
            values=("triton", "cute"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="block_c",
            values=_BLOCK_C_VALUES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="token_block",
            values=_TOKEN_BLOCK_VALUES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="num_warps",
            values=_TRITON_WARPS,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "triton"}),
            otherwise=0,
        ),
    ),
    parameters=_tuning_parameters,
    equivalence_key=_equivalence_key,
)


__all__ = [
    "OPERANDS",
    "SCALAR_COUNTS",
    "ShortConvConfig",
    "ShortConvQuery",
    "TUNING",
    "cute_speculative_legal",
    "default_config",
]
