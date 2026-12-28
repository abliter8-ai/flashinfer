"""Complete packed-call precision decisions and fixed wrapper contracts."""

from __future__ import annotations

import math

from b12x._lib.quant.block_codec import (
    BLOCK_CODECS,
    DENSE_BLOCK_CODECS,
    NRV2_DENSE_CODECS,
    NRV3_DENSE_CODECS,
    PRQ_DENSE_CODECS,
    dense_block_codec,
)

from dataclasses import asdict, dataclass, field, replace

from b12x.preparation import (
    BackendConfig,
    DeviceIdentity,
    FrozenMapping,
    make_fixed_contract,
)
from b12x._lib.utils.split_k_scoring import (
    SMALL_M_SPLIT_K_MAX_TOKENS,
    small_m_split_k_penalty_us,
    split_k_needs_memset,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
    scoring_physical_sm_count,
)
from b12x._lib.dense_gemm.config import (
    PREFILL_128X256_VARIANTS as _PREFILL_128X256_VARIANTS,
    prefill_variant_flags,
)
from b12x.gemm._tuning import _codegen_snapshot, _is_sm121_device

MXFP8_PREFILL_MIN_ROWS = 2048
_MXFP8_TC_GEMV_LARGE_K_MAX_M = 20


def mxfp8_tc_gemv_large_k_max_m() -> int:
    """Return max decode M allowing MXFP8 tc_gemv for large K >= 10240."""
    return _MXFP8_TC_GEMV_LARGE_K_MAX_M


def _mxfp8_tc_gemv_large_k_excluded(query) -> bool:
    """Exclude 320-CTA MXFP8 tc_gemv for large-K decode (K>=10240, M>20) so 160-CTA W8A16 DenseGemm wins."""
    return (
        query.source_contiguous
        and query.padded_in_features >= 10240
        and _MXFP8_TC_GEMV_LARGE_K_MAX_M < query.num_tokens <= 96
    )


def _device_sm_count(device) -> int | None:
    if device is None:
        return None
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        return None
    return sm_count


def _sm120_nvfp4_legacy_n128_upgrade(query, device, split_k: int) -> bool:
    """Return True when SM120 wide NVFP4/MXFP4 M=17..96 uses n_per_cta=128."""
    if not (
        device is not None
        and device.compute_capability == (12, 0)
        and 17 <= query.num_tokens <= 96
        and query.out_features % 128 == 0
    ):
        return False
    sms = _device_sm_count(device)
    min_n128_ctas = min(128, max(2, (sms * 3) // 2)) if sms is not None else 128
    return (query.out_features // 128) * int(split_k) >= min_n128_ctas


def _sm_relative_split_bounds(
    device,
    *,
    base_min_wave: int = 48,
    base_min_ctas: int = 64,
    base_max_ctas: int,
    min_max_ctas: int = 64,
) -> tuple[int, int, int]:
    """Scale split-K wave and CTA bounds monotonically for <48-SM variants and green contexts.

    Devices with >=48 SMs and unspecified devices return the exact baseline tuple
    ``(base_min_wave, base_min_ctas, base_max_ctas)``.
    """
    sms = _device_sm_count(device)
    if sms is None or sms >= 48:
        return (base_min_wave, base_min_ctas, base_max_ctas)
    min_wave = min(base_min_wave, sms)
    min_ctas = min(base_min_ctas, max(2, (sms * base_min_ctas) // 48))
    max_ctas = max(min(base_max_ctas, min_max_ctas), (sms * base_max_ctas) // 48)
    return (min_wave, min_ctas, max_ctas)


def _nvfp4_tc_gemv_evict_ck128_applicable(
    query,
    tile_n: int,
    split_k: int,
    mma_warps: int,
) -> bool:
    """Return True when ``evict_ck128`` changes NVFP4/MXFP4 TC-GEMV codegen."""
    if (
        query.recipe not in ("nvfp4", "mxfp4")
        or tile_n not in (64, 128)
        or (query.out_features * query.padded_in_features // 2) < (16 << 20)
    ):
        return False
    from ._nvfp4_tc_gemv import effective_nvfp4_tc_gemv_chunk_k

    return (
        effective_nvfp4_tc_gemv_chunk_k(
            query.padded_in_features,
            split_k,
            mma_warps,
            tile_n,
            max_rows=query.num_tokens,
        )
        == 128
    )


@dataclass(frozen=True, kw_only=True)
class BlockscaledQuery:
    recipe: str
    num_tokens: int
    in_features: int
    padded_in_features: int
    out_features: int
    activation_mode: str = "auto"
    source_activation: str = "identity"
    swiglu_limit: float | None = None
    round_silu: bool = True
    allow_bf16_atomic_reduction: bool = True
    activation_scale_available: bool = False
    global_scale_kind: str | None = None
    source_contiguous: bool = True
    source_aligned: bool = True
    output_mode: str = "functional"
    workspace_form: str = "owned"
    workspace_nbytes: int | None = None
    expected_m: int | None = None
    # The RHS values and scales are ready before a dependent launch and remain
    # unchanged until this GEMM completes. Required for pre-wait RHS loads.
    rhs_prefetch_ready: bool = False
    codegen: FrozenMapping | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if self.swiglu_limit is not None and type(self.swiglu_limit) in (int, float):
            limit = float(self.swiglu_limit)
            object.__setattr__(
                self,
                "swiglu_limit",
                None if math.isinf(limit) and limit > 0 else limit,
            )
        if self.global_scale_kind is None:
            object.__setattr__(
                self,
                "global_scale_kind",
                "multiplier" if self.recipe == "nvfp4" else "none",
            )
        object.__setattr__(
            self,
            "codegen",
            _codegen_snapshot()
            if self.codegen is None
            else FrozenMapping(self.codegen),
        )


@dataclass(frozen=True, kw_only=True)
class BlockscaledConfig:
    """A16 launch knobs or a quantized dense GEMM configuration.

    Quantized candidates carry the native dense configuration so the
    precision race times activation quantization and the selected GEMM together.
    A null dense configuration uses the dense heuristic. ``a16_backend="packed"``
    retains the packed-weight kernel at every row count; ``"auto"`` may expand
    MXFP8 weights for a BF16 GEMM when caller scratch and capacity permit it.
    """

    mode: str
    tile_m: int | None = None
    tile_n: int | None = None
    tile_k: int | None = None
    split_k: int | None = None
    mma_warps: int | None = None
    dense_config: FrozenMapping | None = None
    a16_backend: str = "auto"
    fuse_swiglu: bool = False
    prefill_variant: str | None = None
    tc_gemv_dsmem: bool | None = None
    tc_gemv_evict_ck128: bool | None = None

    def __post_init__(self):
        if self.dense_config is not None:
            object.__setattr__(self, "dense_config", FrozenMapping(self.dense_config))

    @classmethod
    def from_config(cls, payload):
        keys = set(payload)
        base_keys = {
            "mode",
            "tile_m",
            "tile_n",
            "tile_k",
            "split_k",
            "mma_warps",
            "dense_config",
            "a16_backend",
            "fuse_swiglu",
        }
        optional_keys = {"prefill_variant", "tc_gemv_dsmem", "tc_gemv_evict_ck128"}
        if not (base_keys <= keys <= (base_keys | optional_keys)):
            raise ValueError(
                "packed precision config requires mode, A16 backend/knobs, and dense_config"
            )
        return cls(**dict(payload))

    def to_dict(self):
        payload = asdict(self)
        payload["dense_config"] = (
            None if self.dense_config is None else self.dense_config.to_dict()
        )
        return payload


def quantized_query(query, *, expected_m):
    from b12x.gemm._tuning import DenseGemmQuery

    functional = functional_mxfp8_quantization(
        query, BlockscaledConfig(mode="quantized")
    )
    return DenseGemmQuery(
        recipe="nvfp4" if query.recipe == "nrv2" else query.recipe,
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=query.num_tokens,
        allow_bf16_atomic_reduction=query.allow_bf16_atomic_reduction,
        in_features=query.padded_in_features,
        out_features=query.out_features,
        output_mode="functional" if functional else "provided",
        alpha_mode="unit" if functional else "tensor",
        expected_m=expected_m,
        overrides=FrozenMapping({"load_path": "tma", "swap_ab": False})
        if query.recipe == "nrv2"
        else FrozenMapping(),
        codegen=query.codegen,
        autotune_effort=query.autotune_effort,
    )


def quantized_expected_m(query):
    return (
        query.num_tokens
        if query.recipe == "mxfp8"
        and query.expected_m is None
        and query.num_tokens >= MXFP8_PREFILL_MIN_ROWS
        else query.expected_m
    )


def _validate_query(query, device):
    if not isinstance(query, BlockscaledQuery) or query.recipe not in (
        "nvfp4",
        "mxfp4",
        "mxfp8",
        *DENSE_BLOCK_CODECS,
    ):
        raise ValueError(
            "packed BF16 execution requires NVFP4, MXFP8, or IQ2_XS weights"
        )
    if type(query.allow_bf16_atomic_reduction) is not bool:
        raise TypeError("packed BF16 atomic reduction permission must be bool")
    if not query.allow_bf16_atomic_reduction and query.recipe != "mxfp8":
        raise ValueError("FP32 split-K reduction is qualified for MXFP8 only")
    if query.source_activation not in ("identity", "swiglu_bf16"):
        raise ValueError("unsupported packed source activation")
    if type(query.round_silu) is not bool:
        raise TypeError("round_silu must be a boolean")
    if query.swiglu_limit is not None and (
        type(query.swiglu_limit) is not float
        or not math.isfinite(query.swiglu_limit)
        or query.swiglu_limit <= 0
    ):
        raise ValueError("swiglu_limit must be a positive finite float, inf, or None")
    if query.source_activation != "swiglu_bf16" and (
        query.swiglu_limit is not None or not query.round_silu
    ):
        raise ValueError(
            "swiglu_limit and round_silu require source_activation='swiglu_bf16'"
        )
    if query.source_activation == "swiglu_bf16" and (
        query.recipe not in ("nvfp4", "mxfp8")
        or not query.source_contiguous
        or not query.source_aligned
    ):
        raise ValueError(
            "rounded SwiGLU requires contiguous aligned BF16 gate-first NVFP4 or MXFP8 input"
        )
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.num_tokens,
            query.in_features,
            query.padded_in_features,
            query.out_features,
        )
    ):
        raise ValueError("packed call dimensions must be positive integers")
    if query.in_features > query.padded_in_features or query.in_features % 8:
        raise ValueError("packed logical K must be aligned and fit its stored K")
    if query.padded_in_features % (16 if query.recipe == "nvfp4" else 32):
        raise ValueError("stored K must match the weight scale group")
    if query.recipe in DENSE_BLOCK_CODECS:
        if (
            query.in_features != query.padded_in_features
            or query.in_features % dense_block_codec(query.recipe).block_weights
        ):
            raise ValueError("IQ2_XS requires unpadded K divisible by 256")
        if query.recipe != "nrv2" and (
            query.activation_mode == "quantized" or query.activation_scale_available
        ):
            raise ValueError(
                "IQ2_XS requires BF16 activations without activation scaling"
            )
        if (
            query.recipe == "nrv2"
            and query.activation_scale_available
            and query.activation_mode != "quantized"
        ):
            raise ValueError("NRV2 activation scaling requires explicit quantized mode")
    if query.recipe == "mxfp4" and query.activation_scale_available:
        raise ValueError("MXFP4 does not use an activation global scale")
    if query.recipe == "mxfp4" and query.activation_mode == "a16":
        from ._nvfp4_tc_gemv import nvfp4_tc_gemv_max_rows

        geom_ok = (
            query.num_tokens <= nvfp4_tc_gemv_max_rows()
            and (query.num_tokens <= 32 or query.out_features >= 1024)
            and query.in_features % 8 == 0
            and query.padded_in_features % 64 == 0
            and query.out_features % 8 == 0
            and query.source_aligned
        )
        dev_ok = device is None or device.compute_capability in ((12, 0), (12, 1))
        if not (geom_ok and dev_ok):
            raise ValueError(
                "MXFP4 A16 execution requires an eligible SM120/SM121 TC-GEMV shape"
            )
    if query.activation_mode not in ("auto", "a16", "quantized"):
        raise ValueError("activation mode must be auto, a16, or quantized")
    if query.output_mode not in (
        "functional",
        "provided",
    ) or query.workspace_form not in ("provided", "owned"):
        raise ValueError("unknown packed output or workspace form")
    if query.recipe == "nvfp4":
        kinds = ("multiplier", "reciprocal")
    elif query.recipe in PRQ_DENSE_CODECS:
        kinds = ("none", "multiplier")
    else:
        kinds = ("none",)
    if query.global_scale_kind not in kinds:
        raise ValueError("weight global-scale semantics do not match the recipe")
    if any(
        type(value) is not bool
        for value in (
            query.activation_scale_available,
            query.source_contiguous,
            query.source_aligned,
        )
    ):
        raise TypeError("packed availability and layout coordinates must be boolean")
    if type(query.rhs_prefetch_ready) is not bool:
        raise TypeError("RHS prefetch readiness must be a boolean")
    if query.expected_m is not None and (
        type(query.expected_m) is not int or query.expected_m <= 0
    ):
        raise ValueError("expected_m must be positive or None")
    if query.workspace_nbytes is not None and (
        type(query.workspace_nbytes) is not int or query.workspace_nbytes < 0
    ):
        raise ValueError("workspace limit must be nonnegative or None")
    if query.codegen != _codegen_snapshot():
        raise ValueError("packed declaration code-generation snapshot changed")


def _automatic_a16(query, device):
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.in_features == query.padded_in_features
        and query.in_features % 32 == 0
        and query.out_features % 8 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.num_tokens <= 8
    )


def _is_sm121_subwave_n32(query, active_k: int, device=None) -> bool:
    return (
        _is_sm121_device(device)
        and query.num_tokens <= 16
        and 1024 <= query.out_features < 1536
        and active_k >= 4096
        and (active_k // 64) % 16 == 0
    )


_MXFP8_TC_GEMV_MAX_SMEM_BYTES = 98304


def _tc_gemv_default_config(query, device=None):
    from ._mxfp8_tc_gemv import mxfp8_tc_gemv_active_k

    active_k = mxfp8_tc_gemv_active_k(query.in_features, query.padded_in_features)
    sm120 = device is not None and device.compute_capability == (12, 0)
    sm121 = device is not None and device.compute_capability == (12, 1)
    # On SM121 (48 SMs, LPDDR5x), n_per_cta=32 halves N-tile parallelism into
    # split_k=4 partial reductions and doubles per-CTA accumulator registers,
    # whereas n_per_cta=16 already saturates 48 SMs at N >= 768 without split-K.
    n_per_cta = (
        32
        if (
            sm120
            and query.num_tokens >= 17
            and active_k >= 2048
            and 512 <= query.out_features <= 2560
        )
        else 16
    )
    splits = mxfp8_a16_tc_gemv_splits(query, n_per_cta, device=device)
    n_blocks = (query.out_features + n_per_cta - 1) // n_per_cta
    if n_per_cta == 32 and 4 in splits:
        sk = 4
    elif n_per_cta == 32 and 2 in splits:
        sk = 2
    elif (
        sm121
        and n_per_cta == 16
        and 4 in splits
        and n_blocks >= 64
        and (
            (
                active_k >= 4096
                and query.num_tokens <= 16
                and ((active_k // 64) // 4) % 8 == 0
            )
            or (active_k == 1536 and query.num_tokens <= 16 and n_blocks >= 128)
            or (
                active_k >= 2048
                and 4 <= query.num_tokens <= 8
                and n_blocks >= 384
                and ((active_k // 64) // 4) % 8 == 0
            )
            or (active_k == 2048 and query.num_tokens <= 16 and 192 <= n_blocks <= 768)
            or (
                active_k >= 3072
                and query.num_tokens <= 16
                and n_blocks >= 192
                and ((active_k // 64) // 4) % 12 == 0
            )
        )
    ):
        sk = 4
    elif (
        sm121
        and n_per_cta == 16
        and 1 in splits
        and 25 <= query.num_tokens <= 32
        and active_k >= 3072
        and active_k % 3072 == 0
        and n_blocks >= 192
    ):
        sk = 1
    elif (
        sm121
        and n_per_cta == 16
        and 2 in splits
        and active_k == 768
        and 96 <= n_blocks <= 384
        and (
            query.num_tokens <= 8
            or (query.num_tokens <= 16 and n_blocks >= 256)
            or (17 <= query.num_tokens <= 24 and n_blocks >= 192)
        )
    ):
        sk = 2
    elif (
        sm121
        and n_per_cta == 16
        and 2 in splits
        and active_k in (1024, 1280)
        and 256 <= n_blocks <= 1536
        and query.num_tokens <= 16
    ):
        # Wide short-K projections (4096 <= N <= 24576, K in {1024, 1280},
        # M <= 16) pair split_k=2 with automatic SM121 DSMEM cluster reduction
        # and even 256-bit v8 weight loads (eff_warps=4 at K=1024, eff_warps=5
        # via mma_warps=8 at K=1280).
        sk = 2
    elif (
        sm121
        and n_per_cta == 16
        and 2 in splits
        and active_k >= 2048
        and n_blocks >= 64
        # On SM121 small-N/moderate-K decode (M <= 16), split_k=1 avoids the
        # split-K reduction launch and either retains warps=8 (K=2048,
        # N <= 2048) or preserves even 256-bit paired v8 weight loads across
        # 4 warps (K in {2560, 3584}, N <= 3072, where split_k=2 leaves an odd
        # chunks_per_warp v4 tail).
        and not (
            query.num_tokens <= 16
            and (
                (active_k == 2048 and query.out_features <= 2048)
                or (
                    2560 <= active_k <= 3584
                    and active_k % 512 == 0
                    and active_k % 1024 != 0
                    and query.out_features <= 3072
                )
            )
        )
        and (
            query.num_tokens <= 16
            or (query.num_tokens <= 24 and query.out_features > 2560)
            or (query.num_tokens <= 32 and query.out_features >= 4096)
        )
    ):
        sk = 2
    else:
        sk = splits[0]
    chunks_per_split = (active_k // 64) // sk
    # On SM121 (n_per_cta=16), MXFP8MultiRowTCGemvKernel pairs two 64-element
    # K-chunks into 256-bit v8 weight loads (pair_steps = chunks_per_warp // 2).
    # Require an even chunks_per_warp (chunks_per_split % 16 == 0) for warps=8
    # so warps avoid the unpaired v4 tail loop and odd-warp 128B straddling.
    # For K % 3072 == 0 shapes (e.g. K in {3072, 6144, 12288}), the warps=12/24
    # branches below intentionally trade paired v8 loads for higher warp
    # occupancy when chunks_per_warp == 1 (measured faster on GB10).
    warps8_div = 16 if (sm121 and n_per_cta == 16) else 8
    if (
        sm121
        and n_per_cta == 16
        and n_blocks >= 192
        and active_k >= 3072
        and active_k % 3072 == 0
        and chunks_per_split >= 24
        and chunks_per_split % 24 == 0
        and (
            (query.num_tokens <= 8 and sk in (2, 4))
            or (query.num_tokens <= 16 and active_k >= 12288 and sk == 4)
            or (query.num_tokens <= 16 and sk == 1 and n_blocks > 1536)
        )
    ):
        warps = 24
    elif (
        sm121
        and n_per_cta == 16
        and n_blocks >= 192
        and active_k >= 3072
        and active_k % 3072 == 0
        and chunks_per_split >= 12
        and chunks_per_split % 12 == 0
        and (
            (query.num_tokens <= 8 and sk in (2, 4))
            or (query.num_tokens <= 16 and active_k == 3072 and sk == 4)
            or (17 <= query.num_tokens <= 24 and sk == 1 and n_blocks > 1536)
            or (25 <= query.num_tokens <= 32 and sk == 1)
        )
    ):
        warps = 12
    elif (
        sm121
        and n_per_cta == 16
        and (
            (
                sk == 4
                and active_k == 2048
                and query.num_tokens <= 16
                and 192 <= n_blocks <= 768
            )
            or (
                sk == 1
                and active_k == 768
                and chunks_per_split == 12
                and 96 <= n_blocks <= 384
                and query.num_tokens <= 24
            )
            or (
                sk == 2
                and active_k == 1280
                and 256 <= n_blocks <= 1536
                and query.num_tokens <= 16
            )
        )
    ):
        warps = 8
    elif (
        chunks_per_split > 4
        and chunks_per_split % warps8_div == 0
        and (
            query.num_tokens <= 16
            or (
                (_device_sm_count(device) or 0) > 0
                and (_device_sm_count(device) or 0) <= 64
            )
        )
        and not (sm121 and n_per_cta == 16 and sk in (2, 4) and active_k <= 2048)
    ):
        warps = 8
    else:
        warps = 2 if chunks_per_split <= 4 else 4
    return BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=n_per_cta,
        tile_k=64,
        split_k=sk,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )


def _nvfp4_tc_gemv_default_config(query, device=None):
    n = query.out_features
    k = query.padded_in_features
    m = query.num_tokens
    sm121 = device is not None and device.compute_capability == (12, 1)
    # On SM121 (48 SMs, 24 MiB L2), vocab-scale NVFP4 projections
    # (N >= 131072, K >= 3072, K % 256 == 0) saturate LPDDR5X bandwidth through
    # single-split strided-K256 16-warp tile_n=16 CTAs with zero caller scratch:
    # up to M <= 16 when K <= 3072 (at most one 256-element K-chunk per warp)
    # and up to M <= 12 when K >= 4096 (avoiding multi-iteration register pressure
    # at M=14..16).
    if (
        sm121
        and query.recipe == "nvfp4"
        and n >= 131072
        and k >= 3072
        and k % 256 == 0
        and (m <= 12 or (m <= 16 and k <= 3072))
    ):
        return BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=1,
            mma_warps=16,
            a16_backend="tc_gemv",
        )
    # On SM121, K-warp split tiles (tile_n in (16, 32)) require
    # K % (256 * split_k * mma_warps) == 0 to keep chunk_k=256 weight loads;
    # non-1024-multiple K values drop to chunk_k=128 or 64. The N-warp split
    # tile_n=64 kernel checks only K % (256 * split_k) == 0 and preserves
    # chunk_k=256 across 1024 <= N <= 65536 (512 <= K <= 7680, M <= 16).
    # Short K=1024 wide projections (3072 <= N <= 16384, M <= 8) also favor
    # tile_n=64 to amortize activation reads and CTA launch overhead.
    sm121_n64 = False
    if sm121 and 1024 <= n <= 65536 and 512 <= k <= 7680 and k % 256 == 0 and m <= 16:
        sk64 = nvfp4_a16_tc_gemv_splits(query, 64, device=device)[0]
        if (
            k % 1024 != 0
            and k % (256 * sk64) == 0
            and ((sk64 == 1 and n >= 3072) or k >= 1536)
        ) or (k == 1024 and 3072 <= n <= 16384 and m <= 8):
            sm121_n64 = True
    if sm121_n64:
        n_per_cta = 64
    elif sm121 and n >= 24576 and k % 256 == 0 and m <= 16:
        n_per_cta = 32
    elif (
        (m >= 9 and n >= 1024)
        or (24576 <= n < 131072 and k % 256 == 0)
        or (n >= 131072 and m >= 5 and k % 256 == 0)
    ):
        n_per_cta = 64
    elif n >= 131072 and k % 256 == 0:
        n_per_cta = 32
    else:
        n_per_cta = 16
    splits = nvfp4_a16_tc_gemv_splits(query, n_per_cta, device=device)
    # Prefer split_k=2 on medium-N (e.g. N=5120 -> 320 N16 CTAs, ~1.8 waves)
    # when K is moderate (4096..8192) or preserves chunk_k=256 so occupancy
    # saturates SM120 GDDR7 without dropping to narrower weight loads.
    if (
        not sm121
        and n_per_cta == 16
        and 256 <= (n + 15) // 16 <= 384
        and 4096 <= k <= 8192
        and 2 in splits
    ):
        sk = 2
    else:
        sk = splits[0]
    if n_per_cta == 64:
        if _sm120_nvfp4_legacy_n128_upgrade(
            query, device, sk
        ) and sk in nvfp4_a16_tc_gemv_splits(query, 128, device=device):
            n_per_cta = 128
            warps = 8
        else:
            warps = 8 if m > 32 else 4
    else:
        chunks_per_split = (k // 64) // sk
        if (
            sm121
            and n_per_cta == 32
            and n >= 24576
            and k % 2048 == 0
            and chunks_per_split > 8
            and (m <= 12 or k >= 4096)
        ):
            warps = 8
        elif (
            sm121
            and n_per_cta == 16
            and m <= 16
            and n <= 2048
            and 1280 <= k <= 3584
            and chunks_per_split > 8
        ):
            from ._nvfp4_tc_gemv import (
                effective_nvfp4_tc_gemv_chunk_k,
                effective_nvfp4_tc_gemv_warps,
            )

            # When tile_n=16 falls to chunk_k=64 under 4 warps, requesting 8
            # warps activates 5-7 K-warps per CTA without shrinking chunk_k.
            if (
                effective_nvfp4_tc_gemv_chunk_k(k, sk, 4, 16, max_rows=m) == 64
                and effective_nvfp4_tc_gemv_warps(k, sk, 8, 16, max_rows=m) > 4
            ):
                warps = 8
            else:
                warps = 2 if chunks_per_split <= 4 else 4
        else:
            warps = 2 if chunks_per_split <= 4 else 4
    return BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=n_per_cta,
        tile_k=64,
        split_k=sk,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )


def _mxfp4_quantized_ok(query, device) -> bool:
    try:
        _validate_config(query, BlockscaledConfig(mode="quantized"), device)
    except ValueError:
        return False
    return True


def _q8_0_tc_gemv_default_config(query, device):
    splits = q8_0_a16_tc_gemv_splits(query, device=device)
    n_blocks = (query.out_features + 15) // 16
    sms = _device_sm_count(device) or 48
    if n_blocks >= sms or splits[-1] == 1:
        sk = 1
    else:
        sk = next((s for s in splits if n_blocks * s >= sms), splits[-1])
    chunks_per_split = (query.padded_in_features // 32) // sk
    if query.num_tokens <= 16 and chunks_per_split >= 16:
        warps = 16
    elif chunks_per_split >= 8:
        warps = 8
    elif chunks_per_split >= 4:
        warps = 4
    else:
        warps = 2
    return BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=32,
        split_k=sk,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )


def _nrv2_tc_gemv_default_config(query, device=None):
    from ._nrv2_tc_gemv import effective_nrv2_tc_gemv_warps

    kb_total = query.padded_in_features // 256
    if query.num_tokens <= 8:
        tile_n = 16
        sk = nrv2_a16_tc_gemv_splits(query, tile_n, device=device)[0]
        warps = effective_nrv2_tc_gemv_warps(query.padded_in_features, sk, 8)
    else:
        tile_n = 32 if query.out_features % 32 == 0 else 16
        sk = nrv2_a16_tc_gemv_splits(query, tile_n, device=device)[0]
        target_w = (
            3 if (tile_n == 32 and kb_total % 3 == 0 and kb_total % 4 != 0) else 4
        )
        warps = effective_nrv2_tc_gemv_warps(query.padded_in_features, sk, target_w)
    return BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=256,
        split_k=sk,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )


def _nrv3_tc_gemv_default_config(query, device=None):
    from ._nrv3_tc_gemv import effective_nrv3_tc_gemv_warps

    kb_total = query.padded_in_features // 256
    if query.num_tokens <= 8:
        tile_n = 16
        sk = nrv3_a16_tc_gemv_splits(query, tile_n, device=device)[0]
        warps = effective_nrv3_tc_gemv_warps(query.padded_in_features, sk, 8)
    else:
        tile_n = 32 if query.out_features % 32 == 0 else 16
        sk = nrv3_a16_tc_gemv_splits(query, tile_n, device=device)[0]
        target_w = (
            3 if (tile_n == 32 and kb_total % 3 == 0 and kb_total % 4 != 0) else 4
        )
        warps = effective_nrv3_tc_gemv_warps(query.padded_in_features, sk, target_w)
    return BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=256,
        split_k=sk,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )


def _sm121_mxfp8_m32_tc_gemv_shape(query: BlockscaledQuery) -> bool:
    """Return whether an SM121 M <= 32 MXFP8 shape defaults to TC-GEMV."""
    return (
        query.in_features >= 3072
        and query.in_features % 3072 == 0
        and (
            query.out_features >= 6144
            or (query.out_features >= 3072 and query.in_features >= 6144)
        )
    ) or (query.out_features >= 12288 and query.in_features >= 4096)


def _default_config(query, device):
    if query.activation_mode == "quantized":
        return BlockscaledConfig(mode="quantized")
    if query.recipe == "mxfp4":
        if query.activation_mode == "a16" or (
            not _mxfp4_quantized_ok(query, device)
            and nvfp4_a16_tc_gemv_eligible(query, device)
        ):
            return _nvfp4_tc_gemv_default_config(query, device)
        return BlockscaledConfig(mode="quantized")
    sm120 = device is not None and device.compute_capability == (12, 0)
    sm121 = device is not None and device.compute_capability == (12, 1)
    if (
        mxfp8_a16_tc_gemv_eligible(query, device)
        and not _mxfp8_tc_gemv_large_k_excluded(query)
        and (
            not query.source_contiguous
            or query.num_tokens <= 28
            or (sm120 and query.num_tokens <= 48 and query.out_features <= 5120)
            or (
                sm121
                and query.num_tokens <= 32
                and _sm121_mxfp8_m32_tc_gemv_shape(query)
            )
        )
    ):
        return _tc_gemv_default_config(query, device)
    if nvfp4_a16_tc_gemv_eligible(query, device) and not query.source_contiguous:
        return _nvfp4_tc_gemv_default_config(query, device)
    if q8_0_a16_tc_gemv_eligible(query, device):
        return _q8_0_tc_gemv_default_config(query, device)
    if nrv2_a16_tc_gemv_eligible(query, device) and (
        query.recipe != "nrv2"
        or not query.source_contiguous
        or (
            query.num_tokens <= 28
            and not (query.num_tokens == 1 and query.out_features >= query.in_features)
        )
    ):
        return _nrv2_tc_gemv_default_config(query, device=device)
    if nrv3_a16_tc_gemv_eligible(query, device):
        return _nrv3_tc_gemv_default_config(query, device=device)
    if _automatic_a16(query, device) or (
        query.recipe == "nvfp4" and not query.activation_scale_available
    ):
        if nvfp4_a16_tc_gemv_eligible(query, device):
            return _nvfp4_tc_gemv_default_config(query, device)
        return _a16_default_config(query, device)
    if query.activation_mode == "a16" or query.recipe in DENSE_BLOCK_CODECS:
        if nvfp4_a16_tc_gemv_eligible(query, device):
            return _nvfp4_tc_gemv_default_config(query, device)
        return _a16_default_config(query, device)
    return BlockscaledConfig(mode="quantized")


def _sm121_block_codec_default_config(query, device):
    """SM121 (48 SMs, unified LPDDR5X) defaults for Q8_0 and IQ2_XS/IQ2_XXS.

    Baseline `_a16_default_config` over-splits narrow projections (N < 4096),
    uses tile_n=128 on wide Q8_0 (causing wave tails and register pressure),
    and forces tile_k=128 or SIMT tile_n=4 on small-M IQ2_XS/IQ2_XXS (halving
    the 256-weight super-block). Every tile returned here uses split_k=1 (zero
    caller workspace) and satisfies `row_padding` (`tile_m <= max(16, m)`).
    """
    if (
        device is None
        or device.compute_capability != (12, 1)
        or query.recipe not in BLOCK_CODECS
    ):
        return None
    m, n, k = query.num_tokens, query.out_features, query.in_features
    if n % 128 or n < 1024 or k < 1024:
        return None
    if query.recipe == "q8_0":
        if m > 96:
            return None
        if n >= 4096 and k >= 1536:
            if m <= 32:
                return BlockscaledConfig(
                    mode="a16", tile_m=16, tile_n=32, tile_k=256, split_k=1
                )
            if m <= 64:
                return BlockscaledConfig(
                    mode="a16", tile_m=16, tile_n=64, tile_k=64, split_k=1
                )
            return BlockscaledConfig(
                mode="a16", tile_m=32, tile_n=64, tile_k=64, split_k=1
            )
        if n < 4096:
            if m < 32:
                tile_m = 16
            elif m <= 64 or n < 3072:
                tile_m = 32
            else:
                tile_m = 64
            return BlockscaledConfig(
                mode="a16", tile_m=tile_m, tile_n=64, tile_k=64, split_k=1
            )
        return None
    if m > 64:
        return None
    sms = _device_sm_count(device) or 48
    if n >= 128 * sms:
        if m <= 8:
            return BlockscaledConfig(
                mode="a16", tile_m=8, tile_n=64, tile_k=256, split_k=1
            )
        if m <= 16:
            return BlockscaledConfig(
                mode="a16", tile_m=16, tile_n=64, tile_k=256, split_k=1
            )
        return None
    if m <= 16:
        tile_n = 128 if (n == 4096 and k >= 2048) else 64
        return BlockscaledConfig(
            mode="a16", tile_m=16, tile_n=tile_n, tile_k=256, split_k=1
        )
    if m <= 32:
        if n <= 1536 or n == 4096:
            return BlockscaledConfig(
                mode="a16", tile_m=16, tile_n=64, tile_k=256, split_k=1
            )
        if n == 2048:
            return BlockscaledConfig(
                mode="a16", tile_m=16, tile_n=128, tile_k=256, split_k=1
            )
        return None
    if n == 1024:
        return BlockscaledConfig(
            mode="a16", tile_m=16, tile_n=128, tile_k=256, split_k=1
        )
    return None


def _a16_default_config(query, device):
    if query.recipe == "mxfp8" or device is None:
        if _automatic_a16(query, device):
            return BlockscaledConfig(mode="a16", tile_n=128, tile_k=64, split_k=4)
        return BlockscaledConfig(mode="a16", tile_n=64, tile_k=64, split_k=1)
    sm121_block_codec = _sm121_block_codec_default_config(query, device)
    if sm121_block_codec is not None:
        return sm121_block_codec
    m, n, k = query.num_tokens, query.out_features, query.in_features
    sms = _device_sm_count(device) or 48
    iq2 = query.recipe in ("iq2_xs", "iq2_xxs", *PRQ_DENSE_CODECS)
    if query.recipe == "nrv2" and m == 1 and n >= k:
        return BlockscaledConfig(mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1)
    if query.recipe in DENSE_BLOCK_CODECS and m <= 8:
        # SIMT avoids tile staging for N8 packing and low-reuse GEMVs.
        if query.recipe in BLOCK_CODECS and (
            n % 128 or (m <= 2 and ((iq2 and n >= k) or k <= 1024))
        ):
            rows = max(1, m // 4) if n % 128 else 1 << (m - 1).bit_length()
            return BlockscaledConfig(
                mode="a16",
                tile_m=rows,
                tile_n=4,
                tile_k=256,
                split_k=1,
            )
        if n >= 128 * sms:
            return BlockscaledConfig(
                mode="a16",
                tile_m=8,
                tile_n=64,
                tile_k=256,
                split_k=1,
            )
    # On SM121 (48 SMs, 24 MiB L2), vocab-scale NVFP4 A16 projections above the
    # 80-row TC-GEMV ceiling (81 <= M <= 160, N >= 131072) lose occupancy under
    # 128x128 tiles; 32x64 (M <= 96) and 32x128 (97 <= M <= 160) with tile_k=64
    # double SM residency and require no split-K scratch.
    if (
        device.compute_capability == (12, 1)
        and query.recipe == "nvfp4"
        and n >= 131072
        and 81 <= m <= 160
    ):
        return BlockscaledConfig(
            mode="a16",
            tile_m=32,
            tile_n=64 if m <= 96 else 128,
            tile_k=64,
            split_k=1,
        )
    tile_m = 16 if iq2 else max(16, min(64, 1 << (m.bit_length() - 1)))
    if query.recipe == "nvfp4" and m > 16 and (n + 127) // 128 >= sms / 2:
        if m <= 32:
            tile_m = 32
        elif m <= 64:
            tile_m = 64
        else:
            # Single-pass tile_m=128, tile_n=128 for wide-N NVFP4 A16 at M=65..80
            # so large weights are read once instead of twice.
            tile_m = 128
    rows = (m + tile_m - 1) // tile_m
    wide = rows * ((n + 127) // 128) >= sms / 2
    tile_n = (
        128
        if (
            query.recipe == "nvfp4"
            or (m > 16 and (iq2 or n % 128 or wide))
            or (query.recipe == "q8_0" and n >= k)
        )
        else 64
    )
    tile_k = (128 if m <= 16 else 256) if iq2 else 64
    grid = rows * ((n + tile_n - 1) // tile_n)
    splits = [1]
    if grid < sms:
        for split in (2, 4, 8):
            workspace = split * m * n * 4
            if k // split >= 512 and (
                query.workspace_nbytes is None or workspace <= query.workspace_nbytes
            ):
                splits.append(split)
    # Extra partitions must offset their partial-output and reduction overhead.
    reduction_penalty = 0.005 if iq2 else 0.025
    split_k = min(
        splits,
        key=lambda split: (
            ((grid * split + sms - 1) // sms) / split + reduction_penalty * (split - 1)
        ),
    )
    if query.recipe == "nvfp4" and m <= 16 and split_k == 1:
        tile_k = 128
    return BlockscaledConfig(
        mode="a16",
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        split_k=split_k,
    )


# The A16 warp-MMA kernel converts each MXFP8 weight tile per 16-row M tile, which
# caps it near 150 TFLOPS on SM120 (BF16 GEMM ~420). From this many rows a prepared
# A16 call expands the weight into caller scratch once and runs a BF16 GEMM instead.
MXFP8_A16_DEQUANT_MIN_ROWS = 128
# The expanded weight lives in shared caller scratch; larger weights (e.g. an
# A16 MXFP8 LM head) keep the warp-MMA lowering instead of reserving it.
MXFP8_A16_DEQUANT_MAX_BYTES = 256 << 20


def mxfp8_a16_dequant(query, config):
    """Whether an A16 MXFP8 plan carries the expanded-weight lowering.

    It needs the caller-provided workspace (a plan-owned copy per layer would
    duplicate the weight in BF16), a 32-aligned logical K and a BF16 weight
    that fits both the caller's workspace limit and MXFP8_A16_DEQUANT_MAX_BYTES.
    """
    limit = MXFP8_A16_DEQUANT_MAX_BYTES
    if query.workspace_nbytes is not None:
        limit = min(limit, query.workspace_nbytes)
    return (
        query.recipe == "mxfp8"
        and config.mode == "a16"
        and config.a16_backend == "auto"
        and query.workspace_form == "provided"
        and query.num_tokens >= MXFP8_A16_DEQUANT_MIN_ROWS
        and query.in_features % 32 == 0
        and query.out_features * query.in_features * 2 <= limit
    )


def functional_mxfp8_quantization(query, config):
    return (
        query.recipe == "mxfp8"
        and config.mode == "quantized"
        and query.output_mode == "functional"
        and query.workspace_form == "owned"
        and query.source_activation == "identity"
    )


def effective_a16_config(query, config):
    return (
        config.tile_n,
        config.tile_k,
        min(config.split_k, (query.in_features + config.tile_k - 1) // config.tile_k),
    )


def mxfp8_a16_tc_gemv_eligible(query, device):
    from ._mxfp8_tc_gemv import MXFP8_TC_GEMV_MAX_ROWS

    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.recipe == "mxfp8"
        and query.num_tokens <= MXFP8_TC_GEMV_MAX_ROWS
        # The extended row capacity is qualified for contiguous activations.
        and (query.source_contiguous or query.num_tokens <= 32)
        and query.in_features % 16 == 0
        and query.padded_in_features % 64 == 0
        and query.out_features % 8 == 0
        and query.source_aligned
    )


def _tc_gemv_activation_staging_bytes(query) -> int:
    if query.source_activation == "swiglu_bf16":
        return ((query.num_tokens * query.in_features * 2 + 255) // 256) * 256
    return 0


def mxfp8_a16_tc_gemv_splits(
    query, n_per_cta: int = 16, device=None, *, include_wide_vocab_search: bool = False
):
    from ._mxfp8_tc_gemv import (
        mxfp8_tc_gemv_active_k,
        mxfp8_tc_gemv_workspace_bytes,
    )

    n_per_cta = int(n_per_cta)
    n_blocks = (query.out_features + n_per_cta - 1) // n_per_cta
    active_k = mxfp8_tc_gemv_active_k(query.in_features, query.padded_in_features)
    chunks = active_k // 64
    activation_bytes = _tc_gemv_activation_staging_bytes(query)
    sm121_dsmem = (
        device is not None and device.compute_capability == (12, 1) and n_per_cta == 16
    )
    sm121_subwave_n32 = n_per_cta == 32 and _is_sm121_subwave_n32(
        query, active_k, device
    )
    sms = _device_sm_count(device)
    min_wave, min_ctas, max_ctas = _sm_relative_split_bounds(
        device, base_min_wave=48, base_min_ctas=64, base_max_ctas=448
    )
    max_sk2_blocks = max_ctas // 2
    max_sm121_odd_ctas = (
        576 if (sms is None or sms >= 48) else max(64, (sms * 576) // 48)
    )
    cands = []
    if n_blocks >= min_wave or chunks <= 2 or sm121_subwave_n32:
        cands.append(1)
    for sk in (2, 3, 4, 5, 7, 8, 10, 16):
        if chunks % sk != 0:
            continue
        if query.workspace_nbytes is not None:
            needed = activation_bytes + mxfp8_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, sk, n_per_cta
            )
            if query.workspace_nbytes < needed:
                continue
        if (
            min_ctas <= n_blocks * sk <= max_ctas
            or (sk == 2 and n_blocks <= max_sk2_blocks)
            or (sk == 7 and query.num_tokens >= 17 and n_blocks <= max_sk2_blocks)
            or (
                sm121_dsmem
                and sk in (2, 4)
                and (
                    (n_blocks <= 1536 and n_blocks * sk >= min_ctas)
                    or (
                        include_wide_vocab_search
                        and query.out_features >= 32768
                        and active_k >= 4096
                        and chunks % 24 != 0
                        and query.num_tokens <= 32
                    )
                )
            )
            or (
                sm121_dsmem
                and sk in (3, 5)
                and min_ctas <= n_blocks * sk <= max_sm121_odd_ctas
            )
        ):
            cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def nvfp4_a16_tc_gemv_eligible(query, device):
    from ._nvfp4_tc_gemv import nvfp4_tc_gemv_max_rows

    max_rows = nvfp4_tc_gemv_max_rows()
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.recipe in ("nvfp4", "mxfp4")
        and query.num_tokens <= max_rows
        and (query.num_tokens <= 32 or query.out_features >= 1024)
        and query.in_features % 8 == 0
        and query.padded_in_features % 64 == 0
        and query.out_features % 8 == 0
        and query.source_aligned
    )


def nvfp4_a16_tc_gemv_splits(query, n_per_cta: int = 16, device=None):
    from ._nvfp4_tc_gemv import nvfp4_tc_gemv_workspace_bytes

    n_per_cta = int(n_per_cta)
    n_blocks = (query.out_features + n_per_cta - 1) // n_per_cta
    chunks = query.padded_in_features // 64
    activation_bytes = _tc_gemv_activation_staging_bytes(query)
    sm121_dsmem_lm = (
        device is not None
        and device.compute_capability == (12, 1)
        and n_per_cta == 16
        and query.num_tokens <= 16
        and query.out_features >= 32768
    )
    sms = _device_sm_count(device)
    min_wave, min_ctas, max_ctas = _sm_relative_split_bounds(
        device, base_min_wave=48, base_min_ctas=64, base_max_ctas=512
    )
    max_sk2_blocks = 384 if (sms is None or sms >= 48) else max(48, (sms * 384) // 48)
    max_sk7_blocks = 224 if (sms is None or sms >= 48) else max(32, (sms * 224) // 48)
    cands = []
    if n_blocks >= min_wave or chunks <= 2:
        cands.append(1)
    for sk in (2, 4, 7, 8, 16):
        if chunks % sk != 0:
            continue
        if query.workspace_nbytes is not None:
            needed = activation_bytes + nvfp4_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, sk, n_per_cta
            )
            if query.workspace_nbytes < needed:
                continue
        if (
            min_ctas <= n_blocks * sk <= max_ctas
            or (sk == 2 and n_blocks <= max_sk2_blocks)
            or (sk == 7 and query.num_tokens >= 17 and n_blocks <= max_sk7_blocks)
            # Unpartitioned SM121 allows multi-wave DSMEM clusters (see
            # sm120_dsmem_auto_requires_single_wave), so vocab-scale projections
            # intentionally bypass the 512-CTA cap for split_k in (2, 4).
            or (sm121_dsmem_lm and sk in (2, 4))
        ):
            cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def q8_0_a16_tc_gemv_eligible(query, device):
    from ._q8_0_tc_gemv import Q8_0_TC_GEMV_MAX_ROWS

    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.recipe == "q8_0"
        and query.num_tokens <= Q8_0_TC_GEMV_MAX_ROWS
        and query.in_features == query.padded_in_features
        and query.in_features % 32 == 0
        and query.out_features % 8 == 0
        and query.source_aligned
    )


def q8_0_a16_tc_gemv_splits(query, device=None):
    from ._q8_0_tc_gemv import q8_0_tc_gemv_workspace_bytes

    sms = _device_sm_count(device)
    max_blocks = 256 if (sms is None or sms >= 48) else max(32, (sms * 256) // 48)
    max_ctas = 512 if (sms is None or sms >= 48) else max(64, (sms * 512) // 48)
    n_blocks = (query.out_features + 15) // 16
    chunks = query.padded_in_features // 32
    activation_bytes = (
        ((query.num_tokens * query.in_features * 2 + 255) // 256) * 256
        if query.source_activation == "swiglu_bf16"
        else 0
    )
    cands = [1]
    for sk in (2, 4, 8):
        if chunks % sk != 0:
            continue
        if query.workspace_nbytes is not None:
            needed = activation_bytes + q8_0_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, sk
            )
            if query.workspace_nbytes < needed:
                continue
        if n_blocks < max_blocks and n_blocks * sk <= max_ctas:
            cands.append(sk)
    return tuple(cands)


def nrv2_a16_tc_gemv_eligible(query, device):
    from ._nrv2_tc_gemv import NRV2_TC_GEMV_MAX_ROWS

    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.recipe in NRV2_DENSE_CODECS
        and query.num_tokens <= NRV2_TC_GEMV_MAX_ROWS
        and query.in_features == query.padded_in_features
        and query.in_features % 256 == 0
        and query.out_features % 8 == 0
        and query.source_aligned
    )


def nrv2_a16_tc_gemv_splits(query, tile_n=16, device=None):
    from ._nrv2_tc_gemv import nrv2_tc_gemv_workspace_bytes

    min_wave, min_ctas, max_ctas = _sm_relative_split_bounds(
        device,
        base_min_wave=48,
        base_min_ctas=48,
        base_max_ctas=256,
        min_max_ctas=32,
    )
    n_tiles = (query.out_features + tile_n - 1) // tile_n
    kb_total = query.padded_in_features // 256
    activation_bytes = (
        ((query.num_tokens * query.in_features * 2 + 255) // 256) * 256
        if query.source_activation == "swiglu_bf16"
        else 0
    )
    cands = []
    if n_tiles >= min_wave or kb_total <= 2:
        cands.append(1)
    for sk in (2, 4, 8):
        if sk > kb_total:
            continue
        if query.workspace_nbytes is not None:
            needed = activation_bytes + nrv2_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, tile_n, sk
            )
            if query.workspace_nbytes < needed:
                continue
        if min_ctas <= n_tiles * sk <= max_ctas or (sk == 2 and n_tiles < min_wave):
            cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def nrv3_a16_tc_gemv_eligible(query, device):
    from ._nrv3_tc_gemv import NRV3_TC_GEMV_MAX_ROWS

    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.recipe in NRV3_DENSE_CODECS
        and query.num_tokens <= NRV3_TC_GEMV_MAX_ROWS
        and query.in_features == query.padded_in_features
        and query.in_features % 256 == 0
        and query.out_features % 8 == 0
        and query.source_aligned
    )


def nrv3_a16_tc_gemv_splits(query, tile_n=16, device=None):
    from ._nrv3_tc_gemv import nrv3_tc_gemv_workspace_bytes

    min_wave, min_ctas, max_ctas = _sm_relative_split_bounds(
        device,
        base_min_wave=48,
        base_min_ctas=48,
        base_max_ctas=256,
        min_max_ctas=32,
    )
    n_tiles = (query.out_features + tile_n - 1) // tile_n
    kb_total = query.padded_in_features // 256
    activation_bytes = (
        ((query.num_tokens * query.in_features * 2 + 255) // 256) * 256
        if query.source_activation == "swiglu_bf16"
        else 0
    )
    cands = []
    if n_tiles >= min_wave or kb_total <= 2:
        cands.append(1)
    for sk in (2, 4, 8):
        if sk > kb_total:
            continue
        if query.workspace_nbytes is not None:
            needed = activation_bytes + nrv3_tc_gemv_workspace_bytes(
                query.num_tokens, query.out_features, tile_n, sk
            )
            if query.workspace_nbytes < needed:
                continue
        if min_ctas <= n_tiles * sk <= max_ctas or (sk == 2 and n_tiles < min_wave):
            cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def _validate_config(query, config, device):
    if not isinstance(config, BlockscaledConfig) or config.mode not in (
        "a16",
        "quantized",
    ):
        raise ValueError("invalid packed precision configuration")
    if type(config.fuse_swiglu) is not bool or (
        config.fuse_swiglu
        and (query.source_activation != "swiglu_bf16" or config.mode != "quantized")
    ):
        raise ValueError(
            "fused SwiGLU packing requires a rounded SwiGLU quantized projection"
        )
    if query.activation_mode != "auto" and config.mode != query.activation_mode:
        raise ValueError("configuration conflicts with caller activation precision")
    if (
        config.a16_backend not in ("auto", "packed", "tc_gemv")
        or (
            config.a16_backend == "packed"
            and (config.mode != "a16" or query.recipe != "mxfp8")
        )
        or (
            config.a16_backend == "tc_gemv"
            and (
                config.mode != "a16"
                or query.recipe
                not in ("mxfp8", "nvfp4", "mxfp4", "q8_0", *PRQ_DENSE_CODECS)
            )
        )
    ):
        raise ValueError("explicit A16 backend is incompatible with recipe or mode")
    if (
        config.mode == "a16"
        and query.recipe == "mxfp4"
        and config.a16_backend != "tc_gemv"
    ):
        raise ValueError("MXFP4 A16 execution requires the tc_gemv backend")
    if config.a16_backend == "tc_gemv":
        if query.recipe == "q8_0":
            from ._q8_0_tc_gemv import q8_0_tc_gemv_workspace_bytes

            if not q8_0_a16_tc_gemv_eligible(query, device):
                raise ValueError(
                    "Q8_0 TC-GEMV A16 backend is ineligible for this query"
                )
            if (
                config.tile_m not in (None, 16)
                or config.tile_n != 16
                or config.tile_k != 32
                or type(config.split_k) is not int
                or config.split_k not in (1, 2, 4, 8, 16)
                or (query.padded_in_features // 32) % config.split_k != 0
                or type(config.mma_warps) is not int
                or config.mma_warps not in (2, 4, 8, 16)
                or config.dense_config is not None
                or config.tc_gemv_dsmem is not None
                or config.tc_gemv_evict_ck128 is not None
            ):
                raise ValueError("invalid Q8_0 TC-GEMV A16 configuration")
            if query.workspace_nbytes is not None:
                activation_bytes = _tc_gemv_activation_staging_bytes(query)
                needed = activation_bytes + q8_0_tc_gemv_workspace_bytes(
                    query.num_tokens, query.out_features, config.split_k
                )
                if query.workspace_nbytes < needed:
                    raise ValueError(
                        "caller workspace is too small for Q8_0 TC-GEMV split-K"
                    )
            return
        if query.recipe in PRQ_DENSE_CODECS:
            if query.recipe in NRV2_DENSE_CODECS:
                from ._nrv2_tc_gemv import (
                    effective_nrv2_tc_gemv_warps as effective_prq_warps,
                    nrv2_tc_gemv_workspace_bytes as prq_ws_bytes,
                )

                eligible_prq = nrv2_a16_tc_gemv_eligible(query, device)
                prq_label = "NRV2"
            else:
                from ._nrv3_tc_gemv import (
                    effective_nrv3_tc_gemv_warps as effective_prq_warps,
                    nrv3_tc_gemv_workspace_bytes as prq_ws_bytes,
                )

                eligible_prq = nrv3_a16_tc_gemv_eligible(query, device)
                prq_label = "NRV3"

            if not eligible_prq:
                raise ValueError(
                    f"{prq_label} TC-GEMV A16 backend is ineligible for this query"
                )
            kb_total = query.padded_in_features // 256
            if (
                config.tile_m not in (None, 16)
                or type(config.tile_n) is not int
                or config.tile_n not in (16, 32, 64)
                or config.tile_k != 256
                or type(config.split_k) is not int
                or config.split_k not in (1, 2, 4, 8, 16)
                or config.split_k > kb_total
                or type(config.mma_warps) is not int
                or not (1 <= config.mma_warps <= 16)
                or (config.tile_n // 16)
                * effective_prq_warps(
                    query.padded_in_features, config.split_k, config.mma_warps
                )
                > 16
                or config.dense_config is not None
                or config.tc_gemv_dsmem is not None
                or config.tc_gemv_evict_ck128 is not None
            ):
                raise ValueError(f"invalid {prq_label} TC-GEMV A16 configuration")
            if query.workspace_nbytes is not None:
                activation_bytes = _tc_gemv_activation_staging_bytes(query)
                needed = activation_bytes + prq_ws_bytes(
                    query.num_tokens,
                    query.out_features,
                    config.tile_n,
                    config.split_k,
                )
                if query.workspace_nbytes < needed:
                    raise ValueError(
                        f"caller workspace is too small for {prq_label} TC-GEMV split-K"
                    )
            return
        if query.recipe in ("nvfp4", "mxfp4"):
            from ._nvfp4_tc_gemv import nvfp4_tc_gemv_workspace_bytes

            if not nvfp4_a16_tc_gemv_eligible(query, device):
                raise ValueError(
                    f"{query.recipe.upper()} TC-GEMV A16 backend is ineligible for this query"
                )
            ws_fn = nvfp4_tc_gemv_workspace_bytes
            active_k = query.padded_in_features
            valid_splits = (1, 2, 4, 7, 8, 16)
        else:
            from ._mxfp8_tc_gemv import (
                mxfp8_tc_gemv_active_k,
                mxfp8_tc_gemv_workspace_bytes,
            )

            if not mxfp8_a16_tc_gemv_eligible(query, device):
                raise ValueError(
                    "MXFP8 TC-GEMV A16 backend is ineligible for this query"
                )
            ws_fn = mxfp8_tc_gemv_workspace_bytes
            active_k = mxfp8_tc_gemv_active_k(
                query.in_features, query.padded_in_features
            )
            valid_splits = (1, 2, 3, 4, 5, 7, 8, 10, 16)
        from b12x._lib.utils.dsmem import SM120_DSMEM_CLUSTER_SIZES

        valid_tile_n = (
            (64, 128)
            if query.recipe in ("nvfp4", "mxfp4") and query.num_tokens > 32
            else (16, 32, 64, 128)
            if query.recipe in ("nvfp4", "mxfp4")
            else (16, 32)
        )
        valid_n64_warps = (4, 8) if query.num_tokens > 8 else (4,)
        valid_n128_warps = (8,)
        nvfp4_uneven_ok = (
            query.recipe in ("nvfp4", "mxfp4")
            and config.tile_n in (16, 32)
            and active_k % 256 == 0
            and type(config.split_k) is int
            and config.split_k >= 1
            and (active_k // 256) >= config.split_k
        )
        valid_kwarp_warps = (
            (2, 4, 8, 16)
            if (query.recipe in ("nvfp4", "mxfp4") and config.tile_n == 16)
            else (2, 4, 8, 12, 24)
            if (query.recipe == "mxfp8" and config.tile_n == 16)
            else (2, 4, 8)
        )
        if (
            config.tile_m not in (None, 16)
            or config.tile_n not in valid_tile_n
            or config.tile_k != 64
            or type(config.split_k) is not int
            or config.split_k not in valid_splits
            or ((active_k // 64) % config.split_k != 0 and not nvfp4_uneven_ok)
            or type(config.mma_warps) is not int
            or (
                config.mma_warps not in valid_n128_warps
                if config.tile_n == 128
                else config.mma_warps not in valid_n64_warps
                if config.tile_n == 64
                else config.mma_warps not in valid_kwarp_warps
            )
            or config.dense_config is not None
            or (
                config.tc_gemv_dsmem is not None
                and (
                    type(config.tc_gemv_dsmem) is not bool
                    or query.recipe not in _DSMEM_TC_GEMV_RECIPES
                    or config.split_k not in SM120_DSMEM_CLUSTER_SIZES
                )
            )
            or (
                config.tc_gemv_evict_ck128 is not None
                and (
                    type(config.tc_gemv_evict_ck128) is not bool
                    or query.recipe not in ("nvfp4", "mxfp4")
                    or config.tile_n not in (64, 128)
                )
            )
        ):
            raise ValueError(
                f"invalid {query.recipe.upper()} TC-GEMV A16 configuration"
            )
        if query.recipe == "mxfp8" and config.mma_warps in (12, 24):
            # Defensive ceiling guarding against future MXFP8_TC_GEMV_MAX_ROWS
            # or tile_n > 16 expansion exceeding 96 KiB dynamic shared memory.
            from ._mxfp8_tc_gemv import (
                effective_mxfp8_tc_gemv_warps,
                mxfp8_tc_gemv_dynamic_smem_bytes,
            )

            eff_w = effective_mxfp8_tc_gemv_warps(
                active_k, config.split_k, config.mma_warps
            )
            if (
                mxfp8_tc_gemv_dynamic_smem_bytes(
                    eff_w, query.num_tokens, config.tile_n // 16
                )
                > _MXFP8_TC_GEMV_MAX_SMEM_BYTES
            ):
                raise ValueError(
                    "invalid MXFP8 TC-GEMV A16 configuration: shared memory exceeds 96 KiB"
                )
        if query.workspace_nbytes is not None:
            activation_bytes = _tc_gemv_activation_staging_bytes(query)
            needed = activation_bytes + ws_fn(
                query.num_tokens, query.out_features, config.split_k, config.tile_n
            )
            if query.workspace_nbytes < needed:
                raise ValueError(
                    f"caller workspace is too small for {query.recipe.upper()} TC-GEMV split-K"
                )
        return
    if config.tc_gemv_dsmem is not None:
        raise ValueError(
            "tc_gemv_dsmem requires MXFP8, NVFP4, or MXFP4 TC-GEMV split-K execution"
        )
    if config.tc_gemv_evict_ck128 is not None:
        raise ValueError(
            "tc_gemv_evict_ck128 requires NVFP4 or MXFP4 TC-GEMV tile_n in (64, 128)"
        )
    if config.dense_config is not None:
        if config.mode != "quantized" or query.recipe not in (
            "nvfp4",
            "mxfp4",
            "mxfp8",
        ):
            raise ValueError("dense_config requires quantized FP4 or FP8 execution")
        from b12x.gemm._tuning import TUNING as DENSE_TUNING

        inner = quantized_query(query, expected_m=quantized_expected_m(query))
        DENSE_TUNING.validate_query(inner, device)
        DENSE_TUNING.validate_config(
            inner, DENSE_TUNING.decode_config(config.dense_config), device
        )
    if (
        query.recipe in DENSE_BLOCK_CODECS
        and query.recipe != "nrv2"
        and config.mode != "a16"
    ):
        raise ValueError("IQ2_XS supports only A16 execution")
    if config.mma_warps is not None and not (
        type(config.mma_warps) is int
        and config.mma_warps in (2, 4)
        and config.mode == "a16"
        and query.recipe == "mxfp8"
        and config.tile_m in (None, 16)
    ):
        raise ValueError(
            "explicit compute warps require two- or four-warp MXFP8 A16 M16 execution"
        )
    if config.prefill_variant is not None:
        if config.prefill_variant not in _PREFILL_128X256_VARIANTS:
            raise ValueError(f"invalid prefill_variant: {config.prefill_variant!r}")
        if config.mode != "quantized" or query.recipe != "mxfp8":
            raise ValueError("prefill_variant requires quantized MXFP8 execution")
        if (
            config.dense_config is None
            or config.dense_config.get("tile_m") != 128
            or config.dense_config.get("tile_n") != 256
            or config.dense_config.get("swap_ab")
            or (config.dense_config.get("split_k_slices") or 1) != 1
        ):
            raise ValueError(
                "prefill_variant requires explicit unswapped (128, 256) dense_config"
            )
        if config.prefill_variant == "v15_241_sk":
            if query.workspace_form != "provided":
                raise ValueError(
                    "prefill_variant='v15_241_sk' requires workspace_form='provided'"
                )
            from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

            sm_count = _device_sm_count(device) or 188
            if (
                streamk_required_bytes(
                    query.num_tokens,
                    query.out_features,
                    1,
                    query.padded_in_features,
                    sm_count,
                )
                <= 0
            ):
                raise ValueError(
                    "prefill_variant='v15_241_sk' requires Stream-K eligible geometry"
                )
    if config.mode == "a16":
        if query.recipe == "mxfp4":
            raise ValueError("MXFP4 does not support A16 execution")
        simt = (
            query.recipe in BLOCK_CODECS or query.recipe in NRV2_DENSE_CODECS
        ) and config.tile_n == 4
        row_tiles = (
            (1, 2, 4, 8)
            if simt
            else (8, 16, 32, 64)
            if query.recipe in DENSE_BLOCK_CODECS
            else (16, 32, 64, 128)
            if query.recipe == "nvfp4"
            else (16, 32, 64)
        )
        if (
            (simt and config.tile_m is None)
            or config.tile_m is not None
            and (type(config.tile_m) is not int or config.tile_m not in row_tiles)
        ):
            raise ValueError("invalid A16 row tile")
        if config.tile_m == 128 and config.tile_n != 128:
            raise ValueError("NVFP4 A16 M128 tile requires N128")
        if query.recipe == "mxfp8" and config.tile_m not in (None, 16):
            raise ValueError("MXFP8 A16 requires a 16-row tile")
        if not simt and config.tile_m == 8 and config.split_k != 1:
            raise ValueError("transposed IQ2_XS does not support split-K")
        if (
            query.recipe == "q8_0"
            and config.tile_n == 32
            and (config.tile_m not in (None, 16) or query.num_tokens > 32)
        ):
            raise ValueError("Q8 N32 requires M16 tiles and at most 32 rows")
        if (
            type(config.tile_n) is not int
            or config.tile_n
            not in (
                (4,)
                if simt
                else (32, 64, 128)
                if query.recipe in ("mxfp8", "q8_0")
                else (64, 128)
            )
            or type(config.tile_k) is not int
            or config.tile_k
            not in (
                (256,)
                if simt
                else (128, 256)
                if query.recipe in NRV3_DENSE_CODECS
                else (64, 128, 256)
                if query.recipe
                in ("iq2_xs", "iq2_xxs", "q8_0", *NRV2_DENSE_CODECS, "nvfp4", "mxfp8")
                else (64, 128)
            )
            or type(config.split_k) is not int
            or config.split_k not in ((1,) if simt else (1, 2, 4, 8, 16))
        ):
            raise ValueError("invalid A16 launch geometry")
        if query.padded_in_features % 32 or query.out_features % 8:
            raise ValueError("A16 requires stored K32 and N8")
        if device is None or device.compute_capability not in ((12, 0), (12, 1)):
            raise ValueError("A16 requires SM120/SM121")
        if not query.source_contiguous or not query.source_aligned:
            raise ValueError("A16 requires contiguous 16-byte-aligned source storage")
        if query.workspace_nbytes is not None:
            split = effective_a16_config(query, config)[2]
            needed = (
                split * query.num_tokens * query.out_features * 4 if split > 1 else 0
            )
            if query.workspace_nbytes < needed:
                raise ValueError("caller workspace is too small for A16 split-K")
    else:
        if any(
            value is not None
            for value in (config.tile_m, config.tile_n, config.tile_k, config.split_k)
        ):
            raise ValueError("quantized execution has no A16 launch knobs")
        if query.padded_in_features % (256 if query.recipe == "mxfp4" else 128):
            raise ValueError(
                "quantized execution requires K256 for MXFP4 or K128 otherwise"
            )
        if query.workspace_nbytes is not None:
            from ._preparation import _workspace_bytes

            needed = _workspace_bytes(query, config, device)
            if query.workspace_nbytes < needed:
                raise ValueError(
                    "caller workspace is too small for quantized execution"
                )
        if not functional_mxfp8_quantization(query, config):
            if query.out_features % 8:
                raise ValueError("workspace quantization requires N8")
            if not query.source_contiguous or not query.source_aligned:
                raise ValueError(
                    "workspace quantization requires contiguous aligned source storage"
                )
        if query.recipe in ("nvfp4", "nrv2") and not query.activation_scale_available:
            raise ValueError("quantized NVFP4 requires the caller's activation scale")
        if query.recipe == "mxfp8" and query.activation_scale_available:
            raise ValueError("MXFP8 does not use an activation global scale")


def _tuning_parameters(query, device):
    dense_configs = (None,)
    if (
        query.recipe in ("nvfp4", "mxfp4", "mxfp8")
        and query.activation_mode != "a16"
        and query.autotune_effort != "off"
    ):
        from b12x.gemm._tuning import TUNING as DENSE_TUNING

        try:
            _validate_config(query, BlockscaledConfig(mode="quantized"), device)
        except ValueError:
            pass
        else:
            inner = quantized_query(query, expected_m=quantized_expected_m(query))
            dense_configs += tuple(
                dict.fromkeys(
                    DENSE_TUNING.config_payload(
                        replace(config, prefill_variant=None)
                        if config.prefill_variant is not None
                        else config
                    )
                    for _, config in DENSE_TUNING.choices(inner, device)
                )
            )

    from b12x._lib.utils.dsmem import (
        SM120_DSMEM_AUTO_CLUSTER_SIZES,
        SM120_DSMEM_CLUSTER_SIZES,
        sm120_dsmem_env_disabled,
    )
    from ._mxfp8_tc_gemv import (
        effective_mxfp8_tc_gemv_warps,
        mxfp8_tc_gemv_active_k,
        mxfp8_tc_gemv_dynamic_smem_bytes,
        mxfp8_tc_gemv_workspace_bytes,
    )
    from ._nvfp4_tc_gemv import nvfp4_tc_gemv_workspace_bytes

    expanded = mxfp8_a16_dequant(query, BlockscaledConfig(mode="a16"))
    mxfp8_tc_gemv = mxfp8_a16_tc_gemv_eligible(query, device)
    nvfp4_tc_gemv = nvfp4_a16_tc_gemv_eligible(query, device)
    q8_tc_gemv = q8_0_a16_tc_gemv_eligible(query, device)
    nrv2_tc_gemv = nrv2_a16_tc_gemv_eligible(query, device)
    nrv3_tc_gemv = nrv3_a16_tc_gemv_eligible(query, device)
    prq_tc_gemv = nrv2_tc_gemv or nrv3_tc_gemv
    tc_gemv = mxfp8_tc_gemv or nvfp4_tc_gemv or q8_tc_gemv or prq_tc_gemv
    sm120_plus = device is not None and device.compute_capability in ((12, 0), (12, 1))
    dev_sm_count = _device_sm_count(device)
    dsmem_env_disabled = sm120_dsmem_env_disabled()
    tc_act_bytes = _tc_gemv_activation_staging_bytes(query)

    def _legal_mxfp8_splits(tile_n: int, active_k: int) -> tuple[int, ...]:
        chunks = active_k // 64
        out = []
        for sk in (1, 2, 3, 4, 5, 7, 8, 10, 16):
            if chunks % sk != 0:
                continue
            if query.workspace_nbytes is not None:
                needed = tc_act_bytes + mxfp8_tc_gemv_workspace_bytes(
                    query.num_tokens, query.out_features, sk, tile_n
                )
                if query.workspace_nbytes < needed:
                    continue
            out.append(sk)
        return tuple(out)

    def _legal_nvfp4_splits(tile_n: int, active_k: int) -> tuple[int, ...]:
        chunks = active_k // 64
        out = []
        for sk in (1, 2, 4, 7, 8, 16):
            uneven_ok = (
                tile_n in (16, 32) and active_k % 256 == 0 and (active_k // 256) >= sk
            )
            if chunks % sk != 0 and not uneven_ok:
                continue
            if query.workspace_nbytes is not None:
                needed = tc_act_bytes + nvfp4_tc_gemv_workspace_bytes(
                    query.num_tokens, query.out_features, sk, tile_n
                )
                if query.workspace_nbytes < needed:
                    continue
            out.append(sk)
        return tuple(out)

    if mxfp8_tc_gemv:
        tc_active_k = mxfp8_tc_gemv_active_k(
            query.in_features, query.padded_in_features
        )
        tc_legal_16 = _legal_mxfp8_splits(16, tc_active_k)
        tc_legal_32 = (
            _legal_mxfp8_splits(32, tc_active_k) if query.out_features >= 32 else ()
        )
        tc_legal_64 = ()
        tc_legal_128 = ()
        tc_splits_16 = mxfp8_a16_tc_gemv_splits(
            query, 16, device=device, include_wide_vocab_search=True
        )
        tc_n32_ok = (
            query.num_tokens
            >= (
                12
                if (
                    device is not None
                    and device.compute_capability in ((12, 0), (12, 1))
                )
                else 17
            )
            and query.out_features >= 512
        ) or _is_sm121_subwave_n32(query, tc_active_k, device)
        tc_splits_32 = (
            mxfp8_a16_tc_gemv_splits(query, 32, device=device) if tc_n32_ok else ()
        )
        tc_n64_ok = False
        tc_splits_64 = ()
        tc_n128_sm121 = False
        tc_n128_sm120_legacy_sk = None
        tc_n128_ok = False
        tc_splits_128 = ()
    elif nvfp4_tc_gemv:
        tc_active_k = query.padded_in_features
        if query.num_tokens > 32:
            tc_legal_16 = ()
            tc_legal_32 = ()
            tc_splits_16 = ()
            tc_n32_ok = False
            tc_splits_32 = ()
        else:
            tc_legal_16 = _legal_nvfp4_splits(16, tc_active_k)
            tc_legal_32 = (
                _legal_nvfp4_splits(32, tc_active_k) if query.out_features >= 32 else ()
            )
            tc_splits_16 = nvfp4_a16_tc_gemv_splits(query, 16, device=device)
            tc_n32_ok = query.out_features >= 512
            tc_splits_32 = (
                nvfp4_a16_tc_gemv_splits(query, 32, device=device) if tc_n32_ok else ()
            )
        tc_legal_64 = (
            _legal_nvfp4_splits(64, tc_active_k) if query.out_features >= 64 else ()
        )
        tc_legal_128 = (
            _legal_nvfp4_splits(128, tc_active_k) if query.out_features >= 128 else ()
        )
        tc_n64_ok = query.out_features >= 1024
        tc_splits_64 = (
            nvfp4_a16_tc_gemv_splits(query, 64, device=device) if tc_n64_ok else ()
        )
        tc_n128_sm121 = (
            _is_sm121_device(device)
            and query.out_features >= 1024
            and query.num_tokens >= 9
        )
        tc_n128_sm120_legacy_sk = (
            tc_splits_64[0]
            if (
                tc_splits_64
                and _sm120_nvfp4_legacy_n128_upgrade(query, device, tc_splits_64[0])
            )
            else None
        )
        tc_n128_ok = tc_n128_sm121 or tc_n128_sm120_legacy_sk is not None
        tc_splits_128 = (
            nvfp4_a16_tc_gemv_splits(query, 128, device=device) if tc_n128_ok else ()
        )
    else:
        tc_legal_16 = ()
        tc_legal_32 = ()
        tc_legal_64 = ()
        tc_legal_128 = ()
        tc_splits_16 = ()
        tc_n32_ok = False
        tc_splits_32 = ()
        tc_n64_ok = False
        tc_splits_64 = ()
        tc_n128_sm121 = False
        tc_n128_sm120_legacy_sk = None
        tc_n128_ok = False
        tc_splits_128 = ()
        tc_active_k = query.padded_in_features
    q8_tc_splits = q8_0_a16_tc_gemv_splits(query, device=device) if q8_tc_gemv else ()
    prq_tc_choices = set()
    prq_default_tc_choices = set()
    prq_warp_values = [None]
    if prq_tc_gemv:
        if nrv2_tc_gemv:
            from ._nrv2_tc_gemv import (
                effective_nrv2_tc_gemv_warps as effective_prq_warps,
            )

            prq_splits_fn = nrv2_a16_tc_gemv_splits
        else:
            from ._nrv3_tc_gemv import (
                effective_nrv3_tc_gemv_warps as effective_prq_warps,
            )

            prq_splits_fn = nrv3_a16_tc_gemv_splits

        kb_total = query.padded_in_features // 256
        for sk in prq_splits_fn(query, 16, device=device):
            max_chunks = (kb_total + sk - 1) // sk
            audit_w16 = [2, 4, 8]
            if max_chunks >= 16:
                audit_w16.append(16)
            for w in audit_w16:
                ew = effective_prq_warps(query.padded_in_features, sk, w)
                prq_tc_choices.add((16, sk, ew))
            if query.num_tokens <= 8:
                def_w16 = [4, 8]
                if sk == 1 and kb_total >= 16 and query.out_features >= 4096:
                    def_w16.append(16)
            elif query.out_features % 32 != 0:
                def_w16 = [2, 4, 8]
            else:
                def_w16 = [4, 8]
            for w in def_w16:
                ew = effective_prq_warps(query.padded_in_features, sk, w)
                prq_default_tc_choices.add((16, sk, ew))
        if query.out_features % 32 == 0:
            for sk in prq_splits_fn(query, 32, device=device):
                for w in (2, 3, 4, 8):
                    ew = effective_prq_warps(query.padded_in_features, sk, w)
                    if 2 * ew <= 16:
                        prq_tc_choices.add((32, sk, ew))
                if query.num_tokens > 8:
                    def_w32 = (
                        (3, 4, 8)
                        if (kb_total % 3 == 0 and kb_total % 4 != 0)
                        else (4, 8)
                    )
                    for w in def_w32:
                        ew = effective_prq_warps(query.padded_in_features, sk, w)
                        if 2 * ew <= 16:
                            prq_default_tc_choices.add((32, sk, ew))
            if query.out_features % 64 == 0:
                for sk in prq_splits_fn(query, 64, device=device):
                    for w in (2, 4):
                        ew = effective_prq_warps(query.padded_in_features, sk, w)
                        if 4 * ew <= 16:
                            prq_tc_choices.add((64, sk, ew))
                            if query.num_tokens > 8:
                                prq_default_tc_choices.add((64, sk, ew))
        for _, _, ew in sorted(prq_tc_choices):
            if ew not in prq_warp_values:
                prq_warp_values.append(ew)

    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

    race_prefill_variants = (
        query.recipe == "mxfp8"
        and query.activation_mode != "a16"
        and query.num_tokens >= 512
    )
    sm_count_for_sk = _device_sm_count(device) or 188
    sk_bytes_for_params = streamk_required_bytes(
        query.num_tokens,
        query.out_features,
        1,
        query.padded_in_features,
        sm_count_for_sk,
    )
    prefill_sk_eligible = (
        race_prefill_variants
        and query.workspace_form == "provided"
        and sk_bytes_for_params > 0
        and (
            query.workspace_nbytes is None
            or query.workspace_nbytes >= sk_bytes_for_params
        )
    )
    active_prefill_variants = (
        _PREFILL_128X256_VARIANTS
        if prefill_sk_eligible
        else _PREFILL_128X256_VARIANTS[:2]
    )

    def _is_128x256_dense(dense) -> bool:
        return (
            dense is not None
            and dense.get("tile_m") == 128
            and dense.get("tile_n") == 256
            and not dense.get("swap_ab")
            and (dense.get("split_k_slices") or 1) == 1
        )

    def eligible(parameters):
        if (
            expanded
            and parameters["mode"] == "a16"
            and parameters["a16_backend"] == "auto"
        ):
            return (
                parameters["tile_m"],
                parameters["tile_n"],
                parameters["tile_k"],
                parameters["split_k"],
                parameters["mma_warps"],
                parameters["tc_gemv_dsmem"],
                parameters["tc_gemv_evict_ck128"],
            ) == (16, 64, 64, 1, 4, None, None)
        if parameters["mode"] != "a16":
            pv = parameters["prefill_variant"]
            if race_prefill_variants and _is_128x256_dense(parameters["dense_config"]):
                return pv in active_prefill_variants
            return pv is None
        if parameters["a16_backend"] == "tc_gemv":
            if mxfp8_tc_gemv or nvfp4_tc_gemv:
                if not (parameters["tile_m"] == 16 and parameters["tile_k"] == 64):
                    return False
                tile_n = parameters["tile_n"]
                sk = parameters["split_k"]
                warps = parameters["mma_warps"]
                if tile_n == 16:
                    if sk not in tc_legal_16:
                        return False
                elif tile_n == 32:
                    if sk not in tc_legal_32:
                        return False
                elif tile_n == 64:
                    if sk not in tc_legal_64:
                        return False
                elif tile_n == 128:
                    if sk not in tc_legal_128:
                        return False
                else:
                    return False
                if parameters["tc_gemv_dsmem"] is not None:
                    if (
                        not sm120_plus
                        or dev_sm_count is None
                        or sk not in SM120_DSMEM_CLUSTER_SIZES
                    ):
                        return False
                    if parameters["tc_gemv_dsmem"] is True and (
                        dsmem_env_disabled or dev_sm_count < sk
                    ):
                        return False
                if nvfp4_tc_gemv:
                    if tile_n == 128:
                        if warps != 8:
                            return False
                    elif tile_n == 64:
                        valid_w = (4, 8) if query.num_tokens > 8 else (4,)
                        if warps not in valid_w:
                            return False
                    elif tile_n == 16:
                        if warps not in (2, 4, 8, 16):
                            return False
                    else:
                        if warps not in (2, 4, 8):
                            return False
                    if (
                        tile_n in (16, 32)
                        and warps == 2
                        and ((tc_active_k // 64) // sk) > 8
                    ):
                        from ._nvfp4_tc_gemv import (
                            effective_nvfp4_tc_gemv_chunk_k,
                            effective_nvfp4_tc_gemv_warps,
                        )

                        if effective_nvfp4_tc_gemv_warps(
                            tc_active_k, sk, 2, tile_n, max_rows=query.num_tokens
                        ) == effective_nvfp4_tc_gemv_warps(
                            tc_active_k, sk, 4, tile_n, max_rows=query.num_tokens
                        ) and effective_nvfp4_tc_gemv_chunk_k(
                            tc_active_k, sk, 2, tile_n, max_rows=query.num_tokens
                        ) == effective_nvfp4_tc_gemv_chunk_k(
                            tc_active_k, sk, 4, tile_n, max_rows=query.num_tokens
                        ):
                            return False
                    if parameters["tc_gemv_evict_ck128"] is not None:
                        if not _nvfp4_tc_gemv_evict_ck128_applicable(
                            query, tile_n, sk, warps
                        ):
                            return False
                    return True
                if parameters["tc_gemv_evict_ck128"] is not None:
                    return False
                valid_mx_w = (2, 4, 8, 12, 24) if tile_n == 16 else (2, 4, 8)
                if warps not in valid_mx_w:
                    return False
                chunks_per_split = (tc_active_k // 64) // sk
                if (
                    warps == 2
                    and chunks_per_split > 4
                    and effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 2)
                    == effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 4)
                ):
                    return False
                if warps in (12, 24):
                    eff_w = effective_mxfp8_tc_gemv_warps(tc_active_k, sk, warps)
                    if (
                        mxfp8_tc_gemv_dynamic_smem_bytes(
                            eff_w, query.num_tokens, tile_n // 16
                        )
                        > _MXFP8_TC_GEMV_MAX_SMEM_BYTES
                    ):
                        return False
                return True
            if q8_tc_gemv:
                if (
                    parameters["tc_gemv_dsmem"] is not None
                    or parameters["tc_gemv_evict_ck128"] is not None
                ):
                    return False
                if not (
                    parameters["tile_m"] == 16
                    and parameters["tile_n"] == 16
                    and parameters["tile_k"] == 32
                    and parameters["split_k"] in q8_tc_splits
                ):
                    return False
                chunks_per_split = (query.padded_in_features // 32) // parameters[
                    "split_k"
                ]
                if chunks_per_split <= 4:
                    return parameters["mma_warps"] in (2, 4)
                if chunks_per_split <= 8:
                    return parameters["mma_warps"] in (4, 8)
                return parameters["mma_warps"] in (4, 8, 16)
            if prq_tc_gemv:
                return (
                    parameters["tc_gemv_dsmem"] is None
                    and parameters["tc_gemv_evict_ck128"] is None
                    and parameters["tile_m"] == 16
                    and parameters["tile_k"] == 256
                    and (
                        parameters["tile_n"],
                        parameters["split_k"],
                        parameters["mma_warps"],
                    )
                    in prq_tc_choices
                )
            return False
        if (
            parameters["tc_gemv_dsmem"] is not None
            or parameters["tc_gemv_evict_ck128"] is not None
        ):
            return False
        if query.recipe == "mxfp4":
            return False
        if (
            parameters["tile_n"] == 16
            or parameters["tile_k"] == 32
            or parameters["mma_warps"] not in (None, 2, 4)
            or parameters["split_k"] in (3, 5, 7, 10)
            or (query.recipe != "mxfp8" and parameters["mma_warps"] is not None)
        ):
            return False
        if parameters["tile_n"] == 32 and not (
            query.recipe == "mxfp8"
            or query.recipe == "q8_0"
            and query.num_tokens <= 32
            and parameters["tile_m"] == 16
        ):
            return False
        if parameters["tile_n"] == 4:
            return (
                (
                    query.recipe in BLOCK_CODECS
                    or query.recipe == "nrv2"
                    and query.num_tokens == 1
                )
                and query.num_tokens <= 8
                and parameters["tile_m"] in (1, 2, 4, 8)
                and parameters["tile_k"] == 256
                and parameters["split_k"] == 1
            )
        if parameters["tile_m"] == 8:
            return (
                query.recipe in DENSE_BLOCK_CODECS
                and parameters["split_k"] == 1
                and (
                    parameters["tile_k"] in (128, 256)
                    if query.recipe in NRV3_DENSE_CODECS
                    else True
                )
                and (parameters["tile_n"] == 64 or query.out_features > 64)
            )
        return (
            parameters["tile_m"]
            in ((16, 32, 64, 128) if query.recipe == "nvfp4" else (16, 32, 64))
            and (parameters["tile_m"] != 128 or parameters["tile_n"] == 128)
            and parameters["tile_k"]
            in (
                (128, 256)
                if query.recipe in NRV3_DENSE_CODECS
                else (64, 128, 256)
                if query.recipe
                in ("iq2_xs", "iq2_xxs", "q8_0", *NRV2_DENSE_CODECS, "nvfp4", "mxfp8")
                else (64, 128)
            )
            and (parameters["tile_m"] == 16 or query.recipe != "mxfp8")
        )

    def row_padding(parameters):
        return (
            parameters["mode"] != "a16"
            or parameters["tile_m"] <= max(16, query.num_tokens)
            or (
                query.recipe == "nvfp4"
                and parameters["tile_m"] in (32, 64, 128)
                and parameters["tile_m"] // 2 < query.num_tokens
            )
        )

    def narrow_output(parameters):
        return (
            parameters["mode"] != "a16"
            or parameters["tile_n"] != 128
            or query.out_features > 64
            or query.recipe == "nvfp4"
            or (query.recipe == "mxfp8" and _automatic_a16(query, device))
            or (query.recipe in BLOCK_CODECS and query.num_tokens > 16)
            or (query.recipe == "q8_0" and query.out_features >= query.in_features)
        )

    def expanded_a16(parameters):
        return parameters["a16_backend"] in ("auto", "tc_gemv")

    def dense_tile_n(parameters):
        dense = parameters["dense_config"]
        return dense is None or dense["tile_n"] != 16

    def prefer_tc_gemv(parameters):
        # Single-launch TC-GEMV streams weights directly from DRAM without
        # TMA wave tails or SplitKReduce. At default effort, SM121 prunes
        # TMA A16 and quantized DenseGemm on cold-L2 MXFP8 decode shapes and
        # automatic-A16 NVFP4 shapes (and chunk_k-halving NVFP4 mma_warps=8
        # tiles); other MXFP8 shapes retain compact TMA A16 K256 candidates
        # across M <= 28 and quantized M64xN64 candidates for wide N >= 16384,
        # while other NVFP4/MXFP4 shapes prune TMA A16 and keep quantized A4
        # raced. Audit effort lifts this efficiency predicate.
        if mxfp8_tc_gemv:
            large_k_no_tc_gemv = _mxfp8_tc_gemv_large_k_excluded(query)
            if (
                large_k_no_tc_gemv
                and parameters["mode"] == "a16"
                and parameters["a16_backend"] == "tc_gemv"
            ):
                return False
            if (
                _is_sm121_device(device)
                and not large_k_no_tc_gemv
                and query.activation_mode != "quantized"
                and (
                    (
                        1024 <= query.out_features < 16384
                        and (
                            (query.num_tokens <= 16 and query.in_features >= 1280)
                            or (
                                query.num_tokens <= 24
                                and query.out_features >= 4096
                                and query.in_features >= 1280
                            )
                            or (
                                query.num_tokens <= 28
                                and query.out_features >= 4096
                                and query.in_features >= 2048
                            )
                            or (
                                query.num_tokens <= 32
                                and (
                                    (
                                        not query.source_contiguous
                                        and query.out_features >= 4096
                                        and query.in_features >= 2048
                                    )
                                    or _sm121_mxfp8_m32_tc_gemv_shape(query)
                                )
                            )
                        )
                    )
                    or (
                        16384 <= query.out_features <= 32768
                        and query.num_tokens <= 8
                        and 1024 <= query.in_features <= 2048
                    )
                )
            ):
                # On SM121 (48 SMs, 24 MiB L2), MXFP8MultiRowTCGemv uses
                # evict-first streaming loads and outperforms TMA DenseGemm on
                # cold-L2 multi-layer decode up to M=16 (M=32 on shapes whose
                # SM121 default selects TC-GEMV or non-contiguous wide N>=4096,
                # K>=2048), while quantized DenseGemm remains reachable on
                # narrow-N / wide-WO M=32..48 shapes and at audit effort.
                if parameters["mode"] == "a16" and parameters["a16_backend"] == "auto":
                    return False
                if parameters["mode"] == "quantized":
                    return False
                if (
                    parameters["mode"] == "a16"
                    and parameters["a16_backend"] == "tc_gemv"
                ):
                    return True
            if (
                query.num_tokens > 28
                or query.activation_mode == "quantized"
                or (
                    parameters["mode"] == "a16"
                    and parameters["a16_backend"] == "tc_gemv"
                )
            ):
                return True
            if parameters["mode"] == "a16" and parameters["a16_backend"] == "auto":
                # On SM120 decode (M <= 16), Q-RoPE-eligible short-K wide MXFP8
                # projections (1024 <= K <= 1536, N >= 3072, identity input,
                # e.g. DSA index_q K=1280/1536 N=4096 and MLA q_b K=1024/1280/1536
                # N=12288..32768) rely on a16_backend="tc_gemv" so
                # prepare_tc_gemv_rope can fuse Q-RoPE into the epilogue. TMA A16
                # (a16_backend="auto", DenseGemmKernel in mode="a16") is incompatible
                # with both prepare_tc_gemv_rope and prepare_dense_rope, so
                # letting it win standalone micro-races forces an extra Q-RoPE kernel
                # launch per layer. Non-Q-RoPE shapes (K < 1024 such as TP=4 shared
                # down-projections K=576/640 N=5120, N < 3072, or SwiGLU inputs)
                # retain TMA A16 so lower-CTA DenseGemmKernel remains selectable.
                if (
                    device is not None
                    and device.compute_capability == (12, 0)
                    and query.num_tokens <= 16
                    and 1024 <= query.padded_in_features <= 1536
                    and query.out_features >= 3072
                    and query.source_activation == "identity"
                ):
                    return False
                return (
                    parameters["tile_m"] == 16
                    and parameters["tile_n"] in (32, 64, 128)
                    and parameters["tile_k"] == 256
                    and parameters["split_k"] == 1
                    and parameters["mma_warps"] == 4
                )
            if (
                query.num_tokens >= 6
                and parameters["mode"] == "quantized"
                and query.out_features >= 16384
            ):
                dense = parameters["dense_config"]
                return (
                    dense is not None
                    and dense["tile_m"] == 64
                    and dense["tile_n"] == 64
                    and (
                        dense["tile_k"] == 256
                        or (query.num_tokens > 16 and dense["tile_k"] == 128)
                    )
                    and dense["split_k_slices"] in (1, 2)
                    and not dense["large_m_unroll"]
                    and not dense["swap_ab"]
                    and not dense["programmatic_serialization"]
                )
            return False
        if nvfp4_tc_gemv:
            if (
                _is_sm121_device(device)
                and query.recipe == "nvfp4"
                and query.activation_mode != "quantized"
                and _automatic_a16(query, device)
                and 1024 <= query.out_features < 24576
                and query.padded_in_features >= 1024
            ):
                if (
                    parameters["mode"] != "a16"
                    or parameters["a16_backend"] != "tc_gemv"
                ):
                    return False
                if (
                    parameters["mma_warps"] == 8
                    and parameters["tile_n"] in (16, 32)
                    and query.padded_in_features % (256 * parameters["split_k"] * 4)
                    == 0
                    and query.padded_in_features % (256 * parameters["split_k"] * 8)
                    != 0
                ):
                    return False
                return True
            if query.num_tokens > 32:
                return True
            return parameters["mode"] != "a16" or parameters["a16_backend"] == "tc_gemv"
        if q8_tc_gemv:
            if not (
                parameters["mode"] == "a16" and parameters["a16_backend"] == "tc_gemv"
            ):
                return False
            n_blocks = (query.out_features + 15) // 16
            sms = dev_sm_count or 48
            if n_blocks >= sms and parameters["split_k"] != 1:
                return False
            chunks_per_split = (query.padded_in_features // 32) // parameters["split_k"]
            if (
                query.num_tokens <= 16
                and chunks_per_split >= 16
                and parameters["mma_warps"] != 16
            ):
                return False
            if (
                query.num_tokens > 16
                and chunks_per_split >= 8
                and parameters["mma_warps"] not in (4, 8)
            ):
                return False
            return True
        if prq_tc_gemv:
            if query.recipe == "nrv2":
                return (
                    query.num_tokens > 28
                    or query.activation_mode == "quantized"
                    or (
                        parameters["mode"] == "a16"
                        and (
                            parameters["a16_backend"] == "tc_gemv"
                            or (query.num_tokens == 1 and parameters["tile_n"] == 4)
                        )
                    )
                )
            if parameters["mode"] != "a16":
                return False
            if parameters["a16_backend"] == "tc_gemv":
                return True
            if query.num_tokens > 16 and parameters["a16_backend"] == "auto":
                return (
                    parameters["tile_k"] == 256
                    and parameters["split_k"] == 1
                    and parameters["tile_n"] in (64, 128)
                    and parameters["tile_m"] in (16, 32)
                )
            return False
        return True

    a16_backends = ("auto",)
    if expanded:
        a16_backends = (*a16_backends, "packed")
    if tc_gemv:
        a16_backends = (*a16_backends, "tc_gemv")
    if query.recipe == "mxfp4":
        quantized_ok = _mxfp4_quantized_ok(query, device)
        if query.activation_mode == "a16":
            mxfp4_modes = ("a16",)
        elif query.activation_mode == "quantized":
            mxfp4_modes = ("quantized",)
        elif nvfp4_tc_gemv and quantized_ok:
            mxfp4_modes = ("a16", "quantized")
        elif nvfp4_tc_gemv:
            mxfp4_modes = ("a16",)
        else:
            mxfp4_modes = ("quantized",)
    else:
        mxfp4_modes = ()

    def compact_tc_gemv_schedule(parameters):
        if not (parameters["mode"] == "a16" and parameters["a16_backend"] == "tc_gemv"):
            return True
        if not (mxfp8_tc_gemv or nvfp4_tc_gemv):
            return True
        tile_n = parameters["tile_n"]
        sk = parameters["split_k"]
        warps = parameters["mma_warps"]
        if tile_n == 16:
            if sk not in tc_splits_16:
                return False
        elif tile_n == 32:
            if not tc_n32_ok or sk not in tc_splits_32:
                return False
        elif tile_n == 64:
            if not tc_n64_ok or sk not in tc_splits_64:
                return False
            if query.num_tokens > 16:
                return warps in (4, 8)
            return warps == 4
        elif tile_n == 128:
            if not tc_n128_ok or sk not in tc_splits_128:
                return False
            if not tc_n128_sm121 and sk != tc_n128_sm120_legacy_sk:
                return False
            return warps == 8
        else:
            return False
        chunks_per_split = (tc_active_k // 64) // sk
        if nvfp4_tc_gemv:
            if (
                _is_sm121_device(device)
                and query.recipe == "nvfp4"
                and tile_n == 16
                and sk == 1
                and tc_active_k >= 1024
                and tc_active_k % 256 == 0
                and query.num_tokens <= 16
            ):
                return warps in (4, 8, 16)
            if chunks_per_split <= 8:
                return warps in (2, 4)
            return warps in (4, 8)
        if chunks_per_split <= 4:
            return warps in (2, 4)
        sm121_n16 = _is_sm121_device(device) and tile_n == 16
        small_sm = dev_sm_count is not None and dev_sm_count <= 64
        if sm121_n16:
            eff_w2 = effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 2)
            eff_w4 = effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 4)
            eff_w8 = effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 8)
            allowed_warps = [4]
            if (chunks_per_split % 8 == 0 and (query.num_tokens <= 16 or small_sm)) or (
                eff_w8 > 4
                and (chunks_per_split // eff_w8) >= 2
                and (chunks_per_split // eff_w8) % 2 == 0
            ):
                allowed_warps.append(8)
            if (chunks_per_split % 4 == 0 and chunks_per_split % 8 != 0) or (
                eff_w2 >= 2
                and eff_w2 != eff_w4
                and (chunks_per_split // eff_w2) >= 2
                and (
                    (chunks_per_split // eff_w4) % 2 != 0
                    or (query.out_features // 16) >= 1024
                )
            ):
                allowed_warps.append(2)
            eff_w12 = effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 12)
            eff_w24 = effective_mxfp8_tc_gemv_warps(tc_active_k, sk, 24)
            if eff_w12 > max(eff_w4, eff_w8):
                allowed_warps.append(12)
            if query.num_tokens <= 32 and eff_w24 > max(eff_w4, eff_w8, eff_w12):
                allowed_warps.append(24)
            return warps in allowed_warps
        if chunks_per_split % 8 == 0 and (query.num_tokens <= 16 or small_sm):
            return warps in (4, 8)
        return warps == 4

    def compact_tc_gemv_dsmem(parameters):
        dsmem_val = parameters["tc_gemv_dsmem"]
        if dsmem_val is None:
            return True
        if dsmem_val is True:
            return False
        if not (
            _is_sm121_device(device)
            and not dsmem_env_disabled
            and dev_sm_count is not None
            and parameters["split_k"] in SM120_DSMEM_AUTO_CLUSTER_SIZES
            and dev_sm_count >= parameters["split_k"]
        ):
            return False
        if (
            mxfp8_tc_gemv
            and query.num_tokens <= 16
            and 4096 <= query.out_features < 8192
            and tc_active_k == 2048
        ):
            # Automatic DSMEM (None) resolves to cluster split-K on unpartitioned
            # SM121 while still honoring DSMEM opt-out controls and partitioned
            # green-context single-wave guards; drop non-DSMEM (False) at default
            # effort without duplicating explicit True.
            return False
        return query.recipe in _DSMEM_TC_GEMV_RECIPES and parameters["tile_n"] == 16

    def compact_tc_gemv_evict_ck128(parameters):
        return parameters["tc_gemv_evict_ck128"] is None

    def compact_prq_tc_gemv(parameters):
        if not (
            prq_tc_gemv
            and parameters["mode"] == "a16"
            and parameters["a16_backend"] == "tc_gemv"
        ):
            return True
        return (
            parameters["tile_n"],
            parameters["split_k"],
            parameters["mma_warps"],
        ) in prq_default_tc_choices

    dsmem_knob_eligible = (
        (mxfp8_tc_gemv or nvfp4_tc_gemv)
        and sm120_plus
        and dev_sm_count is not None
        and dev_sm_count >= 2
    )
    dsmem_values = (
        (None,)
        if not dsmem_knob_eligible
        else ((None, False) if dsmem_env_disabled else (None, False, True))
    )
    evict_ck128_possible = nvfp4_tc_gemv and (
        any(
            _nvfp4_tc_gemv_evict_ck128_applicable(query, 64, sk, 4)
            for sk in tc_legal_64
        )
        or any(
            _nvfp4_tc_gemv_evict_ck128_applicable(query, 128, sk, 8)
            for sk in tc_legal_128
        )
    )
    evict_ck128_values = (None, False, True) if evict_ck128_possible else (None,)
    values = {
        "mode": mxfp4_modes
        if query.recipe == "mxfp4"
        else ("a16",)
        if query.recipe in DENSE_BLOCK_CODECS and query.activation_mode == "auto"
        else ("a16", "quantized")
        if query.activation_mode == "auto"
        else (query.activation_mode,),
        "mma_warps": ((2, 4, 8, 12, 24) if mxfp8_tc_gemv else (2, 4))
        if query.recipe == "mxfp8"
        else (None, 2, 4, 8, 16)
        if nvfp4_tc_gemv
        else (None, 2, 4, 8, 16)
        if q8_tc_gemv
        else tuple(prq_warp_values)
        if prq_tc_gemv
        else (None,),
        "dense_config": dense_configs,
        "fuse_swiglu": (False, True)
        if query.source_activation == "swiglu_bf16"
        else (False,),
        "prefill_variant": (None, *active_prefill_variants)
        if race_prefill_variants
        else (None,),
        "a16_backend": a16_backends,
        "tc_gemv_dsmem": dsmem_values,
        "tc_gemv_evict_ck128": evict_ck128_values,
    }
    preds = (
        eligible,
        lambda parameters: (
            parameters["mode"] != "a16"
            or parameters["tile_n"] != 4
            or query.num_tokens <= 8
        ),
    )
    eff_preds = (
        row_padding,
        narrow_output,
        expanded_a16,
        dense_tile_n,
        prefer_tc_gemv,
        compact_tc_gemv_schedule,
        compact_tc_gemv_dsmem,
        compact_tc_gemv_evict_ck128,
        compact_prq_tc_gemv,
    )
    from b12x._lib.dense_gemm.config import _is_high_sm_sm120_device

    high_sm = _is_high_sm_sm120_device(device)
    if high_sm and query.recipe in ("nvfp4", "mxfp8"):
        default_dense_payload = None
        if len(dense_configs) > 1:
            from b12x.gemm._tuning import TUNING as DENSE_TUNING

            try:
                inner = quantized_query(query, expected_m=quantized_expected_m(query))
                default_dense_payload = DENSE_TUNING.config_payload(
                    DENSE_TUNING.default_config(inner, device)
                )
            except ValueError:
                default_dense_payload = None

        def _dense_ok(dense) -> bool:
            if dense is None:
                return True
            if query.recipe == "nvfp4":
                if dense["tile_k"] == 512:
                    return False
                if dense["tile_n"] == 32:
                    return False
                if dense["target_occupancy"] in (3, 4):
                    return False
                return True
            if dense["split_k_slices"] in (4, 8):
                return False
            if query.num_tokens >= 512:
                if dense["swap_ab"] or dense["tile_m"] < 64 or dense["tile_n"] < 64:
                    return False
            return True

        def compact_blockscaled(parameters):
            if parameters["mode"] == "a16":
                if parameters["a16_backend"] == "auto":
                    if query.recipe == "nvfp4" and query.num_tokens > 32:
                        return False
                    if query.recipe == "mxfp8" and (
                        query.out_features == 1536 or query.num_tokens > 28
                    ):
                        return False
                return True
            dense = parameters["dense_config"]
            if dense is None:
                return (
                    True
                    if default_dense_payload is None
                    else _dense_ok(default_dense_payload)
                )
            return _dense_ok(dense)

        default_payload = _default_config(query, device).to_dict()
        if compact_blockscaled(default_payload):
            eff_preds = (*eff_preds, compact_blockscaled)

    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        predicates=preds,
        autotune_effort=query.autotune_effort,
        efficiency_predicates=eff_preds,
    )


def _equivalence(query, device, config):
    if config.mode == "quantized":
        dense = config.dense_config
        if dense is None and query.recipe in ("nvfp4", "mxfp4", "mxfp8"):
            from b12x.gemm._tuning import TUNING as DENSE_TUNING

            inner = quantized_query(query, expected_m=quantized_expected_m(query))
            dense = DENSE_TUNING.config_payload(
                DENSE_TUNING.default_config(inner, device)
            )
        pv = config.prefill_variant
        if (
            pv is None
            and dense is not None
            and query.recipe == "mxfp8"
            and dense.get("tile_m") == 128
            and dense.get("tile_n") == 256
            and not dense.get("swap_ab")
            and (dense.get("split_k_slices") or 1) == 1
        ):
            if (
                config.dense_config is None
                and _is_sm121_device(device)
                and dense.get("tile_k") == 64
            ):
                pv = "v15_241_dp"
            elif dense.get("prefill_variant") is not None:
                pv = dense.get("prefill_variant")
            else:
                from b12x._lib.dense_gemm._prefill_128x256 import (
                    streamk_should_auto_enable,
                )

                sm_c = _device_sm_count(device) or 188
                pv = (
                    "v15_241_sk"
                    if streamk_should_auto_enable(
                        query.num_tokens,
                        query.out_features,
                        1,
                        query.padded_in_features,
                        sm_c,
                    )
                    else "v15_421_dp"
                )
        dense_dict = None if dense is None else dense.to_dict()
        if (
            dense_dict is not None
            and pv is not None
            and "prefill_variant" in dense_dict
        ):
            dense_dict = dict(dense_dict)
            dense_dict["prefill_variant"] = None
        return {
            "mode": "quantized",
            "fuse_swiglu": config.fuse_swiglu,
            "dense_config": dense_dict,
            "prefill_variant": pv,
        }
    if config.a16_backend == "tc_gemv":
        if query.recipe in ("nvfp4", "mxfp4"):
            from ._nvfp4_tc_gemv import (
                effective_nvfp4_tc_gemv_chunk_k,
                effective_nvfp4_tc_gemv_warps,
            )

            return {
                "mode": "a16",
                "backend": "tc_gemv",
                "tile_n": config.tile_n,
                "split_k": config.split_k,
                "chunk_k": effective_nvfp4_tc_gemv_chunk_k(
                    query.padded_in_features,
                    config.split_k,
                    config.mma_warps or 4,
                    config.tile_n or 16,
                    max_rows=query.num_tokens,
                ),
                "warps": effective_nvfp4_tc_gemv_warps(
                    query.padded_in_features,
                    config.split_k,
                    config.mma_warps or 4,
                    config.tile_n or 16,
                    max_rows=query.num_tokens,
                ),
                "dsmem": config.tc_gemv_dsmem,
                "evict_ck128": config.tc_gemv_evict_ck128,
            }
        if query.recipe == "q8_0":
            from ._q8_0_tc_gemv import effective_q8_0_tc_gemv_warps

            return {
                "mode": "a16",
                "backend": "tc_gemv",
                "split_k": config.split_k,
                "warps": effective_q8_0_tc_gemv_warps(
                    query.padded_in_features, config.split_k, config.mma_warps or 8
                ),
            }
        if query.recipe in PRQ_DENSE_CODECS:
            if query.recipe in NRV2_DENSE_CODECS:
                from ._nrv2_tc_gemv import (
                    effective_nrv2_tc_gemv_warps as effective_prq_warps,
                )
            else:
                from ._nrv3_tc_gemv import (
                    effective_nrv3_tc_gemv_warps as effective_prq_warps,
                )

            return {
                "mode": "a16",
                "backend": "tc_gemv",
                "tile_n": config.tile_n,
                "split_k": config.split_k,
                "warps": effective_prq_warps(
                    query.padded_in_features, config.split_k, config.mma_warps or 8
                ),
            }
        from ._mxfp8_tc_gemv import (
            effective_mxfp8_tc_gemv_warps,
            mxfp8_tc_gemv_active_k,
        )

        active_k = mxfp8_tc_gemv_active_k(query.in_features, query.padded_in_features)
        return {
            "mode": "a16",
            "backend": "tc_gemv",
            "tile_n": config.tile_n,
            "split_k": config.split_k,
            "warps": effective_mxfp8_tc_gemv_warps(
                active_k, config.split_k, config.mma_warps or 8
            ),
            "dsmem": config.tc_gemv_dsmem,
        }
    if mxfp8_a16_dequant(query, config):
        return {"mode": "a16", "backend": "dequant"}
    n, k, split = effective_a16_config(query, config)
    return {
        "mode": "a16",
        "tile_m": config.tile_m or 16,
        "tile_n": n,
        "tile_k": k,
        "split_k": split,
        "mma_warps": (config.mma_warps or 4) if query.recipe == "mxfp8" else None,
    }


_DSMEM_TC_GEMV_RECIPES = frozenset(("mxfp8", "nvfp4", "mxfp4"))


def _blockscaled_candidate_score_us(
    query: BlockscaledQuery,
    device: DeviceIdentity | None,
    config: BlockscaledConfig,
    latency_us: float,
) -> float:
    """Adjust small-M (M <= 8) split-K latencies for CUDA-graph capture overhead."""
    latency = float(latency_us)
    if query.num_tokens > SMALL_M_SPLIT_K_MAX_TOKENS:
        return latency
    if config.mode == "a16" and config.a16_backend == "tc_gemv":
        sk = int(config.split_k or 1)
        if sk <= 1:
            return latency
        if query.recipe in _DSMEM_TC_GEMV_RECIPES:
            tile_n = int(config.tile_n or 16)
            n_tiles = max(1, tile_n // 16)
            n_blocks = (query.out_features + tile_n - 1) // tile_n
            max_rows = int(query.num_tokens)
            max_m_tiles = (max_rows + 7) // 8
            if query.recipe == "mxfp8":
                from ._mxfp8_tc_gemv import (
                    effective_mxfp8_tc_gemv_warps,
                    mxfp8_tc_gemv_active_k,
                )

                active_k = mxfp8_tc_gemv_active_k(
                    query.in_features, query.padded_in_features
                )
                raw_warps = int(config.mma_warps or 8)
                eff_warps = (
                    effective_mxfp8_tc_gemv_warps(active_k, sk, raw_warps)
                    if (active_k // 64) // sk > 0
                    else max(1, raw_warps)
                )
                est_regs = (
                    (48 + 14 * max_m_tiles) if n_tiles == 1 else (64 + 24 * max_m_tiles)
                )
            else:
                from ._nvfp4_tc_gemv import effective_nvfp4_tc_gemv_warps

                raw_warps = int(config.mma_warps or 4)
                eff_warps = (
                    effective_nvfp4_tc_gemv_warps(
                        query.padded_in_features,
                        sk,
                        raw_warps,
                        tile_n,
                        max_rows=max_rows,
                    )
                    if (int(query.padded_in_features) // 64) // sk > 0
                    else max(1, raw_warps)
                )
                est_regs = (
                    (56 + 14 * max_m_tiles) if n_tiles == 1 else (72 + 24 * max_m_tiles)
                )
            physical_sm = getattr(device, "physical_sm_count", None)
            if physical_sm is None:
                physical_sm = scoring_physical_sm_count()
            needs_memset = split_k_needs_memset(
                split_k=sk,
                explicit_dsmem=config.tc_gemv_dsmem,
                n_blocks=n_blocks,
                n_tiles=n_tiles,
                device=device,
                physical_sm_count=physical_sm,
                warps=eff_warps,
                max_rows=max_rows,
                estimated_regs_per_thread=est_regs,
            )
        else:
            # Non-DSMEM TC-GEMV codecs (q8_0, nrv2, nrv3) always use
            # flag-zero memsets and global atomic barriers for split_k > 1
            # and never consult DSMEM environment overrides.
            needs_memset = True
        return latency + small_m_split_k_penalty_us(latency, needs_memset=needs_memset)
    if config.mode == "quantized":
        if config.dense_config is not None:
            dense_sk = int(config.dense_config.get("split_k_slices") or 1)
        elif query.recipe in ("nvfp4", "mxfp4", "mxfp8"):
            device_identity = device.identity if hasattr(device, "identity") else device
            if device_identity is not None:
                from b12x.gemm._tuning import TUNING as DENSE_TUNING

                inner = quantized_query(query, expected_m=quantized_expected_m(query))
                dense_sk = int(
                    DENSE_TUNING.default_config(inner, device_identity).split_k_slices
                    or 1
                )
            else:
                dense_sk = 1
        else:
            dense_sk = 1
        if dense_sk > 1:
            return latency + small_m_split_k_penalty_us(latency, needs_memset=True)
        return latency
    if config.tile_n == 4:
        return latency
    if config.tile_k and config.split_k:
        _, _, eff_sk = effective_a16_config(query, config)
    else:
        eff_sk = int(config.split_k or 1)
    if eff_sk > 1:
        return latency + small_m_split_k_penalty_us(latency, needs_memset=True)
    return latency


TUNING = TuningContract(
    component_id="gemm.blockscaled_precision",
    query_schema_version=27,
    config_schema_version=30,
    query_fields=frozenset(BlockscaledQuery.__dataclass_fields__),
    config_fields=frozenset(BlockscaledConfig.__dataclass_fields__),
    encode_query=lambda query: {
        name: getattr(query, name) for name in query.__dataclass_fields__
    },
    encode_config=BlockscaledConfig.to_dict,
    decode_config=BlockscaledConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    candidate_contract_version=90,
    knobs=(
        Knob(
            name="mode", values=("a16", "quantized"), binding=ParameterBinding.COMPILE
        ),
        Knob(
            name="tile_m",
            values=(1, 2, 4, 8, 16, 32, 64, 128),
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="tile_n",
            values=(4, 16, 32, 64, 128),
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="tile_k",
            values=(32, 64, 128, 256),
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="split_k",
            values=(1, 2, 3, 4, 5, 7, 8, 10, 16),
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="mma_warps",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"mode": "a16"}),
        ),
        Knob(
            name="a16_backend",
            values=("auto",),
            when=FrozenMapping({"mode": "a16"}),
            otherwise="auto",
        ),
        Knob(
            name="tc_gemv_dsmem",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"mode": "a16", "a16_backend": "tc_gemv"}),
            otherwise=None,
        ),
        Knob(
            name="tc_gemv_evict_ck128",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"mode": "a16", "a16_backend": "tc_gemv"}),
            otherwise=None,
        ),
        Knob(
            name="fuse_swiglu",
            values=(False,),
            when=FrozenMapping({"mode": "quantized"}),
            otherwise=False,
        ),
        Knob(
            name="dense_config",
            values=(None,),
            when=FrozenMapping({"mode": "quantized"}),
        ),
        Knob(
            name="prefill_variant",
            values=(None, *_PREFILL_128X256_VARIANTS),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"mode": "quantized"}),
            otherwise=None,
        ),
    ),
    parameters=_tuning_parameters,
    equivalence_key=_equivalence,
    candidate_score_us=_blockscaled_candidate_score_us,
)


@dataclass(frozen=True, kw_only=True)
class FixedBlockscaledQuery:
    """Fixed kernel recipe with bounded dynamic M when expected_m is None."""

    recipe: str
    call_kind: str
    max_rows: int
    in_features: int
    padded_in_features: int
    out_features: int
    input_dtype: str
    output_dtype: str
    expected_m: int | None
    alpha_mode: str | None = None
    source_scale_form: str | None = None
    codegen: FrozenMapping | None = None

    def __post_init__(self):
        if self.alpha_mode is None:
            object.__setattr__(
                self, "alpha_mode", "tensor" if self.recipe == "tensor_fp8" else "unit"
            )
        if self.source_scale_form is None:
            form = (
                "none"
                if self.call_kind == "packed"
                and (self.recipe == "tensor_fp8" or self.input_dtype == "float16")
                else "block"
                if self.recipe == "block_fp8"
                else "swizzled"
            )
            object.__setattr__(self, "source_scale_form", form)
        object.__setattr__(
            self,
            "codegen",
            _codegen_snapshot()
            if self.codegen is None
            else FrozenMapping(self.codegen),
        )


def _validate_fixed_query(query, device):
    if not isinstance(query, FixedBlockscaledQuery):
        raise TypeError("query must be FixedBlockscaledQuery")
    if query.codegen != _codegen_snapshot():
        raise ValueError("fixed packed code-generation snapshot changed")
    if (
        min(query.max_rows, query.in_features, query.out_features) <= 0
        or (query.expected_m is not None and query.expected_m <= 0)
        or query.padded_in_features < query.in_features
        or query.output_dtype not in ("bfloat16", "float16")
        or query.alpha_mode not in ("unit", "tensor")
    ):
        raise ValueError("invalid fixed blockscaled metadata")
    if query.call_kind == "serialized":
        if (
            query.recipe not in ("nvfp4", "mxfp4", "block_fp8")
            or query.in_features != query.padded_in_features
            or query.in_features % (256 if query.recipe == "mxfp4" else 128)
            or query.out_features % (128 if query.recipe == "block_fp8" else 8)
        ):
            raise ValueError("unsupported serialized blockscaled recipe or geometry")
        dtype = "float8_e4m3fn" if query.recipe == "block_fp8" else "uint8"
        if query.input_dtype != dtype:
            raise ValueError("serialized values do not match the operand recipe")
    elif query.call_kind == "packed":
        if query.padded_in_features % 128:
            raise ValueError("packed weights require stored K128")
        if query.recipe == "tensor_fp8":
            if query.input_dtype != "float8_e4m3fn":
                raise ValueError("tensor-FP8 requires prequantized E4M3 activations")
            if query.alpha_mode != "tensor":
                raise ValueError("tensor-FP8 requires its combined scale tensor")
        elif query.recipe == "mxfp8":
            if query.input_dtype not in ("float16", "float8_e4m3fn"):
                raise ValueError("BF16 packed MXFP8 belongs to the precision contract")
            if query.input_dtype == "float16" and query.output_dtype != "float16":
                raise ValueError("plain packed MXFP8 preserves source dtype")
            if query.alpha_mode != "unit":
                raise ValueError("packed MXFP8 has no global output scale")
        else:
            raise ValueError("packed NVFP4 belongs to the BF16 precision contract")
    else:
        raise ValueError("native 3D operands belong to the native GEMM contract")
    if query.source_scale_form not in ("none", "swizzled", "mma", "compact", "block"):
        raise ValueError("unknown activation scale storage form")


FIXED_TUNING = replace(
    make_fixed_contract(
        component_id="gemm.blockscaled.fixed",
        query_type=FixedBlockscaledQuery,
        backend="cutedsl",
    ),
    query_schema_version=22,
    validate_query=_validate_fixed_query,
)
