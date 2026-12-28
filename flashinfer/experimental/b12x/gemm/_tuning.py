"""Native three-dimensional dense GEMM host launch contract."""

import b12x._lib.utils.dtypes as _module__lib_utils_dtypes


import b12x._lib.dense_gemm.compile as _module__lib_dense_gemm_compile
import b12x._lib.dense_gemm.config as _module__lib_dense_gemm_config
import b12x._lib.dense_gemm.kernel as _module__lib_dense_gemm_kernel
import b12x._lib.dense_gemm.policy as _module__lib_dense_gemm_policy


from dataclasses import asdict, dataclass, field, fields

from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)

from b12x.preparation import FrozenMapping
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)


RECIPES = (
    "nvfp4",
    "mxfp4",
    "mxfp8",
    "tensor_fp8",
    "block_fp8",
    "mxfp6_e2m3",
    "mxfp6_e3m2",
    "w6a8_e2m3",
    "w6a8_e3m2",
)


@dataclass(frozen=True, kw_only=True)
class DenseGemmQuery:
    recipe: str
    entry_point: str
    weight_storage: str
    output_dtype: str
    batch: int
    max_rows: int
    in_features: int
    out_features: int
    output_mode: str = "functional"
    alpha_mode: str = "tensor"
    expected_m: int | None = None
    overrides: FrozenMapping = FrozenMapping()
    codegen: FrozenMapping | None = None
    workspace_nbytes: int | None = None
    sm_count: int | None = None
    workspace_form: str = "owned"
    sfb_k_replicated: bool = False
    # The RHS values and scales are ready before a dependent launch and remain
    # unchanged until this GEMM completes. Required for pre-wait RHS TMA loads.
    rhs_prefetch_ready: bool = False
    # When false, split-K accumulates FP32 partials and rounds to BF16 once.
    # The available non-atomic reducers accept 2, 4, 5, or 8 slices.
    allow_bf16_atomic_reduction: bool = True
    # Strictly scoped strided-A batch==1 MXFP8 dense GEMM variant.
    # Defaults to False so all contiguous GEMMs (and non-MXFP8 or batched calls)
    # retain the static-layout path; query_from_call infers True only when A has
    # non-contiguous row stride on batch==1 MXFP8 unless strided_a is set.
    strided_a: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        object.__setattr__(self, "overrides", FrozenMapping(self.overrides))
        object.__setattr__(
            self,
            "codegen",
            _codegen_snapshot()
            if self.codegen is None
            else FrozenMapping(self.codegen),
        )


_PREFILL_128X256_VARIANTS = _module__lib_dense_gemm_config.PREFILL_128X256_VARIANTS
_prefill_variant_flags = _module__lib_dense_gemm_config.prefill_variant_flags


def _codegen_snapshot():
    return FrozenMapping(
        {
            "split_k_atomic": _module__lib_dense_gemm_config._B12X_DENSE_SPLITK_TURBO,
            "fused_fp6_quant": _module__lib_dense_gemm_config._DENSE_FUSED_QUANT,
            "bk64_min_k": _module__lib_dense_gemm_config._DENSE_GEMM_BK64_MIN_K,
            "exact_swizzle": _module__lib_dense_gemm_config._DENSE_GEMM_EXACT_SWIZZLE,
            "oob_tile_skip": _module__lib_dense_gemm_config._DENSE_GEMM_OOB_TILE_SKIP,
            "prefill_128x256": {
                "v15": _module__lib_dense_gemm_config._PREFILL_128X256_V15,
                "atom241_race": _module__lib_dense_gemm_config._PREFILL_128X256_ATOM241_RACE,
                "streamk": _module__lib_dense_gemm_config._PREFILL_128X256_STREAMK,
                "quantize_c": _module__lib_dense_gemm_config._PREFILL_128X256_QUANTIZE_C,
            },
        }
    )


@dataclass(frozen=True, kw_only=True)
class DenseGemmConfig:
    backend: str
    tile_m: int
    tile_n: int
    tile_k: int
    load_path: str
    swap_ab: bool
    split_k_slices: int | None
    large_m_unroll: bool | None
    target_occupancy: int | None
    programmatic_serialization: bool = False
    evict_first: bool = False
    preserve_raster: bool | None = None
    prefill_variant: str | None = None


def validate_query(query):
    if query.recipe not in RECIPES:
        raise ValueError("unknown dense GEMM recipe")
    if query.entry_point not in ("gemm.mm", "gemm.blockscaled.mm"):
        raise ValueError("unknown serialized dense GEMM entry point")
    if query.output_dtype not in ("bfloat16", "float16"):
        raise ValueError("dense GEMM search requires BF16 or FP16 output")
    if query.output_mode not in ("functional", "provided"):
        raise ValueError("dense GEMM output mode must be functional or provided")
    if query.alpha_mode not in ("unit", "tensor"):
        raise ValueError("dense GEMM alpha mode must be unit or tensor")
    counts = (query.batch, query.max_rows, query.in_features, query.out_features)
    if any(type(value) is not int or value <= 0 for value in counts):
        raise ValueError("dense GEMM shape coordinates must be positive integers")
    alignment = (
        256 if query.recipe == "mxfp4" else 64 if query.recipe == "mxfp8" else 128
    )
    if query.in_features % alignment:
        raise ValueError("dense GEMM requires recipe-aligned K")
    fp6 = query.recipe.startswith(("mxfp6_", "w6a8_"))
    if query.weight_storage not in (("packed", "expanded") if fp6 else ("native",)):
        raise ValueError("weight storage does not match the dense GEMM recipe")
    if query.recipe == "block_fp8" and (query.batch != 1 or query.out_features % 128):
        raise ValueError("block-FP8 requires one matrix and N divisible by 128")
    if query.expected_m is not None and (
        type(query.expected_m) is not int or query.expected_m <= 0
    ):
        raise ValueError("expected_m must be a positive integer or None")
    if query.sm_count is not None and (
        type(query.sm_count) is not int or query.sm_count <= 0
    ):
        raise ValueError("SM capacity must be a positive integer or None")
    if type(query.sfb_k_replicated) is not bool:
        raise TypeError("weight-scale replication must be a boolean")
    if type(query.rhs_prefetch_ready) is not bool:
        raise TypeError("RHS prefetch readiness must be a boolean")
    if type(query.allow_bf16_atomic_reduction) is not bool:
        raise TypeError("BF16 atomic reduction policy must be a boolean")
    if type(query.strided_a) is not bool:
        raise TypeError("dense GEMM strided_a must be a boolean")
    if query.strided_a and (query.recipe != "mxfp8" or query.batch != 1):
        raise ValueError("dense GEMM strided_a=True requires batch==1 MXFP8")
    if not query.allow_bf16_atomic_reduction and query.recipe != "mxfp8":
        raise ValueError("FP32 split-K reduction is qualified for MXFP8 only")
    if query.sfb_k_replicated and query.recipe != "mxfp8":
        raise ValueError("weight-scale replication requires MXFP8")
    if query.codegen != _codegen_snapshot():
        raise ValueError(
            "dense declaration code-generation controls differ from the loaded kernels"
        )
    allowed = {
        "mma_tiler_mn",
        "load_path",
        "swap_ab",
        "_tile_k_override",
        "_split_k_slices_override",
        "_large_m_unroll_override",
        "_preserve_raster_override",
        "_target_occupancy_override",
    }
    if set(query.overrides) - allowed:
        raise ValueError("unknown dense launch constraint")
    if query.workspace_nbytes is not None and (
        type(query.workspace_nbytes) is not int
        or query.workspace_nbytes < 0
        or query.workspace_nbytes % 4
    ):
        raise ValueError(
            "dense workspace capacity must be a nonnegative FP32 byte count"
        )
    if query.workspace_form not in ("owned", "provided"):
        raise ValueError("unknown dense workspace form")
    if query.workspace_form == "owned" and query.workspace_nbytes is not None:
        raise ValueError("owned dense workspace cannot carry a caller capacity limit")


def operand_options(query):
    recipe = query.recipe
    if recipe.startswith(("mxfp6_", "w6a8_")):
        fmt = recipe.rsplit("_", 1)[1]
        return dict(
            ab_dtype=f"float6_{fmt}fn",
            sf_dtype="float8_e8m0fnu",
            sf_vec_size=32,
            a_preexpanded=True,
            b_preexpanded=query.weight_storage == "expanded",
            b_packed=query.weight_storage == "packed",
            b_fmt=fmt,
            a_fmt="e4m3" if recipe.startswith("w6a8_") else fmt,
        )
    return dict(
        ab_dtype="float4_e2m1fn" if recipe in ("nvfp4", "mxfp4") else "float8_e4m3fn",
        sf_dtype={"nvfp4": "float8_e4m3fn", "block_fp8": "float32"}.get(
            recipe, "float8_e8m0fnu"
        ),
        sf_vec_size={"nvfp4": 16, "block_fp8": 128}.get(recipe, 32),
        plain_fp8=recipe == "tensor_fp8",
        block_fp8=recipe == "block_fp8",
        sfb_k_replicated=query.sfb_k_replicated,
    )


def query_from_call(lhs, rhs, out=None, *, entry_point, options):
    """Normalize the native-call geometry and immutable launch constraints."""
    import torch

    a, sfa = lhs
    b, sfb = rhs
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(
            "dense search requires native three-dimensional operand values"
        )
    m, packed_k, batch = a.shape
    n, rhs_k, rhs_batch = b.shape
    if (
        batch != rhs_batch
        or a.device != b.device
        or a.stride(1) != 1
        or b.stride(1) != 1
    ):
        raise ValueError(
            "dense search requires matching batches/devices and contiguous K storage"
        )
    expected_m = options.get("expected_m")
    if expected_m is not None and (type(expected_m) is not int or expected_m <= 0):
        raise ValueError("expected_m must be a positive integer or None")
    if options.get("cluster_shape_mn", (1, 1)) != (1, 1):
        raise ValueError("dense search requires a single-CTA cluster")
    unsupported = tuple(
        name
        for name in (
            "rhs_values_tiled",
            "_quantized_c",
            "x_bf16",
            "w_gscale",
            "row_scale",
        )
        if options.get(name) is not None
    )
    if unsupported:
        raise ValueError(
            f"dense search does not model auxiliary operands: {unsupported}"
        )
    ab, sf, vec = (
        options.get(name) for name in ("ab_dtype", "sf_dtype", "sf_vec_size")
    )
    storage = "native"
    if ab == "float4_e2m1fn":
        recipe = {("float8_e4m3fn", 16): "nvfp4", ("float8_e8m0fnu", 32): "mxfp4"}.get(
            (sf, vec)
        )
        k = packed_k * 2
        expected_rhs_k = packed_k
        value_dtype = torch.uint8
    elif ab == "float8_e4m3fn":
        if options.get("block_fp8", False):
            recipe = "block_fp8" if (sf, vec) == ("float32", 128) else None
        elif (sf, vec) == ("float8_e8m0fnu", 32):
            recipe = "tensor_fp8" if options.get("plain_fp8", False) else "mxfp8"
        else:
            recipe = None
        k = expected_rhs_k = packed_k
        value_dtype = torch.float8_e4m3fn
    elif ab in ("float6_e2m3fn", "float6_e3m2fn"):
        fmt = "e2m3" if ab == "float6_e2m3fn" else "e3m2"
        a_fmt = options.get("a_fmt") or fmt
        b_fmt = options.get("b_fmt") or fmt
        expanded, packed = (
            options.get("b_preexpanded", False),
            options.get("b_packed", False),
        )
        if (
            not options.get("a_preexpanded", False)
            or expanded == packed
            or b_fmt != fmt
            or a_fmt not in (fmt, "e4m3")
            or (sf, vec) != ("float8_e8m0fnu", 32)
        ):
            raise ValueError(
                "dense FP6 search requires preexpanded A and declared packed or expanded B"
            )
        recipe = ("w6a8_" if a_fmt == "e4m3" else "mxfp6_") + fmt
        storage = "expanded" if expanded else "packed"
        k = packed_k
        expected_rhs_k = k if expanded else 3 * k // 4
        value_dtype = torch.uint8
        if a_fmt == "e4m3" and a.dtype != torch.float8_e4m3fn:
            raise ValueError("W6A8 search requires E4M3 activation values")
    else:
        recipe = None
    if recipe is None:
        raise ValueError("dense operand recipe has no declared search contract")
    expected = operand_options(
        DenseGemmQuery(
            recipe=recipe,
            entry_point=entry_point,
            weight_storage=storage,
            output_dtype=options["c_dtype"],
            batch=batch,
            max_rows=m,
            in_features=k,
            out_features=n,
        )
    )
    for name in (
        "plain_fp8",
        "block_fp8",
        "a_preexpanded",
        "b_preexpanded",
        "b_packed",
    ):
        if recipe == "block_fp8" and name == "plain_fp8":
            continue
        if options.get(name, False) != expected.get(name, False):
            raise ValueError(f"dense {name} does not match the declared recipe")
    if not recipe.startswith(("mxfp6_", "w6a8_")) and any(
        options.get(name) is not None for name in ("a_fmt", "b_fmt")
    ):
        raise ValueError("dense format overrides require an FP6 recipe")
    if (
        rhs_k != expected_rhs_k
        or b.dtype != value_dtype
        or (not recipe.startswith("w6a8_") and a.dtype != value_dtype)
    ):
        raise ValueError("dense operand storage differs from the declared recipe")
    for rows, scales, weight in ((m, sfa, False), (n, sfb, True)):
        if recipe == "block_fp8":
            shape = (rows // 128 if weight else rows, k // 128)
            strides = (shape[1], 1)
        else:
            row_blocks, k_blocks = (rows + 127) // 128, (k // vec + 3) // 4
            shape = (32, 4, row_blocks, 4, k_blocks, batch)
            strides = (16, 4, k_blocks * 512, 1, 512, row_blocks * k_blocks * 512)
        if (
            tuple(scales.shape) != shape
            or scales.stride() != strides
            or scales.dtype != getattr(torch, sf)
            or scales.device != a.device
        ):
            raise ValueError(
                "dense scale storage differs from the measured grouped or block layout"
            )
    alpha = options.get("alpha")
    alpha_dtype = options.get("alpha_dtype") or (
        "float32" if alpha is None else str(alpha.dtype).split(".")[-1]
    )
    if alpha_dtype != "float32" or (
        alpha is not None
        and (
            alpha.dtype != torch.float32
            or alpha.numel() != 1
            or alpha.device != a.device
        )
    ):
        raise ValueError("dense search requires unit alpha or a scalar FP32 tensor")
    workspace = options.get("_split_k_workspace")
    if workspace is not None and (
        workspace.dtype != torch.float32
        or workspace.device != a.device
        or not workspace.is_contiguous()
        or (workspace.numel() and workspace.data_ptr() % 16)
    ):
        raise ValueError(
            "dense workspace must be aligned contiguous FP32 storage on the operand device"
        )
    a_is_strided = m > 1 and int(a.stride(0)) != packed_k
    strided_a_opt = options.get("strided_a")
    if strided_a_opt is None:
        strided_a = a_is_strided and recipe == "mxfp8" and batch == 1
    else:
        if type(strided_a_opt) is not bool:
            raise TypeError("dense GEMM strided_a must be a boolean")
        strided_a = strided_a_opt
        if a_is_strided and not strided_a:
            raise ValueError("strided A operand requires strided_a=True")
    if (
        strided_a
        and m > 1
        and (
            int(a.stride(0)) < packed_k
            or (int(a.stride(0)) * a.element_size()) % 16 != 0
        )
    ):
        raise ValueError(
            f"strided A row stride must be >= {packed_k} and 16-byte aligned, "
            f"got {a.stride(0)}"
        )
    query = DenseGemmQuery(
        recipe=recipe,
        entry_point=entry_point,
        weight_storage=storage,
        output_dtype=options["c_dtype"],
        batch=batch,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="functional" if out is None else "provided",
        alpha_mode="unit" if alpha is None else "tensor",
        expected_m=expected_m,
        sm_count=options.get("sm_count"),
        sfb_k_replicated=options.get("sfb_k_replicated", False),
        rhs_prefetch_ready=options.get("rhs_prefetch_ready", False),
        allow_bf16_atomic_reduction=options.get("allow_bf16_atomic_reduction", True),
        strided_a=strided_a,
        workspace_nbytes=None
        if workspace is None
        else workspace.numel() * workspace.element_size(),
        workspace_form="owned" if workspace is None else "provided",
        overrides=FrozenMapping(
            {
                name: options[name]
                for name in (
                    "mma_tiler_mn",
                    "load_path",
                    "swap_ab",
                    "_tile_k_override",
                    "_split_k_slices_override",
                    "_large_m_unroll_override",
                    "_preserve_raster_override",
                    "_target_occupancy_override",
                )
                if options.get(name) is not None
            }
        ),
    )
    validate_query(query)
    if out is not None and (
        out.shape != (m, n, batch)
        or out.dtype != getattr(torch, query.output_dtype)
        or out.device != a.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            "dense output storage differs from the declared search contract"
        )
    return query


def launch_options(query, config):
    """Translate decisions to existing host overrides without changing specialization."""
    options = dict(
        mma_tiler_mn=(config.tile_m, config.tile_n),
        load_path=config.load_path,
        swap_ab=config.swap_ab,
        _programmatic_serialization=config.programmatic_serialization,
        _evict_first=config.evict_first,
    )
    if query.recipe in ("nvfp4", "mxfp4", "mxfp8"):
        options["_tile_k_override"] = config.tile_k
    for name in (
        "split_k_slices",
        "large_m_unroll",
        "preserve_raster",
        "target_occupancy",
    ):
        value = getattr(config, name)
        if value is not None:
            options[f"_{name}_override"] = value
    if config.prefill_variant is not None:
        atom_241, use_sk = _prefill_variant_flags(config.prefill_variant)
        options["_prefill_atom_241_override"] = atom_241
        options["_prefill_streamk_override"] = use_sk
    return options


def knob_values(query):
    """Recipe-specific host knob choices; validate_config applies interdependent launch constraints."""
    fp4 = query.recipe in ("nvfp4", "mxfp4")
    fp8 = query.recipe in ("mxfp8", "tensor_fp8", "block_fp8")
    ready_small_mxfp8 = (
        query.recipe == "mxfp8"
        and query.rhs_prefetch_ready
        and query.batch == 1
        and query.max_rows <= 96
        and query.output_mode == "provided"
        and query.alpha_mode == "unit"
    )
    mxfp8_prefill_512 = query.recipe == "mxfp8" and query.max_rows >= 512
    mxfp8_128x256_ok = (
        mxfp8_prefill_512
        and query.in_features % 128 == 0
        and not query.sfb_k_replicated
    )
    # Direct gemm.mm and 3D pre-encoded gemm.blockscaled.mm (e.g. q_b) race
    # prefill_variant here; BlockscaledConfig filters dense_config to
    # prefill_variant=None so it owns prefill_variant without cross-product duplicates.
    mxfp8_prefill_variant_ok = mxfp8_128x256_ok and query.entry_point in (
        "gemm.mm",
        "gemm.blockscaled.mm",
    )
    return dict(
        backend=("cutedsl",),
        tile_m=(16, 32, 64, 128),
        tile_n=(16, 32, 64, 128, 256) if mxfp8_128x256_ok else (16, 32, 64, 128),
        tile_k=(128, 256, 512, 1024)
        if query.recipe == "nvfp4"
        else (128, 256, 512)
        if fp4
        else (64, 128, 256)
        if query.recipe in ("mxfp8", "tensor_fp8")
        else (128,),
        load_path=("tma", "cpasync") if query.recipe == "nvfp4" else ("tma",),
        swap_ab=(
            (False,)
            if query.strided_a
            else (False, True)
            if query.recipe in ("nvfp4", "mxfp8", "tensor_fp8")
            else (False,)
        ),
        split_k_slices=(1, 2, 4)
        if (query.recipe == "mxfp8" and query.max_rows == 128)
        else (1, 2, 4, 5, 8)
        if query.recipe in ("mxfp8", "block_fp8")
        else (None,),
        large_m_unroll=(False, True) if fp8 and query.batch == 1 else (None,),
        target_occupancy=(1, 2, 3, 4)
        if fp4 and query.output_mode == "provided"
        else (None,),
        programmatic_serialization=(
            (False, True) if (ready_small_mxfp8 and not query.strided_a) else (False,)
        ),
        evict_first=(
            (False, True)
            if not query.rhs_prefetch_ready and query.max_rows <= 128
            else (False,)
        ),
        preserve_raster=(False, True) if mxfp8_prefill_512 else (None,),
        prefill_variant=(
            (None, *_PREFILL_128X256_VARIANTS) if mxfp8_prefill_variant_ok else (None,)
        ),
    )


def _effective_sm_count(query, device):
    if query.sm_count is not None:
        return query.sm_count
    if device is None:
        return None
    return getattr(device, "sm_count", None)


def _positive_sm_count(query, device) -> int | None:
    raw = _effective_sm_count(query, device)
    if raw is None or int(raw) <= 0:
        return None
    return int(raw)


def _is_sm121_device(device) -> bool:
    return getattr(device, "compute_capability", None) == (12, 1)


def _sm121_prefill_128x256_streamk_default(query: DenseGemmQuery, device) -> bool:
    """Select 2-wave Stream-K (v15_241_sk) on SM121 Prefill128x256 half-wave tails.

    On GB10 (48 SMs), Prefill128x256 pure data-parallel launches suffer a large
    final-wave bubble whenever ``0 < tiles_256 % sm_count <= sm_count // 2``
    (1..24 orphan tiles leaving at least half of the 48 SMs idle). For
    ``gemm.mm`` and pre-encoded ``gemm.blockscaled.mm`` callers that provide
    transient workspace at ``expected_m >= 1536``
    and ``in_features >= 3072`` (>= 48 BK64 iterations to amortize FP32 partial
    reduction), 2-wave Stream-K removes that tail without regressing ``rem > 24``
    or shorter-K shapes.
    """
    if (
        not _is_sm121_device(device)
        or query.recipe != "mxfp8"
        or query.entry_point not in ("gemm.mm", "gemm.blockscaled.mm")
        or query.workspace_form != "provided"
        or query.batch != 1
        or query.output_dtype != "bfloat16"
        or query.sfb_k_replicated
        or query.strided_a
        or query.overrides
        or query.expected_m is None
        or query.max_rows != query.expected_m
        or query.max_rows < 1536
        or query.out_features < 1280
        or query.out_features % 8 != 0
        or query.in_features < 3072
        or query.in_features % 128 != 0
    ):
        return False
    sm_count = _positive_sm_count(query, device)
    if sm_count is None:
        return False
    m_tiles = (query.expected_m + 127) // 128
    tiles_256 = m_tiles * ((query.out_features + 255) // 256)
    full_waves, rem = divmod(tiles_256, sm_count)
    if full_waves < 1 or rem == 0 or rem > sm_count // 2:
        return False
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

    sk_bytes = streamk_required_bytes(
        query.max_rows,
        query.out_features,
        query.batch,
        query.in_features,
        sm_count,
    )
    if sk_bytes <= 0:
        return False
    if query.workspace_nbytes is not None and query.workspace_nbytes < sk_bytes:
        return False
    return True


def _sm121_midbatch_or_shortk_mxfp8_default(
    query: DenseGemmQuery, device
) -> DenseGemmConfig | None:
    """Select SM121 mid-batch (128, 64, 128) and short-K (128, 128, 64) defaults.

    On GB10 (48 SMs, 273 GB/s LPDDR5X):
    - Mid-batch ``256 <= expected_m <= 768``: ``(64, 128, 128)`` splits rows into
      4..12 M-tiles and reloads weights twice as often as ``(128, 64, 128)``.
      Select ``(128, 64, 128)`` for ``512 <= expected_m <= 768`` with
      ``N >= 4096, K <= 6144`` and for ``256 <= expected_m < 512`` with
      ``512 <= N <= 4096, K <= 3072``.
    - Short-K prefill ``2048 <= expected_m <= 3072`` with ``768 <= K <= 1280``
      and ``2048 <= N <= 4096``: ``BK=128`` exposes only 6..10 K-loop stages,
      whereas ``(128, 128, 64)`` doubles pipeline depth while keeping 128-row
      weight reuse.
    - Wide short-K prefill ``expected_m >= 2048`` with ``N >= 16384`` and
      ``K == 1280``: ``(128, 128, 64)`` with ``large_m_unroll=True`` avoids the
      10-stage ``(64, 128, 128)`` pipeline while retaining ``preserve_raster=True``
      for ``expected_m <= 3072`` and ``preserve_raster=False`` for ``expected_m >= 4096``.
    """
    if (
        not _is_sm121_device(device)
        or query.recipe != "mxfp8"
        or query.batch != 1
        or query.output_dtype != "bfloat16"
        or query.sfb_k_replicated
        or query.strided_a
        or query.overrides
        or query.expected_m is None
        or query.out_features % 8 != 0
        or query.in_features % 128 != 0
    ):
        return None
    sm_count = _positive_sm_count(query, device)
    if sm_count is None or not _module__lib_dense_gemm_config._use_low_sm_dense_tactics(
        sm_count
    ):
        return None
    exp_m = query.expected_m
    n = query.out_features
    k = query.in_features
    if (512 <= exp_m <= 768 and query.max_rows >= 512 and n >= 4096 and k <= 6144) or (
        256 <= exp_m < 512 and query.max_rows >= 256 and 512 <= n <= 4096 and k <= 3072
    ):
        return DenseGemmConfig(
            backend="cutedsl",
            tile_m=128,
            tile_n=64,
            tile_k=128,
            load_path="tma",
            swap_ab=False,
            split_k_slices=1,
            large_m_unroll=False,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
            preserve_raster=(False if query.max_rows >= 512 else None),
            prefill_variant=None,
        )
    if (
        2048 <= exp_m <= 3072
        and query.max_rows >= 2048
        and 2048 <= n <= 4096
        and 768 <= k <= 1280
    ):
        return DenseGemmConfig(
            backend="cutedsl",
            tile_m=128,
            tile_n=128,
            tile_k=64,
            load_path="tma",
            swap_ab=False,
            split_k_slices=1,
            large_m_unroll=False,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
            preserve_raster=False,
            prefill_variant=None,
        )
    if exp_m >= 2048 and query.max_rows >= 2048 and n >= 16384 and k == 1280:
        return DenseGemmConfig(
            backend="cutedsl",
            tile_m=128,
            tile_n=128,
            tile_k=64,
            load_path="tma",
            swap_ab=False,
            split_k_slices=1,
            large_m_unroll=True,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
            preserve_raster=exp_m <= 3072,
            prefill_variant=None,
        )
    return None


def _use_sm121_prefill_128x256_default(query: DenseGemmQuery, device) -> bool:
    """Select Prefill128x256 (128, 256, 64) for SM121 MXFP8 prefill defaults.

    GB10 (48 SMs, 99 KiB SMEM, 24 MiB L2) fits the 94.0 KiB Prefill128x256
    SharedStorage at 1 CTA/SM, halves activation traffic per output tile, and
    replaces power-of-two N-tile swizzling with non-power-of-two strip
    swizzling. Retain the (128, 128) default when (128, 256) suffers a worse
    48-SM wave tail: either sub-2048 prefill with utilization below 0.80
    (e.g. M=1024, N=1792/2048 or M=1536, N=1536), or K>=2048 shapes where
    (128, 128) already has >=8-way power-of-two swizzling with activations
    fitting in L2 (<= 16 MiB) and (128, 256) utilization falls below 0.90
    (e.g. M=1024, N=8192; M=2048, N=1024/4096, K<=8192; M=4096, N=2048, K<=4096).
    """
    if (
        not _is_sm121_device(device)
        or query.recipe != "mxfp8"
        or query.batch != 1
        or query.output_dtype != "bfloat16"
        or query.sfb_k_replicated
        or query.strided_a
        or query.overrides
        or query.expected_m is None
        or query.max_rows < 1024
        or query.expected_m < 1024
        or query.out_features < 1024
        or query.out_features % 8 != 0
        or query.in_features < 1536
        or query.in_features % 128 != 0
    ):
        return False
    sm_count = _positive_sm_count(query, device)
    if sm_count is None:
        return False
    n_tiles_128 = (query.out_features + 127) // 128
    m_tiles = (query.expected_m + 127) // 128
    tiles_256 = m_tiles * ((query.out_features + 255) // 256)
    tiles_128 = m_tiles * n_tiles_128
    waves_256 = (tiles_256 + sm_count - 1) // sm_count
    waves_128 = (tiles_128 + sm_count - 1) // sm_count
    util_256 = tiles_256 / (waves_256 * sm_count)
    util_128 = tiles_128 / (waves_128 * sm_count)
    if query.expected_m < 2048 and util_256 < 0.80 and util_128 > util_256:
        return False
    if (
        query.expected_m >= 1024
        and query.in_features >= 2048
        and n_tiles_128 % 8 == 0
        and query.expected_m * query.in_features
        <= _module__lib_dense_gemm_config._LOW_SM_MXFP8_L2_UNROLL_MAX_BYTES
        and util_256 < 0.90
        and util_128 > util_256
    ):
        return False
    return True


def validate_config(query, config, device):
    if not isinstance(config, DenseGemmConfig):
        raise ValueError("dense GEMM requires a typed launch config")
    for name, values in knob_values(query).items():
        value = getattr(config, name)
        if not any(
            type(value) is type(allowed) and value == allowed for allowed in values
        ):
            raise ValueError(f"dense GEMM {name} is outside its recipe/caller domain")
    if (
        query.recipe == "nvfp4"
        and (config.tile_m, config.tile_n) in ((16, 32), (16, 64))
        and query.max_rows > 16
    ):
        raise ValueError("native FP4 M16 tiles require M<=16")
    if (
        query.recipe == "nvfp4"
        and (config.tile_m, config.tile_n) == (16, 32)
        and config.tile_k != 1024
    ):
        raise ValueError("native FP4 M16xN32 tiles require K1024 staging")
    if (
        query.recipe == "mxfp8"
        and config.tile_k == 256
        and (
            query.max_rows > 16
            or query.batch != 1
            or (config.tile_m, config.tile_n) not in ((16, 64), (32, 64), (64, 64))
            or config.load_path != "tma"
            or config.swap_ab
            or query.sfb_k_replicated
        )
    ):
        raise ValueError(
            "MXFP8 K256 requires single-batch M<=16, unswapped 16/32/64x64 "
            "TMA tiles and independent scale blocks"
        )
    if config.tile_k == 1024 and (
        query.recipe != "nvfp4"
        or query.max_rows > 16
        or query.batch != 1
        or not (
            (config.tile_m, config.tile_n) == (64, 64)
            or (
                (config.tile_m, config.tile_n) in ((16, 32), (16, 64))
                and not config.swap_ab
            )
        )
        or config.load_path != "tma"
    ):
        raise ValueError(
            "NVFP4 K1024 requires single-batch M<=16 and supported TMA tiles"
        )
    if config.programmatic_serialization and (
        config.load_path != "tma"
        or config.swap_ab
        or (
            config.split_k_slices != 1
            and (
                config.split_k_slices not in (2, 4, 5, 8)
                or query.allow_bf16_atomic_reduction
            )
        )
        or config.tile_k != 128
    ):
        raise ValueError(
            "programmatic MXFP8 launch requires unswapped BK128 TMA and FP32 split-K partials"
        )
    if config.evict_first and (
        config.load_path != "tma" or config.swap_ab or query.max_rows > config.tile_m
    ):
        raise ValueError(
            "evict-first launch requires unswapped TMA with max_rows <= tile_m"
        )
    effective_sm_count = _effective_sm_count(query, device)
    if config.tile_n == 256 and (
        query.recipe != "mxfp8"
        or query.max_rows < 512
        or query.in_features % 128 != 0
        or config.tile_m != 128
        or config.tile_k != 64
        or config.load_path != "tma"
        or config.swap_ab
        or config.split_k_slices != 1
        or query.sfb_k_replicated
        or config.programmatic_serialization
        or config.evict_first
    ):
        raise ValueError(
            "MXFP8 128x256x64 tile requires prefill (max_rows>=512) with K % 128 == 0, "
            "unswapped BK64 TMA without split-K, PDL, or evict-first"
        )
    if config.prefill_variant is not None:
        if (
            (config.tile_m, config.tile_n) != (128, 256)
            or config.tile_k != 64
            or config.load_path != "tma"
            or config.swap_ab
            or config.split_k_slices != 1
        ):
            raise ValueError(
                "dense prefill_variant requires (128, 256, 64) unswapped TMA"
            )
        if config.prefill_variant == "v15_241_sk":
            if query.workspace_form != "provided":
                raise ValueError(
                    "dense prefill_variant='v15_241_sk' requires workspace_form='provided'"
                )
            from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

            sm_count = int(effective_sm_count) if effective_sm_count else 188
            sk_bytes = streamk_required_bytes(
                query.max_rows,
                query.out_features,
                query.batch,
                query.in_features,
                sm_count,
            )
            if sk_bytes <= 0:
                raise ValueError(
                    "dense prefill_variant='v15_241_sk' requires Stream-K eligible geometry"
                )
            if query.workspace_nbytes is not None and query.workspace_nbytes < sk_bytes:
                raise ValueError(
                    "dense caller workspace is smaller than prefill_variant='v15_241_sk' requires"
                )
    if config.preserve_raster is True and (
        query.recipe != "mxfp8"
        or query.max_rows < 512
        or config.tile_m != 128
        or config.tile_n not in (128, 256)
        or config.tile_k != 64
        or config.swap_ab
        or config.split_k_slices != 1
        or config.large_m_unroll is False
    ):
        raise ValueError(
            "preserve_raster=True is only valid for unswapped MXFP8 BK64 "
            "(128, 128/256) prefill without large_m_unroll=False"
        )
    selected_options = launch_options(query, config)
    for name, value in query.overrides.items():
        if selected_options.get(name) != value:
            raise ValueError(
                f"dense configuration conflicts with caller constraint {name}"
            )
    options = operand_options(query)
    if not _module__lib_dense_gemm_kernel.DenseGemmKernel.can_implement(
        _module__lib_utils_dtypes.get_cutlass_dtype(options["ab_dtype"]),
        _module__lib_utils_dtypes.get_cutlass_dtype(options["sf_dtype"]),
        options["sf_vec_size"],
        _module__lib_utils_dtypes.get_cutlass_dtype(query.output_dtype),
        (config.tile_m, config.tile_n),
        (1, 1),
        query.out_features,
        query.in_features,
        query.batch,
        "k",
        "k",
        "n",
        load_path=config.load_path,
        swap_ab=config.swap_ab,
        block_fp8=query.recipe == "block_fp8",
    ):
        raise ValueError("dense GEMM tile/layout violates the production MMA contract")
    if query.in_features % config.tile_k:
        raise ValueError("dense GEMM K must divide into complete staged tiles")
    if query.recipe in ("nvfp4", "mxfp4"):
        # FP4 allocates at least one A/B/scale stage and one complete C tile.
        sizes = (
            config.tile_m * config.tile_k // 2,
            config.tile_n * config.tile_k // 2,
            max(128, config.tile_m) * config.tile_k // options["sf_vec_size"],
            max(128, config.tile_n) * config.tile_k // options["sf_vec_size"],
            config.tile_m * config.tile_n * 2,
        )
        minimum_smem = 1024 + sum((size + 1023) // 1024 * 1024 for size in sizes)
        capacity = _module__lib_dense_gemm_kernel.utils.get_smem_capacity_in_bytes(
            "sm_120"
        )
        if minimum_smem > capacity:
            raise ValueError(
                f"dense GEMM requires at least {minimum_smem} shared-memory bytes"
            )
    if query.recipe == "tensor_fp8":
        if device is None:
            raise ValueError("tensor-FP8 tile K requires the device SM count")
        tile_k = (
            128
            if config.swap_ab
            else _module__lib_dense_gemm_policy._select_mxfp8_tile_k(
                query.max_rows,
                query.out_features,
                query.in_features,
                query.expected_m,
                query.sm_count if query.sm_count is not None else device.sm_count,
                batch=query.batch,
                plain_fp8=True,
            )
        )
        if config.tile_k != tile_k:
            raise ValueError(
                "tensor-FP8 tile K must match the production-derived value"
            )
    if query.recipe in ("mxfp8", "tensor_fp8"):
        _module__lib_dense_gemm_policy._validate_mxfp8_bk64_plan(
            config.tile_k,
            (config.tile_m, config.tile_n),
            config.swap_ab,
            allow_short_m=(query.in_features % 128 != 0),
        )
    if config.split_k_slices is not None and config.split_k_slices > 1:
        sm_count = effective_sm_count
        non_split_ctas = (
            ((query.max_rows + config.tile_m - 1) // config.tile_m)
            * ((query.out_features + config.tile_n - 1) // config.tile_n)
            * query.batch
        )
        m128_multi_m_split_k = (
            query.recipe == "mxfp8"
            and query.max_rows == 128
            and config.tile_m == 64
            and config.split_k_slices in (2, 4)
            and sm_count is not None
            and non_split_ctas < sm_count
            and query.batch == 1
            and not config.swap_ab
        )
        mxfp8_row_limit = (
            128
            if m128_multi_m_split_k
            else config.tile_m
            if sm_count is not None and non_split_ctas < sm_count
            else min(16, config.tile_m)
        )
        row_limit = (
            mxfp8_row_limit if query.recipe == "mxfp8" else min(8, config.tile_m)
        )
        if (
            query.max_rows > row_limit
            or (
                query.recipe == "mxfp8"
                and query.max_rows == 128
                and config.split_k_slices not in (2, 4)
            )
            or query.batch != 1
            or config.swap_ab
            or query.in_features % (config.tile_k * config.split_k_slices)
        ):
            raise ValueError(
                "dense GEMM split-K requires unswapped single-batch decode and divisible K"
            )
        if (
            query.recipe == "mxfp8"
            and config.tile_m == 128
            and config.tile_n == 128
            and config.tile_k == 128
            and not (
                query.allow_bf16_atomic_reduction
                and _module__lib_dense_gemm_config._B12X_DENSE_SPLITK_TURBO
            )
        ):
            raise ValueError(
                "FP32 split-K partials with (128, 128, 128) exceed SM120 SMEM capacity"
            )
        if (
            config.split_k_slices > 2
            and query.allow_bf16_atomic_reduction
            and not _module__lib_dense_gemm_config._B12X_DENSE_SPLITK_TURBO
        ):
            raise ValueError(
                "multi-way split-K (>2 slices) requires the production atomic reduction path"
            )
        if (
            query.output_dtype != "bfloat16"
            and _module__lib_dense_gemm_config._B12X_DENSE_SPLITK_TURBO
        ):
            raise ValueError("atomic BF16 split-K requires BF16 output")
    from ._preparation import _configured_lowering

    p = _configured_lowering(query, config, device)
    if (
        query.workspace_nbytes is not None
        and p.policy.split_k_slices > 1
        and not p.policy.split_k_atomic_bf16
    ):
        required = p.policy.split_k_slices * query.max_rows * query.out_features * 4
        if query.workspace_nbytes < required:
            raise ValueError(
                "dense caller workspace is smaller than this configuration requires"
            )


def default_config(query, device):
    if _sm121_prefill_128x256_streamk_default(query, device):
        return DenseGemmConfig(
            backend="cutedsl",
            tile_m=128,
            tile_n=256,
            tile_k=64,
            load_path="tma",
            swap_ab=False,
            split_k_slices=1,
            large_m_unroll=True,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
            preserve_raster=query.expected_m >= 3072,
            prefill_variant="v15_241_sk",
        )
    if _use_sm121_prefill_128x256_default(query, device):
        return DenseGemmConfig(
            backend="cutedsl",
            tile_m=128,
            tile_n=256,
            tile_k=64,
            load_path="tma",
            swap_ab=False,
            split_k_slices=1,
            large_m_unroll=True,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
            preserve_raster=query.expected_m >= 3072,
            prefill_variant=(
                "v15_241_dp"
                if query.entry_point in ("gemm.mm", "gemm.blockscaled.mm")
                else None
            ),
        )
    sm121_mxfp8 = _sm121_midbatch_or_shortk_mxfp8_default(query, device)
    if sm121_mxfp8 is not None:
        return sm121_mxfp8
    from ._preparation import _default_lowering

    p = _default_lowering(query, device)
    fp4 = query.recipe in ("nvfp4", "mxfp4")
    fp8 = query.recipe in ("mxfp8", "tensor_fp8", "block_fp8")
    occupancy = None
    if fp4 and query.output_mode == "provided":
        occupancy = p.target_occupancy_override
        if occupancy is None:
            occupancy = _module__lib_dense_gemm_compile._dense_gemm_target_occupancy(
                n=p.n,
                k=p.k,
                l=p.l,
                ab_dtype=_module__lib_utils_dtypes.get_cutlass_dtype(p.ab_dtype),
                c_dtype=_module__lib_utils_dtypes.get_cutlass_dtype(p.c_dtype),
                tile_k=p.tile_k,
                mma_tiler_mn=p.mma_tiler_mn,
                cluster_shape_mn=p.cluster_shape_mn,
                sm_count=p.sm_count,
                load_path=p.load_path,
                swap_ab=p.swap_ab,
                b_tile_major=p.b_tile_major,
            )
    return DenseGemmConfig(
        backend="cutedsl",
        tile_m=p.mma_tiler_mn[0],
        tile_n=p.mma_tiler_mn[1],
        tile_k=p.tile_k,
        load_path=p.load_path,
        swap_ab=p.swap_ab,
        split_k_slices=p.policy.split_k_slices
        if query.recipe in ("mxfp8", "block_fp8")
        else None,
        large_m_unroll=p.policy.large_m_unroll if fp8 and query.batch == 1 else None,
        target_occupancy=occupancy,
        programmatic_serialization=False,
        evict_first=(
            _is_single_m_tile_unswapped_tma(
                query,
                tile_m=p.mma_tiler_mn[0],
                load_path=p.load_path,
                swap_ab=p.swap_ab,
            )
            and (
                p.sm_count <= 64
                or (
                    query.recipe == "nvfp4"
                    and query.out_features >= 32768
                    and 48 <= query.max_rows <= 128
                )
            )
        ),
        preserve_raster=(
            bool(p.policy.preserve_raster)
            if (query.recipe == "mxfp8" and query.max_rows >= 512)
            else None
        ),
    )


def _is_single_m_tile_unswapped_tma(
    query: DenseGemmQuery,
    *,
    tile_m: int,
    load_path: str,
    swap_ab: bool,
) -> bool:
    return (
        not query.rhs_prefetch_ready
        and query.max_rows <= 128
        and query.max_rows <= tile_m
        and load_path == "tma"
        and not swap_ab
    )


def _parameters(query, device):
    values = knob_values(query)
    mapping = {
        "load_path": "load_path",
        "swap_ab": "swap_ab",
        "_tile_k_override": "tile_k",
        "_split_k_slices_override": "split_k_slices",
        "_large_m_unroll_override": "large_m_unroll",
        "_preserve_raster_override": "preserve_raster",
        "_target_occupancy_override": "target_occupancy",
    }
    for name, value in query.overrides.items():
        if name == "mma_tiler_mn":
            values["tile_m"], values["tile_n"] = (value[0],), (value[1],)
        else:
            values[mapping[name]] = (value,)

    def short_unswapped_async(p):
        return (
            query.recipe != "nvfp4"
            or p["load_path"] != "cpasync"
            or (not p["swap_ab"] and query.in_features <= 256)
        )

    output_requires_swapped_store = (query.max_rows > 1 or query.batch > 1) and (
        query.out_features * 2
    ) % 16 != 0
    effective_m = max(query.max_rows, query.expected_m or 0)
    plan_m = query.expected_m if query.expected_m is not None else query.max_rows
    effective_sm_count = _effective_sm_count(query, device)

    def bounded_row_padding(p):
        row_tile = p["tile_n"] if p["swap_ab"] else p["tile_m"]
        if query.recipe == "nvfp4":
            if (
                query.out_features >= 32768
                and 48 <= query.max_rows <= 128
                and not p["swap_ab"]
                and p["tile_m"] == 128
                and p["tile_n"] == 64
            ):
                return True
            return row_tile < 128 or effective_m >= 64 or query.in_features <= 512
        if query.recipe in ("mxfp8", "block_fp8", "tensor_fp8"):
            return row_tile < 128 or effective_m >= 64 or p["tile_k"] == 64
        return True

    def narrow_output_swap(p):
        return (
            query.recipe != "mxfp8"
            or not p["swap_ab"]
            or query.max_rows > 16
            or output_requires_swapped_store
            or 2 * query.out_features <= query.in_features
        )

    def bounded_prefill_k_tile(p):
        return (
            query.recipe != "nvfp4"
            or p["tile_k"] != 512
            or query.max_rows <= 256
            or query.in_features <= 1024
            or (query.out_features <= 1024 and p["tile_m"] == 64)
        )

    def reuse_rows(p):
        row_tile = p["tile_n"] if p["swap_ab"] else p["tile_m"]
        if (
            query.recipe == "mxfp8"
            and 25 <= plan_m <= 48
            and query.in_features == 2048
            and query.out_features >= 20480
        ):
            # Exclude tile_m=16 (3x weight reload at M=36) while keeping
            # tile_m=32 and tile_m=64 raced.
            return row_tile >= 32
        return (
            query.recipe != "mxfp8"
            or min(query.max_rows, plan_m) <= 128
            or row_tile >= 32
        )

    def valid_split_k(p):
        sk = p["split_k_slices"]
        if sk is None or sk == 1:
            return True
        if query.recipe == "mxfp8" and query.max_rows == 128:
            if sk not in (2, 4) or p["tile_m"] not in (64, 128):
                return False
        return (
            not p["swap_ab"]
            and query.batch == 1
            and query.in_features % (p["tile_k"] * sk) == 0
        )

    def valid_tile_256(p):
        if p["tile_n"] != 256:
            return True
        return (
            query.recipe == "mxfp8"
            and query.max_rows >= 512
            and query.in_features % 128 == 0
            and p["tile_m"] == 128
            and p["tile_k"] == 64
            and p["load_path"] == "tma"
            and not p["swap_ab"]
            and p["split_k_slices"] == 1
            and not query.sfb_k_replicated
            and not p["programmatic_serialization"]
            and not p["evict_first"]
        )

    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

    sm_count_for_sk = int(effective_sm_count) if effective_sm_count else 188
    sk_bytes_for_params = streamk_required_bytes(
        query.max_rows,
        query.out_features,
        query.batch,
        query.in_features,
        sm_count_for_sk,
    )
    prefill_sk_eligible = (
        query.recipe == "mxfp8"
        and query.entry_point in ("gemm.mm", "gemm.blockscaled.mm")
        and query.workspace_form == "provided"
        and query.max_rows >= 512
        and query.in_features % 128 == 0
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

    def valid_prefill_variant(p):
        pv = p["prefill_variant"]
        if pv is None:
            return True
        return (
            p["tile_m"] == 128
            and p["tile_n"] == 256
            and p["tile_k"] == 64
            and p["load_path"] == "tma"
            and not p["swap_ab"]
            and p["split_k_slices"] == 1
            and pv in active_prefill_variants
        )

    def valid_preserve_raster(p):
        if p["preserve_raster"] is not True:
            return True
        return (
            query.recipe == "mxfp8"
            and query.max_rows >= 512
            and p["tile_m"] == 128
            and p["tile_n"] in (128, 256)
            and p["tile_k"] == 64
            and not p["swap_ab"]
            and p["split_k_slices"] == 1
            and p["large_m_unroll"] is not False
        )

    def dependent_loads(p):
        return (
            not p["programmatic_serialization"]
            or (
                p["load_path"] == "tma"
                and not p["swap_ab"]
                and (
                    p["split_k_slices"] == 1
                    or (
                        p["split_k_slices"] in (2, 4, 5, 8)
                        and not query.allow_bf16_atomic_reduction
                    )
                )
                and p["tile_k"] == 128
            )
        ) and (
            not p["evict_first"]
            or (
                p["load_path"] == "tma"
                and not p["swap_ab"]
                and query.max_rows <= p["tile_m"]
            )
        )

    def bk64_force_unroll(p):
        # On SM120 high-SM wide-M MXFP8 prefill (M >= 3072, K >= BK64_MIN_K,
        # N >= 1536, tile=(128, 128/256, 64)), large_m_unroll=True lowers register
        # pressure and improves throughput over False.
        if (
            query.recipe != "mxfp8"
            or query.batch != 1
            or plan_m < 3072
            or query.in_features < _module__lib_dense_gemm_config._DENSE_GEMM_BK64_MIN_K
            or query.out_features < 1536
            or (
                effective_sm_count is not None
                and _module__lib_dense_gemm_config._use_low_sm_dense_tactics(
                    effective_sm_count
                )
            )
        ):
            return True
        if (
            p["tile_m"] == 128
            and p["tile_n"] in (128, 256)
            and p["tile_k"] == 64
            and not p["swap_ab"]
        ):
            return p["large_m_unroll"] is True
        return True

    weight_elems = int(query.out_features) * int(query.in_features)
    dense_weight_bytes = (
        (weight_elems * 9) // 16
        if query.recipe == "nvfp4"
        else (weight_elems * 17) // 32
        if query.recipe == "mxfp4"
        else (weight_elems * 33) // 32
    )

    def sm121_single_m_tile_evict_first(p):
        # On SM121 (<= 64 SMs, 24 MiB L2), single-M-tile unswapped TMA GEMMs
        # read every weight block strictly once per call. For weights >= 12 MiB,
        # leaving evict_first=False in the default race allows L2-warm
        # microbenchmarks to select non-streaming loads that regress cold-DRAM
        # latency by 4.5%-20.5% across measured NVFP4/MXFP8 shapes (M=1..128).
        # Audit effort lifts all efficiency predicates.
        if (
            not _is_sm121_device(device)
            or dense_weight_bytes < (12 << 20)
            or (effective_sm_count is not None and effective_sm_count > 64)
            or not _is_single_m_tile_unswapped_tma(
                query,
                tile_m=p["tile_m"],
                load_path=p["load_path"],
                swap_ab=p["swap_ab"],
            )
        ):
            return True
        return p["evict_first"] is True

    def sm121_tile_256_efficiency(p):
        if p["tile_n"] != 256 or not _is_sm121_device(device):
            return True
        if (
            query.max_rows < 1024
            or query.out_features < 1024
            or query.in_features < 1536
            or p["large_m_unroll"] is not True
        ):
            return False
        if (
            query.entry_point in ("gemm.mm", "gemm.blockscaled.mm")
            and p["prefill_variant"] is None
        ):
            return False
        return True

    def compact_mxfp8_search(p):
        # Prune dominated high-SM SM120 MXFP8 tile/split-K combinations during
        # default search; audit effort lifts all efficiency predicates.
        if query.recipe != "mxfp8":
            return True
        tm, tn, tk = p["tile_m"], p["tile_n"], p["tile_k"]
        sk = p["split_k_slices"]
        if query.max_rows >= 512:
            if p["swap_ab"]:
                return False
            if tm < 64 or tn < 64:
                return False
            if (tm, tn, tk) in ((128, 128, 128), (128, 64, 64), (64, 64, 128)):
                return False
            return True
        if tn in (16, 32):
            return False
        if sk in (4, 8):
            return False
        if tm == 16 and tk == 128:
            return False
        if sk is not None and sk > 1 and tk == 64:
            return False
        if (tm, tn, tk) in ((128, 64, 64), (128, 128, 128)):
            return False
        if (tm, tn, tk) == (64, 128, 128) and sk is not None and sk > 1:
            return False
        return True

    constrained = not query.overrides and query.batch == 1
    preds = (
        (
            valid_split_k,
            valid_tile_256,
            valid_prefill_variant,
            valid_preserve_raster,
            dependent_loads,
            short_unswapped_async,
            bounded_prefill_k_tile,
        )
        if constrained
        else (
            valid_split_k,
            valid_tile_256,
            valid_prefill_variant,
            valid_preserve_raster,
            dependent_loads,
        )
    )
    base_eff = (
        (
            bounded_row_padding,
            narrow_output_swap,
            reuse_rows,
            bk64_force_unroll,
            sm121_single_m_tile_evict_first,
            sm121_tile_256_efficiency,
        )
        if constrained
        else ()
    )
    high_sm = _module__lib_dense_gemm_config._is_high_sm_sm120_device(device)
    if constrained and high_sm and query.recipe == "mxfp8":
        default_payload = asdict(default_config(query, device))
        if compact_mxfp8_search(default_payload):
            base_eff = (*base_eff, compact_mxfp8_search)
    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        autotune_effort=query.autotune_effort,
        predicates=preds,
        efficiency_predicates=base_eff,
    )


def _validate_query(query, device):
    if not isinstance(query, DenseGemmQuery):
        raise TypeError("query must be DenseGemmQuery")
    validate_query(query)


TUNING = TuningContract(
    component_id="gemm.mm",
    query_schema_version=25,
    config_schema_version=24,
    query_fields=frozenset(field.name for field in fields(DenseGemmQuery)),
    config_fields=frozenset(field.name for field in fields(DenseGemmConfig)),
    encode_query=lambda query: {
        field.name: getattr(query, field.name) for field in fields(query)
    },
    encode_config=asdict,
    decode_config=lambda payload: DenseGemmConfig(**dict(payload)),
    default_config=default_config,
    validate_query=_validate_query,
    validate_config=validate_config,
    candidate_contract_version=57,
    knobs=(
        Knob(name="backend", values=("cutedsl",), binding=ParameterBinding.COMPILE),
        Knob(name="tile_m", values=(16, 32, 64, 128), binding=ParameterBinding.COMPILE),
        Knob(
            name="tile_n",
            values=(16, 32, 64, 128, 256),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="tile_k",
            values=(64, 128, 256, 512, 1024),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="load_path",
            values=("tma", "cpasync"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="swap_ab", values=(False, True), binding=ParameterBinding.COMPILE),
        Knob(
            name="split_k_slices",
            values=(None, 1, 2, 4, 5, 8),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="target_occupancy",
            values=(None, 1, 2, 3, 4),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="programmatic_serialization",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="evict_first", values=(False, True), binding=ParameterBinding.COMPILE
        ),
        Knob(
            name="preserve_raster",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="prefill_variant",
            values=(None, *_PREFILL_128X256_VARIANTS),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_parameters,
)
