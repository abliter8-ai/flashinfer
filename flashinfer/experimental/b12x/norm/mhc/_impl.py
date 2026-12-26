"""CuTeDSL mHC residual helpers for DeepSeek-style residual mixing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import sys

import torch

from b12x._lib.scratch import (
    ScratchBufferSpec,
    scratch_buffer_spec,
    scratch_tensor,
)
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    dtype_nbytes,
    materialize_scratch_view,
)
from b12x.preparation.types import Plan, plan_from_handle, require_prepared
from ._tuning import MhcConfig, MhcQuery
from ._alias import overlaps

MHC_MULT = 4
MHC_MIXES = (2 + MHC_MULT) * MHC_MULT
MHC_PARTIALS = 1 + MHC_MIXES
MHC_DEFAULT_SPLIT_K = 64
MHC_DEFAULT_BLOCK_K = 256
MHC_DEFAULT_BLOCK_H = 512
MHC_SOURCE_TILE_H = 128
MHC_GRAM_BLOCK_H = 1024
MHC_SUPPORTED_HIDDEN_SIZES = (4096, 5120, 7168)
MHC_SUPPORTED_RMS_EPS = (1.0e-20, 1.0e-6, 1.0e-5)
_COLLAPSE_SUPPORTED_HIDDEN_SIZES = (4096, 5120, 7168)
_INPLACE_POST_PRE_BACKENDS = frozenset(("tf32_fused", "tf32_tma", "tf32_gram_proj"))


def supports_inplace_post_pre(state: "_MhcState") -> bool:
    """Return True when ``state`` loads all 4 residual streams before writing any output stream.

    ``tf32_fused`` (g4/g2/g1), ``tf32_tma``, and ``tf32_gram_proj`` are verified safe for
    ``residual_out is residual``; ``native`` runs concurrent ``partial_group`` CTAs over the
    same residual tiles and is NOT in-place safe.
    """
    return state.config.backend in _INPLACE_POST_PRE_BACKENDS


def supports_fused_finalize_mxfp8(state: "_MhcState") -> bool:
    """Return True when ``state`` can execute ``_fused_tf32.finalize_mxfp8`` directly."""
    from . import _fused_tf32

    if not _fused_tf32.mhc_finalize_mxfp8_enabled():
        return False
    q = state.query
    return (
        state.config.backend == "tf32_fused"
        and bool(q.lagged_mix)
        and bool(q.has_norm_weight)
        and int(q.hidden_size) % 128 == 0
        and q.operation in ("pre", "post_pre")
        and int(state.config.projection_k_splits) < int(q.hidden_size) // 32
    )


def _mxfp8_scale_mma_nbytes(tokens: int, hidden_size: int) -> int:
    return ((int(tokens) + 127) // 128) * ((int(hidden_size) + 127) // 128) * 512


def _validate_mxfp8_outputs(
    fp8_values: torch.Tensor | None,
    fp8_scale_mma: torch.Tensor | None,
    *,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    min_amax: float,
    forbidden_tensors: tuple[torch.Tensor | None, ...],
    lagged_mix: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if (fp8_values is None) != (fp8_scale_mma is None):
        raise ValueError("fp8_values and fp8_scale_mma must be supplied together")
    if fp8_values is None:
        return None, None
    if not lagged_mix:
        raise ValueError("mHC MXFP8 output requires lagged_mix=True")
    if float(min_amax) not in (0.0, 1e-4):
        raise ValueError(f"mHC MXFP8 min_amax must be 0.0 or 1e-4, got {min_amax!r}")
    if hidden_size % 128 != 0:
        raise ValueError(
            f"mHC MXFP8 output requires hidden_size divisible by 128, got {hidden_size}"
        )
    assert fp8_scale_mma is not None
    if (
        tuple(fp8_values.shape) != (tokens, hidden_size)
        or fp8_values.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or fp8_values.device != device
    ):
        raise ValueError(
            f"fp8_values must have shape {(tokens, hidden_size)}, dtype float8_e4m3fn/uint8, "
            f"and device {device}; got shape={tuple(fp8_values.shape)}, "
            f"dtype={fp8_values.dtype}, device={fp8_values.device}"
        )
    _require_contiguous(fp8_values, name="fp8_values")
    if fp8_values.data_ptr() % 8 != 0:
        raise ValueError("fp8_values must be 8-byte aligned")
    expected_scale_bytes = _mxfp8_scale_mma_nbytes(tokens, hidden_size)
    if (
        fp8_scale_mma.dtype != torch.uint8
        or fp8_scale_mma.device != device
        or fp8_scale_mma.numel() != expected_scale_bytes
    ):
        raise ValueError(
            f"fp8_scale_mma must be contiguous uint8 with {expected_scale_bytes} bytes on "
            f"{device}; got shape={tuple(fp8_scale_mma.shape)}, "
            f"dtype={fp8_scale_mma.dtype}, device={fp8_scale_mma.device}"
        )
    _require_contiguous(fp8_scale_mma, name="fp8_scale_mma")
    if fp8_scale_mma.data_ptr() % 4 != 0:
        raise ValueError("fp8_scale_mma must be 4-byte aligned")
    if overlaps(fp8_values, fp8_scale_mma):
        raise ValueError("fp8_values and fp8_scale_mma must not alias")
    for tensor in forbidden_tensors:
        if tensor is not None and (
            overlaps(fp8_values, tensor) or overlaps(fp8_scale_mma, tensor)
        ):
            raise ValueError(
                "mHC MXFP8 output buffers must not alias inputs, outputs, or scratch"
            )
    return fp8_values, fp8_scale_mma


def _run_finalize_or_mxfp8(
    _state: "_MhcState",
    *,
    residual: torch.Tensor,
    partials: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    y: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    norm_weight: torch.Tensor | None,
    pre_mix: torch.Tensor | None = None,
    pre_out: torch.Tensor | None = None,
    fp8_values: torch.Tensor | None = None,
    fp8_scale_mma: torch.Tensor | None = None,
    write_bf16: bool = True,
    min_amax: float = 0.0,
) -> None:
    if fp8_values is not None and supports_fused_finalize_mxfp8(_state):
        from . import _fused_tf32

        assert norm_weight is not None and fp8_scale_mma is not None
        ordinal = int(residual.device.index or 0)
        mxfp8_key = (
            f"finalize_mxfp8_b{int(bool(write_bf16))}_m{int(float(min_amax) > 0.0)}"
        )
        prepared_mxfp8 = _state.launchers.get(mxfp8_key)
        if prepared_mxfp8 is None:
            prepared_mxfp8 = _fused_tf32.lookup_prepared_finalize_mxfp8(
                ordinal=ordinal,
                hidden=int(_state.query.hidden_size),
                norm_dtype=norm_weight.dtype,
                rms_eps=float(_state.query.rms_eps),
                hc_eps=float(_state.query.hc_eps),
                norm_eps=float(_state.query.norm_eps),
                sinkhorn_iters=int(_state.query.sinkhorn_iters),
                k_splits=int(_state.config.projection_k_splits),
                write_bf16=bool(write_bf16),
                min_amax=float(min_amax),
            )
        _fused_tf32.finalize_mxfp8(
            residual=residual,
            partials=partials,
            scale=scale,
            bias=bias,
            y=y,
            post=post,
            comb=comb,
            norm_weight=norm_weight,
            fp8_values=fp8_values,
            fp8_scale_mma=fp8_scale_mma,
            pre_out=pre_out,
            rms_eps=float(_state.query.rms_eps),
            hc_eps=float(_state.query.hc_eps),
            norm_eps=float(_state.query.norm_eps),
            sinkhorn_iters=int(_state.query.sinkhorn_iters),
            k_splits=int(_state.config.projection_k_splits),
            write_bf16=bool(write_bf16),
            min_amax=float(min_amax),
            _prepared=prepared_mxfp8,
        )
        return

    finalize_kwargs = dict(
        residual=residual,
        partials=partials,
        scale=scale,
        bias=bias,
        y=y,
        post=post,
        comb=comb,
        norm_weight=norm_weight,
    )
    if pre_mix is not None or pre_out is not None:
        finalize_kwargs["pre_mix"] = pre_mix
        finalize_kwargs["pre_out"] = pre_out
    _state.launchers["finalize"](**finalize_kwargs)
    if fp8_values is not None:
        assert fp8_scale_mma is not None
        quant_key = f"fallback_mxfp8_quant_m{int(float(min_amax) > 0.0)}"
        prepared_quant = _state.launchers.get(quant_key)
        if prepared_quant is not None:
            # y is already validated contiguous BF16 [tokens, hidden_size] at entry,
            # matching _declare_fallback_mxfp8_quant's compiled (hidden_size, max_tokens) launcher.
            prepared_quant(y, fp8_values, None, fp8_scale_mma)
        else:
            from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

            quantize_mxfp8_rows_cute(
                y,
                fp8_values,
                None,
                fp8_scale_mma,
                expected_m=int(_state.query.max_tokens),
                min_amax=float(min_amax),
            )


_FUSED_L2_LEGACY_BUDGET_BYTES = 46 * 1024 * 1024
_FUSED_L2_REFERENCE_BYTES = 128 * 1024 * 1024
_FUSED_L2_LEGACY_MIN_BYTES = 96 * 1024 * 1024
_FUSED_L2_DEFAULT_ALIGN = 64
_TORCH_CURRENT_STREAM = torch.cuda.current_stream
_TORCH_GET_DEVICE_PROPERTIES = torch.cuda.get_device_properties
_DEVICE_L2_CACHE_BYTES: dict[int, int] = {}
_DEVICE_ACTIVE_SMS: dict[tuple[int, int | None, int | None], int] = {}
_DEVICE_ACTIVE_SMS_MAX_ENTRIES = 256


def _normalize_cuda_ordinal_no_init(
    device: torch.device | int | str | None,
) -> int | None:
    """Resolve ``device`` to a CUDA ordinal without triggering CUDA lazy initialization."""
    if device is None or isinstance(device, bool):
        return None
    if isinstance(device, int):
        return int(device) if device >= 0 else None
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError, ValueError):
        return None
    if dev.type != "cuda":
        return None
    if dev.index is not None:
        return int(dev.index)
    if torch.cuda.is_initialized():
        return int(torch.cuda.current_device())
    compiler = sys.modules.get("b12x._lib.compiler") or sys.modules.get(
        "flashinfer.experimental.b12x._lib.compiler"
    )
    if compiler is not None:
        offline = getattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        if offline is not None:
            return int(offline)
    return None


def _current_raw_stream_no_init(ordinal: int) -> int | None:
    """Return the current CUDA stream handle via PyTorch TLS without driver calls."""
    if not torch.cuda.is_initialized():
        return None
    if torch.cuda.current_stream is _TORCH_CURRENT_STREAM and hasattr(
        torch._C, "_cuda_getCurrentRawStream"
    ):
        try:
            return int(torch._C._cuda_getCurrentRawStream(ordinal))
        except (AssertionError, RuntimeError, TypeError, ValueError):
            return None
    return None


def _resolve_device_l2_cache_bytes(
    device: torch.device | int | str | None,
) -> int | None:
    """Return hardware L2 cache capacity in bytes for ``device``, memoized per CUDA ordinal.

    Returns ``None`` when ``device`` is unspecified, non-CUDA, an uninitialized
    index-less ``"cuda"`` specifier, or when CUDA device properties cannot be
    queried (including CPU-only PyTorch). Memoizes only while
    ``torch.cuda.get_device_properties`` is unpatched so test doubles and
    offline compile workers remain isolated across calls.
    """
    ordinal = _normalize_cuda_ordinal_no_init(device)
    if ordinal is None:
        return None
    get_props = torch.cuda.get_device_properties
    use_cache = get_props is _TORCH_GET_DEVICE_PROPERTIES
    if use_cache:
        cached = _DEVICE_L2_CACHE_BYTES.get(ordinal)
        if cached is not None:
            return cached
        if not torch.cuda.is_available():
            return None
    try:
        props = get_props(ordinal)
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        return None
    if l2_bytes <= 0:
        return None
    if use_cache:
        _DEVICE_L2_CACHE_BYTES[ordinal] = l2_bytes
    return l2_bytes


def _resolve_device_active_sms(
    device: torch.device | int | str | None,
) -> int | None:
    """Return active SM count for ``device``, memoized by ``(ordinal, stream, sm_limit)``.

    Uses ``b12x._lib.utils.device.get_active_sm_count`` (respecting CUDA Green
    Contexts and ``limit_active_sm_count`` scopes) and memoizes the result per
    ``(ordinal, raw_stream, sm_limit)`` while device-query helpers remain
    unpatched, avoiding per-launch CUDA driver probes.
    """
    ordinal = _normalize_cuda_ordinal_no_init(device)
    if ordinal is None:
        return None
    get_props = torch.cuda.get_device_properties
    props_unpatched = get_props is _TORCH_GET_DEVICE_PROPERTIES

    try:
        from b12x._lib.utils import device as device_utils
    except ImportError:
        device_utils = None

    if props_unpatched:
        if not torch.cuda.is_available():
            return None
        if device_utils is not None:
            mod_name = device_utils.__name__
            use_cache = (
                getattr(device_utils.get_active_sm_count, "__module__", None)
                == mod_name
                and getattr(device_utils.get_num_sm, "__module__", None) == mod_name
                and getattr(device_utils._active_green_ctx_sm_count, "__module__", None)
                == mod_name
                and torch.cuda.current_stream is _TORCH_CURRENT_STREAM
            )
            limit = device_utils.active_sm_count_limit(ordinal)
            raw_stream = _current_raw_stream_no_init(ordinal)
            cache_key = (ordinal, raw_stream, limit)
            if use_cache:
                cached = _DEVICE_ACTIVE_SMS.get(cache_key)
                if cached is not None:
                    return cached
            try:
                sms = int(
                    device_utils.get_active_sm_count(torch.device("cuda", ordinal))
                )
            except (AssertionError, RuntimeError, TypeError, ValueError):
                sms = 0
            if sms > 0:
                if use_cache:
                    if len(_DEVICE_ACTIVE_SMS) >= _DEVICE_ACTIVE_SMS_MAX_ENTRIES:
                        _DEVICE_ACTIVE_SMS.clear()
                    _DEVICE_ACTIVE_SMS[cache_key] = sms
                return sms

    try:
        props = get_props(ordinal)
        sms = int(getattr(props, "multi_processor_count", 0) or 0)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        return None
    if sms <= 0:
        return None
    if device_utils is not None:
        limit = device_utils.active_sm_count_limit(ordinal)
        if limit is not None and limit > 0:
            sms = min(sms, int(limit))
    return sms


def _fused_l2_chunk_tokens(
    hidden_size: int,
    *,
    device: torch.device | int | str | None = None,
    l2_cache_bytes: int | None = None,
    align: int = _FUSED_L2_DEFAULT_ALIGN,
    tokens: int | None = None,
    k_splits: int | None = None,
    tile_m: int = _FUSED_L2_DEFAULT_ALIGN,
    active_sms: int | None = None,
) -> int:
    """Token chunk size keeping per-chunk ``residual_out`` L2-resident between
    ``_FusedPartial`` and ``_FusedFinalize``.

    Preserves the 46 MiB legacy target (1408 tokens at ``hidden_size=4096``)
    when hardware L2 capacity is at least 96 MiB or unavailable. Below 96 MiB
    L2, skips chunking when the full ``residual_out`` fits in L2, scales the
    base target proportionally (``46 / 128`` of L2), and floors the chunk to at
    least one full SM wave of ``_FusedPartial`` CTAs (``ceil(active_sms / k_splits) * tile_m``,
    capped at the legacy chunk size) so low-``k_splits`` configs do not starve
    active SMs.
    """
    for name, value in (
        ("hidden_size", hidden_size),
        ("align", align),
        ("tile_m", tile_m),
    ):
        if isinstance(value, bool) or int(value) <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    for name, value in (("k_splits", k_splits), ("active_sms", active_sms)):
        if value is not None and (isinstance(value, bool) or int(value) <= 0):
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if l2_cache_bytes is not None and isinstance(l2_cache_bytes, bool):
        raise ValueError(
            f"l2_cache_bytes must be an integer or None, got {l2_cache_bytes!r}"
        )
    if tokens is not None and (isinstance(tokens, bool) or int(tokens) < 0):
        raise ValueError(f"tokens must be a non-negative integer, got {tokens!r}")

    hidden_size = int(hidden_size)
    align = int(align)
    tile_m = int(tile_m)
    bytes_per_token = MHC_MULT * hidden_size * 2

    if hidden_size == 4096:
        legacy_tokens = max(align, (1408 // align) * align)
    else:
        legacy_raw = _FUSED_L2_LEGACY_BUDGET_BYTES // bytes_per_token
        legacy_tokens = max(align, (legacy_raw // align) * align)

    resolved_l2 = (
        int(l2_cache_bytes)
        if l2_cache_bytes is not None
        else _resolve_device_l2_cache_bytes(device)
    )
    if (
        resolved_l2 is None
        or resolved_l2 <= 0
        or resolved_l2 >= _FUSED_L2_LEGACY_MIN_BYTES
    ):
        return legacy_tokens

    if tokens is not None and int(tokens) > 0:
        if int(tokens) * bytes_per_token <= resolved_l2:
            return min(int(tokens), legacy_tokens)

    budget_bytes = (
        _FUSED_L2_LEGACY_BUDGET_BYTES * resolved_l2
    ) // _FUSED_L2_REFERENCE_BYTES
    raw = budget_bytes // bytes_per_token
    chunk = max(align, (raw // align) * align)

    if k_splits is not None:
        resolved_sms = (
            int(active_sms)
            if active_sms is not None
            else _resolve_device_active_sms(device)
        )
        if resolved_sms is not None and resolved_sms > 0:
            k_splits_i = int(k_splits)
            wave_tiles = (resolved_sms + k_splits_i - 1) // k_splits_i
            wave_tokens = wave_tiles * tile_m
            wave_tokens = max(align, ((wave_tokens + align - 1) // align) * align)
            chunk = min(legacy_tokens, max(chunk, wave_tokens))

    return chunk


def is_same_row_inplace(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when ``a`` and ``b`` alias the exact same row-aligned storage."""
    if a is b:
        return True
    if (
        torch.compiler.is_compiling()
        or a.device.type == "meta"
        or b.device.type == "meta"
        or isinstance(a, torch._subclasses.fake_tensor.FakeTensor)
        or isinstance(b, torch._subclasses.fake_tensor.FakeTensor)
    ):
        return False
    return (
        a.device == b.device
        and a.data_ptr() != 0
        and a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
    )


def _has_cross_chunk_overlap(
    outputs: tuple[torch.Tensor, ...],
    token_inputs: tuple[torch.Tensor, ...],
    shared_inputs: tuple[torch.Tensor | None, ...],
) -> bool:
    """Return True if chunking along tokens could clobber unread inputs or prior chunk outputs."""
    for idx, out_buf in enumerate(outputs):
        for other_out in outputs[idx + 1 :]:
            if overlaps(out_buf, other_out):
                return True
        for shared_in in shared_inputs:
            if shared_in is not None and overlaps(out_buf, shared_in):
                return True
        for tok_in in token_inputs:
            if overlaps(out_buf, tok_in) and not is_same_row_inplace(out_buf, tok_in):
                return True
    return False


def _run_collapse_impl(
    state: torch.Tensor,
    pre_mix: torch.Tensor | None,
    *,
    out: torch.Tensor,
    _state: "_MhcState",
) -> torch.Tensor:
    """Contract BF16 ``[T,4,H]`` using FP32 weights, or a uniform stream mean.

    Accumulation is FP32 with one BF16 output rounding. ``out`` must be a
    disjoint contiguous caller-owned ``[T,H]`` tensor. Warm either mixing mode
    before graph capture; live rows never select a compiled specialization.
    """
    _state.require("collapse", state)
    if (pre_mix is not None) != _state.query.collapse_weighted:
        raise ValueError("collapse weights differ from prepared operand presence")
    if state.ndim != 3 or state.shape[1] != MHC_MULT:
        raise ValueError("state must have shape [T, 4, H]")
    tokens, _, hidden = state.shape
    if hidden not in _COLLAPSE_SUPPORTED_HIDDEN_SIZES:
        raise ValueError(
            f"hidden size must be one of {_COLLAPSE_SUPPORTED_HIDDEN_SIZES}"
        )
    if state.device.type != "cuda":
        raise ValueError("state must be a CUDA tensor")
    for name, tensor, shape, dtype in (
        ("state", state, (tokens, MHC_MULT, hidden), torch.bfloat16),
        ("out", out, (tokens, hidden), torch.bfloat16),
    ):
        _validate_optional_view(
            tensor,
            shape=shape,
            dtype=dtype,
            device=state.device,
            name=name,
        )
    if pre_mix is not None:
        _validate_optional_view(
            pre_mix,
            shape=(tokens, MHC_MULT),
            dtype=torch.float32,
            device=state.device,
            name="pre_mix",
        )
    _state.launchers["collapse"](state=state, pre_mix=pre_mix, out=out)
    return out


def _required_mhc_split_k(hidden_size: int, block_k: int) -> int:
    total_k = MHC_MULT * int(hidden_size)
    block_k = int(block_k)
    if block_k <= 0 or total_k % block_k != 0:
        return -1
    return total_k // block_k


def _supports_fused_mhc_gram(
    *,
    hidden_size: int,
    split_k: int,
    block_k: int,
    block_h: int,
) -> bool:
    hidden_size = int(hidden_size)
    split_k = int(split_k)
    block_k = int(block_k)
    block_h = int(block_h)
    required_split_k = _required_mhc_split_k(hidden_size, block_k)
    return (
        hidden_size in MHC_SUPPORTED_HIDDEN_SIZES
        and block_k == MHC_DEFAULT_BLOCK_K
        and block_h == MHC_DEFAULT_BLOCK_H
        and hidden_size % MHC_SOURCE_TILE_H == 0
        and hidden_size % MHC_GRAM_BLOCK_H == 0
        and required_split_k > 0
        and split_k == required_split_k
    )


def _supports_mhc_post_hidden(hidden_size: int) -> bool:
    return int(hidden_size) in (4096, 5120, 7168)


@dataclass(frozen=True, kw_only=True)
class B12XMHCBinding:
    state: "_MhcState"
    partials: torch.Tensor | None = None
    y: torch.Tensor | None = None
    post_buffer: torch.Tensor | None = None
    comb_buffer: torch.Tensor | None = None
    out: torch.Tensor | None = None
    pre_out: torch.Tensor | None = None
    expected_m: int | None = None
    plan: Plan | None = None

    def pre(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        *,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        pre_mix: torch.Tensor | None = None,
        pre_out: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return b12x_mhc_pre(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            pre_mix=pre_mix,
            pre_out=pre_out,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            binding=self,
        )

    def post_pre(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        *,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        pre_mix: torch.Tensor | None = None,
        pre_out: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        fn_bf16: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return b12x_mhc_post_pre(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            hc_scale,
            hc_base,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            pre_mix=pre_mix,
            pre_out=pre_out,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            fn_bf16=fn_bf16,
            binding=self,
        )


@dataclass(frozen=True, kw_only=True)
class B12XMHCScratchCaps:
    device: torch.device | str
    max_tokens: int
    hidden_size: int
    dtype: torch.dtype = torch.bfloat16
    split_k: int | None = None

    def __post_init__(self) -> None:
        device = torch.device(self.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        object.__setattr__(self, "device", device)
        if self.split_k is None:
            object.__setattr__(
                self,
                "split_k",
                _required_mhc_split_k(self.hidden_size, MHC_DEFAULT_BLOCK_K),
            )
        for name in ("max_tokens", "hidden_size", "split_k"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.dtype != torch.bfloat16:
            raise ValueError(
                f"mHC scratch currently supports torch.bfloat16 outputs, got {self.dtype}"
            )


@dataclass(frozen=True)
class _MHCScratchLayout:
    nbytes: int
    partials_offset_bytes: int


@dataclass(frozen=True)
class _MhcState:
    caps: B12XMHCScratchCaps
    layout: _MHCScratchLayout
    _scratch_specs: tuple[ScratchBufferSpec, ...]
    config: MhcConfig
    query: MhcQuery
    launchers: Mapping[str, Callable]

    @property
    def __b12x_dependencies__(self):
        return (self.launchers,)

    def require(
        self,
        operation,
        tensor,
        *,
        norm_weight=None,
        fn_bf16=None,
        rms_eps=None,
        hc_eps=None,
        sinkhorn_iters=None,
        norm_eps=None,
    ):
        query = self.query
        if operation != query.operation:
            raise ValueError(f"execution prepares {query.operation}, not {operation}")
        if tensor.device != self.caps.device:
            raise ValueError("MHC tensor and prepared device differ")
        if (
            not 0 <= tensor.shape[0] <= query.max_tokens
            or tensor.shape[-1] != query.hidden_size
        ):
            raise ValueError(
                "MHC tensor exceeds its planned token capacity or differs in hidden size"
            )
        if operation == "pre" and (tensor.ndim == 3) != query.expanded_residual:
            raise ValueError("MHC residual layout differs from its prepared invocation")
        if operation in ("pre", "post_pre"):
            if (norm_weight is not None) != query.has_norm_weight:
                raise ValueError("MHC normalization operand presence changed")
            if (
                norm_weight is not None
                and str(norm_weight.dtype).removeprefix("torch.")
                != query.norm_weight_dtype
            ):
                raise ValueError("MHC normalization dtype changed")
            if operation == "post_pre" and (fn_bf16 is not None) != query.has_fn_bf16:
                raise ValueError("MHC BF16 projection operand presence changed")
            if (rms_eps, hc_eps, sinkhorn_iters, norm_eps) != (
                query.rms_eps,
                query.hc_eps,
                query.sinkhorn_iters,
                query.norm_eps,
            ):
                raise ValueError(
                    "MHC numerical recipe differs from prepared invocation"
                )

    @property
    def partial_shape(self):
        if self.config.backend == "tf32_fused":
            return (int(self.config.projection_k_splits), 26)
        return (self.caps.split_k, MHC_PARTIALS)

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    def _partials_from_scratch(
        self,
        *,
        scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    ) -> torch.Tensor:
        scratch_storage = scratch_tensor(
            scratch,
            self._scratch_specs,
            owner="mHC",
        )
        max_tokens = int(self.caps.max_tokens)
        split_k, partial_columns = self.partial_shape
        partials, _ = materialize_scratch_view(
            scratch_storage,
            offset_bytes=self.layout.partials_offset_bytes,
            shape=(max_tokens, split_k, partial_columns),
            dtype=torch.float32,
        )
        return partials

    def bind(
        self,
        *,
        scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
        tokens: int | None = None,
        expected_m: int | None = None,
        y: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        pre_out: torch.Tensor | None = None,
        plan: Plan | None = None,
    ) -> B12XMHCBinding:
        live_tokens = int(self.caps.max_tokens) if tokens is None else int(tokens)
        if not 0 <= live_tokens <= self.query.max_tokens:
            raise ValueError("MHC binding exceeds its planned token capacity")
        if self.query.output_mode != "provided" or not self._scratch_specs:
            raise ValueError("this MHC operation does not declare bound scratch")
        expected_m = _canonicalize_mhc_expected_m(
            expected_m,
            min_tokens=live_tokens,
            max_tokens=int(self.caps.max_tokens),
        )
        partials = self._partials_from_scratch(scratch=scratch)[:live_tokens]
        _validate_optional_view(
            pre_out,
            shape=(live_tokens, MHC_MULT),
            dtype=torch.float32,
            device=self.caps.device,
            name="mHC pre_out",
        )
        _validate_mhc_binding_views(
            partials=partials,
            y=y,
            post=post,
            comb=comb,
            out=out,
            tokens=live_tokens,
            hidden_size=int(self.caps.hidden_size),
            split_k=self.partial_shape[0],
            partial_columns=self.partial_shape[1],
            dtype=self.caps.dtype,
            device=self.caps.device,
        )
        return B12XMHCBinding(
            state=self,
            plan=plan,
            partials=partials,
            y=y,
            post_buffer=post,
            comb_buffer=comb,
            out=out,
            pre_out=pre_out,
            expected_m=expected_m,
        )


def _validate_optional_view(
    tensor: torch.Tensor | None,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> None:
    if tensor is None:
        return
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(
            f"{name} must have shape {shape}, dtype {dtype}, and device {device}; "
            f"got shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"
        )
    _require_contiguous(tensor, name=name)


def _canonicalize_mhc_expected_m(
    expected_m: int | None,
    *,
    min_tokens: int = 0,
    max_tokens: int | None = None,
) -> int | None:
    if expected_m is None:
        return None
    expected = int(expected_m)
    if expected <= 0:
        raise ValueError(f"expected_m must be positive when provided, got {expected}")
    if expected < int(min_tokens):
        raise ValueError(
            f"expected_m={expected} is smaller than live tokens={int(min_tokens)}"
        )
    if max_tokens is not None and expected > int(max_tokens):
        raise ValueError(
            f"expected_m={expected} exceeds MHC scratch capacity {int(max_tokens)}"
        )
    return expected


def _validate_mhc_binding_views(
    *,
    partials: torch.Tensor | None,
    y: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
    out: torch.Tensor | None,
    tokens: int,
    hidden_size: int,
    split_k: int,
    dtype: torch.dtype,
    device: torch.device,
    partial_columns: int = MHC_PARTIALS,
) -> None:
    if partials is not None:
        _validate_optional_view(
            partials,
            shape=(tokens, split_k, partial_columns),
            dtype=torch.float32,
            device=device,
            name="mHC partials",
        )
    _validate_optional_view(
        y,
        shape=(tokens, hidden_size),
        dtype=dtype,
        device=device,
        name="mHC y",
    )
    _validate_optional_view(
        post,
        shape=(tokens, MHC_MULT),
        dtype=torch.float32,
        device=device,
        name="mHC post",
    )
    _validate_optional_view(
        comb,
        shape=(tokens, MHC_MULT, MHC_MULT),
        dtype=torch.float32,
        device=device,
        name="mHC comb",
    )
    _validate_optional_view(
        out,
        shape=(tokens, MHC_MULT, hidden_size),
        dtype=dtype,
        device=device,
        name="mHC out",
    )


def _shape_numel(shape: tuple[int, ...]) -> int:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return numel


def _slice_capacity_view(
    tensor: torch.Tensor | None,
    *,
    tokens: int,
    tail_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    expected = (tokens, *tail_shape)
    if tuple(tensor.shape) == expected:
        return tensor
    if (
        tensor.ndim == len(expected)
        and int(tensor.shape[0]) >= tokens
        and tuple(tensor.shape[1:]) == tail_shape
        and tensor.dtype == dtype
        and tensor.device == device
    ):
        return tensor[:tokens]
    raise ValueError(
        f"{name} must have shape {expected} or capacity >= {tokens} with tail "
        f"{tail_shape}, dtype {dtype}, and device {device}; got "
        f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"
    )


def _layout_mhc_scratch(caps: B12XMHCScratchCaps, config=None) -> _MHCScratchLayout:
    cursor = 0

    def reserve(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[int, int]:
        nonlocal cursor
        offset = align_up(cursor, max(SCRATCH_ALIGN_BYTES, dtype_nbytes(dtype)))
        cursor = offset + _shape_numel(shape) * dtype_nbytes(dtype)
        return offset, cursor

    partials_offset_bytes, _ = reserve(
        (int(caps.max_tokens), int(config.projection_k_splits), 26)
        if config is not None and config.backend == "tf32_fused"
        else (int(caps.max_tokens), int(caps.split_k), MHC_PARTIALS),
        torch.float32,
    )
    return _MHCScratchLayout(
        nbytes=cursor,
        partials_offset_bytes=partials_offset_bytes,
    )


def _require_contiguous(tensor: torch.Tensor, *, name: str) -> None:
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_pre_inputs(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    expanded: bool = False,
) -> tuple[int, int, int]:
    if residual.device.type != "cuda":
        raise ValueError("residual must be a CUDA tensor")
    if residual.dtype != torch.bfloat16:
        raise ValueError(f"residual must be torch.bfloat16, got {residual.dtype}")
    if residual.ndim != (3 if expanded else 2) or (
        expanded and residual.shape[1] != MHC_MULT
    ):
        raise ValueError(
            f"residual must match its declared broadcast or four-stream layout, got {tuple(residual.shape)}"
        )
    tokens, hidden_size = int(residual.shape[0]), int(residual.shape[-1])
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    if fn.dtype != torch.float32:
        raise ValueError(f"fn must be torch.float32, got {fn.dtype}")
    fn_width = MHC_MULT * hidden_size if expanded else hidden_size
    if fn.shape != (MHC_MIXES, fn_width):
        raise ValueError(
            f"fn must have shape {(MHC_MIXES, fn_width)}, got {tuple(fn.shape)}"
        )
    if hc_scale.dtype != torch.float32 or tuple(hc_scale.shape) != (3,):
        raise ValueError(
            f"hc_scale must be float32 shape [3], got {hc_scale.dtype} {tuple(hc_scale.shape)}"
        )
    if hc_base.dtype != torch.float32 or tuple(hc_base.shape) != (MHC_MIXES,):
        raise ValueError(
            f"hc_base must be float32 shape [{MHC_MIXES}], got {hc_base.dtype} {tuple(hc_base.shape)}"
        )
    if (
        fn.device != residual.device
        or hc_scale.device != residual.device
        or hc_base.device != residual.device
    ):
        raise ValueError("fn, hc_scale, and hc_base must be on the residual device")
    _require_contiguous(residual, name="residual")
    _require_contiguous(fn, name="fn")
    _require_contiguous(hc_scale, name="hc_scale")
    _require_contiguous(hc_base, name="hc_base")
    return tokens, hidden_size, MHC_MULT * hidden_size


def _validate_post_pre_inputs(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
) -> tuple[int, int, int]:
    if residual.device.type != "cuda":
        raise ValueError("residual must be a CUDA tensor")
    if residual.dtype != torch.bfloat16:
        raise ValueError(f"residual must be torch.bfloat16, got {residual.dtype}")
    if residual.ndim != 3:
        raise ValueError(
            f"residual must be rank-3 [tokens, 4, hidden], got {tuple(residual.shape)}"
        )
    tokens, hc_mult, hidden_size = map(int, residual.shape)
    if hc_mult != MHC_MULT:
        raise ValueError(f"residual hc dimension must be {MHC_MULT}, got {hc_mult}")
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    if fn.dtype != torch.float32:
        raise ValueError(f"fn must be torch.float32, got {fn.dtype}")
    if fn.shape != (MHC_MIXES, MHC_MULT * hidden_size):
        raise ValueError(
            "fn must have shape "
            f"{(MHC_MIXES, MHC_MULT * hidden_size)}, got {tuple(fn.shape)}"
        )
    if hc_scale.dtype != torch.float32 or tuple(hc_scale.shape) != (3,):
        raise ValueError(
            "hc_scale must be float32 shape [3], got "
            f"{hc_scale.dtype} {tuple(hc_scale.shape)}"
        )
    if hc_base.dtype != torch.float32 or tuple(hc_base.shape) != (MHC_MIXES,):
        raise ValueError(
            f"hc_base must be float32 shape [{MHC_MIXES}], got "
            f"{hc_base.dtype} {tuple(hc_base.shape)}"
        )
    if (
        fn.device != residual.device
        or hc_scale.device != residual.device
        or hc_base.device != residual.device
    ):
        raise ValueError("fn, hc_scale, and hc_base must be on the residual device")
    _require_contiguous(residual, name="residual")
    _require_contiguous(fn, name="fn")
    _require_contiguous(hc_scale, name="hc_scale")
    _require_contiguous(hc_base, name="hc_base")
    return tokens, hidden_size, MHC_MULT * hidden_size


def _validate_norm_weight(
    norm_weight: torch.Tensor | None,
    *,
    hidden_size: int,
    device: torch.device,
) -> None:
    if norm_weight is None:
        return
    if norm_weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"norm_weight must be bf16 or fp32, got {norm_weight.dtype}")
    if norm_weight.device != device:
        raise ValueError("norm_weight must be on the residual device")
    if tuple(norm_weight.shape) != (hidden_size,):
        raise ValueError(
            f"norm_weight must have shape {(hidden_size,)}, got {tuple(norm_weight.shape)}"
        )
    _require_contiguous(norm_weight, name="norm_weight")


def _canonicalize_post_mix_input(
    post: torch.Tensor,
    *,
    tokens: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if post.dtype != torch.float32 or post.device != device:
        raise ValueError(
            f"{name} must be float32 on device {device}, got {post.dtype} on {post.device}"
        )
    if tuple(post.shape) == (tokens, MHC_MULT, 1):
        post = post.squeeze(-1)
    elif tuple(post.shape) != (tokens, MHC_MULT):
        raise ValueError(
            f"{name} must have shape {(tokens, MHC_MULT)} or {(tokens, MHC_MULT, 1)}, "
            f"got {tuple(post.shape)}"
        )
    _require_contiguous(post, name=name)
    return post


def _lagged_mix_views(
    pre_mix: torch.Tensor | None,
    pre_out: torch.Tensor | None,
    *,
    tokens: int,
    device: torch.device,
    outputs: tuple[torch.Tensor | None, ...],
    inputs: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Validate the V4.1 ping-pong coefficient pair and every alias boundary."""
    if (pre_mix is None) != (pre_out is None):
        raise ValueError("pre_mix and caller-owned pre_out must be supplied together")
    if pre_mix is None:
        return None, None
    _validate_optional_view(
        pre_mix,
        shape=(tokens, MHC_MULT),
        dtype=torch.float32,
        device=device,
        name="pre_mix",
    )
    pre_out = _slice_capacity_view(
        pre_out,
        tokens=tokens,
        tail_shape=(MHC_MULT,),
        dtype=torch.float32,
        device=device,
        name="pre_out",
    )
    assert pre_out is not None
    if overlaps(pre_mix, pre_out):
        raise ValueError("pre_mix and pre_out must not alias; use ping-pong buffers")
    for tensor in (*outputs, *inputs):
        if tensor is not None and (
            overlaps(pre_mix, tensor) or overlaps(pre_out, tensor)
        ):
            raise ValueError(
                "lagged MHC coefficient buffers must not alias inputs, outputs, or scratch"
            )
    return pre_mix, pre_out


def _validate_lagged_y_output(y, tensors):
    if any(tensor is not None and overlaps(y, tensor) for tensor in tensors):
        raise ValueError(
            "lagged mHC y output must not alias inputs, residual output, or scratch"
        )


def _b12x_mhc_pre_impl(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    residual_out: torch.Tensor | None = None,
    y_out: torch.Tensor | None = None,
    post_out: torch.Tensor | None = None,
    comb_out: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    binding: B12XMHCBinding | None = None,
    pre_mix: torch.Tensor | None = None,
    pre_out: torch.Tensor | None = None,
    fp8_values: torch.Tensor | None = None,
    fp8_scale_mma: torch.Tensor | None = None,
    write_bf16: bool = True,
    min_amax: float = 0.0,
    _state: _MhcState,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _state.require(
        "pre",
        residual,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
    )
    split_k, block_k, block_h = (
        _state.query.split_k,
        _state.query.block_k,
        _state.query.block_h,
    )
    partials = None
    if binding is not None:
        if binding.state is not _state:
            raise ValueError("binding and plan have different prepared states")
        extras = [
            name
            for name, value in (
                ("residual_out", residual_out),
                ("y_out", y_out),
                ("post_out", post_out),
                ("comb_out", comb_out),
                ("pre_out", pre_out),
            )
            if value is not None
        ]
        if extras:
            raise ValueError(
                "mHC binding owns scratch and output buffers; do not also pass "
                + ", ".join(extras)
            )
        partials = binding.partials
        residual_out, y_out = binding.out, binding.y
        post_out, comb_out, pre_out = (
            binding.post_buffer,
            binding.comb_buffer,
            binding.pre_out,
        )
        split_k = int(binding.state.query.split_k)

    tokens, hidden_size, _ = _validate_pre_inputs(
        residual,
        fn,
        hc_scale,
        hc_base,
        expanded=_state.query.expanded_residual,
    )
    if (residual.ndim == 3) != _state.query.expanded_residual:
        raise ValueError("MHC pre residual layout differs from preparation")
    _validate_norm_weight(norm_weight, hidden_size=hidden_size, device=residual.device)

    split_k, block_k, block_h = int(split_k), int(block_k), int(block_h)
    sinkhorn_iters = int(sinkhorn_iters)
    if sinkhorn_iters <= 0:
        raise ValueError(f"sinkhorn_iters must be positive, got {sinkhorn_iters}")
    if split_k <= 0:
        raise ValueError(f"split_k must be positive, got {split_k}")
    if block_k <= 0:
        raise ValueError(f"block_k must be positive, got {block_k}")
    if block_h <= 0:
        raise ValueError(f"block_h must be positive, got {block_h}")
    pre_mix, pre_out = _lagged_mix_views(
        pre_mix,
        pre_out,
        tokens=tokens,
        device=residual.device,
        outputs=(partials, residual_out, y_out, post_out, comb_out),
        inputs=(residual, fn, hc_scale, hc_base, norm_weight),
    )
    if (pre_mix is not None) != _state.query.lagged_mix:
        raise ValueError(
            "MHC lagged coefficient presence differs from prepared invocation"
        )

    partial_splits, partial_columns = _state.partial_shape
    if partials is None:
        partials = torch.empty(
            (tokens, partial_splits, partial_columns),
            dtype=torch.float32,
            device=residual.device,
        )

    if partials is not None:
        partials = _slice_capacity_view(
            partials,
            tokens=tokens,
            tail_shape=(partial_splits, partial_columns),
            dtype=torch.float32,
            device=residual.device,
            name="mHC partials",
        )
        if partials.dtype != torch.float32 or partials.device != residual.device:
            raise ValueError("mHC partials must be float32 on the residual device")
        _require_contiguous(partials, name="mHC partials")

    if residual_out is None:
        residual_out = torch.empty(
            (tokens, MHC_MULT, hidden_size),
            dtype=residual.dtype,
            device=residual.device,
        )
    else:
        residual_out = _slice_capacity_view(
            residual_out,
            tokens=tokens,
            tail_shape=(MHC_MULT, hidden_size),
            dtype=residual.dtype,
            device=residual.device,
            name="residual_out",
        )

    if y_out is None:
        y_out = torch.empty(
            (tokens, hidden_size), dtype=residual.dtype, device=residual.device
        )
    else:
        y_out = _slice_capacity_view(
            y_out,
            tokens=tokens,
            tail_shape=(hidden_size,),
            dtype=residual.dtype,
            device=residual.device,
            name="y_out",
        )
    if post_out is None:
        post_out = torch.empty(
            (tokens, MHC_MULT), dtype=torch.float32, device=residual.device
        )
    else:
        post_out = _slice_capacity_view(
            post_out,
            tokens=tokens,
            tail_shape=(MHC_MULT,),
            dtype=torch.float32,
            device=residual.device,
            name="post_out",
        )
    if comb_out is None:
        comb_out = torch.empty(
            (tokens, MHC_MULT, MHC_MULT), dtype=torch.float32, device=residual.device
        )
    else:
        comb_out = _slice_capacity_view(
            comb_out,
            tokens=tokens,
            tail_shape=(MHC_MULT, MHC_MULT),
            dtype=torch.float32,
            device=residual.device,
            name="comb_out",
        )

    if residual_out.shape != (tokens, MHC_MULT, hidden_size):
        raise ValueError("residual_out must have shape [tokens, 4, hidden_size]")
    if residual_out.dtype != residual.dtype or residual_out.device != residual.device:
        raise ValueError("residual_out must match the residual dtype and device")
    if (
        y_out.shape != (tokens, hidden_size)
        or y_out.dtype != residual.dtype
        or y_out.device != residual.device
    ):
        raise ValueError(
            "y_out must match shape [tokens, hidden_size], residual dtype, and residual device"
        )
    if (
        post_out.shape != (tokens, MHC_MULT)
        or post_out.dtype != torch.float32
        or post_out.device != residual.device
    ):
        raise ValueError(
            "post_out must match shape [tokens, 4], dtype float32, and residual device"
        )
    if (
        comb_out.shape != (tokens, MHC_MULT, MHC_MULT)
        or comb_out.dtype != torch.float32
        or comb_out.device != residual.device
    ):
        raise ValueError(
            "comb_out must match shape [tokens, 4, 4], dtype float32, and residual device"
        )
    _require_contiguous(residual_out, name="residual_out")
    _require_contiguous(y_out, name="y_out")
    _require_contiguous(post_out, name="post_out")
    _require_contiguous(comb_out, name="comb_out")
    fp8_values, fp8_scale_mma = _validate_mxfp8_outputs(
        fp8_values,
        fp8_scale_mma,
        tokens=tokens,
        hidden_size=hidden_size,
        device=residual.device,
        min_amax=min_amax,
        lagged_mix=bool(_state.query.lagged_mix),
        forbidden_tensors=(
            residual,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            pre_mix,
            pre_out,
            partials,
            residual_out,
            y_out,
            post_out,
            comb_out,
        ),
    )
    fp8_scale_mma_flat = None if fp8_scale_mma is None else fp8_scale_mma.reshape(-1)

    if tokens == 0:
        return residual_out, post_out, comb_out, y_out

    if _state.query.lagged_mix:
        assert pre_mix is not None and pre_out is not None
        if _state.config.lagged_prepare or _state.config.backend in (
            "tf32_fused",
            "tf32_tma",
            "tf32_gram_proj",
        ):
            _validate_lagged_y_output(
                y_out,
                (residual, fn, hc_scale, hc_base, norm_weight, residual_out, partials),
            )
        partial_kwargs = dict(
            residual=residual,
            fn=fn,
            partials=partials,
            out=residual_out,
            pre_mix=pre_mix,
            y=y_out,
        )
        if _state.config.backend in ("tf32_tma", "tf32_gram_proj"):
            partial_kwargs["norm_weight"] = norm_weight
        _state.launchers["partial"](**partial_kwargs)
        _run_finalize_or_mxfp8(
            _state,
            residual=residual_out,
            partials=partials,
            scale=hc_scale,
            bias=hc_base,
            y=y_out,
            post=post_out,
            comb=comb_out,
            norm_weight=norm_weight,
            pre_mix=pre_mix,
            pre_out=pre_out,
            fp8_values=fp8_values,
            fp8_scale_mma=fp8_scale_mma_flat,
            write_bf16=write_bf16,
            min_amax=min_amax,
        )
        return residual_out, post_out, comb_out, y_out
    if (
        partials is not None
        and _supports_fused_mhc_gram(
            hidden_size=hidden_size,
            split_k=split_k,
            block_k=block_k,
            block_h=block_h,
        )
        and float(rms_eps) in MHC_SUPPORTED_RMS_EPS
        and float(hc_eps) == 1.0e-6
        and sinkhorn_iters == 20
    ):
        chunk_m = (
            _fused_l2_chunk_tokens(
                hidden_size,
                device=residual.device,
                tokens=tokens,
                k_splits=int(_state.config.projection_k_splits),
                tile_m=int(_state.config.projection_tile_m),
            )
            if _state.config.backend == "tf32_fused"
            and not _has_cross_chunk_overlap(
                (residual_out, y_out, post_out, comb_out),
                (residual,),
                (fn, hc_scale, hc_base, norm_weight, partials),
            )
            else tokens
        )
        if fp8_values is not None and chunk_m < tokens:
            chunk_m = max(128, (chunk_m // 128) * 128)
        if tokens > chunk_m:
            k_tiles = hidden_size // 128
            for st in range(0, tokens, chunk_m):
                en = min(st + chunk_m, tokens)
                chunk_partials = partials[: en - st]
                _state.launchers["partial"](
                    residual=residual[st:en],
                    fn=fn,
                    partials=chunk_partials,
                    out=residual_out[st:en],
                )
                _run_finalize_or_mxfp8(
                    _state,
                    residual=residual_out[st:en],
                    partials=chunk_partials,
                    scale=hc_scale,
                    bias=hc_base,
                    y=y_out[st:en],
                    post=post_out[st:en],
                    comb=comb_out[st:en],
                    norm_weight=norm_weight,
                    fp8_values=None if fp8_values is None else fp8_values[st:en],
                    fp8_scale_mma=None
                    if fp8_scale_mma_flat is None
                    else fp8_scale_mma_flat[
                        (st // 128) * k_tiles * 512 : ((en + 127) // 128)
                        * k_tiles
                        * 512
                    ],
                    write_bf16=write_bf16,
                    min_amax=min_amax,
                )
        else:
            _state.launchers["partial"](
                residual=residual,
                fn=fn,
                partials=partials,
                out=residual_out,
            )
            _run_finalize_or_mxfp8(
                _state,
                residual=residual_out,
                partials=partials,
                scale=hc_scale,
                bias=hc_base,
                y=y_out,
                post=post_out,
                comb=comb_out,
                norm_weight=norm_weight,
                fp8_values=fp8_values,
                fp8_scale_mma=fp8_scale_mma_flat,
                write_bf16=write_bf16,
                min_amax=min_amax,
            )
        return residual_out, post_out, comb_out, y_out

    raise ValueError(
        "b12x_mhc_pre is served only by the fused Gram kernel, which "
        "supports the decode config "
        f"(hidden_size divisible by {MHC_GRAM_BLOCK_H}, "
        f"split_k=hc_mult*hidden_size/{MHC_DEFAULT_BLOCK_K}, "
        f"block_k={MHC_DEFAULT_BLOCK_K}, block_h={MHC_DEFAULT_BLOCK_H}, "
        f"rms_eps in {MHC_SUPPORTED_RMS_EPS}, hc_eps=1e-06, "
        "sinkhorn_iters=20); got "
        f"hidden_size={hidden_size}, split_k={split_k}, block_k={block_k}, "
        f"block_h={block_h}, rms_eps={rms_eps}, hc_eps={hc_eps}, "
        f"sinkhorn_iters={sinkhorn_iters}"
    )


def _b12x_mhc_post_pre_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    residual_out: torch.Tensor | None = None,
    y_out: torch.Tensor | None = None,
    post_out: torch.Tensor | None = None,
    comb_out: torch.Tensor | None = None,
    fn_bf16: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    binding: B12XMHCBinding | None = None,
    pre_mix: torch.Tensor | None = None,
    pre_out: torch.Tensor | None = None,
    fp8_values: torch.Tensor | None = None,
    fp8_scale_mma: torch.Tensor | None = None,
    write_bf16: bool = True,
    min_amax: float = 0.0,
    _state: _MhcState,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _state.require(
        "post_pre",
        residual,
        norm_weight=norm_weight,
        fn_bf16=fn_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
    )
    split_k, block_k, block_h = (
        _state.query.split_k,
        _state.query.block_k,
        _state.query.block_h,
    )
    expected_m = _state.query.max_tokens
    partials = None
    if binding is not None:
        if binding.state is not _state:
            raise ValueError("binding and plan have different prepared states")
        extras = [
            name
            for name, value in (
                ("residual_out", residual_out),
                ("y_out", y_out),
                ("post_out", post_out),
                ("comb_out", comb_out),
            )
            if value is not None
        ]
        if extras:
            raise ValueError(
                "mHC binding owns scratch and output buffers; "
                f"do not also pass {', '.join(extras)}"
            )
        partials = binding.partials
        residual_out = binding.out
        y_out = binding.y
        post_out = binding.post_buffer
        comb_out = binding.comb_buffer
        split_k = int(binding.state.query.split_k)
        pre_out = binding.pre_out
        if (
            expected_m is not None
            and binding.expected_m is not None
            and int(expected_m) != int(binding.expected_m)
        ):
            raise ValueError(
                "expected_m does not match the mHC binding's expected_m: "
                f"{expected_m} vs {binding.expected_m}"
            )
        if expected_m is None:
            expected_m = binding.expected_m

    tokens, hidden_size, _ = _validate_post_pre_inputs(residual, fn, hc_scale, hc_base)
    expected_m = _canonicalize_mhc_expected_m(expected_m, min_tokens=tokens)
    _validate_norm_weight(norm_weight, hidden_size=hidden_size, device=residual.device)
    pre_mix, pre_out = _lagged_mix_views(
        pre_mix,
        pre_out,
        tokens=tokens,
        device=residual.device,
        outputs=(partials, residual_out, y_out, post_out, comb_out),
        inputs=(x, residual, prev_post, prev_comb, fn, hc_scale, hc_base, norm_weight),
    )
    if (pre_mix is not None) != _state.query.lagged_mix:
        raise ValueError(
            "MHC lagged coefficient presence differs from prepared invocation"
        )
    if x.dtype != residual.dtype or x.dtype != torch.bfloat16:
        raise ValueError(
            f"x and residual must both be torch.bfloat16, got {x.dtype} and {residual.dtype}"
        )
    if x.ndim != 2 or tuple(x.shape) != (tokens, hidden_size):
        raise ValueError(
            f"x must have shape {(tokens, hidden_size)}, got {tuple(x.shape)}"
        )
    if x.device != residual.device:
        raise ValueError(
            "x, residual, fn, hc_scale, and hc_base must be on the same device"
        )
    prev_post = _canonicalize_post_mix_input(
        prev_post,
        tokens=tokens,
        device=residual.device,
        name="prev_post",
    )
    if prev_comb.dtype != torch.float32 or tuple(prev_comb.shape) != (
        tokens,
        MHC_MULT,
        MHC_MULT,
    ):
        raise ValueError(
            f"prev_comb must be float32 shape {(tokens, MHC_MULT, MHC_MULT)}, "
            f"got {prev_comb.dtype} {tuple(prev_comb.shape)}"
        )
    if prev_comb.device != residual.device:
        raise ValueError("prev_comb must be on the residual device")
    _require_contiguous(x, name="x")
    _require_contiguous(prev_comb, name="prev_comb")

    split_k = int(split_k)
    block_k = int(block_k)
    block_h = int(block_h)
    sinkhorn_iters = int(sinkhorn_iters)
    if sinkhorn_iters <= 0:
        raise ValueError(f"sinkhorn_iters must be positive, got {sinkhorn_iters}")
    if split_k <= 0:
        raise ValueError(f"split_k must be positive, got {split_k}")
    if block_k <= 0:
        raise ValueError(f"block_k must be positive, got {block_k}")
    if block_h <= 0:
        raise ValueError(f"block_h must be positive, got {block_h}")

    partial_splits, partial_columns = _state.partial_shape
    if partials is None:
        # The Gram post_pre needs a partials scratch buffer (the launch boundary
        # between the partial pass and the multi-CTA finalize).
        partials = torch.empty(
            (tokens, partial_splits, partial_columns),
            dtype=torch.float32,
            device=residual.device,
        )
    # The source-tile CuTe post_pre path uses the shared scratch partials as
    # the launch boundary between post+partial reduction and y/post/comb finalize.
    if partials is not None:
        partials = _slice_capacity_view(
            partials,
            tokens=tokens,
            tail_shape=(partial_splits, partial_columns),
            dtype=torch.float32,
            device=residual.device,
            name="mHC partials",
        )
        if partials.dtype != torch.float32 or partials.device != residual.device:
            raise ValueError("mHC partials must be float32 on the residual device")
        _require_contiguous(partials, name="mHC partials")

    if residual_out is None:
        residual_out = torch.empty_like(residual)
    else:
        residual_out = _slice_capacity_view(
            residual_out,
            tokens=tokens,
            tail_shape=(MHC_MULT, hidden_size),
            dtype=residual.dtype,
            device=residual.device,
            name="residual_out",
        )
    if y_out is None:
        y_out = torch.empty(
            (tokens, hidden_size), dtype=residual.dtype, device=residual.device
        )
    else:
        y_out = _slice_capacity_view(
            y_out,
            tokens=tokens,
            tail_shape=(hidden_size,),
            dtype=residual.dtype,
            device=residual.device,
            name="y_out",
        )
    if post_out is None:
        post_out = torch.empty(
            (tokens, MHC_MULT), dtype=torch.float32, device=residual.device
        )
    else:
        post_out = _slice_capacity_view(
            post_out,
            tokens=tokens,
            tail_shape=(MHC_MULT,),
            dtype=torch.float32,
            device=residual.device,
            name="post_out",
        )
    if comb_out is None:
        comb_out = torch.empty(
            (tokens, MHC_MULT, MHC_MULT), dtype=torch.float32, device=residual.device
        )
    else:
        comb_out = _slice_capacity_view(
            comb_out,
            tokens=tokens,
            tail_shape=(MHC_MULT, MHC_MULT),
            dtype=torch.float32,
            device=residual.device,
            name="comb_out",
        )

    if (
        residual_out.shape != residual.shape
        or residual_out.dtype != residual.dtype
        or residual_out.device != residual.device
    ):
        raise ValueError("residual_out must match residual shape, dtype, and device")
    if (
        y_out.shape != (tokens, hidden_size)
        or y_out.dtype != residual.dtype
        or y_out.device != residual.device
    ):
        raise ValueError(
            "y_out must match shape [tokens, hidden_size], residual dtype, and residual device"
        )
    if (
        post_out.shape != (tokens, MHC_MULT)
        or post_out.dtype != torch.float32
        or post_out.device != residual.device
    ):
        raise ValueError(
            "post_out must match shape [tokens, 4], dtype float32, and residual device"
        )
    if (
        comb_out.shape != (tokens, MHC_MULT, MHC_MULT)
        or comb_out.dtype != torch.float32
        or comb_out.device != residual.device
    ):
        raise ValueError(
            "comb_out must match shape [tokens, 4, 4], dtype float32, and residual device"
        )
    _require_contiguous(residual_out, name="residual_out")
    _require_contiguous(y_out, name="y_out")
    _require_contiguous(post_out, name="post_out")
    _require_contiguous(comb_out, name="comb_out")
    if overlaps(residual_out, residual):
        if not is_same_row_inplace(residual_out, residual):
            raise ValueError(
                "post_pre residual_out may only alias residual with identical pointer, shape, stride, and dtype"
            )
        if not supports_inplace_post_pre(_state):
            raise ValueError(
                "in-place post_pre residual aliasing requires backend in "
                f"{sorted(_INPLACE_POST_PRE_BACKENDS)}, got {_state.config.backend!r}"
            )
    fp8_values, fp8_scale_mma = _validate_mxfp8_outputs(
        fp8_values,
        fp8_scale_mma,
        tokens=tokens,
        hidden_size=hidden_size,
        device=residual.device,
        min_amax=min_amax,
        lagged_mix=bool(_state.query.lagged_mix),
        forbidden_tensors=(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            fn_bf16,
            hc_scale,
            hc_base,
            norm_weight,
            pre_mix,
            pre_out,
            partials,
            residual_out,
            y_out,
            post_out,
            comb_out,
        ),
    )
    fp8_scale_mma_flat = None if fp8_scale_mma is None else fp8_scale_mma.reshape(-1)

    if tokens == 0:
        return residual_out, post_out, comb_out, y_out

    if _state.query.lagged_mix:
        assert pre_mix is not None and pre_out is not None
        if _state.config.lagged_prepare or _state.config.backend in (
            "tf32_fused",
            "tf32_tma",
            "tf32_gram_proj",
        ):
            _validate_lagged_y_output(
                y_out,
                (
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    fn,
                    hc_scale,
                    hc_base,
                    norm_weight,
                    residual_out,
                    partials,
                ),
            )
        partial_kwargs = dict(
            x=x,
            residual=residual,
            prev_post=prev_post,
            prev_comb=prev_comb,
            fn=fn,
            fn_bf16=fn_bf16,
            partials=partials,
            out=residual_out,
            pre_mix=pre_mix,
            y=y_out,
            norm_weight=norm_weight,
        )
        _state.launchers["partial"](**partial_kwargs)
        _run_finalize_or_mxfp8(
            _state,
            residual=residual_out,
            partials=partials,
            scale=hc_scale,
            bias=hc_base,
            y=y_out,
            post=post_out,
            comb=comb_out,
            norm_weight=norm_weight,
            pre_mix=pre_mix,
            pre_out=pre_out,
            fp8_values=fp8_values,
            fp8_scale_mma=fp8_scale_mma_flat,
            write_bf16=write_bf16,
            min_amax=min_amax,
        )
        return residual_out, post_out, comb_out, y_out
    if (
        partials is not None
        and _supports_fused_mhc_gram(
            hidden_size=hidden_size,
            split_k=split_k,
            block_k=block_k,
            block_h=block_h,
        )
        and float(rms_eps) in MHC_SUPPORTED_RMS_EPS
        and float(hc_eps) == 1.0e-6
        and sinkhorn_iters == 20
    ):
        chunk_m = (
            _fused_l2_chunk_tokens(
                hidden_size,
                device=residual.device,
                tokens=tokens,
                k_splits=int(_state.config.projection_k_splits),
                tile_m=int(_state.config.projection_tile_m),
            )
            if _state.config.backend == "tf32_fused"
            and not _has_cross_chunk_overlap(
                (residual_out, y_out, post_out, comb_out),
                (x, residual, prev_post, prev_comb),
                (fn, fn_bf16, hc_scale, hc_base, norm_weight, partials),
            )
            else tokens
        )
        if fp8_values is not None and chunk_m < tokens:
            chunk_m = max(128, (chunk_m // 128) * 128)
        if tokens > chunk_m:
            k_tiles = hidden_size // 128
            for st in range(0, tokens, chunk_m):
                en = min(st + chunk_m, tokens)
                chunk_partials = partials[: en - st]
                _state.launchers["partial"](
                    x=x[st:en],
                    residual=residual[st:en],
                    prev_post=prev_post[st:en],
                    prev_comb=prev_comb[st:en],
                    fn=fn,
                    fn_bf16=fn_bf16,
                    partials=chunk_partials,
                    out=residual_out[st:en],
                )
                _run_finalize_or_mxfp8(
                    _state,
                    residual=residual_out[st:en],
                    partials=chunk_partials,
                    scale=hc_scale,
                    bias=hc_base,
                    y=y_out[st:en],
                    post=post_out[st:en],
                    comb=comb_out[st:en],
                    norm_weight=norm_weight,
                    fp8_values=None if fp8_values is None else fp8_values[st:en],
                    fp8_scale_mma=None
                    if fp8_scale_mma_flat is None
                    else fp8_scale_mma_flat[
                        (st // 128) * k_tiles * 512 : ((en + 127) // 128)
                        * k_tiles
                        * 512
                    ],
                    write_bf16=write_bf16,
                    min_amax=min_amax,
                )
        else:
            _state.launchers["partial"](
                x=x,
                residual=residual,
                prev_post=prev_post,
                prev_comb=prev_comb,
                fn=fn,
                fn_bf16=fn_bf16,
                partials=partials,
                out=residual_out,
            )
            _run_finalize_or_mxfp8(
                _state,
                residual=residual_out,
                partials=partials,
                scale=hc_scale,
                bias=hc_base,
                y=y_out,
                post=post_out,
                comb=comb_out,
                norm_weight=norm_weight,
                fp8_values=fp8_values,
                fp8_scale_mma=fp8_scale_mma_flat,
                write_bf16=write_bf16,
                min_amax=min_amax,
            )
        return residual_out, post_out, comb_out, y_out

    raise ValueError(
        "b12x_mhc_post_pre is served only by the fused Gram kernel, which "
        "supports the decode config "
        f"(hidden_size divisible by {MHC_GRAM_BLOCK_H}, "
        f"split_k=hc_mult*hidden_size/{MHC_DEFAULT_BLOCK_K}, "
        f"block_k={MHC_DEFAULT_BLOCK_K}, block_h={MHC_DEFAULT_BLOCK_H}, "
        f"rms_eps in {MHC_SUPPORTED_RMS_EPS}, hc_eps=1e-06, "
        "sinkhorn_iters=20); got "
        f"hidden_size={hidden_size}, split_k={split_k}, block_k={block_k}, "
        f"block_h={block_h}, rms_eps={rms_eps}, hc_eps={hc_eps}, "
        f"sinkhorn_iters={sinkhorn_iters}"
    )


def _b12x_mhc_post_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    _state: _MhcState,
) -> torch.Tensor:
    _state.require("post", residual)
    tokens, hc_mult, hidden_size = residual.shape
    if hc_mult != MHC_MULT:
        raise ValueError(f"residual hc dimension must be {MHC_MULT}, got {hc_mult}")
    if x.dtype != residual.dtype or x.dtype != torch.bfloat16:
        raise ValueError(
            f"x and residual must both be torch.bfloat16, got {x.dtype} and "
            f"{residual.dtype}"
        )
    if x.ndim != 2 or tuple(x.shape) != (tokens, hidden_size):
        raise ValueError(
            f"x must have shape {(tokens, hidden_size)}, got {tuple(x.shape)}"
        )
    if x.device != residual.device:
        raise ValueError("x and residual must be on the same device")
    prev_post = _canonicalize_post_mix_input(
        prev_post,
        tokens=tokens,
        device=residual.device,
        name="prev_post",
    )
    if prev_comb.dtype != torch.float32 or tuple(prev_comb.shape) != (
        tokens,
        MHC_MULT,
        MHC_MULT,
    ):
        raise ValueError(
            f"prev_comb must be float32 shape {(tokens, MHC_MULT, MHC_MULT)}, "
            f"got {prev_comb.dtype} {tuple(prev_comb.shape)}"
        )
    if prev_comb.device != residual.device:
        raise ValueError("prev_comb must be on the residual device")
    _require_contiguous(x, name="x")
    _require_contiguous(residual, name="residual")
    _require_contiguous(prev_comb, name="prev_comb")

    if out is None:
        out = torch.empty_like(residual)

    out = _slice_capacity_view(
        out,
        tokens=tokens,
        tail_shape=(MHC_MULT, hidden_size),
        dtype=residual.dtype,
        device=residual.device,
        name="out",
    )
    if (
        out.shape != residual.shape
        or out.dtype != residual.dtype
        or out.device != residual.device
    ):
        raise ValueError("out must match residual shape, dtype, and device")
    _require_contiguous(out, name="out")

    if tokens == 0:
        return out
    if _supports_mhc_post_hidden(hidden_size):
        _state.launchers["post"](
            x=x,
            residual=residual,
            prev_post=prev_post,
            prev_comb=prev_comb,
            out=out,
        )
        return out

    raise ValueError(
        "b12x_mhc_post is served only by the post-only mHC kernel, which "
        f"supports hidden_size in {MHC_SUPPORTED_HIDDEN_SIZES}; "
        f"got hidden_size={hidden_size}"
    )


def _prepared_state(plan, *, output_mode):
    state = require_prepared(plan, "norm.mhc")
    if state.query.output_mode != output_mode:
        raise ValueError("MHC output form differs from prepared invocation")
    return state


def _functional_output_metadata(residual):
    tokens, hidden = residual.shape[0], residual.shape[-1]
    return (
        torch.empty(
            (tokens, MHC_MULT, hidden), dtype=residual.dtype, device=residual.device
        ),
        torch.empty((tokens, MHC_MULT), dtype=torch.float32, device=residual.device),
        torch.empty(
            (tokens, MHC_MULT, MHC_MULT), dtype=torch.float32, device=residual.device
        ),
        torch.empty((tokens, hidden), dtype=residual.dtype, device=residual.device),
    )


@torch.library.custom_op("b12x::mhc_pre_planned_functional", mutates_args=())
def _mhc_pre_planned_functional_op(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _b12x_mhc_pre_impl(
        residual,
        fn,
        hc_scale,
        hc_base,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        _state=_prepared_state(plan_from_handle(plan_handle), output_mode="functional"),
    )


@_mhc_pre_planned_functional_op.register_fake
def _mhc_pre_planned_functional_fake(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _functional_output_metadata(residual)


@torch.library.custom_op(
    "b12x::mhc_pre_lagged_planned_functional", mutates_args=("pre_out",)
)
def _mhc_pre_lagged_planned_functional_op(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor,
    pre_out: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _b12x_mhc_pre_impl(
        residual,
        fn,
        hc_scale,
        hc_base,
        pre_mix=pre_mix,
        pre_out=pre_out,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        _state=_prepared_state(plan_from_handle(plan_handle), output_mode="functional"),
    )


@_mhc_pre_lagged_planned_functional_op.register_fake
def _mhc_pre_lagged_planned_functional_fake(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor,
    pre_out: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _functional_output_metadata(residual)


@torch.library.custom_op("b12x::mhc_post_pre_planned_functional", mutates_args=())
def _mhc_post_pre_planned_functional_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _b12x_mhc_post_pre_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        norm_weight=norm_weight,
        fn_bf16=fn_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        _state=_prepared_state(plan_from_handle(plan_handle), output_mode="functional"),
    )


@_mhc_post_pre_planned_functional_op.register_fake
def _mhc_post_pre_planned_functional_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _functional_output_metadata(residual)


@torch.library.custom_op(
    "b12x::mhc_post_pre_lagged_planned_functional", mutates_args=("pre_out",)
)
def _mhc_post_pre_lagged_planned_functional_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    pre_mix: torch.Tensor,
    pre_out: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _b12x_mhc_post_pre_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        fn_bf16=fn_bf16,
        pre_mix=pre_mix,
        pre_out=pre_out,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        _state=_prepared_state(plan_from_handle(plan_handle), output_mode="functional"),
    )


@_mhc_post_pre_lagged_planned_functional_op.register_fake
def _mhc_post_pre_lagged_planned_functional_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    pre_mix: torch.Tensor,
    pre_out: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    plan_handle: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _functional_output_metadata(residual)


@torch.library.custom_op("b12x::mhc_post_planned_functional", mutates_args=())
def _mhc_post_planned_functional_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    plan_handle: int,
) -> torch.Tensor:
    return _b12x_mhc_post_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        _state=_prepared_state(plan_from_handle(plan_handle), output_mode="functional"),
    )


@_mhc_post_planned_functional_op.register_fake
def _mhc_post_planned_functional_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    plan_handle: int,
) -> torch.Tensor:
    return torch.empty_like(residual)


@torch.library.custom_op("b12x::mhc_collapse", mutates_args=("out",))
def _mhc_collapse_op(
    state: torch.Tensor,
    pre_mix: torch.Tensor | None,
    out: torch.Tensor,
    plan_handle: int,
) -> None:
    _run_collapse_impl(
        state,
        pre_mix,
        out=out,
        _state=_prepared_state(plan_from_handle(plan_handle), output_mode="provided"),
    )


@_mhc_collapse_op.register_fake
def _mhc_collapse_fake(
    state: torch.Tensor,
    pre_mix: torch.Tensor | None,
    out: torch.Tensor,
    plan_handle: int,
) -> None:
    del state, pre_mix, out, plan_handle


def _plan_from_binding(plan, binding):
    if binding is not None:
        if plan is not None:
            raise ValueError("pass a plan or a binding, not both")
        plan = binding.plan
    if plan is None:
        raise TypeError("MHC requires a prepared Plan or a prepared binding")
    return plan


def b12x_mhc_pre(
    residual,
    fn,
    hc_scale,
    hc_base,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    plan: Plan | None = None,
    residual_out=None,
    y_out=None,
    post_out=None,
    comb_out=None,
    pre_mix=None,
    pre_out=None,
    norm_weight=None,
    norm_eps=0.0,
    binding: B12XMHCBinding | None = None,
):
    from . import _ops

    plan = _plan_from_binding(plan, binding)
    if _ops.complete(binding, pre_mix):
        return _ops.run(
            binding,
            (residual, fn, hc_scale, hc_base),
            operation="pre",
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            pre_mix=pre_mix,
            pre_out=pre_out,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            residual_out=residual_out,
            y_out=y_out,
            post_out=post_out,
            comb_out=comb_out,
        )
    functional = binding is None and all(
        value is None for value in (residual_out, y_out, post_out, comb_out)
    )
    if functional and (pre_mix is None) != (pre_out is None):
        raise ValueError("pre_mix and caller-owned pre_out must be supplied together")
    if functional and pre_mix is not None:
        return torch.ops.b12x.mhc_pre_lagged_planned_functional(
            residual,
            fn,
            hc_scale,
            hc_base,
            pre_mix,
            pre_out,
            norm_weight,
            float(rms_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            float(norm_eps),
            plan.handle,
        )
    if functional:
        return torch.ops.b12x.mhc_pre_planned_functional(
            residual,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            float(rms_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            float(norm_eps),
            plan.handle,
        )
    if torch.compiler.is_compiling():
        raise RuntimeError("caller-owned MHC buffers are not supported inside Dynamo")
    return _b12x_mhc_pre_impl(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        pre_mix=pre_mix,
        pre_out=pre_out,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        residual_out=residual_out,
        y_out=y_out,
        post_out=post_out,
        comb_out=comb_out,
        binding=binding,
        _state=_prepared_state(plan, output_mode="provided"),
    )


def b12x_mhc_post_pre(
    x,
    residual,
    prev_post,
    prev_comb,
    fn,
    hc_scale,
    hc_base,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    plan: Plan | None = None,
    residual_out=None,
    y_out=None,
    post_out=None,
    comb_out=None,
    pre_mix=None,
    pre_out=None,
    fn_bf16=None,
    norm_weight=None,
    norm_eps=0.0,
    binding: B12XMHCBinding | None = None,
):
    from . import _ops

    plan = _plan_from_binding(plan, binding)
    if _ops.complete(binding, pre_mix):
        return _ops.run(
            binding,
            (x, residual, prev_post, prev_comb, fn, hc_scale, hc_base),
            operation="post_pre",
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            pre_mix=pre_mix,
            pre_out=pre_out,
            fn_bf16=fn_bf16,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            residual_out=residual_out,
            y_out=y_out,
            post_out=post_out,
            comb_out=comb_out,
        )
    functional = binding is None and all(
        value is None for value in (residual_out, y_out, post_out, comb_out)
    )
    if functional and (pre_mix is None) != (pre_out is None):
        raise ValueError("pre_mix and caller-owned pre_out must be supplied together")
    if functional and pre_mix is not None:
        return torch.ops.b12x.mhc_post_pre_lagged_planned_functional(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            hc_scale,
            hc_base,
            fn_bf16,
            pre_mix,
            pre_out,
            norm_weight,
            float(rms_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            float(norm_eps),
            plan.handle,
        )
    if functional:
        return torch.ops.b12x.mhc_post_pre_planned_functional(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            hc_scale,
            hc_base,
            fn_bf16,
            norm_weight,
            float(rms_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            float(norm_eps),
            plan.handle,
        )
    if torch.compiler.is_compiling():
        raise RuntimeError("caller-owned MHC buffers are not supported inside Dynamo")
    return _b12x_mhc_post_pre_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        residual_out=residual_out,
        y_out=y_out,
        post_out=post_out,
        comb_out=comb_out,
        pre_mix=pre_mix,
        pre_out=pre_out,
        fn_bf16=fn_bf16,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        binding=binding,
        _state=_prepared_state(plan, output_mode="provided"),
    )


def b12x_mhc_post(x, residual, prev_post, prev_comb, *, plan: Plan, out=None):
    if out is None:
        return torch.ops.b12x.mhc_post_planned_functional(
            x, residual, prev_post, prev_comb, plan.handle
        )
    from . import _ops

    _ops.post(x, residual, prev_post, prev_comb, out, plan.handle)
    return out if out.shape[0] == residual.shape[0] else out[: residual.shape[0]]


def run_collapse(state, pre_mix, *, out, plan: Plan):
    torch.ops.b12x.mhc_collapse(state, pre_mix, out, plan.handle)
    return out


__all__ = [
    "B12XMHCBinding",
    "B12XMHCScratchCaps",
    "MHC_DEFAULT_BLOCK_H",
    "MHC_DEFAULT_BLOCK_K",
    "MHC_DEFAULT_SPLIT_K",
    "MHC_GRAM_BLOCK_H",
    "MHC_MULT",
    "MHC_MIXES",
    "MHC_PARTIALS",
    "MHC_SOURCE_TILE_H",
    "MHC_SUPPORTED_HIDDEN_SIZES",
    "b12x_mhc_post",
    "b12x_mhc_pre",
    "b12x_mhc_post_pre",
    "run_collapse",
    "supports_fused_finalize_mxfp8",
    "supports_inplace_post_pre",
]

# Register all mHC custom_ops in _ops at import time so Inductor compile workers
# always observe every b12x::mhc_* schema without lazy import races.
from . import _ops as _mhc_ops  # noqa: E402, F401
