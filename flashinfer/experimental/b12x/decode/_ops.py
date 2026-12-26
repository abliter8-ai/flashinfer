"""Thin torch/runtime dispatch helpers for ``b12x.decode`` (zero global mutable state)."""

from __future__ import annotations

import contextlib
import functools

import torch

from b12x.preparation.types import Plan, require_prepared

from ._preparation import PreparedDecodeState
from ._tile_ar import (
    commit_decode_channel_eager_slots,
    encode_slot_mode,
    peek_decode_channel_sentinel_params,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
    validate_raw_dual_stage_ipc_pair,
    validate_tile_ar_bank_policy,
    validate_tile_ar_ipc_params,
)
from ._trellismx_layer import init_trellismx_decode_scratch
from ._w4a8_layer import configure_l2_persistence, init_w4a8_decode_scratch

_REQUIRED_RAW_IPC_KEYS = (
    "peer_table_address",
    "signal_table_address",
    "shard_packs",
    "region_packs",
)
# cudaStream_t 0 (null) and 1 (cudaStreamLegacy) map to torch.cuda.default_stream,
# never ExternalStream(0). Handle 2 (cudaStreamPerThread) is rejected.
_DEFAULT_STREAM_HANDLES = frozenset({0, 1})
_PER_THREAD_STREAM_HANDLE = 2


def _normalize_device(dev: torch.device | str | int) -> torch.device:
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None and torch.cuda.is_initialized():
        return torch.device("cuda", torch.cuda.current_device())
    return d


def _validate_channel_identity(
    state: PreparedDecodeState,
    channel,
    resid_device: torch.device | None = None,
) -> None:
    """Validate that a supplied PCIe Lamport channel matches the prepared plan rank/topology/device."""
    ch_ws = getattr(channel, "world_size", None)
    ch_rank = getattr(channel, "rank", None)
    ch_dev = getattr(channel, "device", None)
    if ch_ws is None or int(ch_ws) != int(state.query.world_size):
        raise ValueError(
            f"channel world_size={ch_ws!r} does not match prepared decode plan "
            f"world_size={state.query.world_size}"
        )
    if ch_rank is None or int(ch_rank) != int(state.query.rank):
        raise ValueError(
            f"channel rank={ch_rank!r} does not match prepared decode plan "
            f"rank={state.query.rank}"
        )
    if ch_dev is None:
        raise ValueError("channel is missing required device attribute")
    if resid_device is not None and _normalize_device(ch_dev) != _normalize_device(
        resid_device
    ):
        raise ValueError(
            f"channel device={ch_dev!r} does not match resid_in device={resid_device!r}"
        )


def _validate_ipc_bank_policy(
    state: PreparedDecodeState,
    *,
    num_banks: int,
    bank_stride: int,
    effective_bank_stride: int,
    dev_slot: bool,
    dual_ar: bool,
    shard_packs: int,
    label: str = "decode",
) -> int:
    """Enforce compiled-vs-runtime bank count, eager dual-AR separation, and PDL bank checks."""
    compiled_num_banks = int(state.runner.kernel.num_banks)
    if state.post_runner is not None:
        post_num_banks = int(state.post_runner.kernel.num_banks)
        if post_num_banks != compiled_num_banks:
            raise ValueError(
                f"compiled TrellisMX pre/post num_banks mismatch: {compiled_num_banks} vs {post_num_banks}"
            )
    return validate_tile_ar_bank_policy(
        label=label,
        world_size=state.query.world_size,
        compiled_num_banks=compiled_num_banks,
        bank_stride_packs=effective_bank_stride,
        slot_mode=(1 if dev_slot else 0),
        dual_ar=dual_ar,
        use_pdl=state.config.use_pdl,
        runtime_num_banks=num_banks,
        runtime_bank_stride=bank_stride,
        shard_packs=shard_packs,
        transport=state.config.transport,
    )


def _validate_raw_ipc_kwargs(
    state: PreparedDecodeState,
    kwargs: dict[str, object],
    *,
    dual_ar: bool,
    default_slot_mode: int,
    label: str,
) -> tuple[str, int, int, int, int, int, int, int]:
    """Validate raw multi-GPU IPC descriptor pointers, capacity, bank policy, and slot_mode."""
    missing = [k for k in _REQUIRED_RAW_IPC_KEYS if int(kwargs.get(k, 0) or 0) <= 0]
    if missing:
        raise ValueError(
            f"{label} with world_size > 1 requires a matching channel or complete positive "
            f"raw IPC arguments; missing/non-positive: {', '.join(missing)}"
        )
    peer_tbl = int(kwargs["peer_table_address"])
    sig_tbl = int(kwargs["signal_table_address"])
    shard_packs = int(kwargs["shard_packs"])
    region_packs = int(kwargs["region_packs"])
    bank_stride_packs = int(kwargs.get("bank_stride_packs", 0) or 0)
    ag_off_packs = int(kwargs.get("ag_off_packs", 0) or 0)
    raw_slot_mode = kwargs.get("slot_mode")
    if raw_slot_mode is not None:
        if (
            isinstance(raw_slot_mode, bool)
            or not isinstance(raw_slot_mode, int)
            or raw_slot_mode not in (0, 1, 2)
        ):
            raise ValueError(
                f"{label} received invalid slot_mode={raw_slot_mode!r}; expected 0, 1, or 2"
            )
        eff_slot_mode = int(raw_slot_mode)
    else:
        eff_slot_mode = int(default_slot_mode)
    dev_slot = eff_slot_mode != 0

    ar_kind = "mlp" if state.query.backend == "w4a8_ffn" else "attn"
    transport, num_banks, bank_stride, _ = _cached_tile_ar_geometry(
        state.query.world_size,
        state.query.max_tokens,
        state.query.hidden_size,
        shard_packs,
        state.query.wire_mode,
        state.config.transport,
        ar_kind,
    )
    compiled_num_banks = _validate_ipc_bank_policy(
        state,
        num_banks=num_banks,
        bank_stride=bank_stride,
        effective_bank_stride=bank_stride_packs,
        dev_slot=dev_slot,
        dual_ar=dual_ar,
        shard_packs=shard_packs,
        label=label,
    )
    validate_tile_ar_ipc_params(
        label=label,
        world_size=state.query.world_size,
        tokens=state.query.max_tokens,
        hidden_size=state.query.hidden_size,
        two_shot=(transport == "rsag"),
        num_banks=compiled_num_banks,
        peer_table_address=peer_tbl,
        signal_table_address=sig_tbl,
        shard_packs=shard_packs,
        region_packs=region_packs,
        bank_stride_packs=bank_stride_packs,
        ag_off_packs=ag_off_packs,
        slot_mode=eff_slot_mode,
        dual_ar=dual_ar,
        use_pdl=state.config.use_pdl,
    )
    return (
        transport,
        compiled_num_banks,
        peer_tbl,
        sig_tbl,
        shard_packs,
        region_packs,
        bank_stride_packs,
        eff_slot_mode,
    )


def _normalize_stream(stream, device: torch.device) -> tuple[object | None, int | None]:
    """Resolve ``stream`` to ``(stream_obj, handle)``, mapping 0/1 to ``default_stream``."""
    target_dev = _normalize_device(device)
    if stream is None:
        if target_dev.type == "cuda" and torch.cuda.is_initialized():
            cur = torch.cuda.current_stream(target_dev)
            return cur, int(cur.cuda_stream)
        return None, None
    if isinstance(stream, bool):
        raise TypeError(f"unsupported CUDA stream specification: {stream!r}")
    if isinstance(stream, torch.cuda.Stream):
        if target_dev.type == "cuda" and _normalize_device(stream.device) != target_dev:
            raise ValueError(
                f"CUDA stream device={stream.device!r} does not match tensor device={device!r}"
            )
        handle = int(stream.cuda_stream)
        if handle == _PER_THREAD_STREAM_HANDLE:
            raise ValueError(
                "cudaStreamPerThread (CUstream(2)) cannot be represented safely by torch stream interop"
            )
        return stream, handle
    if hasattr(stream, "cuda_stream"):
        stream_dev = getattr(stream, "device", None)
        if (
            stream_dev is not None
            and target_dev.type == "cuda"
            and _normalize_device(stream_dev) != target_dev
        ):
            raise ValueError(
                f"CUDA stream device={stream_dev!r} does not match tensor device={device!r}"
            )
        handle = int(stream.cuda_stream)
    elif isinstance(stream, int):
        handle = int(stream)
    else:
        raise TypeError(f"unsupported CUDA stream specification: {stream!r}")
    if handle < 0:
        raise ValueError(f"CUDA stream handle must be non-negative, got {handle}")
    if handle == _PER_THREAD_STREAM_HANDLE:
        raise ValueError(
            "cudaStreamPerThread (CUstream(2)) cannot be represented safely by torch stream interop; "
            "pass a concrete torch.cuda.Stream or its cuda_stream handle instead"
        )
    if target_dev.type == "cuda" and torch.cuda.is_available():
        default = torch.cuda.default_stream(target_dev)
        default_h = int(default.cuda_stream)
        if handle in _DEFAULT_STREAM_HANDLES or handle == default_h:
            return default, default_h
        current = torch.cuda.current_stream(target_dev)
        current_h = int(current.cuda_stream)
        if handle == current_h:
            return current, current_h
        return torch.cuda.ExternalStream(handle, device=target_dev), handle
    norm_h = 0 if handle in _DEFAULT_STREAM_HANDLES else handle
    return norm_h, norm_h


@contextlib.contextmanager
def _enter_stream_context(stream, device: torch.device):
    target_dev = _normalize_device(device)
    if target_dev.type != "cuda":
        yield
        return
    if not torch.cuda.is_initialized() and not (
        stream is not None and torch.cuda.is_available()
    ):
        yield
        return
    target_stream = stream
    if target_stream is None:
        target_stream, _ = _normalize_stream(None, target_dev)
    elif isinstance(target_stream, int):
        target_stream, _ = _normalize_stream(target_stream, target_dev)
    with torch.cuda.device(target_dev):
        if target_stream is not None and not isinstance(target_stream, int):
            with torch.cuda.stream(target_stream):
                yield
        else:
            yield


def _resolve_single_stream(
    device: torch.device,
    *,
    explicit_stream=None,
    pre_stream=None,
    post_stream=None,
    label: str,
):
    """Resolve one execution stream across all TrellisMX stages, rejecting conflicts before launch."""
    provided = [s for s in (explicit_stream, pre_stream, post_stream) if s is not None]
    if not provided:
        cur_stream, _ = _normalize_stream(None, device)
        return cur_stream
    # When explicit_stream is None, pre_stream and post_stream must agree with each other
    # (and an omitted peer defaults to the current stream).
    if explicit_stream is not None:
        ref_stream, ref_h = _normalize_stream(explicit_stream, device)
        for stage_name, cand in (("pre", pre_stream), ("post", post_stream)):
            if cand is not None:
                _, cand_h = _normalize_stream(cand, device)
                if cand_h != ref_h:
                    raise ValueError(
                        f"{label} received conflicting {stage_name}_kwargs stream "
                        f"({cand!r}) vs explicit stream ({explicit_stream!r})"
                    )
        return ref_stream

    # explicit_stream is None: if only one of pre/post passed a stream, compare against current stream.
    _, cur_h = _normalize_stream(None, device)
    pre_obj, pre_h = _normalize_stream(pre_stream, device)
    post_obj, post_h = _normalize_stream(post_stream, device)
    if pre_stream is not None and post_stream is not None:
        if pre_h != post_h:
            raise ValueError(
                f"{label} received conflicting streams in pre_kwargs ({pre_stream!r}) "
                f"and post_kwargs ({post_stream!r})"
            )
        return pre_obj
    only_name, only_raw, only_obj, only_h = (
        ("pre_kwargs", pre_stream, pre_obj, pre_h)
        if pre_stream is not None
        else ("post_kwargs", post_stream, post_obj, post_h)
    )
    if cur_h is None or only_h != cur_h:
        raise ValueError(
            f"{label} received stream={only_raw!r} only in {only_name}; pass stream=... "
            "to run_trellismx_decode_layer or pass the same stream to both pre_kwargs and post_kwargs"
        )
    return only_obj


@functools.lru_cache(maxsize=128)
def _cached_tile_ar_geometry(
    world_size: int,
    max_tokens: int,
    hidden_size: int,
    shard_packs: int,
    wire_mode: str,
    config_transport: str,
    kind: str = "attn",
) -> tuple[str, int, int, int]:
    """Pure functional cache for static tile-AR transport & Lamport bank geometry."""
    transport, _ = resolve_tile_ar_transport(
        max_tokens,
        world_size,
        wire_mode=wire_mode,
        transport_override=(None if config_transport == "bypass" else config_transport),
        kind=kind,
    )
    num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
        max_tokens,
        hidden_size,
        shard_packs,
        two_shot=(transport == "rsag"),
    )
    return transport, num_banks, bank_stride, ag_off


def _peek_sentinel_params(
    channel,
    *,
    capturing: bool | None = None,
    slot_offset: int = 0,
) -> tuple[int, int, int, int, bool, int]:
    """Read channel sentinel params without mutating ``state.eager_slot``."""
    return peek_decode_channel_sentinel_params(
        channel, capturing=capturing, slot_offset=slot_offset
    )


def _resolve_channel_ipc_kwargs(
    state: PreparedDecodeState,
    channel,
    *,
    dual_ar: bool,
    capturing: bool | None = None,
    slot_offset: int = 0,
    resid_device: torch.device | None = None,
    validate_identity: bool = True,
) -> tuple[dict[str, int], bool]:
    """Resolve live Lamport sentinel & bank geometry kwargs for one persistent launch.

    Pure read-only resolver (does not advance ``state.eager_slot``). Returns
    ``(ipc_kwargs, device_slot_selection)`` and validates topology, device, and
    bank separation so eager dual-AR launches and multi-bank PDL launches never
    silently alias buffers or dereference zero peer entries.
    """
    if validate_identity:
        _validate_channel_identity(state, channel, resid_device=resid_device)
    peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
        _peek_sentinel_params(channel, capturing=capturing, slot_offset=slot_offset)
    )
    ar_kind = "mlp" if state.query.backend == "w4a8_ffn" else "attn"
    transport, num_banks, bank_stride, ag_off = _cached_tile_ar_geometry(
        state.query.world_size,
        state.query.max_tokens,
        state.query.hidden_size,
        shard_packs,
        state.query.wire_mode,
        state.config.transport,
        ar_kind,
    )
    compiled_num_banks = _validate_ipc_bank_policy(
        state,
        num_banks=num_banks,
        bank_stride=bank_stride,
        effective_bank_stride=bank_stride,
        dev_slot=dev_slot,
        dual_ar=dual_ar,
        shard_packs=shard_packs,
        label="_resolve_channel_ipc_kwargs",
    )
    slot_mode = encode_slot_mode(dev_slot, slot_bias)
    validate_tile_ar_ipc_params(
        label="_resolve_channel_ipc_kwargs",
        world_size=state.query.world_size,
        tokens=state.query.max_tokens,
        hidden_size=state.query.hidden_size,
        two_shot=(transport == "rsag"),
        num_banks=compiled_num_banks,
        peer_table_address=peer_tbl,
        signal_table_address=sig_tbl,
        shard_packs=shard_packs,
        region_packs=region_packs,
        bank_stride_packs=bank_stride,
        ag_off_packs=ag_off,
        slot_mode=slot_mode,
        dual_ar=dual_ar,
        use_pdl=state.config.use_pdl,
    )
    ipc_kwargs = {
        "peer_table_address": peer_tbl,
        "signal_table_address": sig_tbl,
        "shard_packs": shard_packs,
        "region_packs": region_packs,
        "bank_stride_packs": bank_stride,
        "ag_off_packs": ag_off,
        "slot_mode": slot_mode,
    }
    return ipc_kwargs, dev_slot


def _merge_validated_ipc_kwargs(
    target: dict[str, object],
    ipc_kwargs: dict[str, int],
    *,
    label: str,
) -> dict[str, object]:
    """Reject caller-supplied IPC kwargs that conflict with validated channel parameters."""
    merged = dict(target)
    for key, value in ipc_kwargs.items():
        if key in merged and merged[key] != value:
            raise ValueError(
                f"{label} received caller IPC override {key}={merged[key]!r} "
                f"conflicting with validated channel value {value!r}"
            )
        merged[key] = value
    return merged


def _channel_is_capturing(channel) -> bool:
    """Query stream capture state once per host dispatch."""
    from b12x.comm.pcie.pcie_oneshot import _is_current_stream_capturing

    return bool(_is_current_stream_capturing(channel.device))


def run_w4a8_decode_layer(
    plan: Plan,
    *,
    scratch: torch.Tensor,
    resid_in: torch.Tensor,
    channel=None,
    **kwargs,
) -> None:
    """Execute a prepared ``Plan`` for ``W4A8DecodeLayerKernel`` or ``W4A8DecodeFfnKernel``."""
    state: PreparedDecodeState = require_prepared(
        plan, "moe.decode", device=resid_in.device
    )
    if state.query.backend not in ("w4a8", "w4a8_ffn"):
        raise ValueError(
            f"run_w4a8_decode_layer requires backend 'w4a8' or 'w4a8_ffn', got {state.query.backend!r}"
        )
    m = int(resid_in.shape[0])
    if m == 0:
        return
    if channel is not None:
        _validate_channel_identity(state, channel, resid_device=resid_in.device)
    use_channel = channel is not None and state.query.world_size > 1
    dual_ar = state.query.backend == "w4a8"
    resolved_stream, _ = _normalize_stream(kwargs.get("stream"), resid_in.device)
    with _enter_stream_context(resolved_stream, resid_in.device):
        is_capturing = _channel_is_capturing(channel) if use_channel else False
        if use_channel:
            ipc_kwargs, _ = _resolve_channel_ipc_kwargs(
                state,
                channel,
                dual_ar=dual_ar,
                capturing=is_capturing,
                slot_offset=0,
                resid_device=resid_in.device,
                validate_identity=False,
            )
            kwargs = _merge_validated_ipc_kwargs(
                kwargs, ipc_kwargs, label="run_w4a8_decode_layer"
            )
        elif state.query.world_size > 1:
            inv = getattr(plan, "invocation", None) or {}
            default_dev_slot = bool(inv.get("device_slot_selection", True))
            default_slot_mode = encode_slot_mode(
                default_dev_slot, int(inv.get("slot_bias", 0))
            )
            _validate_raw_ipc_kwargs(
                state,
                kwargs,
                dual_ar=dual_ar,
                default_slot_mode=default_slot_mode,
                label="run_w4a8_decode_layer",
            )
        if resolved_stream is not None:
            kwargs = dict(kwargs)
            kwargs["stream"] = resolved_stream
        state.runner(resid_in=resid_in, scratch=scratch, **kwargs)
        if use_channel:
            commit_decode_channel_eager_slots(channel, capturing=is_capturing, count=1)


def run_trellismx_decode_layer(
    plan: Plan,
    *,
    p8_moe,
    p8_scratch: torch.Tensor,
    scratch: torch.Tensor,
    resid_in: torch.Tensor,
    resid_out: torch.Tensor,
    channel=None,
    p8_config=None,
    stream=None,
    pre_kwargs: dict[str, object],
    post_kwargs: dict[str, object],
) -> None:
    """Execute a prepared 3-stage PDL TrellisMX P8 persistent decode layer."""
    state: PreparedDecodeState = require_prepared(
        plan, "moe.decode", device=resid_in.device
    )
    if state.query.backend != "trellismx_p8" or state.post_runner is None:
        raise ValueError(
            "run_trellismx_decode_layer requires a prepared 'trellismx_p8' plan"
        )
    m = int(resid_in.shape[0])
    if m == 0:
        return
    if channel is not None:
        _validate_channel_identity(state, channel, resid_device=resid_in.device)
    if m > state.runner.kernel.max_tokens or m > state.post_runner.kernel.max_tokens:
        max_cap = min(
            state.runner.kernel.max_tokens, state.post_runner.kernel.max_tokens
        )
        raise ValueError(
            f"TrellisMX decode rows {m} exceeds compiled max_tokens {max_cap}"
        )
    scratch_bytes = scratch.numel() * scratch.element_size()
    req_bytes = max(
        state.runner.layout.total_bytes, state.post_runner.layout.total_bytes
    )
    if scratch_bytes < req_bytes:
        raise ValueError(
            f"TrellisMX decode scratch buffer too small: {scratch_bytes} B < "
            f"required {req_bytes} B"
        )
    resolved_stream = _resolve_single_stream(
        resid_in.device,
        explicit_stream=stream,
        pre_stream=pre_kwargs.get("stream"),
        post_stream=post_kwargs.get("stream"),
        label="run_trellismx_decode_layer",
    )

    use_channel = channel is not None and state.query.world_size > 1
    with _enter_stream_context(resolved_stream, resid_in.device):
        is_capturing = _channel_is_capturing(channel) if use_channel else False
        if use_channel:
            pre_ipc, dev_slot = _resolve_channel_ipc_kwargs(
                state,
                channel,
                dual_ar=False,
                capturing=is_capturing,
                slot_offset=0,
                resid_device=resid_in.device,
                validate_identity=False,
            )
            # In eager mode (device_slot_selection=False), Stage 1 (Attn-AR) and Stage 3 (MLP-AR)
            # each consume one Lamport epoch/slot, so peek Stage 3 at slot_offset=1 without
            # mutating state.eager_slot until each stage actually launches.
            if dev_slot:
                post_ipc = pre_ipc
            else:
                post_ipc, _ = _resolve_channel_ipc_kwargs(
                    state,
                    channel,
                    dual_ar=False,
                    capturing=is_capturing,
                    slot_offset=1,
                    resid_device=resid_in.device,
                    validate_identity=False,
                )
            eff_pre_kwargs = _merge_validated_ipc_kwargs(
                pre_kwargs, pre_ipc, label="run_trellismx_decode_layer(pre)"
            )
            eff_post_kwargs = _merge_validated_ipc_kwargs(
                post_kwargs, post_ipc, label="run_trellismx_decode_layer(post)"
            )
        else:
            eff_pre_kwargs = dict(pre_kwargs)
            eff_post_kwargs = dict(post_kwargs)
            if state.query.world_size > 1:
                inv = getattr(plan, "invocation", None) or {}
                default_dev_slot = bool(inv.get("device_slot_selection", True))
                default_slot_mode = encode_slot_mode(
                    default_dev_slot, int(inv.get("slot_bias", 0))
                )
                (
                    pre_transport,
                    compiled_num_banks,
                    pre_peer,
                    pre_sig,
                    pre_shard,
                    pre_region,
                    pre_bank_stride,
                    pre_slot_mode,
                ) = _validate_raw_ipc_kwargs(
                    state,
                    eff_pre_kwargs,
                    dual_ar=False,
                    default_slot_mode=default_slot_mode,
                    label="run_trellismx_decode_layer(pre)",
                )
                (
                    post_transport,
                    _,
                    post_peer,
                    post_sig,
                    post_shard,
                    post_region,
                    post_bank_stride,
                    post_slot_mode,
                ) = _validate_raw_ipc_kwargs(
                    state,
                    eff_post_kwargs,
                    dual_ar=False,
                    default_slot_mode=default_slot_mode,
                    label="run_trellismx_decode_layer(post)",
                )
                validate_raw_dual_stage_ipc_pair(
                    label="run_trellismx_decode_layer",
                    world_size=state.query.world_size,
                    tokens=state.query.max_tokens,
                    hidden_size=state.query.hidden_size,
                    compiled_num_banks=compiled_num_banks,
                    pre_two_shot=(pre_transport == "rsag"),
                    post_two_shot=(post_transport == "rsag"),
                    pre_peer=pre_peer,
                    pre_sig=pre_sig,
                    pre_shard=pre_shard,
                    pre_region=pre_region,
                    pre_bank_stride=pre_bank_stride,
                    pre_slot_mode=pre_slot_mode,
                    post_peer=post_peer,
                    post_sig=post_sig,
                    post_shard=post_shard,
                    post_region=post_region,
                    post_bank_stride=post_bank_stride,
                    post_slot_mode=post_slot_mode,
                )

        if resolved_stream is not None:
            eff_pre_kwargs["stream"] = resolved_stream
            eff_post_kwargs["stream"] = resolved_stream

        views = p8_moe.scratch_views(m, p8_scratch, config=p8_config)
        if not bool(views.get("supports_prepacked_input", False)):
            raise ValueError(
                "P8NativeTPMoE arm does not support prepacked_input for TrellisMX persistent decode"
            )
        live_input_mode = str(views["p8_input_mode"])
        compiled_input_mode = str(state.runner.kernel.p8_input_mode)
        if live_input_mode != compiled_input_mode:
            raise ValueError(
                f"compiled TrellisMX pre kernel p8_input_mode={compiled_input_mode!r} "
                f"does not match live P8NativeTPMoE arm p8_input_mode={live_input_mode!r}"
            )
        live_rp2 = int(views["rp2_stride"])
        compiled_rp2 = int(state.runner.kernel.rp2_stride)
        if live_rp2 != compiled_rp2:
            raise ValueError(
                f"compiled TrellisMX pre kernel rp2_stride={compiled_rp2} "
                f"does not match live P8NativeTPMoE arm rp2_stride={live_rp2}"
            )
        live_fp16_route = bool(views["fp16_route_output"])
        compiled_fp16_route = bool(state.post_runner.kernel.fp16_route_output)
        if live_fp16_route != compiled_fp16_route:
            raise ValueError(
                f"compiled TrellisMX post kernel fp16_route_output={compiled_fp16_route} "
                f"does not match live P8NativeTPMoE arm fp16_route_output={live_fp16_route}"
            )

        # Stage 1 (PDL): WO + Attn-AR + Post-Attn mHC + Router + Shared FC1 + P8 Input Boundary.
        topk_weights, topk_ids = state.runner(
            resid_in=resid_in,
            gate_up_suh=views["gate_up_suh"],
            p8_packed_a=views["packed_a"],
            p8_scale_flat=views["scale_flat"],
            scratch=scratch,
            **eff_pre_kwargs,
        )
        if use_channel:
            commit_decode_channel_eager_slots(channel, capturing=is_capturing, count=1)
        # Stage 2 (PDL): P8NativeTPMoE routed FC1 + FC2 (prepacked_input=True, mode_flags=6).
        route_output, route_is_fp16 = p8_moe.run_routed_fc1_fc2(
            topk_weights,
            topk_ids,
            scratch=p8_scratch,
            config=p8_config,
            prepacked_input=True,
        )
        if bool(route_is_fp16) != compiled_fp16_route:
            raise ValueError(
                f"P8NativeTPMoE.run_routed_fc1_fc2 returned fp16_route_output={bool(route_is_fp16)}, "
                f"expected compiled fp16_route_output={compiled_fp16_route}"
            )
        # Stage 3 (PDL): P8CoupledTopKSum + outer_h512 + Shared Down + ffn.fn + MLP-AR + Epilogue.
        state.post_runner(
            route_output=route_output,
            down_svh=views["down_svh"],
            resid_out=resid_out,
            scratch=scratch,
            rows=m,
            **eff_post_kwargs,
        )
        if use_channel:
            commit_decode_channel_eager_slots(channel, capturing=is_capturing, count=1)


__all__ = [
    "configure_l2_persistence",
    "init_trellismx_decode_scratch",
    "init_w4a8_decode_scratch",
    "run_trellismx_decode_layer",
    "run_w4a8_decode_layer",
]
