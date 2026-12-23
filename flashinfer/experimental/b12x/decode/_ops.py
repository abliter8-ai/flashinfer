"""Thin torch/runtime dispatch helpers for ``b12x.decode`` (zero global mutable state)."""

from __future__ import annotations

import contextlib
import functools

import torch

from b12x.preparation.types import Plan, require_prepared

from ._preparation import PreparedDecodeState
from ._tile_ar import (
    LAMPORT_NUM_BANKS,
    commit_decode_channel_eager_slots,
    encode_slot_mode,
    peek_decode_channel_sentinel_params,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
)
from ._trellismx_layer import init_trellismx_decode_scratch
from ._w4a8_layer import configure_l2_persistence, init_w4a8_decode_scratch

_REQUIRED_RAW_IPC_KEYS = (
    "peer_table_address",
    "signal_table_address",
    "shard_packs",
    "region_packs",
)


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


def _validate_raw_ipc_kwargs(kwargs: dict[str, object], *, label: str) -> None:
    """Require a complete non-zero raw IPC descriptor when multi-GPU dispatch omits channel."""
    missing = [k for k in _REQUIRED_RAW_IPC_KEYS if int(kwargs.get(k, 0) or 0) <= 0]
    if missing:
        raise ValueError(
            f"{label} with world_size > 1 requires a matching channel or complete positive "
            f"raw IPC arguments; missing/non-positive: {', '.join(missing)}"
        )


def _stream_handle(stream, device: torch.device) -> int | None:
    if stream is None:
        if device.type == "cuda" and torch.cuda.is_initialized():
            return int(torch.cuda.current_stream(device).cuda_stream)
        return None
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    if isinstance(stream, int):
        return int(stream)
    raise TypeError(f"unsupported CUDA stream specification: {stream!r}")


def _enter_stream_context(stream, device: torch.device):
    if stream is None or device.type != "cuda":
        return contextlib.nullcontext()
    if isinstance(stream, torch.cuda.Stream):
        return torch.cuda.stream(stream)
    if hasattr(stream, "cuda_stream"):
        return torch.cuda.stream(
            torch.cuda.ExternalStream(int(stream.cuda_stream), device=device)
        )
    if isinstance(stream, int):
        return torch.cuda.stream(torch.cuda.ExternalStream(int(stream), device=device))
    raise TypeError(f"unsupported CUDA stream specification: {stream!r}")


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
        return None
    # When explicit_stream is None, pre_stream and post_stream must agree with each other
    # (and an omitted peer defaults to the current stream).
    if explicit_stream is not None:
        ref_stream = explicit_stream
        ref_h = _stream_handle(ref_stream, device)
        for stage_name, cand in (("pre", pre_stream), ("post", post_stream)):
            if cand is not None:
                cand_h = _stream_handle(cand, device)
                if cand_h != ref_h:
                    raise ValueError(
                        f"{label} received conflicting {stage_name}_kwargs stream "
                        f"({cand!r}) vs explicit stream ({ref_stream!r})"
                    )
        return ref_stream

    # explicit_stream is None: if only one of pre/post passed a stream, compare against current stream.
    cur_h = _stream_handle(None, device)
    pre_h = _stream_handle(pre_stream, device)
    post_h = _stream_handle(post_stream, device)
    if pre_stream is not None and post_stream is not None:
        if pre_h != post_h:
            raise ValueError(
                f"{label} received conflicting streams in pre_kwargs ({pre_stream!r}) "
                f"and post_kwargs ({post_stream!r})"
            )
        return pre_stream
    only_name, only_stream, only_h = (
        ("pre_kwargs", pre_stream, pre_h)
        if pre_stream is not None
        else ("post_kwargs", post_stream, post_h)
    )
    if cur_h is None or only_h != cur_h:
        raise ValueError(
            f"{label} received stream={only_stream!r} only in {only_name}; pass stream=... "
            "to run_trellismx_decode_layer or pass the same stream to both pre_kwargs and post_kwargs"
        )
    return only_stream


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
) -> tuple[dict[str, int], bool]:
    """Resolve live Lamport sentinel & bank geometry kwargs for one persistent launch.

    Pure read-only resolver (does not advance ``state.eager_slot``). Returns
    ``(ipc_kwargs, device_slot_selection)`` and validates topology, device, and
    bank separation so eager dual-AR launches and multi-bank PDL launches never
    silently alias buffers or dereference zero peer entries.
    """
    _validate_channel_identity(state, channel, resid_device=resid_device)
    peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
        _peek_sentinel_params(channel, capturing=capturing, slot_offset=slot_offset)
    )
    ar_kind = "mlp" if state.query.backend == "w4a8_ffn" else "attn"
    _, num_banks, bank_stride, ag_off = _cached_tile_ar_geometry(
        state.query.world_size,
        state.query.max_tokens,
        state.query.hidden_size,
        shard_packs,
        state.query.wire_mode,
        state.config.transport,
        ar_kind,
    )
    compiled_num_banks = int(state.runner.kernel.num_banks)
    if state.post_runner is not None:
        post_num_banks = int(state.post_runner.kernel.num_banks)
        if post_num_banks != compiled_num_banks:
            raise ValueError(
                f"compiled TrellisMX pre/post num_banks mismatch: {compiled_num_banks} vs {post_num_banks}"
            )
    if bank_stride > 0 and compiled_num_banks != num_banks:
        raise ValueError(
            f"compiled decode plan num_banks={compiled_num_banks} does not match "
            f"runtime PCIe Lamport channel num_banks={num_banks} (shard_packs={shard_packs})"
        )
    if (not dev_slot) and dual_ar and (bank_stride == 0 or compiled_num_banks < 2):
        raise ValueError(
            "eager single-launch dual-AR W4A8 decode requires multi-bank PCIe Lamport "
            "capacity (num_banks >= 2 and bank_stride_packs > 0) to prevent Attn-AR / MLP-AR "
            "buffer aliasing; allocate a larger PCIeOneshotAllReduce buffer or capture inside a CUDA graph"
        )
    if state.config.use_pdl and (
        compiled_num_banks < LAMPORT_NUM_BANKS
        or (num_banks < LAMPORT_NUM_BANKS and bank_stride == 0)
    ):
        raise ValueError(
            f"PDL-enabled decode expects {LAMPORT_NUM_BANKS}-bank PCIe Lamport separation "
            f"(got compiled num_banks={compiled_num_banks}, channel num_banks={num_banks}, "
            f"shard_packs={shard_packs}); enlarge the PCIeOneshotAllReduce buffer or disable use_pdl "
            f"via DecodeLayerConfig(transport={state.config.transport!r}, use_pdl=False)"
        )
    ipc_kwargs = {
        "peer_table_address": peer_tbl,
        "signal_table_address": sig_tbl,
        "shard_packs": shard_packs,
        "region_packs": region_packs,
        "bank_stride_packs": bank_stride,
        "ag_off_packs": ag_off,
        "slot_mode": encode_slot_mode(dev_slot, slot_bias),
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
    state: PreparedDecodeState = require_prepared(plan, "moe.decode")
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
    stream_arg = kwargs.get("stream")
    with _enter_stream_context(stream_arg, resid_in.device):
        is_capturing = _channel_is_capturing(channel) if use_channel else False
        if use_channel:
            dual_ar = state.query.backend == "w4a8"
            ipc_kwargs, _ = _resolve_channel_ipc_kwargs(
                state,
                channel,
                dual_ar=dual_ar,
                capturing=is_capturing,
                slot_offset=0,
                resid_device=resid_in.device,
            )
            kwargs = _merge_validated_ipc_kwargs(
                kwargs, ipc_kwargs, label="run_w4a8_decode_layer"
            )
        elif state.query.world_size > 1:
            _validate_raw_ipc_kwargs(kwargs, label="run_w4a8_decode_layer")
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
    state: PreparedDecodeState = require_prepared(plan, "moe.decode")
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
                _validate_raw_ipc_kwargs(
                    eff_pre_kwargs, label="run_trellismx_decode_layer(pre)"
                )
                _validate_raw_ipc_kwargs(
                    eff_post_kwargs, label="run_trellismx_decode_layer(post)"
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
