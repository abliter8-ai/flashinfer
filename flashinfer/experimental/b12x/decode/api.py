"""Public API for ``b12x.decode`` (``moe.decode``): SM120 persistent post-attention decode."""

from __future__ import annotations

import torch

from ._mhc_norm import (
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    mhc_fn_sinkhorn_reference,
    mhc_post_contract_norm_reference,
)
from ._ops import (
    _cached_tile_ar_geometry,
    configure_l2_persistence,
    init_trellismx_decode_scratch,
    init_w4a8_decode_scratch,
    run_trellismx_decode_layer,
    run_w4a8_decode_layer,
)
from ._preparation import PreparedDecodeState, plan_decode_layer
from ._tile_ar import (
    LAMPORT_NUM_BANKS,
    TILE_COLS,
    TILE_PACKS,
    TileAllReduceKernel,
    commit_decode_channel_eager_slots,
    compile_tile_allreduce,
    decode_channel_sentinel_params,
    peek_decode_channel_sentinel_params,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
    validate_decode_geometry,
)
from ._trellismx_layer import (
    TrellisMXDecodeScratchLayout,
    TrellisMXPostFfnKernel,
    TrellisMXPreFfnKernel,
    _compile_trellismx_decode_post_ffn_cubin,
    _compile_trellismx_decode_pre_ffn_cubin,
    compile_trellismx_decode_post_ffn,
    compile_trellismx_decode_pre_ffn,
    compute_trellismx_decode_scratch_layout,
)
from ._tuning import (
    DecodeLayerConfig,
    DecodeLayerQuery,
    TUNING,
)
from ._w4a8_layer import (
    GB202_MID_M_MAX_REGS,
    GB202_MID_M_MAX_TOKENS,
    GB202_MID_M_SMEM_LIMIT,
    GB202_SMALL_M_MAX_REGS,
    GB202_SMALL_M_MAX_TOKENS,
    GB202_SMALL_M_SMEM_LIMIT,
    W4A8DecodeFfnKernel,
    W4A8DecodeLayerKernel,
    W4A8DecodeScratchLayout,
    _compile_w4a8_decode_cubin,
    compile_w4a8_decode_layer,
    compute_w4a8_decode_scratch_layout,
    query_persistent_blocks_per_sm,
)

SUPPORTS_PERSISTENT_W4A8_DECODE = True
SUPPORTS_PERSISTENT_TRELLISMX_P8_DECODE = True
SUPPORTS_TP3_RANK2_ZERO_PAD_SKIP = True


def is_supported(
    device: torch.device | int | str | None = None,
    *,
    hidden_size: int = 5120,
    inter_local: int = 576,
    experts: int = 384,
    top_k: int = 6,
    shared_inter: int = 0,
    local_groups: int = 2,
    rank_dim: int = 1024,
    group_width: int = 4096,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    world_size: int = 4,
    max_tokens: int = 16,
    backend: str | None = None,
) -> bool:
    """Return True when SM120+ persistent decode megakernels support this configuration.

    Delegates backend-aware geometry validation to :func:`validate_decode_geometry`.
    Note that non-512 ``head_dim`` values apply to the direct kernel compilers
    (:func:`compile_w4a8_decode_layer` / :func:`compile_trellismx_decode_pre_ffn`);
    :func:`plan_decode_layer` (``DecodeLayerQuery``) fixes ``head_dim=512``,
    ``nope_dim=448``, ``rope_dim=64``.
    """
    if device is None:
        if not torch.cuda.is_available():
            return False
        dev = torch.device("cuda", torch.cuda.current_device())
    else:
        dev = torch.device(device)
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    if major < 12:
        return False
    try:
        validate_decode_geometry(
            backend=backend,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=shared_inter,
            world_size=world_size,
            max_tokens=max_tokens,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
        )
    except ValueError:
        return False
    return True


def clear_caches() -> None:
    """Clear all compiled persistent decode kernel caches in this package."""
    _cached_tile_ar_geometry.cache_clear()
    compile_tile_allreduce.cache_clear()
    _compile_w4a8_decode_cubin.cache_clear()
    compile_w4a8_decode_layer.cache_clear()
    _compile_trellismx_decode_pre_ffn_cubin.cache_clear()
    compile_trellismx_decode_pre_ffn.cache_clear()
    _compile_trellismx_decode_post_ffn_cubin.cache_clear()
    compile_trellismx_decode_post_ffn.cache_clear()


__all__ = [
    "DecodeLayerConfig",
    "DecodeLayerQuery",
    "EPILOGUE_COLLAPSE_FINAL_NORM",
    "EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED",
    "EPILOGUE_FUSED_NEXT_PRE_ATTN",
    "EPILOGUE_POST_ONLY",
    "GB202_MID_M_MAX_REGS",
    "GB202_MID_M_MAX_TOKENS",
    "GB202_MID_M_SMEM_LIMIT",
    "GB202_SMALL_M_MAX_REGS",
    "GB202_SMALL_M_MAX_TOKENS",
    "GB202_SMALL_M_SMEM_LIMIT",
    "LAMPORT_NUM_BANKS",
    "PreparedDecodeState",
    "SUPPORTS_PERSISTENT_TRELLISMX_P8_DECODE",
    "SUPPORTS_PERSISTENT_W4A8_DECODE",
    "SUPPORTS_TP3_RANK2_ZERO_PAD_SKIP",
    "TILE_COLS",
    "TILE_PACKS",
    "TUNING",
    "TileAllReduceKernel",
    "TrellisMXDecodeScratchLayout",
    "TrellisMXPostFfnKernel",
    "TrellisMXPreFfnKernel",
    "W4A8DecodeFfnKernel",
    "W4A8DecodeLayerKernel",
    "W4A8DecodeScratchLayout",
    "clear_caches",
    "commit_decode_channel_eager_slots",
    "compile_tile_allreduce",
    "compile_trellismx_decode_post_ffn",
    "compile_trellismx_decode_pre_ffn",
    "compile_w4a8_decode_layer",
    "compute_trellismx_decode_scratch_layout",
    "compute_w4a8_decode_scratch_layout",
    "configure_l2_persistence",
    "decode_channel_sentinel_params",
    "init_trellismx_decode_scratch",
    "init_w4a8_decode_scratch",
    "is_supported",
    "mhc_fn_sinkhorn_reference",
    "mhc_post_contract_norm_reference",
    "peek_decode_channel_sentinel_params",
    "plan_decode_layer",
    "query_persistent_blocks_per_sm",
    "resolve_tile_ar_transport",
    "run_trellismx_decode_layer",
    "run_w4a8_decode_layer",
    "tile_ar_bank_geometry",
]
