"""SM120 HW-roofline persistent post-attention decode megakernel library.

Lightweight package entry point: importing ``b12x.decode`` does not import
``torch``, ``triton``, ``cutlass``, or ``api`` until an entry point is accessed.
"""

from __future__ import annotations

from .._lib.meta import OpMeta, Provenance, install_lazy_api

_ENTRY_POINTS = (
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
)

META = OpMeta(
    name="decode",
    group="moe",
    api_style="planned",
    entry_points=_ENTRY_POINTS,
    archs=("sm120a", "sm121a"),
    dtypes=("bfloat16", "mxfp8", "mxfp4", "trellismx_p8"),
    recipes=("w4a8_mxfp4", "trellismx_p8"),
    test_path="tests/experimental/b12x/decode/test_w4a8_decode_layer.py",
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="040a51d9",
        paths=("flashinfer/experimental/b12x/decode/",),
    ),
    notes=(
        "SM120 persistent post-attention decode megakernel library covering "
        "W4A8 MXFP4 (canonical_presplit + inline CSF) and 3-stage PDL TrellisMX P8 "
        "across TP1/TP2/TP3/TP4."
    ),
)

install_lazy_api(globals(), META)
