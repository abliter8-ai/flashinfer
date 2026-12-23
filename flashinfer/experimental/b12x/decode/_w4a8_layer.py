"""Single-launch persistent SM120 W4A8 MXFP4 post-attention decode megakernel.

Implements BOTH:
- ``W4A8DecodeLayerKernel``: single-launch full post-attention decode layer
  (``invRoPE + WO-A || attn.fn/Sinkhorn`` -> ``WO-B || Tile Attn-AR || Post-Attn mHC + Pre-FFN Norm/MXFP8``
  -> ``Router+TopK+[LPT] || Shared FC1+SwiGLU || ffn.fn/Sinkhorn``
  -> ``Routed W4A8 FC1+SwiGLU->MXFP8``
  -> ``Tile-Major W4A8 FC2 + Shared Down || Tile MLP-AR || Post-FFN Epilogue``).
- ``W4A8DecodeFfnKernel``: standalone FFN-only persistent variant (Phases 2-4).

GB202 (SM 12.0) Dual-Occupancy Hardware Contracts:
- ``SmallM`` (``1 <= M <= 16``): ``3 CTAs/SM x 128 thr = 564 CTAs`` (clamped to
  ``get_active_sm_count()``), hard build-time assertion ``smem_bytes <= 32,768``
  (strictly below GB202's 33,109 B 3-CTA/SM limit after 1 KiB/CTA HW reserve),
  compiled with ``--maxrregcount=168`` (8-reg granularity for 384 thr/SM).
- ``MidM`` (``17 <= M <= 128``): ``2 CTAs/SM x 256 thr = 376 CTAs``, hard
  assertion ``smem_bytes <= 49,152``, compiled with ``--maxrregcount=128``.
- Runtime ``cuOccupancyMaxActiveBlocksPerMultiprocessor`` residency verification
  before persistent launch (zero deadlock under Green Contexts or occupancy drop).
- Supports BOTH ``canonical_presplit`` and ``standard`` W4A8 weight packs, BOTH
  dense repacked UE8M0 scales and inline 1-bit CSF scales (``CsfInlineReader``),
  BOTH ``n64_tail`` (TP4 ``I_local=576``) and standard ``N256`` (TP3 ``768``,
  TP2 ``1152``, TP1 ``2304``), and BOTH DS4.1 Target (``E=384, k=6``) and
  DSpark Draft (``E=128, k=3``).
- Tags every compiled W4A8 handle with ``tag_compiled_w4a8_weight_pack``.
- Includes optional 32 MiB stream-level ``cudaAccessPolicyWindow`` L2
  persistence helper (``configure_l2_persistence``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    attach_programs,
    compile_only_launches_enabled,
    planning,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    create_l2_evict_first_policy,
    create_l2_evict_last_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_i32 as _ld_global_cg_i32,
    ld_global_nc_u8,
    ld_global_nc_u16_zext_u32,
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    st_shared_u8,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import (
    bf16_mma_m16n8k16_f32,
    e2m1x8_to_qmma_e2m1x8,
    e2m1x8_to_qmma_e2m1x8_presplit,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    ld_global_acquire_i32,
    st_global_release_i32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.csf_blocks import csf_group_bounds_nc
from b12x._lib.quant.csf_inline import (
    COMPACT_1BIT_SLOT_BYTES,
    CsfInlineReader,
    _bfe_u32_4bit,
    _ctz_u32,
    _selp_patch_word_eq,
)
from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _f8_128x4_offset,
    _load_u8,
    _load_v4_u32,
    _load_weight_v4_u32,
    _load_weight_v8_u32,
    _ue8m0_to_bf16x2_sm120,
)
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _ld_global_cg_v4_f32,
    _st_relaxed_gpu_i32,
    _warp_reduce_sum_f32,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

from ._args import (
    W4A8_ARG_AG_OFF_PACKS,
    W4A8_ARG_ALPHA13,
    W4A8_ARG_ALPHA2,
    W4A8_ARG_ATTN_BIAS,
    W4A8_ARG_ATTN_COMB_IN,
    W4A8_ARG_ATTN_FN,
    W4A8_ARG_ATTN_OUT,
    W4A8_ARG_ATTN_POST_IN,
    W4A8_ARG_ATTN_PRE_IN,
    W4A8_ARG_ATTN_SCALE,
    W4A8_ARG_BANK_STRIDE_PACKS,
    W4A8_ARG_CORR_BIAS,
    W4A8_ARG_COS_SIN,
    W4A8_ARG_COS_SIN_STRIDE,
    W4A8_ARG_FFN_BIAS,
    W4A8_ARG_FFN_COMB_IN,
    W4A8_ARG_FFN_FN,
    W4A8_ARG_FFN_NORM_W,
    W4A8_ARG_FFN_POST_IN,
    W4A8_ARG_FFN_SCALE,
    W4A8_ARG_HEAD_HIDDEN,
    W4A8_ARG_IMG_BIAS,
    W4A8_ARG_IMG_MASK,
    W4A8_ARG_NEXT_NORM_W,
    W4A8_ARG_NEXT_PRE_MIX,
    W4A8_ARG_NEXT_Y_FP8,
    W4A8_ARG_NEXT_Y_NORM,
    W4A8_ARG_NEXT_Y_SF_MMA,
    W4A8_ARG_NEXT_Y_SF_ROWS,
    W4A8_ARG_NUM_PTRS,
    W4A8_ARG_NUM_SCALARS,
    W4A8_ARG_NUM_VALID,
    W4A8_ARG_PEER_PTRS,
    W4A8_ARG_POSITIONS,
    W4A8_ARG_REGION_PACKS,
    W4A8_ARG_RESID_IN,
    W4A8_ARG_RESID_OUT,
    W4A8_ARG_ROUTER_W,
    W4A8_ARG_SHARD_PACKS,
    W4A8_ARG_SH_DOWN_S,
    W4A8_ARG_SH_DOWN_W,
    W4A8_ARG_SH_GU_S,
    W4A8_ARG_SH_GU_W,
    W4A8_ARG_SIGNAL_PTRS,
    W4A8_ARG_STREAM_MEAN,
    W4A8_ARG_TOKEN_SCALE,
    W4A8_ARG_W13_RP,
    W4A8_ARG_W13_SFB,
    W4A8_ARG_W2_RP,
    W4A8_ARG_W2_SFB,
    W4A8_ARG_WO_A_S,
    W4A8_ARG_WO_A_W,
    W4A8_ARG_WO_B_S,
    W4A8_ARG_WO_B_W,
    load_arg_i64,
    load_arg_ptr,
)
from ._mhc_norm import (
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    MHC_PARTIAL_STRIDE,
    VALID_EPILOGUE_MODES,
    _atomic_add_release_gpu_i32,
    _fence_release_gpu,
    mhc_background_fn_sinkhorn_cta,
    mhc_post_update_contract_tile_warp,
    rmsnorm_mxfp8_tile_warp,
)
from ._tile_ar import (
    LAMPORT_NUM_BANKS,
    TILE_COLS,
    TILE_PACKS,
    encode_slot_mode,
    resolve_tile_ar_transport,
    tile_ar_advance_epoch_direct,
    tile_ar_advance_epoch_epilogue,
    tile_ar_bank_geometry,
    tile_ar_push_pack_oneshot,
    tile_ar_push_pack_rs,
    tile_ar_read_and_advance_epoch,
    tile_ar_read_epoch_only,
    tile_ar_recv_tile_warp,
    tile_ar_slot_and_bank_offset,
)
from ._midm_ops import (
    router_midm_smem_x_n16_cta,
    wo_a_inv_rope_quant_mxfp8_cta,
    wo_a_midm_mxfp8_cta,
)
from ._wo_router import (
    _ctz_u32,
    _quant_bf16x8_to_mxfp8_4lane,
    _store_mxfp8_n32_4lane,
    _transpose_4x4_quad_u32,
    _warp_pack_m16n8_bf16_row,
    route_dedup_o1_publish_cta,
    route_dedup_registers_warp,
    route_dedup_registers_warp64,
    route_lpt_sort_smem_cta,
    router_fast_gemv_topk_cta,
    router_gemv_topk_cta,
    router_midm_smem_cta,
    router_topk_4warp_single_row_cta,
    router_topk_multiwarp_row_cta,
    router_topk_single_row_warp,
    wo_a_midm_smem_cta,
    wo_a_smallm_n32_cta,
    wo_a_tile_cta,
    wo_b_midm_smem_cta,
    wo_b_midm_smem_x_cta,
    wo_b_smallm_mxfp8_cta,
    wo_b_smallm_reg_mxfp8_cta,
    wo_b_tile_cta,
)

# GB202 (SM 12.0) hard SMEM ceilings after 1 KiB/CTA system SMEM reservation:
# - 4 CTAs/SM: floor(102400 / 4) - 1024 = 24,576 B -> hard cap 24,576 B (128 regs/thr = 16 warps/SM)
# - 3 CTAs/SM: floor(102400 / 3) - 1024 = 33,109 B -> hard cap 32,768 B (168 regs/thr = 12 warps/SM)
# - 2 CTAs/SM: floor(102400 / 2) - 1024 = 50,176 B -> hard cap 49,152 B (128 regs/thr = 16 warps/SM)
GB202_SMALL_M_4CTA_SMEM_LIMIT = 24_576
GB202_SMALL_M_4CTA_MAX_REGS = 128
GB202_SMALL_M_SMEM_LIMIT = 32_768
GB202_MID_M_SMEM_LIMIT = 49_152
GB202_SMALL_M_MAX_REGS = 168
GB202_MID_M_MAX_REGS = 128
GB202_SMALL_M_MAX_TOKENS = 16
GB202_MID_M_MAX_TOKENS = 128

_NUM_PERSISTENT_BARRIERS = 12
_FN_CTAS = 40  # Divides 4*5120=20480 (512 elems/CTA), 4*4096=16384 (use 32)
_L2_PERSIST_DEFAULT_BYTES = 32 * 1024 * 1024


def _fn_ctas_for_hidden(hidden_size: int) -> int:
    k_total = 4 * int(hidden_size)
    for c in (40, 32, 28, 20, 16):
        if k_total % c == 0 and (k_total // c) % 64 == 0:
            return c
    for c in (40, 32, 28, 20, 16):
        if k_total % c == 0 and (k_total // c) % 8 == 0:
            return c
    return 16


def _wo_a_split_k(
    local_groups: int,
    rank_dim: int,
    max_ctas: int,
    group_width: int = 4096,
    num_warps: int = 4,
    fn_ctas: int = _FN_CTAS,
    n_step: int | None = None,
) -> int:
    # SmallM N16: sk=4 TP4 -> 512 CTAs, sk=2 TP3 -> 384 CTAs;
    # SmallM N32: sk=8 TP4 -> 512 CTAs, sk=5 TP3 -> 480 CTAs (+40 fn0 = 520 <= 564);
    # MidM N32:   sk=5 TP4 -> 320 CTAs, sk=3 TP3 -> 288 CTAs.
    eff_n_step = (32 if num_warps == 8 else 16) if n_step is None else int(n_step)
    n_blocks = int(local_groups) * (int(rank_dim) // eff_n_step)
    chunks = int(group_width) // 64
    k128 = int(group_width) // 128
    if num_warps == 8:
        cands = (5, 4, 3, 2, 1)
    elif eff_n_step == 32:
        cands = (8, 7, 6, 5, 4, 3, 2, 1)
    else:
        cands = (4, 2, 1)
    for sk in cands:
        if (
            n_blocks * sk + int(fn_ctas) <= max_ctas
            and sk <= k128
            and (eff_n_step in (32, 64) or (chunks % (sk * num_warps) == 0))
        ):
            return sk
    return 1


def _router_split_k(
    hidden_size: int,
    experts: int,
    num_warps: int,
    shared_inter: int = 0,
    max_ctas: int = 564,
    decouple_sh_fc1: bool = False,
    fn_ctas_override: int | None = None,
    n_step: int = 16,
) -> int:
    """Choose router split-K (full grid when ShFC1 & ffn.fn are decoupled into P3!)."""
    total_chunks = int(hidden_size) // 64
    r_blocks = (int(experts) + int(n_step) - 1) // int(n_step)
    fn_ctas = (
        _fn_ctas_for_hidden(hidden_size)
        if fn_ctas_override is None
        else int(fn_ctas_override)
    )
    if decouple_sh_fc1:
        avail = max(1, int(max_ctas))
    else:
        sh_blocks = (int(shared_inter) // 16) if int(shared_inter) > 0 else 0
        min_sh_sk = 4 if int(max_ctas) >= 500 else 2
        avail = max(1, int(max_ctas) - fn_ctas - min_sh_sk * sh_blocks)
        if avail < r_blocks:
            avail = max(1, int(max_ctas) - fn_ctas - 2 * sh_blocks)
        if avail < r_blocks:
            avail = max(1, int(max_ctas) - fn_ctas - sh_blocks)
    if num_warps == 4 and total_chunks % 4 == 0:
        cands = (20, 10, 5, 4, 2, 1)
    elif num_warps == 8 and int(n_step) == 32 and r_blocks <= 6:
        cands = (20, 16, 10, 8, 5, 4, 2, 1)
    else:
        cands = (10, 8, 5, 4, 2, 1)
    # Pick minimum split-K that saturates all 188 SMs (24*10=240 CTAs for E=384 instead of
    # 480 CTAs -> 2x fewer split-K partials/atomics/reduction loads!), falling back to largest.
    if num_warps == 4 and decouple_sh_fc1:
        for sk in reversed(cands):
            if (
                sk <= total_chunks
                and total_chunks % sk == 0
                and r_blocks * sk <= avail
                and r_blocks * sk >= 188
            ):
                return sk
    for sk in cands:
        if sk <= total_chunks and total_chunks % sk == 0 and r_blocks * sk <= avail:
            return sk
    return 1


def _sh_fc1_split_k(
    hidden_size: int,
    shared_inter: int,
    num_warps: int,
    avail_ctas: int,
    n_step: int = 16,
) -> int:
    """Choose balanced Shared FC1 split-K (<= 8 for N32, <= 4 for N16 -> 144 CTAs for 576)."""
    if int(shared_inter) <= 0:
        return 1
    total_chunks = int(hidden_size) // 128
    sh_blocks = max(1, int(shared_inter) // int(n_step))
    cap = 8 if int(n_step) == 32 else 4
    max_sk = min(cap, total_chunks, max(1, int(avail_ctas)) // sh_blocks)
    return max(1, max_sk)


def _fc1_max_split_k(is_small_m: bool, hidden_size: int) -> int:
    if not is_small_m:
        return 1
    k_slices = int(hidden_size) // 128
    return max(1, min(20, k_slices))


def w4a8_decode_split_k_params(
    *,
    max_tokens: int,
    hidden_size: int,
    local_groups: int,
    rank_dim: int,
    group_width: int = 4096,
    experts: int = 384,
    shared_inter: int = 0,
    has_attn_fn: bool = True,
) -> tuple[int, int, int, int, int, int, int]:
    """Deterministic ``(fn_ctas, wo_a_split_k, router_split_k, sh_fc1_split_k, fc1_max_split_k, sh_n_step, max_group_rows)`` for W4A8 decode."""
    is_small_m = int(max_tokens) <= GB202_SMALL_M_MAX_TOKENS
    num_warps = 4 if is_small_m else 8
    max_group_rows = 8 if is_small_m else 16
    grid_cap = 564 if is_small_m else 376
    can_n32_wo = (int(rank_dim) % 128 == 0) and (int(group_width) % 128 == 0)
    use_smallm_n32_wo_a = is_small_m and can_n32_wo
    use_midm_mxfp8_wo_a = (
        (not is_small_m)
        and (int(rank_dim) % 32 == 0)
        and (int(group_width) % 256 == 0)
        and (int(max_tokens) <= 128)
    )
    use_midm_smem_x_router = (
        (not is_small_m)
        and (int(experts) % 16 == 0)
        and (int(hidden_size) % 64 == 0)
        and (int(max_tokens) <= 128)
    )
    sh_n_step = 32 if int(shared_inter) > 0 else 16
    if (
        is_small_m
        and ((4 * int(hidden_size)) % 80 == 0)
        and (((4 * int(hidden_size)) // 80) % 64 == 0)
    ):
        fn_ctas = 80
    else:
        fn_ctas = _fn_ctas_for_hidden(hidden_size)
    fn0_ctas_p0 = fn_ctas if bool(has_attn_fn) else 0
    wo_n_step_init = (
        32 if (use_midm_mxfp8_wo_a or (not is_small_m) or use_smallm_n32_wo_a) else 16
    )
    wo_a_split_k = _wo_a_split_k(
        local_groups,
        rank_dim,
        grid_cap,
        group_width,
        num_warps,
        fn0_ctas_p0,
        n_step=32 if use_midm_mxfp8_wo_a else wo_n_step_init,
    )
    if (
        use_midm_smem_x_router
        and (int(experts) // 16 >= 16)
        and ((int(hidden_size) // 64) % 10 == 0)
        and ((int(experts) // 16) * 10 <= grid_cap)
    ):
        router_split_k = 10
    elif (
        use_midm_smem_x_router
        and (int(experts) // 16 >= 16)
        and ((int(hidden_size) // 64) % 5 == 0)
        and ((int(experts) // 16) * 5 <= grid_cap)
    ):
        router_split_k = 5
    else:
        router_split_k = _router_split_k(
            hidden_size,
            experts,
            num_warps,
            shared_inter,
            grid_cap,
            decouple_sh_fc1=True,
            fn_ctas_override=fn_ctas,
            n_step=16,
        )
    sh_fc1_split_k = _sh_fc1_split_k(
        hidden_size,
        shared_inter,
        num_warps,
        grid_cap if is_small_m else 192,
        n_step=sh_n_step,
    )
    fc1_max_split_k = _fc1_max_split_k(is_small_m, hidden_size)
    return (
        fn_ctas,
        wo_a_split_k,
        router_split_k,
        sh_fc1_split_k,
        fc1_max_split_k,
        sh_n_step,
        max_group_rows,
    )


def configure_l2_persistence(
    arena: torch.Tensor,
    *,
    max_persist_bytes: int = _L2_PERSIST_DEFAULT_BYTES,
    stream=None,
) -> bool:
    """Configure stream-level GB202 ``cudaAccessPolicyWindow`` L2 persistence on scratch.

    Pins up to ``max_persist_bytes`` (default 32 MiB of GB202's 128 MiB L2)
    covering ``arena`` with ``CU_ACCESS_PROPERTY_PERSISTING`` so streaming
    ``L2::evict_first`` weights never evict hot activations, routing tables, or
    Lamport scratch. Used by downstream recipe wrappers (e.g.
    ``PreparedPersistentDecodeLayer._ensure_l2_persistence``). Returns True on
    success, False if unsupported on host/driver.
    """
    if not arena.is_cuda or arena.numel() == 0:
        return False
    nbytes = min(int(arena.numel() * arena.element_size()), int(max_persist_bytes))
    if nbytes <= 0:
        return False
    try:
        dev = arena.device
        with torch.cuda.device(dev):
            status = cuda.cuCtxSetLimit(
                cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, nbytes
            )[0]
            if status != cuda.CUresult.CUDA_SUCCESS:
                return False
            attr_val = cuda.CUstreamAttrValue()
            win = attr_val.accessPolicyWindow
            win.base_ptr = int(arena.data_ptr())
            win.num_bytes = nbytes
            win.hitRatio = 1.0
            win.hitProp = cuda.CUaccessProperty.CU_ACCESS_PROPERTY_PERSISTING
            win.missProp = cuda.CUaccessProperty.CU_ACCESS_PROPERTY_STREAMING
            cu_stream = cuda_stream_from_int_or_current(
                stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
            )
            status = cuda.cuStreamSetAttribute(
                cu_stream,
                cuda.CUstreamAttrID.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                attr_val,
            )[0]
            return status == cuda.CUresult.CUDA_SUCCESS
    except Exception:
        return False


def query_persistent_blocks_per_sm(
    compiled_program,
    *,
    threads: int,
    dynamic_smem_bytes: int = 0,
    allow_load: bool = False,
) -> int | None:
    """Query actual ``cuOccupancyMaxActiveBlocksPerMultiprocessor`` for a compiled kernel."""
    if not torch.cuda.is_initialized():
        return None
    if isinstance(compiled_program, DeferredCuTeKernel):
        resolved = getattr(compiled_program, "_resolved", None)
        if resolved is None:
            if (
                not allow_load
                or planning()
                or compile_only_launches_enabled()
                or torch.cuda.is_current_stream_capturing()
            ):
                return None
            try:
                resolved = compiled_program._load()
            except Exception:
                return None
        compiled_program = resolved
    executable = getattr(compiled_program, "_executable", None)
    if executable is None or not getattr(executable, "kernel_info", None):
        return None
    library = cuda.CUlibrary(int(executable.library))
    min_blocks: int | None = None
    for name in executable.kernel_info:
        status, kernel_h = cuda.cuLibraryGetKernel(library, name.encode())
        if status != cuda.CUresult.CUDA_SUCCESS:
            continue
        status, func = cuda.cuKernelGetFunction(kernel_h)
        if status != cuda.CUresult.CUDA_SUCCESS:
            continue
        status, bpsm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            func, int(threads), int(dynamic_smem_bytes)
        )
        if status != cuda.CUresult.CUDA_SUCCESS:
            return 0
        val = int(bpsm)
        min_blocks = val if min_blocks is None else min(min_blocks, val)
    return min_blocks


@dsl_user_op
def _ld_global_nc_l2_evict_v2_u32_ro(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """Load 64 bits (2 x uint32) via non-coherent cache with L2::evict_first policy."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L2::cache_hint.v2.u32 {$0, $1}, [$2], $3;",
        "=r,=r,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_l2_evict_v4_u32_ro(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """Load 128 bits (4 x uint32) via non-coherent cache with L2::evict_first policy."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _csf_load_bounds_warp64(
    csf_base: Int64,
    source_expert: Int32,
    row_group: Int32,
    lane: Int32,
    *,
    column_groups: cutlass.Constexpr[int],
    page_bases_off: cutlass.Constexpr[int],
    offsets_off: cutlass.Constexpr[int],
    pages: cutlass.Constexpr[int],
    prefixes: cutlass.Constexpr[int],
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load all <=64 column-group (first, end) bounds into warp-distributed registers (0 SMEM!)."""
    f_lo, e_lo = Uint32(0), Uint32(0)
    f_hi, e_hi = Uint32(0), Uint32(0)
    grp_base = row_group * Int32(column_groups)
    if lane < Int32(column_groups):
        f_lo, e_lo = csf_group_bounds_nc(
            csf_base,
            source_expert,
            grp_base + lane,
            page_bases_off=page_bases_off,
            offsets_off=offsets_off,
            pages=pages,
            prefixes=prefixes,
        )
    if const_expr(column_groups > 32):
        if lane < Int32(column_groups - 32):
            f_hi, e_hi = csf_group_bounds_nc(
                csf_base,
                source_expert,
                grp_base + Int32(32) + lane,
                page_bases_off=page_bases_off,
                offsets_off=offsets_off,
                pages=pages,
                prefixes=prefixes,
            )
    return f_lo, e_lo, f_hi, e_hi


@cute.jit
def _csf_get_bounds_warp64(
    f_lo: Uint32,
    e_lo: Uint32,
    f_hi: Uint32,
    e_hi: Uint32,
    k_cur: Int32,
    *,
    column_groups: cutlass.Constexpr[int],
) -> tuple[Uint32, Uint32]:
    """2-cycle warp-shuffle lookup of (first, end) for column_group k_cur (< 64)."""
    k31 = k_cur & Int32(31)
    fl = Uint32(cute.arch.shuffle_sync(f_lo, k31))
    el = Uint32(cute.arch.shuffle_sync(e_lo, k31))
    if const_expr(column_groups > 32):
        fh = Uint32(cute.arch.shuffle_sync(f_hi, k31))
        eh = Uint32(cute.arch.shuffle_sync(e_hi, k31))
        is_hi = k_cur >= Int32(32)
        return (fh if is_hi else fl), (eh if is_hi else el)
    return fl, el


@cute.jit
def _csf_load_cword(
    codes_grp_base: Int64,
    k_cur: Int32,
    nr: Int32,
    r_my: Int32,
    *,
    is_tail_nc2: cutlass.Constexpr[bool],
    rows_div_128: cutlass.Constexpr[bool],
) -> Uint32:
    """Load 32-bit 1-bit CSF code word for one slice."""
    col_off = (
        (Int64(k_cur) << Int64(6))
        if const_expr(rows_div_128)
        else ((Int64(k_cur) * Int64(nr)) >> Int64(1))
    )
    code_word_off = (
        Int64((r_my >> Int32(4)) << Int32(2))
        if const_expr(is_tail_nc2)
        else Int64((r_my >> Int32(3)) << Int32(2))
    )
    return ld_global_nc_u32(codes_grp_base + col_off + code_word_off)


@cute.jit
def _csf_load_cword_pair32(
    codes_grp_base: Int64,
    k_cur: Int32,
    nr: Int32,
    r0: Int32,
    *,
    is_tail_nc2: cutlass.Constexpr[bool],
    rows_div_128: cutlass.Constexpr[bool],
) -> tuple[Uint32, Uint32]:
    """Load both 1-bit CSF code words for contiguous 32-row block (r0, r0+16)."""
    col_off = (
        (Int64(k_cur) << Int64(6))
        if const_expr(rows_div_128)
        else ((Int64(k_cur) * Int64(nr)) >> Int64(1))
    )
    if const_expr(is_tail_nc2):
        w_off0 = Int64((r0 >> Int32(4)) << Int32(2))
        return (
            ld_global_nc_u32(codes_grp_base + col_off + w_off0),
            ld_global_nc_u32(codes_grp_base + col_off + w_off0 + Int64(4)),
        )
    w_off0 = Int64((r0 >> Int32(3)) << Int32(2))
    return (
        ld_global_nc_u32(codes_grp_base + col_off + w_off0),
        ld_global_nc_u32(codes_grp_base + col_off + w_off0 + Int64(8)),
    )


@cute.jit
def _csf_direct_finish_pair32(
    src_rec_base: Int64,
    vo_base: Int64,
    base_bcast0: Uint32,
    base_bcast1: Uint32,
    cword0: Uint32,
    cword1: Uint32,
    first: Uint32,
    end: Uint32,
    pos0: Uint32,
    val0: Uint32,
    r0: Int32,
    warp_row_lo: Int32,
    lane: Int32,
    *,
    is_tail_nc2: cutlass.Constexpr[bool],
) -> tuple[Uint32, Uint32]:
    """Single-pass warp-cooperative direct-register CSF decode for contiguous 32-row block (r0, r0+16)."""
    if const_expr(is_tail_nc2):
        sh2 = ((r0 & Int32(15)) << Int32(1)).to(Uint32)
        c2_0 = (cword0 >> sh2) & Uint32(3)
        c2_1 = (cword1 >> sh2) & Uint32(3)
        sfb0 = (base_bcast0 & Uint32(0x0000FFFF)) + (
            (c2_0 * Uint32(0x00204081)) & Uint32(0x01010101)
        )
        sfb1 = (base_bcast1 & Uint32(0x0000FFFF)) + (
            (c2_1 * Uint32(0x00204081)) & Uint32(0x01010101)
        )
    else:
        sh4 = ((r0 & Int32(7)) << Int32(2)).to(Uint32)
        nib0 = _bfe_u32_4bit(cword0, sh4)
        nib1 = _bfe_u32_4bit(cword1, sh4)
        sfb0 = base_bcast0 + ((nib0 * Uint32(0x00204081)) & Uint32(0x01010101))
        sfb1 = base_bcast1 + ((nib1 * Uint32(0x00204081)) & Uint32(0x01010101))

    if first < end:
        r1 = r0 + Int32(16)
        count = (end - first).to(Int32)
        my_pos0 = pos0.to(Int32)
        my_hit0 = Int32(0)
        if lane < count:
            my_erow0 = (
                (my_pos0 >> Int32(1))
                if const_expr(is_tail_nc2)
                else (my_pos0 >> Int32(2))
            )
            if ((my_erow0 ^ warp_row_lo) & Int32(-32)) == Int32(0):
                my_hit0 = Int32(1)
        hit_mask0 = cute.arch.vote_ballot_sync(my_hit0 != Int32(0)).to(Uint32)
        if hit_mask0 != Uint32(0):
            my_packed0 = pos0 | (val0 << Uint32(16))
            while hit_mask0 != Uint32(0):
                src_lane = _ctz_u32(hit_mask0)
                hit_mask0 = hit_mask0 & (hit_mask0 - Uint32(1))
                packed = cute.arch.shuffle_sync(my_packed0, src_lane)
                p_pos = (packed & Uint32(0xFFFF)).to(Int32)
                p_val = packed >> Uint32(16)
                erow = (
                    (p_pos >> Int32(1))
                    if const_expr(is_tail_nc2)
                    else (p_pos >> Int32(2))
                )
                ecol = (
                    (p_pos & Int32(1))
                    if const_expr(is_tail_nc2)
                    else (p_pos & Int32(3))
                )
                sh = (ecol << Int32(3)).to(Uint32)
                clear_mask = ~(Uint32(0xFF) << sh)
                ins = p_val << sh
                sfb0 = _selp_patch_word_eq(sfb0, erow, r0, clear_mask, ins)
                sfb1 = _selp_patch_word_eq(sfb1, erow, r1, clear_mask, ins)

        chunk_base = Int32(32)
        while chunk_base < count:
            idx = chunk_base + lane
            my_pos = Uint32(0)
            my_val = Uint32(0)
            my_hit = Int32(0)
            if idx < count:
                entry = first + idx.to(Uint32)
                my_pos = ld_global_nc_u16_zext_u32(
                    src_rec_base + (entry.to(Int64) << Int64(1))
                )
                my_val = ld_global_nc_u8(vo_base + entry.to(Int64)).to(Uint32)
                my_erow = (
                    (my_pos.to(Int32) >> Int32(1))
                    if const_expr(is_tail_nc2)
                    else (my_pos.to(Int32) >> Int32(2))
                )
                if ((my_erow ^ warp_row_lo) & Int32(-32)) == Int32(0):
                    my_hit = Int32(1)
            hit_mask = cute.arch.vote_ballot_sync(my_hit != Int32(0)).to(Uint32)
            if hit_mask != Uint32(0):
                my_packed = my_pos | (my_val << Uint32(16))
                while hit_mask != Uint32(0):
                    src_lane = _ctz_u32(hit_mask)
                    hit_mask = hit_mask & (hit_mask - Uint32(1))
                    packed = cute.arch.shuffle_sync(my_packed, src_lane)
                    p_pos = (packed & Uint32(0xFFFF)).to(Int32)
                    p_val = packed >> Uint32(16)
                    erow = (
                        (p_pos >> Int32(1))
                        if const_expr(is_tail_nc2)
                        else (p_pos >> Int32(2))
                    )
                    ecol = (
                        (p_pos & Int32(1))
                        if const_expr(is_tail_nc2)
                        else (p_pos & Int32(3))
                    )
                    sh = (ecol << Int32(3)).to(Uint32)
                    clear_mask = ~(Uint32(0xFF) << sh)
                    ins = p_val << sh
                    sfb0 = _selp_patch_word_eq(sfb0, erow, r0, clear_mask, ins)
                    sfb1 = _selp_patch_word_eq(sfb1, erow, r1, clear_mask, ins)
            chunk_base = chunk_base + Int32(32)
    return sfb0, sfb1


@cute.jit
def _csf_direct_prefetch_slice(
    csf_base: Int64,
    codes_grp_base: Int64,
    source_expert: Int32,
    row_group: Int32,
    k_cur: Int32,
    nr: Int32,
    r_my: Int32,
    *,
    is_tail_nc2: cutlass.Constexpr[bool],
    rows_div_128: cutlass.Constexpr[bool],
    column_groups: cutlass.Constexpr[int],
    page_bases_off: cutlass.Constexpr[int],
    offsets_off: cutlass.Constexpr[int],
    pages: cutlass.Constexpr[int],
    prefixes: cutlass.Constexpr[int],
) -> tuple[Uint32, Uint32, Uint32]:
    """Zero-SMEM non-blocking prefetch of (code_word, first, end) for one 1-bit CSF slice."""
    col_off = (
        (Int64(k_cur) << Int64(6))
        if const_expr(rows_div_128)
        else ((Int64(k_cur) * Int64(nr)) >> Int64(1))
    )
    code_word_off = (
        Int64((r_my >> Int32(4)) << Int32(2))
        if const_expr(is_tail_nc2)
        else Int64((r_my >> Int32(3)) << Int32(2))
    )
    cword = ld_global_nc_u32(codes_grp_base + col_off + code_word_off)
    first, end = csf_group_bounds_nc(
        csf_base,
        source_expert,
        row_group * Int32(column_groups) + k_cur,
        page_bases_off=page_bases_off,
        offsets_off=offsets_off,
        pages=pages,
        prefixes=prefixes,
    )
    return cword, first, end


@cute.jit
def _csf_prefetch_exc0(
    src_rec_base: Int64,
    vo_base: Int64,
    first: Uint32,
    end: Uint32,
    lane: Int32,
) -> tuple[Uint32, Uint32]:
    """Issue parallel non-blocking loads of chunk-0 exception (pos0, val0) across 32 lanes."""
    pos0 = Uint32(0)
    val0 = Uint32(0)
    entry0 = first + lane.to(Uint32)
    if entry0 < end:
        pos0 = ld_global_nc_u16_zext_u32(src_rec_base + (entry0.to(Int64) << Int64(1)))
        val0 = ld_global_nc_u8(vo_base + entry0.to(Int64)).to(Uint32)
    return pos0, val0


@cute.jit
def _csf_direct_finish_slice(
    src_rec_base: Int64,
    vo_base: Int64,
    base_bcast: Uint32,
    cword: Uint32,
    first: Uint32,
    end: Uint32,
    pos0: Uint32,
    val0: Uint32,
    r_my: Int32,
    warp_row_lo: Int32,
    lane: Int32,
    *,
    is_tail_nc2: cutlass.Constexpr[bool],
) -> Uint32:
    """Zero-SMEM zero-barrier warp-cooperative 16-row direct-register 1-bit CSF decode."""
    if const_expr(is_tail_nc2):
        c2 = (cword >> ((r_my & Int32(15)) << Int32(1)).to(Uint32)) & Uint32(3)
        sfb = (base_bcast & Uint32(0x0000FFFF)) + (
            (c2 * Uint32(0x00204081)) & Uint32(0x01010101)
        )
    else:
        nib = _bfe_u32_4bit(cword, ((r_my & Int32(7)) << Int32(2)).to(Uint32))
        sfb = base_bcast + ((nib * Uint32(0x00204081)) & Uint32(0x01010101))

    if first < end:
        count = (end - first).to(Int32)
        my_pos0 = pos0.to(Int32)
        my_hit0 = Int32(0)
        if lane < count:
            my_erow0 = (
                (my_pos0 >> Int32(1))
                if const_expr(is_tail_nc2)
                else (my_pos0 >> Int32(2))
            )
            if ((my_erow0 ^ warp_row_lo) & Int32(-16)) == Int32(0):
                my_hit0 = Int32(1)
        hit_mask0 = cute.arch.vote_ballot_sync(my_hit0 != Int32(0)).to(Uint32)
        if hit_mask0 != Uint32(0):
            my_packed0 = pos0 | (val0 << Uint32(16))
            while hit_mask0 != Uint32(0):
                src_lane = _ctz_u32(hit_mask0)
                hit_mask0 = hit_mask0 & (hit_mask0 - Uint32(1))
                packed = cute.arch.shuffle_sync(my_packed0, src_lane)
                p_pos = (packed & Uint32(0xFFFF)).to(Int32)
                p_val = packed >> Uint32(16)
                erow = (
                    (p_pos >> Int32(1))
                    if const_expr(is_tail_nc2)
                    else (p_pos >> Int32(2))
                )
                ecol = (
                    (p_pos & Int32(1))
                    if const_expr(is_tail_nc2)
                    else (p_pos & Int32(3))
                )
                sh = (ecol << Int32(3)).to(Uint32)
                sfb = _selp_patch_word_eq(
                    sfb, erow, r_my, ~(Uint32(0xFF) << sh), p_val << sh
                )
        chunk_base = Int32(32)
        while chunk_base < count:
            idx = chunk_base + lane
            my_pos = Uint32(0)
            my_val = Uint32(0)
            my_hit = Int32(0)
            if idx < count:
                entry = first + idx.to(Uint32)
                my_pos = ld_global_nc_u16_zext_u32(
                    src_rec_base + (entry.to(Int64) << Int64(1))
                )
                my_val = ld_global_nc_u8(vo_base + entry.to(Int64)).to(Uint32)
                my_erow = (
                    (my_pos.to(Int32) >> Int32(1))
                    if const_expr(is_tail_nc2)
                    else (my_pos.to(Int32) >> Int32(2))
                )
                if ((my_erow ^ warp_row_lo) & Int32(-16)) == Int32(0):
                    my_hit = Int32(1)
            hit_mask = cute.arch.vote_ballot_sync(my_hit != Int32(0)).to(Uint32)
            if hit_mask != Uint32(0):
                my_packed = my_pos | (my_val << Uint32(16))
                while hit_mask != Uint32(0):
                    src_lane = _ctz_u32(hit_mask)
                    hit_mask = hit_mask & (hit_mask - Uint32(1))
                    packed = cute.arch.shuffle_sync(my_packed, src_lane)
                    p_pos = (packed & Uint32(0xFFFF)).to(Int32)
                    p_val = packed >> Uint32(16)
                    erow = (
                        (p_pos >> Int32(1))
                        if const_expr(is_tail_nc2)
                        else (p_pos >> Int32(2))
                    )
                    ecol = (
                        (p_pos & Int32(1))
                        if const_expr(is_tail_nc2)
                        else (p_pos & Int32(3))
                    )
                    sh = (ecol << Int32(3)).to(Uint32)
                    sfb = _selp_patch_word_eq(
                        sfb, erow, r_my, ~(Uint32(0xFF) << sh), p_val << sh
                    )
            chunk_base = chunk_base + Int32(32)
    return sfb


@dsl_user_op
def _atomic_add_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """Fast GPU-scope relaxed atomic add for dynamic persistent work-stealing cursors."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _spin_wait_eq_i32(addr: Int64, expected: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(expected).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred wait_p;
            .reg .s32 seen;
        decode_spin_eq:
            ld.global.cg.s32 seen, [$0];
            setp.ne.s32 wait_p, seen, $1;
            @wait_p nanosleep.u32 16;
            @wait_p bra decode_spin_eq;
            ld.global.acquire.gpu.s32 seen, [$0];
        }
        """,
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _spin_wait_eq_i32_long(addr: Int64, expected: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(expected).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred wait_p;
            .reg .s32 seen;
        decode_spin_eq_long:
            ld.global.cg.s32 seen, [$0];
            setp.ne.s32 wait_p, seen, $1;
            @wait_p nanosleep.u32 32;
            @wait_p bra decode_spin_eq_long;
            ld.global.acquire.gpu.s32 seen, [$0];
        }
        """,
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _spin_wait_ready_tile_u32(
    addr: Int64, expected_epoch: Int32, *, loc=None, ip=None
) -> Int32:
    """Spin on ready-tile slot encoding ((epoch & 0x00FFFFFF) << 8) | tile_t; return tile_t."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(expected_epoch).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred wait_p;
                .reg .u32 seen;
                .reg .u32 ep;
            decode_spin_rtile:
                ld.global.cg.u32 seen, [$1];
                shr.u32 ep, seen, 8;
                setp.ne.u32 wait_p, ep, $2;
                @wait_p nanosleep.u32 16;
                @wait_p bra decode_spin_rtile;
                ld.global.acquire.gpu.u32 seen, [$1];
                and.b32 $0, seen, 255;
            }
            """,
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _persistent_grid_barrier(
    sync_cnt_ptr: cute.Pointer,
    sync_sense_ptr: cute.Pointer,
    phase_slot: cutlass.Constexpr[int],
    replay_tag: Int32,
    tid: Int32,
    grid_ctas: Int32,
    *,
    do_fence: cutlass.Constexpr[bool] = True,
    slot_stride_bytes: cutlass.Constexpr[int] = 4,
) -> None:
    """Deadlock-free, self-resetting monotonic-tag persistent grid barrier.

    CUDA-graph replay safe with zero host memsets: ``cnt[phase_slot]`` resets
    to 0 on the final arriving CTA BEFORE publishing ``sense[phase_slot] = replay_tag``.
    """
    if const_expr(do_fence):
        fence_acq_rel_gpu()
    cute.arch.sync_threads()
    if tid == Int32(0):
        c_addr = Int64(sync_cnt_ptr.toint()) + Int64(phase_slot * slot_stride_bytes)
        s_addr = Int64(sync_sense_ptr.toint()) + Int64(phase_slot * slot_stride_bytes)
        prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
        if prev == grid_ctas - Int32(1):
            _st_relaxed_gpu_i32(c_addr, Int32(0))
            st_global_release_i32(s_addr, replay_tag)
        else:
            _spin_wait_eq_i32(s_addr, replay_tag)
    cute.arch.sync_threads()


@cute.jit
def _producer_barrier(
    sync_cnt_ptr: cute.Pointer,
    sync_sense_ptr: cute.Pointer,
    phase_slot: cutlass.Constexpr[int],
    replay_tag: Int32,
    is_producer: cutlass.Boolean,
    expected_producers: Int32,
    tid: Int32,
    *,
    do_fence: cutlass.Constexpr[bool] = False,
    slot_stride_bytes: cutlass.Constexpr[int] = 4,
    reset_addr0: Int64 = Int64(0),
    reset_addr1: Int64 = Int64(0),
    reset_addr2: Int64 = Int64(0),
) -> None:
    """Low-contention producer-only persistent barrier (128B cache-line padded)."""
    if expected_producers > Int32(0):
        c_addr = Int64(sync_cnt_ptr.toint()) + Int64(phase_slot * slot_stride_bytes)
        s_addr = Int64(sync_sense_ptr.toint()) + Int64(phase_slot * slot_stride_bytes)
        if is_producer:
            if const_expr(do_fence):
                fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                if prev == expected_producers - Int32(1):
                    _st_relaxed_gpu_i32(c_addr, Int32(0))
                    if reset_addr0 != Int64(0):
                        _st_relaxed_gpu_i32(reset_addr0, Int32(0))
                    if reset_addr1 != Int64(0):
                        _st_relaxed_gpu_i32(reset_addr1, Int32(0))
                    if reset_addr2 != Int64(0):
                        _st_relaxed_gpu_i32(reset_addr2, Int32(0))
                    st_global_release_i32(s_addr, replay_tag)
                else:
                    _spin_wait_eq_i32(s_addr, replay_tag)
        else:
            if tid == Int32(0):
                _spin_wait_eq_i32(s_addr, replay_tag)
        cute.arch.sync_threads()


@cute.jit
def _shared_swiglu_f32(
    g: Float32,
    u: Float32,
    *,
    has_swiglu_limit: cutlass.Constexpr[bool],
    swiglu_limit: cutlass.Constexpr[float],
) -> Float32:
    gv = g
    uv = u
    if const_expr(has_swiglu_limit):
        lim = Float32(swiglu_limit)
        gv = cutlass.min(gv, lim)
        uv = cutlass.max(cutlass.min(uv, lim), -lim)
    return (
        gv * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv, fastmath=True)) * uv
    )


@cute.jit
def _shared_expert_fc1_mxfp8_smem_cta(
    y_fp8_u32: cute.Tensor,
    y_sf_u8: cute.Tensor,
    sh_gu_w_ptr: cute.Pointer,
    sh_gu_s_ptr: cute.Pointer,
    sh_inter_ptr: cute.Pointer,
    smem_base: Int32,  # >= 18 KiB union
    n16_idx: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    max_split_k: cutlass.Constexpr[int] = 1,
    split_k: Int32 = Int32(1),
    k_split: Int32 = Int32(0),
    splitk_scratch_ptr: cute.Pointer | None = None,
    splitk_flags_ptr: cute.Pointer | None = None,
    smem_flag: cute.Tensor | None = None,
    has_swiglu_limit: cutlass.Constexpr[bool] = False,
    swiglu_limit: cutlass.Constexpr[float] = 0.0,
) -> None:
    """MidM (8-warp) SM120 Native Hardware MXFP8 QMMA Shared FC1+SwiGLU (runtime split-K!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    n8 = lane & Int32(1)
    sf_row_off = (q + n8 * Int32(8)) << Int32(2)

    first_n = n16_idx * Int32(16)
    k_blocks4 = (hidden_size // 32 + 3) // 4
    total_k128 = hidden_size // 128
    k128_begin = (k_split * Int32(total_k128)) // split_k
    k128_end = ((k_split + Int32(1)) * Int32(total_k128)) // split_k
    n_k128 = k128_end - k128_begin

    w_base = Int64(sh_gu_w_ptr.toint())
    s_base = Int64(sh_gu_s_ptr.toint())
    out_base = Int64(sh_inter_ptr.toint())
    l2_policy = create_l2_evict_first_policy()

    st_stride = 4352
    n_st = 3
    m_tiles = (rows + Int32(7)) >> Int32(3)
    y_k_words = hidden_size // 4
    y_k_groups = hidden_size // 32

    red_smem = cute.make_tensor(
        cute.make_ptr(
            Float32, smem_base + Int32(13312), cute.AddressSpace.smem, assumed_align=16
        ),
        cute.make_layout((4 * 256,)),
    )
    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8 * 256,)),
    )
    mt_base = Int32(0)
    while mt_base < m_tiles:
        rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
        two_way_k = rem_mt <= Int32(4)
        my_mt = mt_base + ((warp & Int32(3)) if two_way_k else warp)
        my_k_half = (warp >> Int32(2)) if two_way_k else Int32(0)
        active_w = my_mt < m_tiles
        tok = cutlass.min(my_mt * Int32(8) + q, rows - Int32(1))

        for pre_s in cutlass.range_constexpr(n_st - 1):
            if Int32(pre_s) < n_k128:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_s = k128_begin + Int32(pre_s)
                is_up_w = tid >> Int32(7)
                in_w = tid & Int32(127)
                rl = in_w >> Int32(3)
                c16 = in_w & Int32(7)
                sw_off = (
                    (is_up_w << Int32(11))
                    + (rl << Int32(7))
                    + ((c16 ^ (rl & Int32(7))) << Int32(4))
                )
                w_row = is_up_w * Int32(shared_inter) + first_n + rl
                cp_async4_shared_global_l2hint(
                    st_ptr + sw_off,
                    w_base
                    + Int64(w_row) * Int64(hidden_size)
                    + Int64(k_s * Int32(128) + (c16 << Int32(4))),
                    l2_policy,
                )
                if tid < Int32(32):
                    is_up_s = tid >> Int32(4)
                    rl_s = tid & Int32(15)
                    s_row = is_up_s * Int32(shared_inter) + first_n + rl_s
                    cp_async_u32_shared_global_l2hint(
                        st_ptr + Int32(4096) + (tid << Int32(2)),
                        s_base + _f8_128x4_offset(s_row, k_s * Int32(4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()

        ga0, ga1, ga2, ga3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        ua0, ua1, ua2, ua3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k128:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            k_cur = k128_begin + step
            pf_step = step + Int32(n_st - 1)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(n_st - 1)
            if pf_step < n_k128:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_pf = k128_begin + pf_step
                is_up_w = tid >> Int32(7)
                in_w = tid & Int32(127)
                rl = in_w >> Int32(3)
                c16 = in_w & Int32(7)
                sw_off = (
                    (is_up_w << Int32(11))
                    + (rl << Int32(7))
                    + ((c16 ^ (rl & Int32(7))) << Int32(4))
                )
                w_row = is_up_w * Int32(shared_inter) + first_n + rl
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw_off,
                    w_base
                    + Int64(w_row) * Int64(hidden_size)
                    + Int64(k_pf * Int32(128) + (c16 << Int32(4))),
                    l2_policy,
                )
                if tid < Int32(32):
                    is_up_s = tid >> Int32(4)
                    rl_s = tid & Int32(15)
                    s_row = is_up_s * Int32(shared_inter) + first_n + rl_s
                    cp_async_u32_shared_global_l2hint(
                        pf_ptr + Int32(4096) + (tid << Int32(2)),
                        s_base + _f8_128x4_offset(s_row, k_pf * Int32(4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(n_st - 1)
            else:
                if n_k128 - Int32(1) - step >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            sfa_g = ld_shared_u32(cur_ptr + Int32(4096) + sf_row_off)
            sfa_u = ld_shared_u32(cur_ptr + Int32(4160) + sf_row_off)
            sf_row_base = Int64(tok) * Int64(y_k_groups) + Int64(k_cur * Int32(4))
            sfb_w = Uint32(0)
            if active_w:
                for kb_s in cutlass.range_constexpr(4):
                    sfb_w = sfb_w | (
                        y_sf_u8[sf_row_base + Int64(kb_s)].to(Uint32)
                        << Uint32(kb_s * 8)
                    )
            q_sw = q << Int32(4)
            c_b = c << Int32(2)
            for kb in cutlass.range_constexpr(4):
                if active_w and ((not two_way_k) or (my_k_half == Int32(kb >> 1))):
                    w_k_off = Int64(tok) * Int64(y_k_words) + Int64(
                        k_cur * Int32(32) + Int32(kb * 8) + c
                    )
                    b0 = Uint32(y_fp8_u32[w_k_off])
                    b1 = Uint32(y_fp8_u32[w_k_off + Int64(4)])
                    sw0 = (Int32(kb * 32) ^ q_sw) + c_b
                    sw1 = (Int32(kb * 32 + 16) ^ q_sw) + c_b
                    a0 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw0)
                    a2 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw1)
                    a1 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw0)
                    a3 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw1)
                    ga0, ga1, ga2, ga3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        ga0,
                        ga1,
                        ga2,
                        ga3,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        sfa_g,
                        sfb_w,
                        bid_a=kb,
                        bid_b=kb,
                    )
                    a0 = ld_shared_u32(cur_ptr + Int32(2048) + (q << Int32(7)) + sw0)
                    a2 = ld_shared_u32(cur_ptr + Int32(2048) + (q << Int32(7)) + sw1)
                    a1 = ld_shared_u32(
                        cur_ptr + Int32(2048) + ((q + Int32(8)) << Int32(7)) + sw0
                    )
                    a3 = ld_shared_u32(
                        cur_ptr + Int32(2048) + ((q + Int32(8)) << Int32(7)) + sw1
                    )
                    ua0, ua1, ua2, ua3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        ua0,
                        ua1,
                        ua2,
                        ua3,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        sfa_u,
                        sfb_w,
                        bid_a=kb,
                        bid_b=kb,
                    )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(n_st):
                cur_st = Int32(0)

        if two_way_k:
            if warp >= Int32(4):
                rb = (warp & Int32(3)) * Int32(256) + lane * Int32(8)
                red_smem[rb + Int32(0)] = ga0
                red_smem[rb + Int32(1)] = ga1
                red_smem[rb + Int32(2)] = ga2
                red_smem[rb + Int32(3)] = ga3
                red_smem[rb + Int32(4)] = ua0
                red_smem[rb + Int32(5)] = ua1
                red_smem[rb + Int32(6)] = ua2
                red_smem[rb + Int32(7)] = ua3
            cute.arch.sync_threads()
            if warp < rem_mt:
                rb = warp * Int32(256) + lane * Int32(8)
                ga0, ga1, ga2, ga3 = (
                    ga0 + red_smem[rb],
                    ga1 + red_smem[rb + Int32(1)],
                    ga2 + red_smem[rb + Int32(2)],
                    ga3 + red_smem[rb + Int32(3)],
                )
                ua0, ua1, ua2, ua3 = (
                    ua0 + red_smem[rb + Int32(4)],
                    ua1 + red_smem[rb + Int32(5)],
                    ua2 + red_smem[rb + Int32(6)],
                    ua3 + red_smem[rb + Int32(7)],
                )

        if warp < rem_mt:
            mt_cur = mt_base + warp
            direct_write = (
                cutlass.Boolean(True)
                if const_expr(max_split_k == 1)
                else (split_k == Int32(1))
            )
            if direct_write:
                r_lo_abs = mt_cur * Int32(8) + c * Int32(2)
                ov0 = _shared_swiglu_f32(
                    ga0,
                    ua0,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ov1 = _shared_swiglu_f32(
                    ga1,
                    ua1,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ov2 = _shared_swiglu_f32(
                    ga2,
                    ua2,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ov3 = _shared_swiglu_f32(
                    ga3,
                    ua3,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                p0, p1, p2, p3, q0, q1, q2, q3 = _warp_pack_m16n8_bf16_row(ov0, ov2, c)
                r0, r1, r2, r3, s0, s1, s2, s3 = _warp_pack_m16n8_bf16_row(ov1, ov3, c)
                if r_lo_abs < rows:
                    d0 = out_base + (
                        Int64(r_lo_abs) * Int64(shared_inter) + Int64(first_n)
                    ) * Int64(2)
                    if q == Int32(0):
                        st_global_v4_u32(d0, p0, p1, p2, p3)
                    if q == Int32(2):
                        st_global_v4_u32(d0 + Int64(16), q0, q1, q2, q3)
                if r_lo_abs + Int32(1) < rows:
                    d1 = out_base + (
                        Int64(r_lo_abs + Int32(1)) * Int64(shared_inter)
                        + Int64(first_n)
                    ) * Int64(2)
                    if q == Int32(0):
                        st_global_v4_u32(d1, r0, r1, r2, r3)
                    if q == Int32(2):
                        st_global_v4_u32(d1 + Int64(16), s0, s1, s2, s3)
            else:
                wb = warp * Int32(256)
                r_lo = c * Int32(2)
                ep_smem[wb + r_lo * Int32(16) + q] = ga0
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + q] = ga1
                ep_smem[wb + r_lo * Int32(16) + q + Int32(8)] = ga2
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)] = ga3
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + q] = ua0
                ep_smem[wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + q] = ua1
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + q + Int32(8)] = ua2
                ep_smem[
                    wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = ua3
                cute.arch.sync_warp()
                lr = lane >> Int32(2)
                if mt_cur * Int32(8) + lr < rows:
                    e4 = lane * Int32(4)
                    sp_base = Int64(splitk_scratch_ptr.toint()) + (
                        (Int64(n16_idx) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_cur)
                    ) * Int64(256 * 4)
                    st_global_v4_f32(
                        sp_base + Int64(e4) * Int64(4),
                        ep_smem[wb + e4],
                        ep_smem[wb + e4 + Int32(1)],
                        ep_smem[wb + e4 + Int32(2)],
                        ep_smem[wb + e4 + Int32(3)],
                    )
                    st_global_v4_f32(
                        sp_base + Int64(Int32(128) + e4) * Int64(4),
                        ep_smem[wb + Int32(128) + e4],
                        ep_smem[wb + Int32(128) + e4 + Int32(1)],
                        ep_smem[wb + Int32(128) + e4 + Int32(2)],
                        ep_smem[wb + Int32(128) + e4 + Int32(3)],
                    )
        cute.arch.sync_threads()
        mt_base += Int32(8)

    if const_expr(max_split_k > 1):
        if split_k > Int32(1):
            cute.arch.sync_threads()
            if tid == Int32(0):
                f_addr = Int64(splitk_flags_ptr.toint()) + Int64(n16_idx) * Int64(128)
                prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                if prev == split_k - Int32(1):
                    _st_relaxed_gpu_i32(f_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                    n16_idx
                ) * Int64(split_k) * Int64(m_tiles) * Int64(256 * 4)
                split_stride_bytes = Int64(m_tiles) * Int64(256 * 4)
                mt_r = warp
                while mt_r < m_tiles:
                    if lane < Int32(16):
                        lr = lane >> Int32(1)
                        half_n = lane & Int32(1)
                        r_abs = mt_r * Int32(8) + lr
                        if r_abs < rows:
                            g0, g1, g2, g3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            g4, g5, g6, g7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            u0, u1, u2, u3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            u4, u5, u6, u7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            ge_off = Int64(
                                mt_r * Int32(256) + lr * Int32(16) + half_n * Int32(8)
                            ) * Int64(4)
                            ue_off = ge_off + Int64(128 * 4)
                            sp = Int32(0)
                            while sp < split_k:
                                sp_p = tile_sp_base + Int64(sp) * split_stride_bytes
                                vg0, vg1, vg2, vg3 = _ld_global_cg_v4_f32(sp_p + ge_off)
                                vg4, vg5, vg6, vg7 = _ld_global_cg_v4_f32(
                                    sp_p + ge_off + Int64(16)
                                )
                                vu0, vu1, vu2, vu3 = _ld_global_cg_v4_f32(sp_p + ue_off)
                                vu4, vu5, vu6, vu7 = _ld_global_cg_v4_f32(
                                    sp_p + ue_off + Int64(16)
                                )
                                g0, g1, g2, g3 = g0 + vg0, g1 + vg1, g2 + vg2, g3 + vg3
                                g4, g5, g6, g7 = g4 + vg4, g5 + vg5, g6 + vg6, g7 + vg7
                                u0, u1, u2, u3 = u0 + vu0, u1 + vu1, u2 + vu2, u3 + vu3
                                u4, u5, u6, u7 = u4 + vu4, u5 + vu5, u6 + vu6, u7 + vu7
                                sp += Int32(1)
                            ov0 = _shared_swiglu_f32(
                                g0,
                                u0,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov1 = _shared_swiglu_f32(
                                g1,
                                u1,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov2 = _shared_swiglu_f32(
                                g2,
                                u2,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov3 = _shared_swiglu_f32(
                                g3,
                                u3,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov4 = _shared_swiglu_f32(
                                g4,
                                u4,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov5 = _shared_swiglu_f32(
                                g5,
                                u5,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov6 = _shared_swiglu_f32(
                                g6,
                                u6,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov7 = _shared_swiglu_f32(
                                g7,
                                u7,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            col = first_n + half_n * Int32(8)
                            st_global_v4_u32(
                                out_base
                                + (Int64(r_abs) * Int64(shared_inter) + Int64(col))
                                * Int64(2),
                                pack_f32x2_to_bfloat2(ov0, ov1),
                                pack_f32x2_to_bfloat2(ov2, ov3),
                                pack_f32x2_to_bfloat2(ov4, ov5),
                                pack_f32x2_to_bfloat2(ov6, ov7),
                            )
                    mt_r += Int32(8)
                cute.arch.sync_threads()
        else:
            if const_expr(smem_flag is not None):
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
            cute.arch.sync_threads()
    else:
        if const_expr(smem_flag is not None):
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
        cute.arch.sync_threads()


@cute.jit
def _shared_expert_fc1_mxfp8_smallm_cta(
    y_fp8_u32: cute.Tensor,
    y_sf_u8: cute.Tensor,
    sh_gu_w_ptr: cute.Pointer,
    sh_gu_s_ptr: cute.Pointer,
    sh_inter_ptr: cute.Pointer,
    smem_base: Int32,  # >= 14 KiB union (3 x 4352 = 13,056 B)
    n16_idx: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    max_split_k: cutlass.Constexpr[int] = 4,
    split_k: Int32 = Int32(1),
    k_split: Int32 = Int32(0),
    splitk_scratch_ptr: cute.Pointer | None = None,
    splitk_flags_ptr: cute.Pointer | None = None,
    smem_flag: cute.Tensor | None = None,
    has_swiglu_limit: cutlass.Constexpr[bool] = False,
    swiglu_limit: cutlass.Constexpr[float] = 0.0,
    do_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """SmallM (4-warp) SM120 Native Hardware MXFP8 QMMA Shared FC1+SwiGLU (3-stage cp.async4, runtime split-K!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    n8 = lane & Int32(1)
    sf_row_off = (q + n8 * Int32(8)) << Int32(2)
    warp_shift = (warp << Int32(3)).to(Uint32)
    sw0 = ((warp << Int32(5)) ^ (q << Int32(4))) + (c << Int32(2))
    sw1 = (((warp << Int32(5)) + Int32(16)) ^ (q << Int32(4))) + (c << Int32(2))

    first_n = n16_idx * Int32(16)
    k_blocks4 = (hidden_size // 32 + 3) // 4
    total_k128 = hidden_size // 128
    k128_begin = (k_split * Int32(total_k128)) // split_k
    k128_end = ((k_split + Int32(1)) * Int32(total_k128)) // split_k
    n_k128 = k128_end - k128_begin

    w_base = Int64(sh_gu_w_ptr.toint())
    s_base = Int64(sh_gu_s_ptr.toint())
    out_base = Int64(sh_inter_ptr.toint())
    l2_policy = create_l2_evict_first_policy()

    st_stride = 4352
    n_st = 3
    m_tiles = (rows + Int32(7)) >> Int32(3)
    y_k_words = hidden_size // 4
    y_k_groups = hidden_size // 32
    rl_st = tid >> Int32(3)
    c16_st = tid & Int32(7)
    sw_row_st = (rl_st << Int32(7)) + ((c16_st ^ (rl_st & Int32(7))) << Int32(4))

    smem_partials = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((2 * 4 * 128,)),
    )

    mt = Int32(0)
    while mt < m_tiles:
        has_mt1 = (mt + Int32(1)) < m_tiles
        tok0 = cutlass.min(mt * Int32(8) + q, rows - Int32(1))
        tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + q, rows - Int32(1))

        for pre_s in cutlass.range_constexpr(n_st - 1):
            if Int32(pre_s) < n_k128:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_s = k128_begin + Int32(pre_s)
                k_off = Int64(k_s * Int32(128) + (c16_st << Int32(4)))
                cp_async4_shared_global_l2hint(
                    st_ptr + sw_row_st,
                    w_base + Int64(first_n + rl_st) * Int64(hidden_size) + k_off,
                    l2_policy,
                )
                cp_async4_shared_global_l2hint(
                    st_ptr + Int32(2048) + sw_row_st,
                    w_base
                    + Int64(Int32(shared_inter) + first_n + rl_st) * Int64(hidden_size)
                    + k_off,
                    l2_policy,
                )
                if tid < Int32(32):
                    is_up_s = tid >> Int32(4)
                    rl_s = tid & Int32(15)
                    s_row = is_up_s * Int32(shared_inter) + first_n + rl_s
                    cp_async_u32_shared_global_l2hint(
                        st_ptr + Int32(4096) + (tid << Int32(2)),
                        s_base + _f8_128x4_offset(s_row, k_s * Int32(4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()

        g0_0, g0_1, g0_2, g0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        g1_0, g1_1, g1_2, g1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        u0_0, u0_1, u0_2, u0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        u1_0, u1_1, u1_2, u1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k128:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            k_cur = k128_begin + step
            pf_step = step + Int32(n_st - 1)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(n_st - 1)
            if pf_step < n_k128:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_pf = k128_begin + pf_step
                k_off = Int64(k_pf * Int32(128) + (c16_st << Int32(4)))
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw_row_st,
                    w_base + Int64(first_n + rl_st) * Int64(hidden_size) + k_off,
                    l2_policy,
                )
                cp_async4_shared_global_l2hint(
                    pf_ptr + Int32(2048) + sw_row_st,
                    w_base
                    + Int64(Int32(shared_inter) + first_n + rl_st) * Int64(hidden_size)
                    + k_off,
                    l2_policy,
                )
                if tid < Int32(32):
                    is_up_s = tid >> Int32(4)
                    rl_s = tid & Int32(15)
                    s_row = is_up_s * Int32(shared_inter) + first_n + rl_s
                    cp_async_u32_shared_global_l2hint(
                        pf_ptr + Int32(4096) + (tid << Int32(2)),
                        s_base + _f8_128x4_offset(s_row, k_pf * Int32(4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(n_st - 1)
            else:
                if n_k128 - Int32(1) - step >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Each warp w owns kb = warp (K32 slice) with byte-0 scale selection (bid_a=0, bid_b=0)!
            sfa_g = (
                ld_shared_u32(cur_ptr + Int32(4096) + sf_row_off) >> warp_shift
            ) & Uint32(0xFF)
            sfa_u = (
                ld_shared_u32(cur_ptr + Int32(4160) + sf_row_off) >> warp_shift
            ) & Uint32(0xFF)
            k_g_idx = Int64(k_cur * Int32(4) + warp)
            k_w_idx = Int64(k_cur * Int32(32) + (warp << Int32(3)) + c)
            sfb0 = y_sf_u8[Int64(tok0) * Int64(y_k_groups) + k_g_idx].to(Uint32)
            w0_off = Int64(tok0) * Int64(y_k_words) + k_w_idx
            b0_0 = Uint32(y_fp8_u32[w0_off])
            b1_0 = Uint32(y_fp8_u32[w0_off + Int64(4)])

            a0 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw0)
            a2 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw1)
            a1 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw0)
            a3 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw1)
            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                g0_0,
                g0_1,
                g0_2,
                g0_3,
                a0,
                a1,
                a2,
                a3,
                b0_0,
                b1_0,
                sfa_g,
                sfb0,
                bid_a=0,
                bid_b=0,
            )
            if has_mt1:
                sfb1 = y_sf_u8[Int64(tok1) * Int64(y_k_groups) + k_g_idx].to(Uint32)
                w1_off = Int64(tok1) * Int64(y_k_words) + k_w_idx
                b0_1 = Uint32(y_fp8_u32[w1_off])
                b1_1 = Uint32(y_fp8_u32[w1_off + Int64(4)])
                g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    g1_0,
                    g1_1,
                    g1_2,
                    g1_3,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_1,
                    b1_1,
                    sfa_g,
                    sfb1,
                    bid_a=0,
                    bid_b=0,
                )

            a0 = ld_shared_u32(cur_ptr + Int32(2048) + (q << Int32(7)) + sw0)
            a2 = ld_shared_u32(cur_ptr + Int32(2048) + (q << Int32(7)) + sw1)
            a1 = ld_shared_u32(
                cur_ptr + Int32(2048) + ((q + Int32(8)) << Int32(7)) + sw0
            )
            a3 = ld_shared_u32(
                cur_ptr + Int32(2048) + ((q + Int32(8)) << Int32(7)) + sw1
            )
            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                u0_0,
                u0_1,
                u0_2,
                u0_3,
                a0,
                a1,
                a2,
                a3,
                b0_0,
                b1_0,
                sfa_u,
                sfb0,
                bid_a=0,
                bid_b=0,
            )
            if has_mt1:
                sfb1 = y_sf_u8[Int64(tok1) * Int64(y_k_groups) + k_g_idx].to(Uint32)
                w1_off = Int64(tok1) * Int64(y_k_words) + k_w_idx
                b0_1 = Uint32(y_fp8_u32[w1_off])
                b1_1 = Uint32(y_fp8_u32[w1_off + Int64(4)])
                u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    u1_0,
                    u1_1,
                    u1_2,
                    u1_3,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_1,
                    b1_1,
                    sfa_u,
                    sfb1,
                    bid_a=0,
                    bid_b=0,
                )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(n_st):
                cur_st = Int32(0)

        w_off_g = warp * Int32(128)
        w_off_u = (Int32(4) + warp) * Int32(128)
        r_lo = c * Int32(2)
        for sub in cutlass.range_constexpr(2):
            if True if const_expr(sub == 0) else has_mt1:
                mt_cur = mt + Int32(sub)
                gt0 = g0_0 if const_expr(sub == 0) else g1_0
                gt1 = g0_1 if const_expr(sub == 0) else g1_1
                gt2 = g0_2 if const_expr(sub == 0) else g1_2
                gt3 = g0_3 if const_expr(sub == 0) else g1_3
                ut0 = u0_0 if const_expr(sub == 0) else u1_0
                ut1 = u0_1 if const_expr(sub == 0) else u1_1
                ut2 = u0_2 if const_expr(sub == 0) else u1_2
                ut3 = u0_3 if const_expr(sub == 0) else u1_3
                smem_partials[w_off_g + r_lo * Int32(16) + q] = gt0
                smem_partials[w_off_g + (r_lo + Int32(1)) * Int32(16) + q] = gt1
                smem_partials[w_off_g + r_lo * Int32(16) + q + Int32(8)] = gt2
                smem_partials[
                    w_off_g + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = gt3
                smem_partials[w_off_u + r_lo * Int32(16) + q] = ut0
                smem_partials[w_off_u + (r_lo + Int32(1)) * Int32(16) + q] = ut1
                smem_partials[w_off_u + r_lo * Int32(16) + q + Int32(8)] = ut2
                smem_partials[
                    w_off_u + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = ut3
                cute.arch.sync_threads()

                if True if const_expr(max_split_k == 1) else (split_k == Int32(1)):
                    if tid < Int32(16):
                        lr = tid >> Int32(1)
                        half_n = tid & Int32(1)
                        r_abs = mt_cur * Int32(8) + lr
                        if r_abs < rows:
                            g0, g1, g2, g3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            g4, g5, g6, g7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            u0, u1, u2, u3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            u4, u5, u6, u7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            for w in cutlass.range_constexpr(4):
                                off_b = lr * Int32(16) + half_n * Int32(8)
                                bg = Int32(w * 128) + off_b
                                bu = Int32((4 + w) * 128) + off_b
                                g0, g1, g2, g3 = (
                                    g0 + smem_partials[bg],
                                    g1 + smem_partials[bg + Int32(1)],
                                    g2 + smem_partials[bg + Int32(2)],
                                    g3 + smem_partials[bg + Int32(3)],
                                )
                                g4, g5, g6, g7 = (
                                    g4 + smem_partials[bg + Int32(4)],
                                    g5 + smem_partials[bg + Int32(5)],
                                    g6 + smem_partials[bg + Int32(6)],
                                    g7 + smem_partials[bg + Int32(7)],
                                )
                                u0, u1, u2, u3 = (
                                    u0 + smem_partials[bu],
                                    u1 + smem_partials[bu + Int32(1)],
                                    u2 + smem_partials[bu + Int32(2)],
                                    u3 + smem_partials[bu + Int32(3)],
                                )
                                u4, u5, u6, u7 = (
                                    u4 + smem_partials[bu + Int32(4)],
                                    u5 + smem_partials[bu + Int32(5)],
                                    u6 + smem_partials[bu + Int32(6)],
                                    u7 + smem_partials[bu + Int32(7)],
                                )
                            ov0 = _shared_swiglu_f32(
                                g0,
                                u0,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov1 = _shared_swiglu_f32(
                                g1,
                                u1,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov2 = _shared_swiglu_f32(
                                g2,
                                u2,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov3 = _shared_swiglu_f32(
                                g3,
                                u3,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov4 = _shared_swiglu_f32(
                                g4,
                                u4,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov5 = _shared_swiglu_f32(
                                g5,
                                u5,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov6 = _shared_swiglu_f32(
                                g6,
                                u6,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov7 = _shared_swiglu_f32(
                                g7,
                                u7,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            col = first_n + half_n * Int32(8)
                            st_global_v4_u32(
                                out_base
                                + (Int64(r_abs) * Int64(shared_inter) + Int64(col))
                                * Int64(2),
                                pack_f32x2_to_bfloat2(ov0, ov1),
                                pack_f32x2_to_bfloat2(ov2, ov3),
                                pack_f32x2_to_bfloat2(ov4, ov5),
                                pack_f32x2_to_bfloat2(ov6, ov7),
                            )
                else:
                    sp_base = Int64(splitk_scratch_ptr.toint()) + (
                        (Int64(n16_idx) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_cur)
                    ) * Int64(256 * 4)
                    if tid < Int32(64):
                        is_u = tid >> Int32(5)
                        in_u = tid & Int32(31)
                        lr = in_u >> Int32(2)
                        if mt_cur * Int32(8) + lr < rows:
                            e4 = in_u * Int32(4)
                            s0, s1, s2, s3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            for w in cutlass.range_constexpr(4):
                                s_idx = (Int32(w) + is_u * Int32(4)) * Int32(128) + e4
                                s0, s1, s2, s3 = (
                                    s0 + smem_partials[s_idx],
                                    s1 + smem_partials[s_idx + Int32(1)],
                                    s2 + smem_partials[s_idx + Int32(2)],
                                    s3 + smem_partials[s_idx + Int32(3)],
                                )
                            st_global_v4_f32(
                                sp_base + (is_u * Int32(128) + e4) * Int32(4),
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                cute.arch.sync_threads()
        mt += Int32(2)

    if const_expr(max_split_k > 1):
        if split_k > Int32(1):
            cute.arch.sync_threads()
            if tid == Int32(0):
                f_addr = Int64(splitk_flags_ptr.toint()) + Int64(n16_idx) * Int64(128)
                prev = _atomic_add_release_gpu_i32(f_addr, Int32(1))
                if prev == split_k - Int32(1):
                    _st_relaxed_gpu_i32(f_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                    n16_idx
                ) * Int64(split_k) * Int64(m_tiles) * Int64(256 * 4)
                split_stride_bytes = Int64(m_tiles) * Int64(256 * 4)
                mt_r = Int32(0)
                while mt_r < m_tiles:
                    if tid < Int32(16):
                        lr = tid >> Int32(1)
                        half_n = tid & Int32(1)
                        r_abs = mt_r * Int32(8) + lr
                        if r_abs < rows:
                            g0, g1, g2, g3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            g4, g5, g6, g7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            u0, u1, u2, u3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            u4, u5, u6, u7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            ge_off = Int64(
                                mt_r * Int32(256) + lr * Int32(16) + half_n * Int32(8)
                            ) * Int64(4)
                            ue_off = ge_off + Int64(128 * 4)
                            sp = Int32(0)
                            while sp < split_k:
                                sp_p = tile_sp_base + Int64(sp) * split_stride_bytes
                                vg0, vg1, vg2, vg3 = _ld_global_cg_v4_f32(sp_p + ge_off)
                                vg4, vg5, vg6, vg7 = _ld_global_cg_v4_f32(
                                    sp_p + ge_off + Int64(16)
                                )
                                vu0, vu1, vu2, vu3 = _ld_global_cg_v4_f32(sp_p + ue_off)
                                vu4, vu5, vu6, vu7 = _ld_global_cg_v4_f32(
                                    sp_p + ue_off + Int64(16)
                                )
                                g0, g1, g2, g3 = g0 + vg0, g1 + vg1, g2 + vg2, g3 + vg3
                                g4, g5, g6, g7 = g4 + vg4, g5 + vg5, g6 + vg6, g7 + vg7
                                u0, u1, u2, u3 = u0 + vu0, u1 + vu1, u2 + vu2, u3 + vu3
                                u4, u5, u6, u7 = u4 + vu4, u5 + vu5, u6 + vu6, u7 + vu7
                                sp += Int32(1)
                            ov0 = _shared_swiglu_f32(
                                g0,
                                u0,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov1 = _shared_swiglu_f32(
                                g1,
                                u1,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov2 = _shared_swiglu_f32(
                                g2,
                                u2,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov3 = _shared_swiglu_f32(
                                g3,
                                u3,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov4 = _shared_swiglu_f32(
                                g4,
                                u4,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov5 = _shared_swiglu_f32(
                                g5,
                                u5,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov6 = _shared_swiglu_f32(
                                g6,
                                u6,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            ov7 = _shared_swiglu_f32(
                                g7,
                                u7,
                                has_swiglu_limit=has_swiglu_limit,
                                swiglu_limit=swiglu_limit,
                            )
                            col = first_n + half_n * Int32(8)
                            st_global_v4_u32(
                                out_base
                                + (Int64(r_abs) * Int64(shared_inter) + Int64(col))
                                * Int64(2),
                                pack_f32x2_to_bfloat2(ov0, ov1),
                                pack_f32x2_to_bfloat2(ov2, ov3),
                                pack_f32x2_to_bfloat2(ov4, ov5),
                                pack_f32x2_to_bfloat2(ov6, ov7),
                            )
                    mt_r += Int32(1)
                cute.arch.sync_threads()
                if const_expr(do_fence):
                    if tid == Int32(0):
                        _fence_release_gpu()
                    cute.arch.sync_threads()
        else:
            if tid == Int32(0):
                if const_expr(do_fence):
                    _fence_release_gpu()
                if const_expr(smem_flag is not None):
                    smem_flag[0] = Int32(1)
            cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            if const_expr(do_fence):
                _fence_release_gpu()
            if const_expr(smem_flag is not None):
                smem_flag[0] = Int32(1)
        cute.arch.sync_threads()


@cute.jit
def _shared_expert_down_n64_cta(
    sh_inter_ptr: cute.Pointer,
    sh_down_w_ptr: cute.Pointer,
    sh_down_s_ptr: cute.Pointer,
    sh_out_ptr: cute.Pointer,
    smem_partials: cute.Tensor,  # Float32[warps * 128]
    tile_t: Int32,  # 0 .. num_tiles - 1
    sub_block: Int32,  # 0..3 when n_sub_blocks=4 (N64), 0..1 when n_sub_blocks=8 (N128)
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    n_sub_blocks: Int32 = Int32(4),
    mt_group: cutlass.Constexpr[int] = 2,
    do_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """MXFP8 Shared Expert Down (N32/N64/N128) with Blackwell 256-bit v8 K=128 + clean K64 tail."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)

    k_blocks4 = (shared_inter // 32 + 3) // 4
    k_chunks = shared_inter // 64
    max_steps = (k_chunks + num_warps - 1) // num_warps
    w_base = Int64(sh_down_w_ptr.toint())
    s_base = Int64(sh_down_s_ptr.toint())
    x_base = Int64(sh_inter_ptr.toint())
    x_row_bytes = Int64(shared_inter * 2)
    out_base = Int64(sh_out_ptr.toint())
    l2_policy = create_l2_evict_first_policy()
    cols_per_sub = n_sub_blocks * Int32(16)

    n16_sub = Int32(0)
    while n16_sub < n_sub_blocks:
        first_n = (
            tile_t * Int32(TILE_COLS) + sub_block * cols_per_sub + n16_sub * Int32(16)
        )
        row_a = first_n + group
        row_b = first_n + group + Int32(8)
        row_a_w = w_base + Int64(row_a) * Int64(shared_inter)
        row_b_w = w_base + Int64(row_b) * Int64(shared_inter)
        m_tiles = (rows + Int32(7)) >> Int32(3)
        mt = Int32(0)
        while mt < m_tiles:
            has_mt1 = (mt + Int32(1)) < m_tiles
            tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
            tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
            x_row0 = x_base + Int64(tok0) * x_row_bytes
            x_row1 = x_base + Int64(tok1) * x_row_bytes
            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            k128_chunks = shared_inter // 128
            has_k64_tail = (shared_inter % 128) == 64
            if const_expr(k128_chunks > 0):
                # Blackwell 256-bit v8 K128 bulk (half the scale loads, 2x wider bursts, 0 spills)!
                k128 = warp
                while k128 < Int32(k128_chunks):
                    k_col = k128 * Int32(128) + quad * Int32(32)
                    sf_g = k128 * Int32(4) + quad
                    pa = _load_weight_v8_u32(row_a_w + Int64(k_col), False)
                    pb = _load_weight_v8_u32(row_b_w + Int64(k_col), False)
                    sa = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, sf_g, k_blocks4), False
                        )
                    )
                    sb = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, sf_g, k_blocks4), False
                        )
                    )
                    x_off0 = Int64(k_col) * Int64(2)
                    for quarter in cutlass.range_constexpr(4):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa[quarter * 2], sa)
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa[quarter * 2 + 1], sa
                        )
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb[quarter * 2], sb)
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb[quarter * 2 + 1], sb
                        )
                        h_off = x_off0 + Int64(quarter * 16)
                        x0, x1, x2, x3 = _load_v4_u32(x_row0 + h_off, True)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                        if has_mt1:
                            x0, x1, x2, x3 = _load_v4_u32(x_row1 + h_off, True)
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                            )
                    k128 += Int32(num_warps)
            if const_expr(has_k64_tail):
                if warp == Int32(0):
                    k_col = Int32(k128_chunks * 128) + quad * Int32(16)
                    sf_g = Int32(k128_chunks * 4) + (quad >> Int32(1))
                    w_off = Int64(k_col)
                    x_off = Int64(k_col) * Int64(2)
                    pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                        row_a_w + w_off, False, l2_policy
                    )
                    pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                        row_b_w + w_off, False, l2_policy
                    )
                    sa = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, sf_g, k_blocks4), False
                        )
                    )
                    sb = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, sf_g, k_blocks4), False
                        )
                    )
                    for half in cutlass.range_constexpr(2):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa0 if const_expr(half == 0) else pa2, sa
                        )
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa1 if const_expr(half == 0) else pa3, sa
                        )
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb0 if const_expr(half == 0) else pb2, sb
                        )
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb1 if const_expr(half == 0) else pb3, sb
                        )
                        h_off = x_off + Int64(half * 16)
                        x0, x1, x2, x3 = _load_v4_u32(x_row0 + h_off, True)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                        if has_mt1:
                            x0, x1, x2, x3 = _load_v4_u32(x_row1 + h_off, True)
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                            )

            w_off_s = warp * Int32(128)
            r_lo = quad * Int32(2)
            for sub in cutlass.range_constexpr(2):
                if True if const_expr(sub == 0) else has_mt1:
                    mt_cur = mt + Int32(sub)
                    t0 = a0 if const_expr(sub == 0) else b0
                    t1 = a1 if const_expr(sub == 0) else b1
                    t2 = a2 if const_expr(sub == 0) else b2
                    t3 = a3 if const_expr(sub == 0) else b3
                    smem_partials[w_off_s + r_lo * Int32(16) + group] = t0
                    smem_partials[w_off_s + (r_lo + Int32(1)) * Int32(16) + group] = t1
                    smem_partials[w_off_s + r_lo * Int32(16) + group + Int32(8)] = t2
                    smem_partials[
                        w_off_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                    ] = t3
                    cute.arch.sync_threads()

                    if tid < Int32(16):
                        lr = tid >> Int32(1)
                        half_n = tid & Int32(1)
                        r_abs = mt_cur * Int32(8) + lr
                        if r_abs < rows:
                            f0, f1, f2, f3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            f4, f5, f6, f7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            for w in cutlass.range_constexpr(num_warps):
                                s_idx = (
                                    Int32(w * 128) + lr * Int32(16) + half_n * Int32(8)
                                )
                                f0 = f0 + smem_partials[s_idx + Int32(0)]
                                f1 = f1 + smem_partials[s_idx + Int32(1)]
                                f2 = f2 + smem_partials[s_idx + Int32(2)]
                                f3 = f3 + smem_partials[s_idx + Int32(3)]
                                f4 = f4 + smem_partials[s_idx + Int32(4)]
                                f5 = f5 + smem_partials[s_idx + Int32(5)]
                                f6 = f6 + smem_partials[s_idx + Int32(6)]
                                f7 = f7 + smem_partials[s_idx + Int32(7)]
                            p0 = pack_f32x2_to_bfloat2(f0, f1)
                            p1 = pack_f32x2_to_bfloat2(f2, f3)
                            p2 = pack_f32x2_to_bfloat2(f4, f5)
                            p3 = pack_f32x2_to_bfloat2(f6, f7)
                            col = first_n + half_n * Int32(8)
                            st_global_v4_u32(
                                out_base
                                + (Int64(r_abs) * Int64(hidden_size) + Int64(col))
                                * Int64(2),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                    cute.arch.sync_threads()
            mt += Int32(2)
        n16_sub += Int32(1)
    if const_expr(do_fence):
        cute.arch.sync_threads()
        if tid == Int32(0):
            _fence_release_gpu()
        cute.arch.sync_threads()


@cute.jit
def _shared_expert_down_midm_smem_cta(
    sh_inter_ptr: cute.Pointer,
    sh_down_w_ptr: cute.Pointer,
    sh_down_s_ptr: cute.Pointer,
    sh_out_ptr: cute.Pointer,
    smem_base: Int32,  # >= 22 KiB union (4 x 4352 + 4096 red_smem = 21,504 B, no bf16_buf!)
    tile_t: Int32,  # 0 .. num_tiles - 1
    sub_n64: Int32,  # 0..3 (N64 = 2 x N32 per CTA -> 80 CTAs!)
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    use_mxfp8_mma: cutlass.Constexpr[bool] = False,
    prequant_mxfp8_in: cutlass.Constexpr[bool] = False,
    max_tokens: cutlass.Constexpr[int] = 64,
) -> None:
    """MidM (8-warp) 4-stage XOR-swizzled N32 Shared Down (W8A16 or SM120 MXFP8 QMMA!).

    Deletes the old 8 KiB BF16 SMEM buffer & middle ``bar.sync``, uses 4-stage
    ``cp.async4`` with 16B XOR swizzle (0 bank conflicts!), and when
    ``use_mxfp8_mma=True, prequant_mxfp8_in=True`` consumes pre-quantized E4M3 +
    4B-aligned UE8M0 scales directly from ``shared_inter_off`` (0 inline quant!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n8_sf = lane & Int32(1)

    k_blocks4 = (shared_inter // 32 + 3) // 4
    k128_full = shared_inter // 128
    has_k64_tail = (shared_inter % 128) == 64
    n_k_steps = k128_full + (1 if has_k64_tail else 0)
    sh_sf_stride = ((shared_inter // 32 + 3) // 4) * 4
    w_base = Int64(sh_down_w_ptr.toint())
    s_base = Int64(sh_down_s_ptr.toint())
    x_base = Int64(sh_inter_ptr.toint())
    x_sf_base = x_base + Int64(((max_tokens * shared_inter + 15) // 16) * 16)
    x_row_bytes = Int64(shared_inter * 2)
    out_base = Int64(sh_out_ptr.toint())
    l2_policy = create_l2_evict_first_policy()

    st_stride = 4352
    n_st = 4
    red_smem = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(n_st * st_stride),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((4 * 256,)),
    )
    rl_cp = tid >> Int32(3)  # 0..31
    cp_col16 = tid & Int32(7)  # 0..7
    cp_swiz_off = (rl_cp << Int32(7)) + (
        (cp_col16 << Int32(4)) ^ ((rl_cp & Int32(7)) << Int32(4))
    )
    g_swiz_fp8 = group << Int32(4)

    m_tiles = (rows + Int32(7)) >> Int32(3)
    n32_sub = Int32(0)
    while n32_sub < Int32(2):
        first_n = tile_t * Int32(TILE_COLS) + sub_n64 * Int32(64) + n32_sub * Int32(32)
        mt_base = Int32(0)
        while mt_base < m_tiles:
            rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
            two_way_k = rem_mt <= Int32(4)
            my_mt = mt_base + ((warp & Int32(3)) if two_way_k else warp)
            my_k_half = (warp >> Int32(2)) if two_way_k else Int32(0)
            active_w = my_mt < m_tiles
            tok = cutlass.min(my_mt * Int32(8) + group, rows - Int32(1))
            x_tok_base = x_base + Int64(tok) * x_row_bytes
            x_tok_fp8 = x_base + Int64(tok) * Int64(shared_inter)
            x_tok_sf = x_sf_base + Int64(tok) * Int64(sh_sf_stride)

            for pre_s in cutlass.range_constexpr(min(n_st - 1, n_k_steps)):
                st_ptr = smem_base + Int32(pre_s * st_stride)
                is_t_pre = has_k64_tail and (pre_s == k128_full)
                if (not is_t_pre) or (cp_col16 < Int32(4)):
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(shared_inter)
                        + Int64(Int32(pre_s * 128) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                if tid < Int32(32):
                    cp_async_u32_shared_global_l2hint(
                        st_ptr + Int32(4096) + (tid << Int32(2)),
                        s_base
                        + _f8_128x4_offset(first_n + tid, Int32(pre_s * 4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            k_cur = Int32(0)
            cur_st = Int32(0)
            while k_cur < Int32(n_k_steps):
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                is_tail_cur = (
                    (k_cur == Int32(k128_full))
                    if const_expr(has_k64_tail)
                    else cutlass.Boolean(False)
                )
                pf_k = k_cur + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if pf_k < Int32(n_k_steps):
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    is_t_pf = (
                        (pf_k == Int32(k128_full))
                        if const_expr(has_k64_tail)
                        else cutlass.Boolean(False)
                    )
                    if (not is_t_pf) or (cp_col16 < Int32(4)):
                        cp_async4_shared_global_l2hint(
                            pf_ptr + cp_swiz_off,
                            w_base
                            + Int64(first_n + rl_cp) * Int64(shared_inter)
                            + Int64(pf_k * Int32(128) + (cp_col16 << Int32(4))),
                            l2_policy,
                        )
                    if tid < Int32(32):
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, pf_k * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    rem_s = Int32(n_k_steps - 1) - k_cur
                    if rem_s >= Int32(2):
                        cute.arch.cp_async_wait_group(2)
                    elif rem_s == Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if const_expr(use_mxfp8_mma):
                    sfa0 = Uint32(0)
                    sfa1 = Uint32(0)
                    sfb_pre = Uint32(0)
                    if active_w:
                        sfa0 = ld_shared_u32(
                            cur_ptr
                            + Int32(4096)
                            + ((group + n8_sf * Int32(8)) << Int32(2))
                        )
                        sfa1 = ld_shared_u32(
                            cur_ptr
                            + Int32(4096)
                            + ((group + Int32(16) + n8_sf * Int32(8)) << Int32(2))
                        )
                        if const_expr(prequant_mxfp8_in):
                            sfb_pre = ld_global_u32(x_tok_sf + Int64(k_cur * Int32(4)))
                    for kb in cutlass.range_constexpr(4):
                        if (
                            active_w
                            and ((not is_tail_cur) or const_expr(kb < 2))
                            and ((not two_way_k) or (my_k_half == Int32(kb >> 1)))
                        ):
                            if const_expr(prequant_mxfp8_in):
                                x_k_off = (
                                    x_tok_fp8
                                    + Int64(k_cur * Int32(128) + Int32(kb * 32))
                                    + Int64(quad << Int32(2))
                                )
                                bq0 = ld_global_u32(x_k_off)
                                bq1 = ld_global_u32(x_k_off + Int64(16))
                                sfb_q = sfb_pre
                            else:
                                k_lo = (
                                    k_cur * Int32(128)
                                    + Int32(kb * 32)
                                    + (quad << Int32(2))
                                )
                                x0, x1 = ld_global_v2_u32(
                                    x_tok_base + Int64(k_lo) * Int64(2)
                                )
                                x2, x3 = ld_global_v2_u32(
                                    x_tok_base + Int64(k_lo + Int32(16)) * Int64(2)
                                )
                                bq0, bq1, sfb_q = _quant_bf16x8_to_mxfp8_4lane(
                                    x0, x1, x2, x3
                                )
                            sw0 = (Int32(kb * 32) ^ g_swiz_fp8) + (quad << Int32(2))
                            sw1 = (Int32(kb * 32 + 16) ^ g_swiz_fp8) + (
                                quad << Int32(2)
                            )
                            wa0 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw0)
                            wa2 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw1)
                            wa1 = ld_shared_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0
                            )
                            wa3 = ld_shared_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1
                            )
                            a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                bq0,
                                bq1,
                                sfa0,
                                sfb_q,
                                bid_a=kb,
                                bid_b=(kb if const_expr(prequant_mxfp8_in) else 0),
                            )
                            wb0 = ld_shared_u32(
                                cur_ptr + ((group + Int32(16)) << Int32(7)) + sw0
                            )
                            wb2 = ld_shared_u32(
                                cur_ptr + ((group + Int32(16)) << Int32(7)) + sw1
                            )
                            wb1 = ld_shared_u32(
                                cur_ptr + ((group + Int32(24)) << Int32(7)) + sw0
                            )
                            wb3 = ld_shared_u32(
                                cur_ptr + ((group + Int32(24)) << Int32(7)) + sw1
                            )
                            b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                b0,
                                b1,
                                b2,
                                b3,
                                wb0,
                                wb1,
                                wb2,
                                wb3,
                                bq0,
                                bq1,
                                sfa1,
                                sfb_q,
                                bid_a=kb,
                                bid_b=(kb if const_expr(prequant_mxfp8_in) else 0),
                            )
                else:
                    sc_a0 = Uint32(0)
                    sc_b0 = Uint32(0)
                    sc_a1 = Uint32(0)
                    sc_b1 = Uint32(0)
                    if active_w:
                        sc_a0 = ld_shared_u32(
                            cur_ptr + Int32(4096) + (group << Int32(2))
                        )
                        sc_b0 = ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + Int32(8)) << Int32(2))
                        )
                        sc_a1 = ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + Int32(16)) << Int32(2))
                        )
                        sc_b1 = ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + Int32(24)) << Int32(2))
                        )
                    for kb in cutlass.range_constexpr(4):
                        if (
                            active_w
                            and ((not is_tail_cur) or const_expr(kb < 2))
                            and ((not two_way_k) or (my_k_half == Int32(kb >> 1)))
                        ):
                            swiz_fp8 = (
                                Int32(kb * 32) + (quad << Int32(3))
                            ) ^ g_swiz_fp8
                            k_col = (
                                k_cur * Int32(128) + Int32(kb * 32) + (quad << Int32(3))
                            )
                            x0, x1, x2, x3 = _load_v4_u32(
                                x_tok_base + Int64(k_col) * Int64(2), True
                            )
                            pa0, pa1 = ld_shared_v2_u32(
                                cur_ptr + (group << Int32(7)) + swiz_fp8
                            )
                            pb0, pb1 = ld_shared_v2_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(7)) + swiz_fp8
                            )
                            sa = _ue8m0_to_bf16x2_sm120(
                                (sc_a0 >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            sb = _ue8m0_to_bf16x2_sm120(
                                (sc_b0 >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )

                            pa0, pa1 = ld_shared_v2_u32(
                                cur_ptr + ((group + Int32(16)) << Int32(7)) + swiz_fp8
                            )
                            pb0, pb1 = ld_shared_v2_u32(
                                cur_ptr + ((group + Int32(24)) << Int32(7)) + swiz_fp8
                            )
                            sa = _ue8m0_to_bf16x2_sm120(
                                (sc_a1 >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            sb = _ue8m0_to_bf16x2_sm120(
                                (sc_b1 >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                            )
                cute.arch.sync_threads()
                k_cur += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

            if two_way_k:
                if warp >= Int32(4):
                    rb = (warp & Int32(3)) * Int32(256) + lane * Int32(8)
                    red_smem[rb + Int32(0)] = a0
                    red_smem[rb + Int32(1)] = a1
                    red_smem[rb + Int32(2)] = a2
                    red_smem[rb + Int32(3)] = a3
                    red_smem[rb + Int32(4)] = b0
                    red_smem[rb + Int32(5)] = b1
                    red_smem[rb + Int32(6)] = b2
                    red_smem[rb + Int32(7)] = b3
                cute.arch.sync_threads()
                if warp < rem_mt:
                    rb = warp * Int32(256) + lane * Int32(8)
                    a0 = a0 + red_smem[rb + Int32(0)]
                    a1 = a1 + red_smem[rb + Int32(1)]
                    a2 = a2 + red_smem[rb + Int32(2)]
                    a3 = a3 + red_smem[rb + Int32(3)]
                    b0 = b0 + red_smem[rb + Int32(4)]
                    b1 = b1 + red_smem[rb + Int32(5)]
                    b2 = b2 + red_smem[rb + Int32(6)]
                    b3 = b3 + red_smem[rb + Int32(7)]

            if warp < rem_mt:
                mt_cur = mt_base + warp
                r_lo_abs = mt_cur * Int32(8) + quad * Int32(2)
                for n16_h in cutlass.range_constexpr(2):
                    p0, p1, p2, p3, q0, q1, q2, q3 = _warp_pack_m16n8_bf16_row(
                        a0 if const_expr(n16_h == 0) else b0,
                        a2 if const_expr(n16_h == 0) else b2,
                        quad,
                    )
                    r0, r1, r2, r3, s0, s1, s2, s3 = _warp_pack_m16n8_bf16_row(
                        a1 if const_expr(n16_h == 0) else b1,
                        a3 if const_expr(n16_h == 0) else b3,
                        quad,
                    )
                    col_h = first_n + Int32(n16_h * 16)
                    if r_lo_abs < rows:
                        d0 = out_base + (
                            Int64(r_lo_abs) * Int64(hidden_size) + Int64(col_h)
                        ) * Int64(2)
                        if group == Int32(0):
                            st_global_v4_u32(d0, p0, p1, p2, p3)
                        if group == Int32(2):
                            st_global_v4_u32(d0 + Int64(16), q0, q1, q2, q3)
                    if r_lo_abs + Int32(1) < rows:
                        d1 = out_base + (
                            Int64(r_lo_abs + Int32(1)) * Int64(hidden_size)
                            + Int64(col_h)
                        ) * Int64(2)
                        if group == Int32(0):
                            st_global_v4_u32(d1, r0, r1, r2, r3)
                        if group == Int32(2):
                            st_global_v4_u32(d1 + Int64(16), s0, s1, s2, s3)
            cute.arch.sync_threads()
            mt_base += Int32(8)
        n32_sub += Int32(1)


@cute.jit
def _shared_expert_fc1_mxfp8_n32_smallm_cta(
    y_fp8_ptr: cute.Pointer,
    y_sf_ptr: cute.Pointer,
    sh_gu_w_ptr: cute.Pointer,
    sh_gu_s_ptr: cute.Pointer,
    sh_inter_ptr: cute.Pointer,
    smem_base: Int32,  # >= 14,080 B (3 x 4352 + 1024 B h16_0 staging)
    n32_idx: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int] = 16,
    max_split_k: cutlass.Constexpr[int] = 8,
    split_k: Int32 = Int32(1),
    k_split: Int32 = Int32(0),
    splitk_scratch_ptr: cute.Pointer | None = None,
    splitk_flags_ptr: cute.Pointer | None = None,
    smem_flag: cute.Tensor | None = None,
    has_swiglu_limit: cutlass.Constexpr[bool] = False,
    swiglu_limit: cutlass.Constexpr[float] = 0.0,
    do_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """SmallM (4-warp) 3-stage SMEM ``cp.async4`` N32 MXFP8 Shared FC1 + SwiGLU -> MXFP8.

    Processes two sequential N16 halves inside the 3-stage 4,352 B SMEM ring so only
    8 float accumulators + 6 operand regs are live at once (ZERO shuffles, ZERO spills!).
    Packs ``[sh_inter_fp8 | sh_inter_sf_4B_aligned]`` inside ``shared_inter_off``.
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    n8 = lane & Int32(1)
    sf_row_off = (q + n8 * Int32(8)) << Int32(2)
    warp_shift = (warp << Int32(3)).to(Uint32)
    sw0 = ((warp << Int32(5)) ^ (q << Int32(4))) + (c << Int32(2))
    sw1 = (((warp << Int32(5)) + Int32(16)) ^ (q << Int32(4))) + (c << Int32(2))

    first_n = n32_idx * Int32(32)
    k_blocks4 = (hidden_size // 32 + 3) // 4
    total_k128 = hidden_size // 128
    k128_begin = (k_split * Int32(total_k128)) // split_k
    k128_end = ((k_split + Int32(1)) * Int32(total_k128)) // split_k
    n_k128 = k128_end - k128_begin

    w_base = Int64(sh_gu_w_ptr.toint())
    s_base = Int64(sh_gu_s_ptr.toint())
    y_fp8_base = Int64(y_fp8_ptr.toint())
    y_sf_base = Int64(y_sf_ptr.toint())
    out_fp8_base = Int64(sh_inter_ptr.toint())
    out_sf_base = out_fp8_base + Int64(((max_tokens * shared_inter + 15) // 16) * 16)
    sh_sf_stride = ((shared_inter // 32 + 3) // 4) * 4
    y_sf_stride = hidden_size // 32
    l2_policy = create_l2_evict_first_policy()

    st_stride = 4352
    n_st = 3
    rl_st = tid >> Int32(3)
    cp_col16 = tid & Int32(7)
    sw_row_st = (rl_st << Int32(7)) + ((cp_col16 ^ (rl_st & Int32(7))) << Int32(4))

    smem_partials = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((2 * 4 * 128,)),
    )
    h0_smem = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(n_st * st_stride),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((128,)),
    )

    m_tiles = (rows + Int32(7)) >> Int32(3)
    mt = Int32(0)
    while mt < m_tiles:
        tok0 = cutlass.min(mt * Int32(8) + q, rows - Int32(1))
        x0_fp8 = y_fp8_base + Int64(tok0) * Int64(hidden_size)
        x0_sf = y_sf_base + Int64(tok0) * Int64(y_sf_stride)

        h16 = Int32(0)
        while h16 < Int32(2):
            cur_first_n = first_n + h16 * Int32(16)
            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < n_k128:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    k_s = k128_begin + Int32(pre_s)
                    k_off = Int64(k_s * Int32(128) + (cp_col16 << Int32(4)))
                    cp_async4_shared_global_l2hint(
                        st_ptr + sw_row_st,
                        w_base
                        + Int64(cur_first_n + rl_st) * Int64(hidden_size)
                        + k_off,
                        l2_policy,
                    )
                    cp_async4_shared_global_l2hint(
                        st_ptr + Int32(2048) + sw_row_st,
                        w_base
                        + Int64(Int32(shared_inter) + cur_first_n + rl_st)
                        * Int64(hidden_size)
                        + k_off,
                        l2_policy,
                    )
                    if tid < Int32(32):
                        is_up_s = tid >> Int32(4)
                        rl_s = tid & Int32(15)
                        s_row = is_up_s * Int32(shared_inter) + cur_first_n + rl_s
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base + _f8_128x4_offset(s_row, k_s * Int32(4), k_blocks4),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            u0, u1, u2, u3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            step = Int32(0)
            cur_st = Int32(0)
            while step < n_k128:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_cur = k128_begin + step
                pf_step = step + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if pf_step < n_k128:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    k_pf = k128_begin + pf_step
                    k_off = Int64(k_pf * Int32(128) + (cp_col16 << Int32(4)))
                    cp_async4_shared_global_l2hint(
                        pf_ptr + sw_row_st,
                        w_base
                        + Int64(cur_first_n + rl_st) * Int64(hidden_size)
                        + k_off,
                        l2_policy,
                    )
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(2048) + sw_row_st,
                        w_base
                        + Int64(Int32(shared_inter) + cur_first_n + rl_st)
                        * Int64(hidden_size)
                        + k_off,
                        l2_policy,
                    )
                    if tid < Int32(32):
                        is_up_s = tid >> Int32(4)
                        rl_s = tid & Int32(15)
                        s_row = is_up_s * Int32(shared_inter) + cur_first_n + rl_s
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(s_row, k_pf * Int32(4), k_blocks4),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    if n_k128 - Int32(1) - step >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                sfa_g = (
                    ld_shared_u32(cur_ptr + Int32(4096) + sf_row_off) >> warp_shift
                ) & Uint32(0xFF)
                sfa_u = (
                    ld_shared_u32(cur_ptr + Int32(4160) + sf_row_off) >> warp_shift
                ) & Uint32(0xFF)
                sfb0 = (
                    ld_global_u32(x0_sf + Int64(k_cur * Int32(4))) >> warp_shift
                ) & Uint32(0xFF)
                x_off_k = Int64(
                    k_cur * Int32(128) + (warp << Int32(5)) + (c << Int32(2))
                )
                b0_0 = ld_global_u32(x0_fp8 + x_off_k)
                b1_0 = ld_global_u32(x0_fp8 + x_off_k + Int64(16))

                a0 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw0)
                a2 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw1)
                a1 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw0)
                a3 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw1)
                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    g0,
                    g1,
                    g2,
                    g3,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_0,
                    b1_0,
                    sfa_g,
                    sfb0,
                    bid_a=0,
                    bid_b=0,
                )

                a0 = ld_shared_u32(cur_ptr + Int32(2048) + (q << Int32(7)) + sw0)
                a2 = ld_shared_u32(cur_ptr + Int32(2048) + (q << Int32(7)) + sw1)
                a1 = ld_shared_u32(
                    cur_ptr + Int32(2048) + ((q + Int32(8)) << Int32(7)) + sw0
                )
                a3 = ld_shared_u32(
                    cur_ptr + Int32(2048) + ((q + Int32(8)) << Int32(7)) + sw1
                )
                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    u0,
                    u1,
                    u2,
                    u3,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_0,
                    b1_0,
                    sfa_u,
                    sfb0,
                    bid_a=0,
                    bid_b=0,
                )
                cute.arch.sync_threads()
                step += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

            w_off_g = warp * Int32(128)
            w_off_u = (Int32(4) + warp) * Int32(128)
            r_lo = c * Int32(2)
            smem_partials[w_off_g + r_lo * Int32(16) + q] = g0
            smem_partials[w_off_g + (r_lo + Int32(1)) * Int32(16) + q] = g1
            smem_partials[w_off_g + r_lo * Int32(16) + q + Int32(8)] = g2
            smem_partials[w_off_g + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)] = g3
            smem_partials[w_off_u + r_lo * Int32(16) + q] = u0
            smem_partials[w_off_u + (r_lo + Int32(1)) * Int32(16) + q] = u1
            smem_partials[w_off_u + r_lo * Int32(16) + q + Int32(8)] = u2
            smem_partials[w_off_u + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)] = u3
            cute.arch.sync_threads()

            if True if const_expr(max_split_k == 1) else (split_k == Int32(1)):
                if h16 == Int32(0):
                    if tid < Int32(16):
                        lr = tid >> Int32(1)
                        half_n = tid & Int32(1)
                        r_abs = mt * Int32(8) + lr
                        if r_abs < rows:
                            off_b = lr * Int32(16) + half_n * Int32(8)
                            for j in cutlass.range_constexpr(8):
                                sg = Float32(0.0)
                                su = Float32(0.0)
                                for w in cutlass.range_constexpr(4):
                                    sg = (
                                        sg
                                        + smem_partials[
                                            Int32(w * 128) + off_b + Int32(j)
                                        ]
                                    )
                                    su = (
                                        su
                                        + smem_partials[
                                            Int32((4 + w) * 128) + off_b + Int32(j)
                                        ]
                                    )
                                h0_smem[off_b + Int32(j)] = _shared_swiglu_f32(
                                    sg,
                                    su,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                else:
                    if warp == Int32(0):
                        lr = lane >> Int32(2)
                        q4 = lane & Int32(3)
                        half_n = q4 & Int32(1)
                        r_abs = mt * Int32(8) + lr
                        ov0, ov1, ov2, ov3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        ov4, ov5, ov6, ov7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        if r_abs < rows:
                            off_b = lr * Int32(16) + half_n * Int32(8)
                            if q4 < Int32(2):
                                ov0, ov1, ov2, ov3 = (
                                    h0_smem[off_b],
                                    h0_smem[off_b + Int32(1)],
                                    h0_smem[off_b + Int32(2)],
                                    h0_smem[off_b + Int32(3)],
                                )
                                ov4, ov5, ov6, ov7 = (
                                    h0_smem[off_b + Int32(4)],
                                    h0_smem[off_b + Int32(5)],
                                    h0_smem[off_b + Int32(6)],
                                    h0_smem[off_b + Int32(7)],
                                )
                            else:
                                gv0, gv1, gv2, gv3 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                gv4, gv5, gv6, gv7 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                uv0, uv1, uv2, uv3 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                uv4, uv5, uv6, uv7 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                for w in cutlass.range_constexpr(4):
                                    bg = Int32(w * 128) + off_b
                                    bu = Int32((4 + w) * 128) + off_b
                                    gv0, gv1, gv2, gv3 = (
                                        gv0 + smem_partials[bg],
                                        gv1 + smem_partials[bg + Int32(1)],
                                        gv2 + smem_partials[bg + Int32(2)],
                                        gv3 + smem_partials[bg + Int32(3)],
                                    )
                                    gv4, gv5, gv6, gv7 = (
                                        gv4 + smem_partials[bg + Int32(4)],
                                        gv5 + smem_partials[bg + Int32(5)],
                                        gv6 + smem_partials[bg + Int32(6)],
                                        gv7 + smem_partials[bg + Int32(7)],
                                    )
                                    uv0, uv1, uv2, uv3 = (
                                        uv0 + smem_partials[bu],
                                        uv1 + smem_partials[bu + Int32(1)],
                                        uv2 + smem_partials[bu + Int32(2)],
                                        uv3 + smem_partials[bu + Int32(3)],
                                    )
                                    uv4, uv5, uv6, uv7 = (
                                        uv4 + smem_partials[bu + Int32(4)],
                                        uv5 + smem_partials[bu + Int32(5)],
                                        uv6 + smem_partials[bu + Int32(6)],
                                        uv7 + smem_partials[bu + Int32(7)],
                                    )
                                ov0 = _shared_swiglu_f32(
                                    gv0,
                                    uv0,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov1 = _shared_swiglu_f32(
                                    gv1,
                                    uv1,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov2 = _shared_swiglu_f32(
                                    gv2,
                                    uv2,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov3 = _shared_swiglu_f32(
                                    gv3,
                                    uv3,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov4 = _shared_swiglu_f32(
                                    gv4,
                                    uv4,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov5 = _shared_swiglu_f32(
                                    gv5,
                                    uv5,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov6 = _shared_swiglu_f32(
                                    gv6,
                                    uv6,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                                ov7 = _shared_swiglu_f32(
                                    gv7,
                                    uv7,
                                    has_swiglu_limit=has_swiglu_limit,
                                    swiglu_limit=swiglu_limit,
                                )
                        _store_mxfp8_n32_4lane(
                            ov0,
                            ov1,
                            ov2,
                            ov3,
                            ov4,
                            ov5,
                            ov6,
                            ov7,
                            out_fp8_base,
                            out_sf_base,
                            r_abs,
                            rows,
                            shared_inter,
                            first_n,
                            q4,
                            sf_row_stride=sh_sf_stride,
                        )
            else:
                sp_base = Int64(splitk_scratch_ptr.toint()) + (
                    (Int64(n32_idx) * Int64(split_k) + Int64(k_split)) * Int64(m_tiles)
                    + Int64(mt)
                ) * Int64(512 * 4)
                if tid < Int32(64):
                    is_up_w = tid >> Int32(5)
                    in32 = tid & Int32(31)
                    lr = in32 >> Int32(2)
                    if mt * Int32(8) + lr < rows:
                        e4 = in32 * Int32(4)
                        s0, s1, s2, s3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        for w in cutlass.range_constexpr(4):
                            s_idx = (is_up_w * Int32(4) + Int32(w)) * Int32(128) + e4
                            s0 = s0 + smem_partials[s_idx + Int32(0)]
                            s1 = s1 + smem_partials[s_idx + Int32(1)]
                            s2 = s2 + smem_partials[s_idx + Int32(2)]
                            s3 = s3 + smem_partials[s_idx + Int32(3)]
                        dst_off = (
                            is_up_w * Int32(256) + h16 * Int32(128) + e4
                        ) * Int32(4)
                        st_global_v4_f32(sp_base + Int64(dst_off), s0, s1, s2, s3)
            cute.arch.sync_threads()
            h16 += Int32(1)
        mt += Int32(1)

    if const_expr(max_split_k > 1):
        if split_k > Int32(1):
            if tid == Int32(0):
                f_addr = Int64(splitk_flags_ptr.toint()) + Int64(n32_idx) * Int64(128)
                prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                if prev == split_k - Int32(1):
                    _st_relaxed_gpu_i32(f_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                    n32_idx
                ) * Int64(split_k) * Int64(m_tiles) * Int64(512 * 4)
                split_stride_bytes = Int64(m_tiles) * Int64(512 * 4)
                mt_r = warp
                while mt_r < m_tiles:
                    lr = lane >> Int32(2)
                    q4 = lane & Int32(3)
                    sub_16 = q4 >> Int32(1)
                    half_n = q4 & Int32(1)
                    r_abs = mt_r * Int32(8) + lr
                    ov0, ov1, ov2, ov3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    ov4, ov5, ov6, ov7 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    if r_abs < rows:
                        g0, g1, g2, g3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        g4, g5, g6, g7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        u0, u1, u2, u3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        u4, u5, u6, u7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        ge_off = Int64(
                            mt_r * Int32(512)
                            + sub_16 * Int32(128)
                            + lr * Int32(16)
                            + half_n * Int32(8)
                        ) * Int64(4)
                        ue_off = ge_off + Int64(256 * 4)
                        sp = Int32(0)
                        while sp < split_k:
                            sp_p = tile_sp_base + Int64(sp) * split_stride_bytes
                            vg0, vg1, vg2, vg3 = _ld_global_cg_v4_f32(sp_p + ge_off)
                            vg4, vg5, vg6, vg7 = _ld_global_cg_v4_f32(
                                sp_p + ge_off + Int64(16)
                            )
                            vu0, vu1, vu2, vu3 = _ld_global_cg_v4_f32(sp_p + ue_off)
                            vu4, vu5, vu6, vu7 = _ld_global_cg_v4_f32(
                                sp_p + ue_off + Int64(16)
                            )
                            g0, g1, g2, g3 = g0 + vg0, g1 + vg1, g2 + vg2, g3 + vg3
                            g4, g5, g6, g7 = g4 + vg4, g5 + vg5, g6 + vg6, g7 + vg7
                            u0, u1, u2, u3 = u0 + vu0, u1 + vu1, u2 + vu2, u3 + vu3
                            u4, u5, u6, u7 = u4 + vu4, u5 + vu5, u6 + vu6, u7 + vu7
                            sp += Int32(1)
                        ov0 = _shared_swiglu_f32(
                            g0,
                            u0,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov1 = _shared_swiglu_f32(
                            g1,
                            u1,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov2 = _shared_swiglu_f32(
                            g2,
                            u2,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov3 = _shared_swiglu_f32(
                            g3,
                            u3,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov4 = _shared_swiglu_f32(
                            g4,
                            u4,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov5 = _shared_swiglu_f32(
                            g5,
                            u5,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov6 = _shared_swiglu_f32(
                            g6,
                            u6,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov7 = _shared_swiglu_f32(
                            g7,
                            u7,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                    _store_mxfp8_n32_4lane(
                        ov0,
                        ov1,
                        ov2,
                        ov3,
                        ov4,
                        ov5,
                        ov6,
                        ov7,
                        out_fp8_base,
                        out_sf_base,
                        r_abs,
                        rows,
                        shared_inter,
                        first_n,
                        q4,
                        sf_row_stride=sh_sf_stride,
                    )
                    mt_r += Int32(4)
                cute.arch.sync_threads()
                if const_expr(do_fence):
                    if tid == Int32(0):
                        _fence_release_gpu()
                    cute.arch.sync_threads()
        else:
            if tid == Int32(0):
                if const_expr(do_fence):
                    _fence_release_gpu()
                if const_expr(smem_flag is not None):
                    smem_flag[0] = Int32(1)
            cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            if const_expr(do_fence):
                _fence_release_gpu()
            if const_expr(smem_flag is not None):
                smem_flag[0] = Int32(1)
        cute.arch.sync_threads()


@cute.jit
def _shared_expert_fc1_mxfp8_n32_midm_cta(
    y_fp8_u32: cute.Tensor,
    y_sf_u8: cute.Tensor,
    sh_gu_w_ptr: cute.Pointer,
    sh_gu_s_ptr: cute.Pointer,
    sh_inter_ptr: cute.Pointer,
    smem_base: Int32,  # >= 33,536 B (3 x 8448 + 8192 red_smem)
    n32_idx: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int] = 64,
    max_split_k: cutlass.Constexpr[int] = 8,
    split_k: Int32 = Int32(1),
    k_split: Int32 = Int32(0),
    splitk_scratch_ptr: cute.Pointer | None = None,
    splitk_flags_ptr: cute.Pointer | None = None,
    smem_flag: cute.Tensor | None = None,
    has_swiglu_limit: cutlass.Constexpr[bool] = False,
    swiglu_limit: cutlass.Constexpr[float] = 0.0,
) -> None:
    """MidM (8-warp) 3-stage SMEM-tiled N32 MXFP8 Shared FC1 + SwiGLU -> MXFP8."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    n8 = lane & Int32(1)
    sf_lo_off = (q + n8 * Int32(8)) << Int32(2)
    sf_hi_off = (q + Int32(16) + n8 * Int32(8)) << Int32(2)

    first_n = n32_idx * Int32(32)
    k_blocks4 = (hidden_size // 32 + 3) // 4
    total_k128 = hidden_size // 128
    k128_begin = (k_split * Int32(total_k128)) // split_k
    k128_end = ((k_split + Int32(1)) * Int32(total_k128)) // split_k
    n_k128 = k128_end - k128_begin

    w_base = Int64(sh_gu_w_ptr.toint())
    s_base = Int64(sh_gu_s_ptr.toint())
    out_fp8_base = Int64(sh_inter_ptr.toint())
    out_sf_base = out_fp8_base + Int64(((max_tokens * shared_inter + 15) // 16) * 16)
    sh_sf_stride = ((shared_inter // 32 + 3) // 4) * 4
    l2_policy = create_l2_evict_first_policy()

    st_stride = 8448  # 4096 B gate + 4096 B up + 256 B scales
    n_st = 3
    m_tiles = (rows + Int32(7)) >> Int32(3)
    y_k_words = hidden_size // 4
    y_k_groups = hidden_size // 32
    rl_cp = tid >> Int32(3)  # 0..31
    cp_col16 = tid & Int32(7)  # 0..7
    sw_row_cp = (rl_cp << Int32(7)) + ((cp_col16 ^ (rl_cp & Int32(7))) << Int32(4))

    red_smem = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(n_st * st_stride),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((4 * 512,)),
    )
    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8 * 512,)),
    )

    mt_base = Int32(0)
    while mt_base < m_tiles:
        rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
        two_way_k = rem_mt <= Int32(4)
        my_mt = mt_base + ((warp & Int32(3)) if two_way_k else warp)
        my_k_half = (warp >> Int32(2)) if two_way_k else Int32(0)
        active_w = my_mt < m_tiles
        tok = cutlass.min(my_mt * Int32(8) + q, rows - Int32(1))

        for pre_s in cutlass.range_constexpr(n_st - 1):
            if Int32(pre_s) < n_k128:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_s = k128_begin + Int32(pre_s)
                k_off = Int64(k_s * Int32(128) + (cp_col16 << Int32(4)))
                cp_async4_shared_global_l2hint(
                    st_ptr + sw_row_cp,
                    w_base + Int64(first_n + rl_cp) * Int64(hidden_size) + k_off,
                    l2_policy,
                )
                cp_async4_shared_global_l2hint(
                    st_ptr + Int32(4096) + sw_row_cp,
                    w_base
                    + Int64(Int32(shared_inter) + first_n + rl_cp) * Int64(hidden_size)
                    + k_off,
                    l2_policy,
                )
                if tid < Int32(64):
                    is_up_s = tid >> Int32(5)
                    rl_s = tid & Int32(31)
                    s_row = is_up_s * Int32(shared_inter) + first_n + rl_s
                    cp_async_u32_shared_global_l2hint(
                        st_ptr + Int32(8192) + (tid << Int32(2)),
                        s_base + _f8_128x4_offset(s_row, k_s * Int32(4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()

        gl0, gl1, gl2, gl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        gh0, gh1, gh2, gh3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        ul0, ul1, ul2, ul3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        uh0, uh1, uh2, uh3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k128:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            k_cur = k128_begin + step
            pf_step = step + Int32(n_st - 1)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(n_st - 1)
            if pf_step < n_k128:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_pf = k128_begin + pf_step
                k_off = Int64(k_pf * Int32(128) + (cp_col16 << Int32(4)))
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw_row_cp,
                    w_base + Int64(first_n + rl_cp) * Int64(hidden_size) + k_off,
                    l2_policy,
                )
                cp_async4_shared_global_l2hint(
                    pf_ptr + Int32(4096) + sw_row_cp,
                    w_base
                    + Int64(Int32(shared_inter) + first_n + rl_cp) * Int64(hidden_size)
                    + k_off,
                    l2_policy,
                )
                if tid < Int32(64):
                    is_up_s = tid >> Int32(5)
                    rl_s = tid & Int32(31)
                    s_row = is_up_s * Int32(shared_inter) + first_n + rl_s
                    cp_async_u32_shared_global_l2hint(
                        pf_ptr + Int32(8192) + (tid << Int32(2)),
                        s_base + _f8_128x4_offset(s_row, k_pf * Int32(4), k_blocks4),
                        l2_policy,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(n_st - 1)
            else:
                if n_k128 - Int32(1) - step >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            sfa_gl = ld_shared_u32(cur_ptr + Int32(8192) + sf_lo_off)
            sfa_gh = ld_shared_u32(cur_ptr + Int32(8192) + sf_hi_off)
            sfa_ul = ld_shared_u32(cur_ptr + Int32(8320) + sf_lo_off)
            sfa_uh = ld_shared_u32(cur_ptr + Int32(8320) + sf_hi_off)
            sf_row_base = Int64(tok) * Int64(y_k_groups) + Int64(k_cur * Int32(4))
            sfb_w = Uint32(0)
            if active_w:
                for kb_s in cutlass.range_constexpr(4):
                    sfb_w = sfb_w | (
                        y_sf_u8[sf_row_base + Int64(kb_s)].to(Uint32)
                        << Uint32(kb_s * 8)
                    )
            q_sw = q << Int32(4)
            c_b = c << Int32(2)
            for kb in cutlass.range_constexpr(4):
                if active_w and ((not two_way_k) or (my_k_half == Int32(kb >> 1))):
                    w_k_off = Int64(tok) * Int64(y_k_words) + Int64(
                        k_cur * Int32(32) + Int32(kb * 8) + c
                    )
                    b0 = Uint32(y_fp8_u32[w_k_off])
                    b1 = Uint32(y_fp8_u32[w_k_off + Int64(4)])
                    sw0 = (Int32(kb * 32) ^ q_sw) + c_b
                    sw1 = (Int32(kb * 32 + 16) ^ q_sw) + c_b
                    a0 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw0)
                    a2 = ld_shared_u32(cur_ptr + (q << Int32(7)) + sw1)
                    a1 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw0)
                    a3 = ld_shared_u32(cur_ptr + ((q + Int32(8)) << Int32(7)) + sw1)
                    gl0, gl1, gl2, gl3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        gl0,
                        gl1,
                        gl2,
                        gl3,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        sfa_gl,
                        sfb_w,
                        bid_a=kb,
                        bid_b=kb,
                    )
                    a0 = ld_shared_u32(cur_ptr + ((q + Int32(16)) << Int32(7)) + sw0)
                    a2 = ld_shared_u32(cur_ptr + ((q + Int32(16)) << Int32(7)) + sw1)
                    a1 = ld_shared_u32(cur_ptr + ((q + Int32(24)) << Int32(7)) + sw0)
                    a3 = ld_shared_u32(cur_ptr + ((q + Int32(24)) << Int32(7)) + sw1)
                    gh0, gh1, gh2, gh3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        gh0,
                        gh1,
                        gh2,
                        gh3,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        sfa_gh,
                        sfb_w,
                        bid_a=kb,
                        bid_b=kb,
                    )
                    a0 = ld_shared_u32(cur_ptr + Int32(4096) + (q << Int32(7)) + sw0)
                    a2 = ld_shared_u32(cur_ptr + Int32(4096) + (q << Int32(7)) + sw1)
                    a1 = ld_shared_u32(
                        cur_ptr + Int32(4096) + ((q + Int32(8)) << Int32(7)) + sw0
                    )
                    a3 = ld_shared_u32(
                        cur_ptr + Int32(4096) + ((q + Int32(8)) << Int32(7)) + sw1
                    )
                    ul0, ul1, ul2, ul3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        ul0,
                        ul1,
                        ul2,
                        ul3,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        sfa_ul,
                        sfb_w,
                        bid_a=kb,
                        bid_b=kb,
                    )
                    a0 = ld_shared_u32(
                        cur_ptr + Int32(4096) + ((q + Int32(16)) << Int32(7)) + sw0
                    )
                    a2 = ld_shared_u32(
                        cur_ptr + Int32(4096) + ((q + Int32(16)) << Int32(7)) + sw1
                    )
                    a1 = ld_shared_u32(
                        cur_ptr + Int32(4096) + ((q + Int32(24)) << Int32(7)) + sw0
                    )
                    a3 = ld_shared_u32(
                        cur_ptr + Int32(4096) + ((q + Int32(24)) << Int32(7)) + sw1
                    )
                    uh0, uh1, uh2, uh3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        uh0,
                        uh1,
                        uh2,
                        uh3,
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                        sfa_uh,
                        sfb_w,
                        bid_a=kb,
                        bid_b=kb,
                    )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(n_st):
                cur_st = Int32(0)

        if two_way_k:
            if warp >= Int32(4):
                rb = (warp & Int32(3)) * Int32(512) + lane * Int32(16)
                (
                    red_smem[rb + Int32(0)],
                    red_smem[rb + Int32(1)],
                    red_smem[rb + Int32(2)],
                    red_smem[rb + Int32(3)],
                ) = gl0, gl1, gl2, gl3
                (
                    red_smem[rb + Int32(4)],
                    red_smem[rb + Int32(5)],
                    red_smem[rb + Int32(6)],
                    red_smem[rb + Int32(7)],
                ) = gh0, gh1, gh2, gh3
                (
                    red_smem[rb + Int32(8)],
                    red_smem[rb + Int32(9)],
                    red_smem[rb + Int32(10)],
                    red_smem[rb + Int32(11)],
                ) = ul0, ul1, ul2, ul3
                (
                    red_smem[rb + Int32(12)],
                    red_smem[rb + Int32(13)],
                    red_smem[rb + Int32(14)],
                    red_smem[rb + Int32(15)],
                ) = uh0, uh1, uh2, uh3
            cute.arch.sync_threads()
            if warp < rem_mt:
                rb = warp * Int32(512) + lane * Int32(16)
                gl0, gl1, gl2, gl3 = (
                    gl0 + red_smem[rb],
                    gl1 + red_smem[rb + Int32(1)],
                    gl2 + red_smem[rb + Int32(2)],
                    gl3 + red_smem[rb + Int32(3)],
                )
                gh0, gh1, gh2, gh3 = (
                    gh0 + red_smem[rb + Int32(4)],
                    gh1 + red_smem[rb + Int32(5)],
                    gh2 + red_smem[rb + Int32(6)],
                    gh3 + red_smem[rb + Int32(7)],
                )
                ul0, ul1, ul2, ul3 = (
                    ul0 + red_smem[rb + Int32(8)],
                    ul1 + red_smem[rb + Int32(9)],
                    ul2 + red_smem[rb + Int32(10)],
                    ul3 + red_smem[rb + Int32(11)],
                )
                uh0, uh1, uh2, uh3 = (
                    uh0 + red_smem[rb + Int32(12)],
                    uh1 + red_smem[rb + Int32(13)],
                    uh2 + red_smem[rb + Int32(14)],
                    uh3 + red_smem[rb + Int32(15)],
                )

        if warp < rem_mt:
            mt_cur = mt_base + warp
            wb = warp * Int32(512)
            r_lo = c * Int32(2)
            direct_write = (
                cutlass.Boolean(True)
                if const_expr(max_split_k == 1)
                else (split_k == Int32(1))
            )
            if direct_write:
                ep_smem[wb + r_lo * Int32(16) + q] = _shared_swiglu_f32(
                    gl0,
                    ul0,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + q] = _shared_swiglu_f32(
                    gl1,
                    ul1,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ep_smem[wb + r_lo * Int32(16) + q + Int32(8)] = _shared_swiglu_f32(
                    gl2,
                    ul2,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)] = (
                    _shared_swiglu_f32(
                        gl3,
                        ul3,
                        has_swiglu_limit=has_swiglu_limit,
                        swiglu_limit=swiglu_limit,
                    )
                )
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + q] = _shared_swiglu_f32(
                    gh0,
                    uh0,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                ep_smem[wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + q] = (
                    _shared_swiglu_f32(
                        gh1,
                        uh1,
                        has_swiglu_limit=has_swiglu_limit,
                        swiglu_limit=swiglu_limit,
                    )
                )
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + q + Int32(8)] = (
                    _shared_swiglu_f32(
                        gh2,
                        uh2,
                        has_swiglu_limit=has_swiglu_limit,
                        swiglu_limit=swiglu_limit,
                    )
                )
                ep_smem[
                    wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = _shared_swiglu_f32(
                    gh3,
                    uh3,
                    has_swiglu_limit=has_swiglu_limit,
                    swiglu_limit=swiglu_limit,
                )
                cute.arch.sync_warp()
                lr = lane >> Int32(2)
                q4 = lane & Int32(3)
                sub_16 = q4 >> Int32(1)
                half_n = q4 & Int32(1)
                r_abs = mt_cur * Int32(8) + lr
                eb = wb + sub_16 * Int32(128) + lr * Int32(16) + half_n * Int32(8)
                _store_mxfp8_n32_4lane(
                    ep_smem[eb],
                    ep_smem[eb + Int32(1)],
                    ep_smem[eb + Int32(2)],
                    ep_smem[eb + Int32(3)],
                    ep_smem[eb + Int32(4)],
                    ep_smem[eb + Int32(5)],
                    ep_smem[eb + Int32(6)],
                    ep_smem[eb + Int32(7)],
                    out_fp8_base,
                    out_sf_base,
                    r_abs,
                    rows,
                    shared_inter,
                    first_n,
                    q4,
                    sf_row_stride=sh_sf_stride,
                )
            else:
                ep_smem[wb + r_lo * Int32(16) + q] = gl0
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + q] = gl1
                ep_smem[wb + r_lo * Int32(16) + q + Int32(8)] = gl2
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)] = gl3
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + q] = gh0
                ep_smem[wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + q] = gh1
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + q + Int32(8)] = gh2
                ep_smem[
                    wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = gh3
                ep_smem[wb + Int32(256) + r_lo * Int32(16) + q] = ul0
                ep_smem[wb + Int32(256) + (r_lo + Int32(1)) * Int32(16) + q] = ul1
                ep_smem[wb + Int32(256) + r_lo * Int32(16) + q + Int32(8)] = ul2
                ep_smem[
                    wb + Int32(256) + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = ul3
                ep_smem[wb + Int32(384) + r_lo * Int32(16) + q] = uh0
                ep_smem[wb + Int32(384) + (r_lo + Int32(1)) * Int32(16) + q] = uh1
                ep_smem[wb + Int32(384) + r_lo * Int32(16) + q + Int32(8)] = uh2
                ep_smem[
                    wb + Int32(384) + (r_lo + Int32(1)) * Int32(16) + q + Int32(8)
                ] = uh3
                cute.arch.sync_warp()
                lr = lane >> Int32(2)
                if mt_cur * Int32(8) + lr < rows:
                    e4 = lane * Int32(4)
                    sp_base = Int64(splitk_scratch_ptr.toint()) + (
                        (Int64(n32_idx) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_cur)
                    ) * Int64(512 * 4)
                    for blk128 in cutlass.range_constexpr(4):
                        off_b = Int32(blk128 * 128) + e4
                        st_global_v4_f32(
                            sp_base + Int64(off_b) * Int64(4),
                            ep_smem[wb + off_b],
                            ep_smem[wb + off_b + Int32(1)],
                            ep_smem[wb + off_b + Int32(2)],
                            ep_smem[wb + off_b + Int32(3)],
                        )
        cute.arch.sync_threads()
        mt_base += Int32(8)

    if const_expr(max_split_k > 1):
        if split_k > Int32(1):
            cute.arch.sync_threads()
            if tid == Int32(0):
                f_addr = Int64(splitk_flags_ptr.toint()) + Int64(n32_idx) * Int64(128)
                prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                if prev == split_k - Int32(1):
                    _st_relaxed_gpu_i32(f_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                    n32_idx
                ) * Int64(split_k) * Int64(m_tiles) * Int64(512 * 4)
                split_stride_bytes = Int64(m_tiles) * Int64(512 * 4)
                mt_r = warp
                while mt_r < m_tiles:
                    lr = lane >> Int32(2)
                    q4 = lane & Int32(3)
                    sub_16 = q4 >> Int32(1)
                    half_n = q4 & Int32(1)
                    r_abs = mt_r * Int32(8) + lr
                    ov0, ov1, ov2, ov3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    ov4, ov5, ov6, ov7 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    if r_abs < rows:
                        g0, g1, g2, g3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        g4, g5, g6, g7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        u0, u1, u2, u3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        u4, u5, u6, u7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        ge_off = Int64(
                            mt_r * Int32(512)
                            + sub_16 * Int32(128)
                            + lr * Int32(16)
                            + half_n * Int32(8)
                        ) * Int64(4)
                        ue_off = ge_off + Int64(256 * 4)
                        sp = Int32(0)
                        while sp < split_k:
                            sp_p = tile_sp_base + Int64(sp) * split_stride_bytes
                            vg0, vg1, vg2, vg3 = _ld_global_cg_v4_f32(sp_p + ge_off)
                            vg4, vg5, vg6, vg7 = _ld_global_cg_v4_f32(
                                sp_p + ge_off + Int64(16)
                            )
                            vu0, vu1, vu2, vu3 = _ld_global_cg_v4_f32(sp_p + ue_off)
                            vu4, vu5, vu6, vu7 = _ld_global_cg_v4_f32(
                                sp_p + ue_off + Int64(16)
                            )
                            g0, g1, g2, g3 = g0 + vg0, g1 + vg1, g2 + vg2, g3 + vg3
                            g4, g5, g6, g7 = g4 + vg4, g5 + vg5, g6 + vg6, g7 + vg7
                            u0, u1, u2, u3 = u0 + vu0, u1 + vu1, u2 + vu2, u3 + vu3
                            u4, u5, u6, u7 = u4 + vu4, u5 + vu5, u6 + vu6, u7 + vu7
                            sp += Int32(1)
                        ov0 = _shared_swiglu_f32(
                            g0,
                            u0,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov1 = _shared_swiglu_f32(
                            g1,
                            u1,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov2 = _shared_swiglu_f32(
                            g2,
                            u2,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov3 = _shared_swiglu_f32(
                            g3,
                            u3,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov4 = _shared_swiglu_f32(
                            g4,
                            u4,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov5 = _shared_swiglu_f32(
                            g5,
                            u5,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov6 = _shared_swiglu_f32(
                            g6,
                            u6,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                        ov7 = _shared_swiglu_f32(
                            g7,
                            u7,
                            has_swiglu_limit=has_swiglu_limit,
                            swiglu_limit=swiglu_limit,
                        )
                    _store_mxfp8_n32_4lane(
                        ov0,
                        ov1,
                        ov2,
                        ov3,
                        ov4,
                        ov5,
                        ov6,
                        ov7,
                        out_fp8_base,
                        out_sf_base,
                        r_abs,
                        rows,
                        shared_inter,
                        first_n,
                        q4,
                        sf_row_stride=sh_sf_stride,
                    )
                    mt_r += Int32(8)
                cute.arch.sync_threads()
        else:
            if const_expr(smem_flag is not None):
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
            cute.arch.sync_threads()
    else:
        if const_expr(smem_flag is not None):
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
        cute.arch.sync_threads()


@cute.jit
def _shared_expert_down_n64_mxfp8_cta(
    sh_inter_ptr: cute.Pointer,
    sh_down_w_ptr: cute.Pointer,
    sh_down_s_ptr: cute.Pointer,
    sh_out_ptr: cute.Pointer,
    smem_base: Int32,  # >= 7 KiB union (3 x 2304 = 6912 B << 32 KiB!)
    tile_t: Int32,  # 0 .. num_tiles - 1
    sub_block: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    shared_inter: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int] = 16,
    n_sub_blocks: Int32 = Int32(4),
    do_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """3-stage SMEM ``cp.async4`` Native SM120 MXFP8 QMMA Shared Expert Down (SmallM).

    Stages ``[16, 128]`` FP8 weights + UE8M0 scales into 16B XOR-swizzled SMEM
    (0 bank conflicts, 0 shuffles, 0 dequant, 8 live regs, 2x weight reuse at M=9..16!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n8_sf = lane & Int32(1)
    warp_shift = (warp << Int32(3)).to(Uint32)

    k_blocks4 = (shared_inter // 32 + 3) // 4
    k128_chunks = shared_inter // 128
    has_k64_tail = (shared_inter % 128) == 64
    sh_sf_stride = ((shared_inter // 32 + 3) // 4) * 4

    w_base = Int64(sh_down_w_ptr.toint())
    s_base = Int64(sh_down_s_ptr.toint())
    x_fp8_base = Int64(sh_inter_ptr.toint())
    x_sf_base = x_fp8_base + Int64(((max_tokens * shared_inter + 15) // 16) * 16)
    out_base = Int64(sh_out_ptr.toint())
    l2_policy = create_l2_evict_first_policy()
    cols_per_sub = n_sub_blocks * Int32(16)

    st_stride = 2304  # 2048 B (16x128 FP8, 16B XOR-swizzled) + 64 B scales + align
    n_st = 3
    rl_cp = tid >> Int32(3)  # 0..15
    cp_col16 = tid & Int32(7)  # 0..7
    cp_swiz_off = (rl_cp << Int32(7)) + (
        (cp_col16 << Int32(4)) ^ ((rl_cp & Int32(7)) << Int32(4))
    )
    g_swiz_fp8 = group << Int32(4)
    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((4 * 128,)),
    )

    n16_sub = Int32(0)
    while n16_sub < n_sub_blocks:
        first_n = (
            tile_t * Int32(TILE_COLS) + sub_block * cols_per_sub + n16_sub * Int32(16)
        )
        m_tiles = (rows + Int32(7)) >> Int32(3)
        mt = Int32(0)
        while mt < m_tiles:
            tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
            x0_fp8 = x_fp8_base + Int64(tok0) * Int64(shared_inter)
            x0_sf = x_sf_base + Int64(tok0) * Int64(sh_sf_stride)
            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

            if const_expr(k128_chunks > 0):
                for pre_s in cutlass.range_constexpr(n_st - 1):
                    if Int32(pre_s) < Int32(k128_chunks):
                        st_ptr = smem_base + Int32(pre_s * st_stride)
                        cp_async4_shared_global_l2hint(
                            st_ptr + cp_swiz_off,
                            w_base
                            + Int64(first_n + rl_cp) * Int64(shared_inter)
                            + Int64(Int32(pre_s * 128) + (cp_col16 << Int32(4))),
                            l2_policy,
                        )
                        if tid < Int32(16):
                            cp_async_u32_shared_global_l2hint(
                                st_ptr + Int32(2048) + (tid << Int32(2)),
                                s_base
                                + _f8_128x4_offset(
                                    first_n + tid, Int32(pre_s * 4), k_blocks4
                                ),
                                l2_policy,
                            )
                        cute.arch.cp_async_commit_group()

                k_cur = Int32(0)
                cur_st = Int32(0)
                while k_cur < Int32(k128_chunks):
                    cur_ptr = smem_base + cur_st * Int32(st_stride)
                    k_pf = k_cur + Int32(n_st - 1)
                    pf_st = cur_st - Int32(1)
                    if pf_st < Int32(0):
                        pf_st = Int32(n_st - 1)
                    if k_pf < Int32(k128_chunks):
                        pf_ptr = smem_base + pf_st * Int32(st_stride)
                        cp_async4_shared_global_l2hint(
                            pf_ptr + cp_swiz_off,
                            w_base
                            + Int64(first_n + rl_cp) * Int64(shared_inter)
                            + Int64(k_pf * Int32(128) + (cp_col16 << Int32(4))),
                            l2_policy,
                        )
                        if tid < Int32(16):
                            cp_async_u32_shared_global_l2hint(
                                pf_ptr + Int32(2048) + (tid << Int32(2)),
                                s_base
                                + _f8_128x4_offset(
                                    first_n + tid, k_pf * Int32(4), k_blocks4
                                ),
                                l2_policy,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(n_st - 1)
                    else:
                        if Int32(k128_chunks - 1) - k_cur >= Int32(1):
                            cute.arch.cp_async_wait_group(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    sfa = (
                        ld_shared_u32(
                            cur_ptr
                            + Int32(2048)
                            + ((group + n8_sf * Int32(8)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    sfb0 = (
                        ld_global_u32(x0_sf + Int64(k_cur * Int32(4))) >> warp_shift
                    ) & Uint32(0xFF)
                    k_in_s = warp << Int32(5)
                    sw0 = (k_in_s ^ g_swiz_fp8) + (quad << Int32(2))
                    sw1 = ((k_in_s + Int32(16)) ^ g_swiz_fp8) + (quad << Int32(2))
                    wa0 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw0)
                    wa2 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw1)
                    wa1 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0
                    )
                    wa3 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1
                    )
                    x_off_k = Int64(k_cur * Int32(128) + k_in_s) + Int64(
                        quad << Int32(2)
                    )
                    xb0 = ld_global_u32(x0_fp8 + x_off_k)
                    xb1 = ld_global_u32(x0_fp8 + x_off_k + Int64(16))
                    a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa0,
                        wa1,
                        wa2,
                        wa3,
                        xb0,
                        xb1,
                        sfa,
                        sfb0,
                        bid_a=0,
                        bid_b=0,
                    )
                    cute.arch.sync_threads()
                    k_cur += Int32(1)
                    cur_st += Int32(1)
                    if cur_st == Int32(n_st):
                        cur_st = Int32(0)
            if const_expr(has_k64_tail):
                if warp == Int32(0):
                    row_a = first_n + group
                    row_b = first_n + group + Int32(8)
                    sf_row = first_n + group + n8_sf * Int32(8)
                    row_a_w = w_base + Int64(row_a) * Int64(shared_inter)
                    row_b_w = w_base + Int64(row_b) * Int64(shared_inter)
                    k_col = Int32(k128_chunks * 128) + quad * Int32(16)
                    pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                        row_a_w + Int64(k_col), False, l2_policy
                    )
                    pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                        row_b_w + Int64(k_col), False, l2_policy
                    )
                    sfa = ld_global_u32(
                        s_base
                        + _f8_128x4_offset(sf_row, Int32(k128_chunks * 4), k_blocks4)
                    )
                    wa0_0, wa2_0, wa0_1, wa2_1 = _transpose_4x4_quad_u32(
                        pa0, pa1, pa2, pa3, quad
                    )
                    wa1_0, wa3_0, wa1_1, wa3_1 = _transpose_4x4_quad_u32(
                        pb0, pb1, pb2, pb3, quad
                    )
                    x0_0, x0_1, x0_2, x0_3 = ld_global_v4_u32(x0_fp8 + Int64(k_col))
                    sfb0 = ld_global_u32(x0_sf + Int64(k128_chunks * 4))
                    xb0_0, xb1_0, xb0_1, xb1_1 = _transpose_4x4_quad_u32(
                        x0_0, x0_1, x0_2, x0_3, quad
                    )
                    a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa0_0,
                        wa1_0,
                        wa2_0,
                        wa3_0,
                        xb0_0,
                        xb1_0,
                        sfa,
                        sfb0,
                        bid_a=0,
                        bid_b=0,
                    )
                    a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa0_1,
                        wa1_1,
                        wa2_1,
                        wa3_1,
                        xb0_1,
                        xb1_1,
                        sfa,
                        sfb0,
                        bid_a=1,
                        bid_b=1,
                    )

            w_off_s = warp * Int32(128)
            r_lo = quad * Int32(2)
            ep_smem[w_off_s + r_lo * Int32(16) + group] = a0
            ep_smem[w_off_s + (r_lo + Int32(1)) * Int32(16) + group] = a1
            ep_smem[w_off_s + r_lo * Int32(16) + group + Int32(8)] = a2
            ep_smem[w_off_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3
            cute.arch.sync_threads()

            if tid < Int32(16):
                lr = tid >> Int32(1)
                half_n = tid & Int32(1)
                r_abs = mt * Int32(8) + lr
                if r_abs < rows:
                    f0, f1, f2, f3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    f4, f5, f6, f7 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    for w in cutlass.range_constexpr(num_warps):
                        s_idx = Int32(w * 128) + lr * Int32(16) + half_n * Int32(8)
                        f0 = f0 + ep_smem[s_idx + Int32(0)]
                        f1 = f1 + ep_smem[s_idx + Int32(1)]
                        f2 = f2 + ep_smem[s_idx + Int32(2)]
                        f3 = f3 + ep_smem[s_idx + Int32(3)]
                        f4 = f4 + ep_smem[s_idx + Int32(4)]
                        f5 = f5 + ep_smem[s_idx + Int32(5)]
                        f6 = f6 + ep_smem[s_idx + Int32(6)]
                        f7 = f7 + ep_smem[s_idx + Int32(7)]
                    p0 = pack_f32x2_to_bfloat2(f0, f1)
                    p1 = pack_f32x2_to_bfloat2(f2, f3)
                    p2 = pack_f32x2_to_bfloat2(f4, f5)
                    p3 = pack_f32x2_to_bfloat2(f6, f7)
                    dst = out_base + (
                        Int64(r_abs) * Int64(hidden_size)
                        + Int64(first_n + half_n * Int32(8))
                    ) * Int64(2)
                    st_global_v4_u32(dst, p0, p1, p2, p3)
            cute.arch.sync_threads()
            mt += Int32(1)
        n16_sub += Int32(1)
    if const_expr(do_fence):
        if tid < Int32(16):
            fence_acq_rel_gpu()
        cute.arch.sync_threads()


@dataclass(frozen=True)
class W4A8DecodeScratchLayout:
    """Deterministic caller-owned scratch layout for persistent W4A8 decode layers."""

    total_bytes: int
    sync_bytes: int
    work_bytes: int
    sync_cnt_off: int
    sync_sense_off: int
    sync_tree_off: int
    epoch_word_off: int
    wo_tmp_off: int
    wo_splitk_off: int
    wo_splitk_flags_off: int
    wo_local_off: int
    wo_tile_ready_off: int
    fn0_partials_off: int
    fn0_arrive_off: int
    fn1_partials_off: int
    fn1_arrive_off: int
    attn_pre_off: int
    attn_post_off: int
    attn_comb_off: int
    ffn_post_off: int
    ffn_comb_off: int
    y_pre_norm_off: int
    tile_sq_off: int
    y_ffn_norm_off: int
    y_ffn_fp8_off: int
    y_ffn_sf_off: int
    router_partials_off: int
    router_counter_off: int
    router_logits_off: int
    topk_logits_off: int
    topk_ids_off: int
    topk_weights_off: int
    route_meta_off: int
    shared_inter_off: int
    shared_out_off: int
    sh_fc1_splitk_off: int
    sh_fc1_splitk_flags_off: int
    fc1_splitk_off: int
    fc1_splitk_flags_off: int
    moe_inter_fp8_off: int
    moe_inter_sf_off: int
    fc2_routes_off: int
    fc2_tile_arrive_off: int
    mlp_local_off: int
    mlp_tile_pushed_off: int
    ffn_dag_ctrl_off: int
    fc1_exp_cnt_off: int
    fc1_exp_sense_off: int
    resid_mid_off: int

    def spec(self, device: torch.device) -> ScratchBufferSpec:
        return scratch_buffer_spec(
            "decode_w4a8_layer",
            nbytes=self.total_bytes,
            device=torch.device(device),
            alignment=SCRATCH_ALIGN_BYTES,
        )

    def work_spec(self, device: torch.device) -> ScratchBufferSpec:
        return scratch_buffer_spec(
            "decode_w4a8_work",
            nbytes=self.work_bytes,
            device=torch.device(device),
            alignment=SCRATCH_ALIGN_BYTES,
        )


def compute_w4a8_decode_scratch_layout(
    *,
    max_tokens: int,
    hidden_size: int,
    local_groups: int,
    rank_dim: int,
    experts: int,
    top_k: int,
    inter_local: int,
    shared_inter: int = 0,
    max_group_rows: int = 8,
    wo_a_split_k: int = 4,
    router_split_k: int = 4,
    sh_fc1_split_k: int = 1,
    fc1_split_k: int = 8,
    fn_ctas_override: int | None = None,
    sh_n_step: int = 16,
    group_width: int = 4096,
) -> W4A8DecodeScratchLayout:
    """Compute exact 256B-aligned offsets for all persistent scratch sub-buffers."""
    m = int(max_tokens)
    h = int(hidden_size)
    num_tiles = h // TILE_COLS
    if fn_ctas_override is not None:
        fn_ctas = int(fn_ctas_override)
    elif (
        m <= GB202_SMALL_M_MAX_TOKENS
        and (4 * h) % 80 == 0
        and ((4 * h) // 80) % 64 == 0
    ):
        fn_ctas = 80
    else:
        fn_ctas = _fn_ctas_for_hidden(h)
    m_tiles = (m + 7) // 8
    max_pairs = m * int(top_k)
    inter_pad = ((int(inter_local) + 127) // 128) * 128
    n_n64 = int(inter_local) // 64
    wo_n_blocks = int(local_groups) * (int(rank_dim) // 16)
    r_n_blocks = (int(experts) + 15) // 16
    sh_n_blocks = max(1, int(shared_inter) // int(sh_n_step))
    sh_elem_per_mt = 512 if int(sh_n_step) == 32 else 256

    cursor = 0

    def alloc(nbytes: int) -> int:
        nonlocal cursor
        off = cursor
        cursor = align_up(cursor + max(int(nbytes), 16), SCRATCH_ALIGN_BYTES)
        return off

    # Self-resetting zero-initialized sync/control region at offset 0 (zeroed once at init!).
    # Every atomic/sense counter is 128B cache-line isolated (ZERO L2 false sharing across 564 CTAs!).
    sync_cnt_off = alloc(_NUM_PERSISTENT_BARRIERS * 128)
    sync_sense_off = alloc(_NUM_PERSISTENT_BARRIERS * 128)
    sync_tree_off = alloc(16 * 128)
    epoch_word_off = alloc(384)
    wo_splitk_flags_off = alloc(wo_n_blocks * 128)
    # [0..num_tiles-1]*128 = WO-B arrive cnt, [num_tiles..2*num_tiles-1]*128 = tile sense,
    # [2*num_tiles]*128 = sq_cnt, [2*num_tiles+1]*128 = sq_sense!
    wo_tile_ready_off = alloc((2 * num_tiles + 4) * 128)
    fn0_arrive_off = alloc(4 * 128)
    fn1_arrive_off = alloc(4 * 128)
    router_counter_off = alloc(
        max(
            (r_n_blocks + 4) * 4,
            (r_n_blocks + 6) * 128,
            ((int(experts) * 4 + 127) // 128) * 128 + 18 * 128,
        )
    )
    sh_fc1_splitk_flags_off = alloc(sh_n_blocks * 128)
    # Adaptive SmallM FC1 split-K supports up to 2 full waves (<= 1280 split slots) for rows <= 4.
    fc1_splitk_slots = max(1280, max_pairs * n_n64) if int(fc1_split_k) > 1 else 1
    fc1_splitk_flags_off = alloc(fc1_splitk_slots * 128)
    fc2_tile_arrive_off = alloc(num_tiles * 128)
    # [0..num_tiles-1]*128 = tile pushed sense, [num_tiles]*128 = EndNorm cnt, [num_tiles+1]*128 = EndNorm sense!
    mlp_tile_pushed_off = alloc((num_tiles + 4) * 128)
    # Decoupled FFN DAG control block (16 x 128B cache-line isolated slots!):
    # [0]=sh_fc1_cnt, [1]=sh_fc1_sense, [2]=fn1_cnt, [3]=fn1_sense,
    # [4]=router_sense, [5]=p3_cursor, [6]=p4_cursor, [7]=p4_recv_cursor,
    # [8]=sh_down_cnt, [9]=sh_down_sense
    ffn_dag_ctrl_off = alloc(16 * 128)
    # Per-expert FC1 -> FC2 readiness (128B isolated -> ZERO false sharing between writers & spinners!).
    fc1_exp_cnt_off = alloc(max_pairs * 128)
    fc1_exp_sense_off = alloc(max_pairs * 128)
    sync_bytes = cursor

    # Ephemeral data workspace (0-based in work_ptr; no zero-init required -> ScratchArena-aliasable!).
    wcursor = 0

    def walloc(nbytes: int) -> int:
        nonlocal wcursor
        off = wcursor
        wcursor = align_up(wcursor + max(int(nbytes), 16), SCRATCH_ALIGN_BYTES)
        return off

    wo_tmp_off = walloc(m * int(local_groups) * int(rank_dim) * 2)
    wo_local_off = walloc(m * h * 2)
    fn0_partials_off = walloc(m * fn_ctas * MHC_PARTIAL_STRIDE * 4)
    fn1_partials_off = walloc(m * fn_ctas * MHC_PARTIAL_STRIDE * 4)
    attn_pre_off = walloc(m * 4 * 4)
    attn_post_off = walloc(m * 4 * 4)
    attn_comb_off = walloc(m * 16 * 4)
    ffn_post_off = walloc(m * 4 * 4)
    ffn_comb_off = walloc(m * 16 * 4)
    y_pre_norm_off = walloc(m * h * 2)
    tile_sq_off = walloc(m * num_tiles * 4)
    y_ffn_norm_off = walloc(m * h * 2)
    y_ffn_fp8_off = walloc(m * h)
    y_ffn_sf_off = walloc(m * (h // 32))
    topk_logits_off = walloc(max_pairs * 4)
    topk_ids_off = walloc(max_pairs * 4)
    topk_weights_off = walloc(max_pairs * 4)
    route_meta_off = walloc((1 + (2 + int(max_group_rows)) * max_pairs) * 4)
    shared_inter_off = walloc(max(1, m * int(shared_inter)) * 2)
    shared_out_off = walloc(m * h * 2)
    moe_inter_fp8_off = walloc(max_pairs * inter_pad)
    moe_inter_sf_off = walloc(max_pairs * (inter_pad // 32))
    woa_quant_bytes = align_up(
        m * int(local_groups) * int(group_width), SCRATCH_ALIGN_BYTES
    ) + align_up(
        m * int(local_groups) * max(1, int(group_width) // 32), SCRATCH_ALIGN_BYTES
    )
    fc2_routes_off = walloc(max(max_pairs * h * 2, woa_quant_bytes))
    resid_mid_off = walloc(m * 4 * h * 2)

    # Barrier-disjoint phase union:
    #   Branch A (Phase 0 ONLY, dead before Barrier 2): wo_splitk_off
    #   Branch B (Phase 2-4 ONLY, after Barrier 2): router_partials + router_logits + sh_fc1_splitk + fc1_splitk + mlp_local
    # Keeps M=128 work_bytes <= 31.2 MiB (fits 100% inside GB202's 32 MiB L2 persistence window!).
    union_base = wcursor
    wo_n32_blocks = int(local_groups) * max(1, int(rank_dim) // 32)
    wo_splitk_slots = max(
        wo_n_blocks * int(wo_a_split_k),
        (wo_n32_blocks * max(int(wo_a_split_k), 8) * 2)
        if int(wo_a_split_k) > 1
        else wo_n_blocks,
        640 if int(wo_a_split_k) > 1 else wo_n_blocks,
    )
    wo_splitk_off = union_base
    branch_a_end = align_up(
        union_base + max(wo_splitk_slots * m_tiles * 128 * 4, 16), SCRATCH_ALIGN_BYTES
    )

    wcursor = union_base
    r_n_blocks_32 = (int(experts) + 31) // 32
    r_partials_base_bytes = align_up(
        max(r_n_blocks * 128, r_n_blocks_32 * 256) * int(router_split_k) * m_tiles * 4,
        256,
    )
    router_partials_off = walloc(
        r_partials_base_bytes + 8 * int(experts) * 12 + int(experts) * 2 * 4
    )
    router_logits_off = walloc(m * int(experts) * 4)
    sh_fc1_splitk_off = walloc(
        (sh_n_blocks * int(sh_fc1_split_k) * m_tiles * sh_elem_per_mt * 4)
        if (int(shared_inter) > 0 and int(sh_fc1_split_k) > 1)
        else 16
    )
    # Adaptive SmallM FC1 split-K supports up to 1280 split slots and group_count <= 8 (rows <= 8).
    fc1_splitk_off = walloc((1280 * 8 * 128 * 4) if int(fc1_split_k) > 1 else 16)
    mlp_local_off = walloc(m * h * 2)
    wcursor = max(branch_a_end, wcursor)
    work_bytes = wcursor

    return W4A8DecodeScratchLayout(
        total_bytes=sync_bytes + work_bytes,
        sync_bytes=sync_bytes,
        work_bytes=work_bytes,
        sync_cnt_off=sync_cnt_off,
        sync_sense_off=sync_sense_off,
        sync_tree_off=sync_tree_off,
        epoch_word_off=epoch_word_off,
        wo_tmp_off=wo_tmp_off,
        wo_splitk_off=wo_splitk_off,
        wo_splitk_flags_off=wo_splitk_flags_off,
        wo_local_off=wo_local_off,
        wo_tile_ready_off=wo_tile_ready_off,
        fn0_partials_off=fn0_partials_off,
        fn0_arrive_off=fn0_arrive_off,
        fn1_partials_off=fn1_partials_off,
        fn1_arrive_off=fn1_arrive_off,
        attn_pre_off=attn_pre_off,
        attn_post_off=attn_post_off,
        attn_comb_off=attn_comb_off,
        ffn_post_off=ffn_post_off,
        ffn_comb_off=ffn_comb_off,
        y_pre_norm_off=y_pre_norm_off,
        tile_sq_off=tile_sq_off,
        y_ffn_norm_off=y_ffn_norm_off,
        y_ffn_fp8_off=y_ffn_fp8_off,
        y_ffn_sf_off=y_ffn_sf_off,
        router_partials_off=router_partials_off,
        router_counter_off=router_counter_off,
        router_logits_off=router_logits_off,
        topk_logits_off=topk_logits_off,
        topk_ids_off=topk_ids_off,
        topk_weights_off=topk_weights_off,
        route_meta_off=route_meta_off,
        shared_inter_off=shared_inter_off,
        shared_out_off=shared_out_off,
        sh_fc1_splitk_off=sh_fc1_splitk_off,
        sh_fc1_splitk_flags_off=sh_fc1_splitk_flags_off,
        fc1_splitk_off=fc1_splitk_off,
        fc1_splitk_flags_off=fc1_splitk_flags_off,
        moe_inter_fp8_off=moe_inter_fp8_off,
        moe_inter_sf_off=moe_inter_sf_off,
        fc2_routes_off=fc2_routes_off,
        fc2_tile_arrive_off=fc2_tile_arrive_off,
        mlp_local_off=mlp_local_off,
        mlp_tile_pushed_off=mlp_tile_pushed_off,
        ffn_dag_ctrl_off=ffn_dag_ctrl_off,
        fc1_exp_cnt_off=fc1_exp_cnt_off,
        fc1_exp_sense_off=fc1_exp_sense_off,
        resid_mid_off=resid_mid_off,
    )


def init_w4a8_decode_scratch(
    scratch: torch.Tensor, layout: W4A8DecodeScratchLayout
) -> None:
    """Zero-initialize only the self-resetting control counters once before first launch."""
    if scratch.numel() * scratch.element_size() < layout.sync_bytes:
        raise ValueError(
            f"decode sync scratch too small: need {layout.sync_bytes} B, got "
            f"{scratch.numel() * scratch.element_size()} B"
        )
    # Control counters occupy [0, sync_bytes); zero once and all kernels self-reset on device.
    scratch.view(torch.uint8).narrow(0, 0, layout.sync_bytes).zero_()


@cute.jit
def _sptr(scratch_ptr: cute.Pointer, dtype, offset: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        Int64(scratch_ptr.toint()) + Int64(offset),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )


@cute.jit
def _flat(ptr: cute.Pointer, n_log2: cutlass.Constexpr[int] = 36):
    return cute.make_tensor(ptr, cute.make_layout((Int64(1) << Int64(n_log2),)))


class W4A8DecodeLayerKernel:
    """Single-launch persistent SM120 W4A8 MXFP4 post-attention decode megakernel.

    Supports both full-layer (``ffn_only=False``) and standalone FFN-only
    (``ffn_only=True``) execution across TP1/TP2/TP3/TP4, SmallM (``3x128``) &
    MidM (``2x256``), ``canonical_presplit`` & ``standard``, dense & inline CSF
    scales, and all 4 mHC epilogue modes + ``WRITE_STREAM_MEAN``.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 5120,
        inter_local: int = 576,
        experts: int = 384,
        top_k: int = 6,
        local_groups: int = 2,
        rank_dim: int = 1024,
        group_width: int = 4096,
        shared_inter: int = 0,
        world_size: int = 4,
        rank: int = 0,
        max_tokens: int = 16,
        weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline: bool = False,
        transport: str = "oneshot",
        mlp_transport: str | None = None,
        wire_mode: str = "bf16",
        epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
        has_attn_fn: bool = True,
        run_ffn_fn: bool = True,
        write_stream_mean: bool = False,
        has_token_scale: bool = False,
        fuse_inv_rope: bool = True,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        fn_is_bf16: bool = False,
        norm_is_bf16: bool = True,
        score_func: str = "sigmoid",
        renormalize: bool = True,
        has_correction_bias: bool = True,
        has_image_bias: bool = False,
        has_valid_tokens: bool = False,
        bias_is_bf16: bool = False,
        rms_eps: float = 1e-20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
        sinkhorn_iters: int = 20,
        swiglu_limit: float | None = None,
        emit_next_mxfp8: bool = True,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        num_banks: int = LAMPORT_NUM_BANKS,
        ffn_only: bool = False,
        use_pdl: bool = True,
    ) -> None:
        if hidden_size <= 0 or hidden_size % TILE_COLS != 0:
            raise ValueError(
                f"hidden_size must be a multiple of {TILE_COLS}, got {hidden_size}"
            )
        if inter_local < 64 or inter_local % 64 != 0:
            raise ValueError(
                f"inter_local must be a multiple of 64 >= 64, got {inter_local}"
            )
        if epilogue_mode not in VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")
        if not 1 <= max_tokens <= GB202_MID_M_MAX_TOKENS:
            raise ValueError(
                f"max_tokens must be in [1, {GB202_MID_M_MAX_TOKENS}], got {max_tokens}"
            )
        if shared_inter < 0 or (shared_inter > 0 and shared_inter % 64 != 0):
            raise ValueError(
                f"shared_inter must be 0 or a multiple of 64 >= 64, got {shared_inter}"
            )
        if not ffn_only:
            if int(local_groups) <= 0:
                raise ValueError(f"local_groups must be >= 1, got {local_groups}")
            if int(rank_dim) < 128 or int(rank_dim) % 128 != 0:
                raise ValueError(
                    f"rank_dim must be a positive multiple of 128, got {rank_dim}"
                )
            if int(group_width) < 128 or int(group_width) % 128 != 0:
                raise ValueError(
                    f"group_width must be a positive multiple of 128, got {group_width}"
                )
            if fuse_inv_rope and int(group_width) % int(head_dim) != 0:
                raise ValueError(
                    f"fuse_inv_rope=True requires group_width % head_dim ({head_dim}) == 0, "
                    f"got {group_width}"
                )

        self.hidden_size = int(hidden_size)
        self.num_tiles = self.hidden_size // TILE_COLS
        self.inter_local = int(inter_local)
        self.inter_pad = ((self.inter_local + 127) // 128) * 128
        self.n64_tail = (self.inter_local % 128) == 64
        self.n_n64_tiles = self.inter_local // 64
        self.k_slices_fc1 = self.hidden_size // 128
        self.k_slices_fc2 = (self.inter_local + 127) // 128
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.local_groups = int(local_groups)
        self.rank_dim = int(rank_dim)
        self.group_width = int(group_width)
        self.shared_inter = int(shared_inter)
        self.has_shared_expert = self.shared_inter > 0
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.max_tokens = int(max_tokens)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        self.csf_inline = bool(csf_inline)
        self.transport = str(transport)
        self.mlp_transport = str(transport if mlp_transport is None else mlp_transport)
        self.wire_mode = str(wire_mode)
        self.mlp_wire_mode = "bf16" if self.mlp_transport != "rsag" else self.wire_mode
        self.epilogue_mode = int(epilogue_mode)
        self.has_attn_fn = bool(has_attn_fn)
        self.run_ffn_fn = bool(run_ffn_fn)
        self.write_stream_mean = bool(write_stream_mean)
        self.has_token_scale = bool(has_token_scale)
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.fn_is_bf16 = bool(fn_is_bf16)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        self.num_banks = int(num_banks)
        self.ffn_only = bool(ffn_only)
        self.use_pdl = bool(use_pdl)

        # Dual-occupancy GB202 regime selection.
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        can_n32_wo = (self.rank_dim % 128 == 0) and (self.group_width % 128 == 0)
        self.use_mxfp8_wo_a = False
        self.use_mxfp8_wo_b = can_n32_wo
        self.use_mxfp8_sh_down = self.has_shared_expert
        self.use_smallm_n32_wo_a = self.is_small_m and can_n32_wo
        self.use_smallm_smem_wo_b = self.is_small_m and self.use_mxfp8_wo_b
        self.use_midm_mxfp8_wo_a = (
            (not self.is_small_m)
            and (self.rank_dim % 32 == 0)
            and (self.group_width % 256 == 0)
            and (self.max_tokens <= 128)
        )
        self.use_midm_smem_x_wo_b = (
            (not self.is_small_m)
            and self.use_mxfp8_wo_b
            and (self.hidden_size % 32 == 0)
            and (self.rank_dim % 128 == 0)
            and (self.max_tokens <= 128)
        )
        self.use_midm_smem_x_router = (
            (not self.is_small_m)
            and (self.experts % 16 == 0)
            and (self.hidden_size % 64 == 0)
            and (self.max_tokens <= 128)
        )
        # SmallM M=4..8 coalesced 512B MPS bursts in do_recv_p1 beat 16-col direct RS pushes
        # from 320 WO-B CTAs by -1.7..-2.7 us/layer across Target and Draft!
        self.wob_direct_push_rsag = False
        self.target_ctas_per_sm = 3 if self.is_small_m else 2
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_rregcount = (
            GB202_SMALL_M_MAX_REGS if self.is_small_m else GB202_MID_M_MAX_REGS
        )
        self.smem_limit = (
            GB202_SMALL_M_SMEM_LIMIT if self.is_small_m else GB202_MID_M_SMEM_LIMIT
        )

        # Hybrid Expert Scheduler threshold (M <= 8 and M*top_k <= 64 -> zero-LPT warp-register dedup).
        self.use_register_dispatch = (
            self.max_tokens <= 8 and (self.max_tokens * self.top_k) <= 64
        )
        self.max_pairs = self.max_tokens * self.top_k
        (
            self.fn_ctas,
            self.wo_a_split_k,
            self.router_split_k,
            self.sh_fc1_split_k,
            self.fc1_max_split_k,
            self.sh_n_step,
            self.max_group_rows,
        ) = w4a8_decode_split_k_params(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            group_width=self.group_width,
            experts=self.experts,
            shared_inter=self.shared_inter,
            has_attn_fn=self.has_attn_fn,
        )
        self.fc1_split_k = self.fc1_max_split_k

        # Inline CSF readers (w13: 2 sections [up, gate]; w2: 1 section).
        if self.csf_inline:
            self.w13_csf_reader = CsfInlineReader(
                (
                    2 * self.inter_local,
                    self.hidden_size // 32,
                    1,
                    9,
                    self.inter_local,
                    self.hidden_size // 32,
                    self.experts,
                    8,
                    1,
                    3,
                    2,
                ),
                coherent=False,
            )
            self.w2_csf_reader = CsfInlineReader(
                (
                    self.hidden_size,
                    self.inter_local // 32,
                    1,
                    9,
                    self.hidden_size,
                    self.inter_local // 32,
                    self.experts,
                    8,
                    1,
                    3,
                    1,
                ),
                coherent=False,
            )
        else:
            self.w13_csf_reader = None
            self.w2_csf_reader = None

        # Unioned Shared Memory layout (strict GB202 build-time assertion!).
        # Multi-stage cp.async4 ring buffer: 3 stages on SmallM (<= 32 KiB -> 3 CTAs/SM),
        # 4 stages on MidM (<= 48 KiB -> 2 CTAs/SM) for full GDDR7 MSHR saturation!
        self.a_stage_bytes = min(self.max_group_rows, 16) * 128
        self.sfa_stage_bytes = 128
        self.b_half_bytes = 64 * 128 // 2  # 4096 B
        self.sfb_half_bytes = (
            COMPACT_1BIT_SLOT_BYTES  # 256 B (both dense N64 & CSF 1-bit!)
        )
        self.stage_bytes = (
            self.a_stage_bytes
            + self.sfa_stage_bytes
            + 2 * (self.b_half_bytes + self.sfb_half_bytes)
        )
        # Align each stage to 256 B.
        self.stage_stride = ((self.stage_bytes + 255) // 256) * 256
        lpt_bytes = (2 * self.experts + self.max_tokens + 16 + 2 * self.max_pairs) * 4
        wo_partials_bytes = (2 * self.num_warps * 128) * 4  # Gate+Up shared partials

        # SmallM runs direct-to-register FC1 & FC2 (zero w4a8_stages SMEM!), so its true
        # union peak is 3-stage WO/ShFC1 (13,056 B) + 1,152 B ctrl tail = 14.3 KiB <= 24 KiB (4 CTAs/SM!).
        if self.is_small_m:
            self.w4a8_stages = 1
            small_payload = max(3 * 4352 + 1024, 8192, lpt_bytes, wo_partials_bytes)
            small_payload = ((small_payload + 255) // 256) * 256
            self.ctrl_offset = small_payload
        else:
            preferred_stages = 4
            chosen_stages = 2
            for cand_st in (preferred_stages, 3, 2):
                cand_ctrl = cand_st * self.stage_stride
                cand_min = max(
                    cand_ctrl + 1152, lpt_bytes + 1152, wo_partials_bytes + 1152
                )
                cand_bytes = ((cand_min + 255) // 256) * 256
                if cand_bytes <= self.smem_limit:
                    chosen_stages = cand_st
                    break
            self.w4a8_stages = chosen_stages
            min_midm_payload = (3 * 8448 + 4 * 512 * 4) if self.use_mxfp8_sh_down else 0
            if (
                self.use_midm_mxfp8_wo_a
                or self.use_midm_smem_x_wo_b
                or self.use_midm_smem_x_router
            ):
                min_midm_payload = max(
                    min_midm_payload, 38144 if self.max_tokens <= 64 else 42240
                )
            min_midm_payload = ((min_midm_payload + 255) // 256) * 256
            self.ctrl_offset = max(
                self.w4a8_stages * self.stage_stride, min_midm_payload
            )
        # Control union tail (flags + SMEM pair_ids/tok_ids [32 x Int32 = 128B each] + 64-entry reg dedup).
        self.pair_smem_off = self.ctrl_offset + 64
        self.tok_smem_off = self.ctrl_offset + 192
        self.batch_exp_smem_off = self.ctrl_offset + 64
        self.batch_cnt_smem_off = self.ctrl_offset + 80
        self.batch_pairs_smem_off = self.ctrl_offset + 192
        min_union = max(
            self.ctrl_offset + 1152, lpt_bytes + 1152, wo_partials_bytes + 1152
        )
        self.smem_bytes = ((min_union + 255) // 256) * 256
        self.smem_words = self.smem_bytes // 4
        if self.smem_bytes > self.smem_limit:
            raise ValueError(
                f"W4A8DecodeLayerKernel SMEM ({self.smem_bytes} B) exceeds GB202 "
                f"{self.target_ctas_per_sm}-CTA/SM limit ({self.smem_limit} B)!"
            )

    def scratch_layout(self) -> W4A8DecodeScratchLayout:
        return compute_w4a8_decode_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            experts=self.experts,
            top_k=self.top_k,
            inter_local=self.inter_local,
            shared_inter=self.shared_inter,
            max_group_rows=self.max_group_rows,
            wo_a_split_k=self.wo_a_split_k,
            router_split_k=self.router_split_k,
            sh_fc1_split_k=self.sh_fc1_split_k,
            fc1_split_k=self.fc1_max_split_k,
            fn_ctas_override=self.fn_ctas,
            sh_n_step=self.sh_n_step,
            group_width=self.group_width,
        )

    @cute.jit
    def _run_fc1_paired_n64_task(
        self,
        y_fp8_u32: cute.Tensor,
        y_sf_u8: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb: cute.Tensor,
        alpha13: cute.Tensor,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        fc1_splitk_f32: cute.Tensor,
        fc1_splitk_flags_ptr: cute.Pointer,
        smem_base: Int32,
        smem_flag: cute.Tensor,
        expert: Int32,
        nt64: Int32,
        k_split: Int32,
        eff_fc1_sk: Int32,
        task_id: Int32,
        group_count: Int32,
        pair_ids_smem: Int32,
        tok_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """Paired Gate + Up W4A8 FC1 (N=64, K=H) + inline SwiGLU + MXFP8 quantize!

        Supports multi-stage ``w4a8_stages`` (3 SmallM / 4 MidM) ``cp.async4`` ring
        buffer, arbitrary uneven runtime ``eff_fc1_sk`` (up to 20 on SmallM!), SMEM
        ``pair_ids``/``tok_ids`` (zero lmem!), and defers global visibility to Barrier 4!
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        k_begin = (k_split * Int32(self.k_slices_fc1)) // eff_fc1_sk
        k_end = ((k_split + Int32(1)) * Int32(self.k_slices_fc1)) // eff_fc1_sk
        slices_per_split = k_end - k_begin

        # Scalar accumulators (avoid rmem local-stack allocation!):
        # - SmallM (4 warps, max_group_rows<=8): each warp computes up/gate half -> 8 regs.
        # - MidM   (8 warps, max_group_rows<=16): single zero-spill 16-row pass
        #   with L2::evict_last weight reuse -> 16 regs TOTAL (STACK<=48, 0 spills)!
        u0_0, u0_1, u0_2, u0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        g0_0, g0_1, g0_2, g0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        w_sub = warp & Int32(3)
        phys_tile = nt64 >> Int32(1)
        half = nt64 & Int32(1)

        if const_expr(self.is_small_m):
            # 100%-coalesced LDG.E.128 (v4.u32) direct-to-register ZERO-A/B-SMEM W4A8 FC1!
            # Warps 0,2 own UP (n32=0,1); Warps 1,3 own GATE (n32=0,1). Each warp owns 32
            # contiguous rows (sub_frag 0+1) -> 32.0/32.0 B/sector (ZERO excessive sectors!),
            # 2x fewer LDG instructions, and 2x fewer CSF bounds/exception scans per warp!
            is_gate_w = w_sub & Int32(1)
            n32 = w_sub >> Int32(1)
            row_lo_64 = (n32 * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            is_act_row = q < group_count
            tok_q = (
                ld_shared_u32(tok_ids_smem + (q << Int32(2))).to(Int32)
                if is_act_row
                else Int32(0)
            )
            a_row_w = Int64(tok_q) * Int64(self.hidden_size // 4)
            sf_row_b = Int64(y_sf_u8.iterator.toint()) + Int64(tok_q) * Int64(
                self.hidden_size // 32
            )

            my_w = Int64(0)
            my_sf = Int64(0)
            kb_stride_w = Int64(1024)
            k_stride_w = Int64(4096)
            k_stride_sf = Int64(256)
            if const_expr(self.n64_tail):
                n_rows = (
                    Int32(64)
                    if phys_tile == Int32(self.inter_local // 128)
                    else Int32(128)
                )
                k32_total = self.hidden_size // 32
                kb_stride_w = Int64((n_rows >> Int32(5)) * Int32(128))
                k_stride_w = kb_stride_w * Int64(4)
                k_stride_sf = Int64(n_rows)
                proj_w = Int64(self.inter_local * k32_total * 4)
                proj_sf = Int64(self.inter_local * k32_total // 4)
                my_w = (
                    Int64(expert) * Int64(self.inter_local * k32_total * 8)
                    + Int64(phys_tile) * Int64(128 * k32_total * 4)
                    + Int64(k_begin) * k_stride_w
                    + Int64((half * Int32(2) + n32) * Int32(128) + lane * Int32(4))
                    + Int64(is_gate_w) * proj_w
                )
                my_sf = (
                    Int64(expert) * Int64(self.inter_local * k32_total // 2)
                    + Int64(phys_tile) * Int64(128 * k32_total // 4)
                    + Int64(k_begin) * k_stride_sf
                    + Int64(half * Int32(64) + row_lo_64)
                    + Int64(is_gate_w) * proj_sf
                )
            else:
                n_tiles_total = (2 * self.inter_local) // 256
                my_gn64 = nt64 + is_gate_w * Int32(self.n_n64_tiles)
                my_pt = my_gn64 >> Int32(2)
                my_q = my_gn64 & Int32(3)
                my_tidx = (Int64(expert) * Int64(n_tiles_total) + Int64(my_pt)) * Int64(
                    self.k_slices_fc1
                ) + Int64(k_begin)
                my_w = my_tidx * Int64(4096) + Int64(
                    (my_q * Int32(2) + n32) * Int32(128) + lane * Int32(4)
                )
                my_sf = my_tidx * Int64(256) + Int64(my_q * Int32(64) + row_lo_64)

            if const_expr(self.csf_inline):
                w0_0, w0_1, w0_2, w0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                w1_0, w1_1, w1_2, w1_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if slices_per_split > Int32(0):
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w), l2_policy
                    )
                    w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w + kb_stride_w), l2_policy
                    )
                st13 = self.w13_csf_reader.plane.storage
                csf_base = Int64(w13_sfb.iterator.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + Int64(st13.source_records)
                my_exp = expert * Int32(2) + is_gate_w
                row_base13 = phys_tile * Int32(128)
                nr13 = (
                    Int32(128)
                    if const_expr(st13.rows % 128 == 0)
                    else cutlass.min(Int32(128), Int32(st13.rows) - row_base13)
                )
                csf_r0 = half * Int32(64) + row_lo_64
                warp_row_lo = half * Int32(64) + n32 * Int32(32)
                base_addr_m = (
                    csf_base
                    + Int64(st13.bases)
                    + Int64(my_exp * Int32(st13.rows) + row_base13 + csf_r0)
                )
                b0_u8 = ld_global_nc_u8(base_addr_m).to(Uint32)
                b1_u8 = ld_global_nc_u8(base_addr_m + Int64(16)).to(Uint32)
                base0_bcast = byte_perm(b0_u8, Uint32(0), Int32(0x0000))
                base1_bcast = byte_perm(b1_u8, Uint32(0), Int32(0x0000))
                my_codes_grp = (
                    csf_base
                    + Int64(st13.codes)
                    + Int64(my_exp) * Int64(st13.code_bytes)
                    + Int64(phys_tile) * Int64(128 * st13.columns // 8)
                )

                use_reg_b13 = st13.column_groups <= 64
                fm_lo, em_lo, fm_hi, em_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if const_expr(use_reg_b13):
                    fm_lo, em_lo, fm_hi, em_hi = _csf_load_bounds_warp64(
                        csf_base,
                        my_exp,
                        phys_tile,
                        lane,
                        column_groups=st13.column_groups,
                        page_bases_off=st13.page_bases,
                        offsets_off=st13.offsets,
                        pages=st13.pages,
                        prefixes=st13.prefixes,
                    )

                cw0, cw1, f_m, e_m, p0_m, v0_m = (
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                asc0 = Uint32(0)
                if slices_per_split > Int32(0):
                    cw0, cw1 = _csf_load_cword_pair32(
                        my_codes_grp,
                        k_begin,
                        nr13,
                        csf_r0,
                        is_tail_nc2=False,
                        rows_div_128=(st13.rows % 128 == 0),
                    )
                    if const_expr(use_reg_b13):
                        f_m, e_m = _csf_get_bounds_warp64(
                            fm_lo,
                            em_lo,
                            fm_hi,
                            em_hi,
                            k_begin,
                            column_groups=st13.column_groups,
                        )
                    else:
                        f_m, e_m = csf_group_bounds_nc(
                            csf_base,
                            my_exp,
                            phys_tile * Int32(st13.column_groups) + k_begin,
                            page_bases_off=st13.page_bases,
                            offsets_off=st13.offsets,
                            pages=st13.pages,
                            prefixes=st13.prefixes,
                        )
                    if is_act_row:
                        asc0 = ld_global_nc_u32(sf_row_b + Int64(k_begin * Int32(4)))
                    p0_m, v0_m = _csf_prefetch_exc0(
                        src_rec_base, vo_base, f_m, e_m, lane
                    )

                step = Int32(0)
                k_cur = k_begin
                while step < slices_per_split:
                    # Half-step continuous LDG.E.128 pipeline: issue kb=2,3 BEFORE CSF finish & kb=0,1 QMMA!
                    w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w + Int64(2) * kb_stride_w),
                        l2_policy,
                    )
                    w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w + Int64(3) * kb_stride_w),
                        l2_policy,
                    )
                    sfb_lo, sfb_hi = _csf_direct_finish_pair32(
                        src_rec_base,
                        vo_base,
                        base0_bcast,
                        base1_bcast,
                        cw0,
                        cw1,
                        f_m,
                        e_m,
                        p0_m,
                        v0_m,
                        csf_r0,
                        warp_row_lo,
                        lane,
                        is_tail_nc2=False,
                    )
                    ax0_0, ax2_0, ax0_1, ax2_1 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act_row:
                        if const_expr(self.canonical_presplit):
                            aw0 = a_row_w + Int64(k_cur * Int32(32)) + Int64(c)
                            ax0_0 = Uint32(y_fp8_u32[aw0])
                            ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(4)])
                            ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                            ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(12)])
                        else:
                            aw0 = (
                                a_row_w
                                + Int64(k_cur * Int32(32))
                                + Int64(c << Int32(1))
                            )
                            ax0_0 = Uint32(y_fp8_u32[aw0])
                            ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(1)])
                            ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                            ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(9)])
                    if const_expr(self.canonical_presplit):
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_0,
                            ax2_0,
                            sfb_lo,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_0,
                            ax2_0,
                            sfb_hi,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_1,
                            ax2_1,
                            sfb_lo,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_1,
                            ax2_1,
                            sfb_hi,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                    else:
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_0,
                            ax2_0,
                            sfb_lo,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_0,
                            ax2_0,
                            sfb_hi,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_1,
                            ax2_1,
                            sfb_lo,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_1,
                            ax2_1,
                            sfb_hi,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )

                    has_nxt_k = (step + Int32(1)) < slices_per_split
                    nxt_cw0, nxt_cw1, nxt_f_m, nxt_e_m, nxt_p0_m, nxt_v0_m = (
                        cw0,
                        cw1,
                        f_m,
                        e_m,
                        p0_m,
                        v0_m,
                    )
                    nxt_asc0 = asc0
                    nw0_0, nw0_1, nw0_2, nw0_3 = w0_0, w0_1, w0_2, w0_3
                    nw1_0, nw1_1, nw1_2, nw1_3 = w1_0, w1_1, w1_2, w1_3
                    if has_nxt_k:
                        my_w_nxt = my_w + k_stride_w
                        nw0_0, nw0_1, nw0_2, nw0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w_nxt), l2_policy
                        )
                        nw1_0, nw1_1, nw1_2, nw1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w_nxt + kb_stride_w), l2_policy
                        )
                        k_nxt = k_cur + Int32(1)
                        if const_expr(use_reg_b13):
                            nxt_f_m, nxt_e_m = _csf_get_bounds_warp64(
                                fm_lo,
                                em_lo,
                                fm_hi,
                                em_hi,
                                k_nxt,
                                column_groups=st13.column_groups,
                            )
                        else:
                            nxt_f_m, nxt_e_m = csf_group_bounds_nc(
                                csf_base,
                                my_exp,
                                phys_tile * Int32(st13.column_groups) + k_nxt,
                                page_bases_off=st13.page_bases,
                                offsets_off=st13.offsets,
                                pages=st13.pages,
                                prefixes=st13.prefixes,
                            )
                        nxt_cw0, nxt_cw1 = _csf_load_cword_pair32(
                            my_codes_grp,
                            k_nxt,
                            nr13,
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=(st13.rows % 128 == 0),
                        )
                        if is_act_row:
                            nxt_asc0 = ld_global_nc_u32(
                                sf_row_b + Int64(k_nxt * Int32(4))
                            )
                        nxt_p0_m, nxt_v0_m = _csf_prefetch_exc0(
                            src_rec_base, vo_base, nxt_f_m, nxt_e_m, lane
                        )

                    ax0_2, ax2_2, ax0_3, ax2_3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act_row:
                        if const_expr(self.canonical_presplit):
                            aw2 = (
                                a_row_w
                                + Int64(k_cur * Int32(32) + Int32(16))
                                + Int64(c)
                            )
                            ax0_2 = Uint32(y_fp8_u32[aw2])
                            ax2_2 = Uint32(y_fp8_u32[aw2 + Int64(4)])
                            ax0_3 = Uint32(y_fp8_u32[aw2 + Int64(8)])
                            ax2_3 = Uint32(y_fp8_u32[aw2 + Int64(12)])
                        else:
                            aw2 = (
                                a_row_w
                                + Int64(k_cur * Int32(32) + Int32(16))
                                + Int64(c << Int32(1))
                            )
                            ax0_2 = Uint32(y_fp8_u32[aw2])
                            ax2_2 = Uint32(y_fp8_u32[aw2 + Int64(1)])
                            ax0_3 = Uint32(y_fp8_u32[aw2 + Int64(8)])
                            ax2_3 = Uint32(y_fp8_u32[aw2 + Int64(9)])
                    if const_expr(self.canonical_presplit):
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_2,
                            ax2_2,
                            sfb_lo,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_2,
                            ax2_2,
                            sfb_hi,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_3,
                            ax2_3,
                            sfb_lo,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_3,
                            ax2_3,
                            sfb_hi,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                    else:
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_2,
                            ax2_2,
                            sfb_lo,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_2,
                            ax2_2,
                            sfb_hi,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_3,
                            ax2_3,
                            sfb_lo,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_3,
                            ax2_3,
                            sfb_hi,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                    w0_0, w0_1, w0_2, w0_3 = nw0_0, nw0_1, nw0_2, nw0_3
                    w1_0, w1_1, w1_2, w1_3 = nw1_0, nw1_1, nw1_2, nw1_3
                    cw0, cw1, f_m, e_m, p0_m, v0_m = (
                        nxt_cw0,
                        nxt_cw1,
                        nxt_f_m,
                        nxt_e_m,
                        nxt_p0_m,
                        nxt_v0_m,
                    )
                    asc0 = nxt_asc0
                    my_w = my_w + k_stride_w
                    k_cur += Int32(1)
                    step += Int32(1)
            else:
                sfb_lo = (
                    ld_global_nc_u32(get_ptr_as_int64(w13_sfb, my_sf))
                    if slices_per_split > Int32(0)
                    else Uint32(0)
                )
                sfb_hi = (
                    ld_global_nc_u32(get_ptr_as_int64(w13_sfb, my_sf + Int64(16)))
                    if slices_per_split > Int32(0)
                    else Uint32(0)
                )
                asc0 = (
                    ld_global_nc_u32(sf_row_b + Int64(k_begin * Int32(4)))
                    if (slices_per_split > Int32(0) and is_act_row)
                    else Uint32(0)
                )
                step = Int32(0)
                k_cur = k_begin
                while step < slices_per_split:
                    has_nxt_k = (step + Int32(1)) < slices_per_split
                    nxt_sfb_lo = sfb_lo
                    nxt_sfb_hi = sfb_hi
                    nxt_asc0 = asc0
                    if has_nxt_k:
                        nxt_sfb_lo = ld_global_nc_u32(
                            get_ptr_as_int64(w13_sfb, my_sf + k_stride_sf)
                        )
                        nxt_sfb_hi = ld_global_nc_u32(
                            get_ptr_as_int64(w13_sfb, my_sf + k_stride_sf + Int64(16))
                        )
                        if is_act_row:
                            nxt_asc0 = ld_global_nc_u32(
                                sf_row_b + Int64((k_cur + Int32(1)) * Int32(4))
                            )
                    for kb_p in cutlass.range_constexpr(2):
                        kb0 = kb_p * 2
                        kb1 = kb_p * 2 + 1
                        kb_off0 = Int64(kb0) * kb_stride_w
                        kb_off1 = Int64(kb1) * kb_stride_w
                        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w + kb_off0), l2_policy
                        )
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w + kb_off1), l2_policy
                        )
                        ax0_0, ax2_0, ax0_1, ax2_1 = (
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        if is_act_row:
                            if const_expr(self.canonical_presplit):
                                aw0 = (
                                    a_row_w
                                    + Int64(k_cur * Int32(32) + Int32(kb0 * 8))
                                    + Int64(c)
                                )
                                ax0_0 = Uint32(y_fp8_u32[aw0])
                                ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(4)])
                                ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                                ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(12)])
                            else:
                                aw0 = (
                                    a_row_w
                                    + Int64(k_cur * Int32(32) + Int32(kb0 * 8))
                                    + Int64(c << Int32(1))
                                )
                                ax0_0 = Uint32(y_fp8_u32[aw0])
                                ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(1)])
                                ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                                ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(9)])
                        if const_expr(self.canonical_presplit):
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_0,
                                ax2_0,
                                sfb_lo,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_0,
                                ax2_0,
                                sfb_hi,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_1,
                                ax2_1,
                                sfb_lo,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_1,
                                ax2_1,
                                sfb_hi,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                        else:
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_0,
                                ax2_0,
                                sfb_lo,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_0,
                                ax2_0,
                                sfb_hi,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_1,
                                ax2_1,
                                sfb_lo,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_1,
                                ax2_1,
                                sfb_hi,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                    sfb_lo = nxt_sfb_lo
                    sfb_hi = nxt_sfb_hi
                    asc0 = nxt_asc0
                    my_w = my_w + k_stride_w
                    my_sf = my_sf + k_stride_sf
                    k_cur += Int32(1)
                    step += Int32(1)

            # SmallM Epilogue: reuse smem_base as FP32 staging [2 (up/gate), 8, 64]
            up_smem = cute.make_tensor(
                cute.make_ptr(
                    Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                ),
                cute.make_layout((self.max_group_rows * 64,)),
            )
            gate_smem = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(self.max_group_rows * 64 * 4),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((self.max_group_rows * 64,)),
            )
            m0 = c * Int32(2)
            m1 = m0 + Int32(1)
            dst_smem_s = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base
                    + (
                        Int32(self.max_group_rows * 64 * 4)
                        if ((w_sub & Int32(1)) != Int32(0))
                        else Int32(0)
                    ),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((self.max_group_rows * 64,)),
            )
            r0_lo_c = (w_sub >> Int32(1)) * Int32(32) + q
            if m0 < group_count:
                dst_smem_s[m0 * Int32(64) + r0_lo_c] = u0_0
                dst_smem_s[m0 * Int32(64) + r0_lo_c + Int32(8)] = u0_2
                dst_smem_s[m0 * Int32(64) + r0_lo_c + Int32(16)] = g0_0
                dst_smem_s[m0 * Int32(64) + r0_lo_c + Int32(24)] = g0_2
            if m1 < group_count:
                dst_smem_s[m1 * Int32(64) + r0_lo_c] = u0_1
                dst_smem_s[m1 * Int32(64) + r0_lo_c + Int32(8)] = u0_3
                dst_smem_s[m1 * Int32(64) + r0_lo_c + Int32(16)] = g0_1
                dst_smem_s[m1 * Int32(64) + r0_lo_c + Int32(24)] = g0_3
            cute.arch.sync_threads()

            a_scale = Float32(alpha13[Int64(expert)])
            ready_for_act = Int32(1)
            if const_expr(self.fc1_max_split_k > 1):
                if eff_fc1_sk > Int32(1):
                    # Parallel v4 adaptive split-K (up + gate concurrently, group_count <= 8!).
                    sp_base_i64 = get_ptr_as_int64(
                        fc1_splitk_f32,
                        (Int64(task_id) * Int64(eff_fc1_sk) + Int64(k_split))
                        * Int64(8 * 128),
                    )
                    r = warp
                    while r < group_count:
                        is_g = lane >> Int32(4)
                        c4 = (lane & Int32(15)) * Int32(4)
                        rb = r * Int32(64) + c4
                        if is_g == Int32(0):
                            st_global_v4_f32(
                                sp_base_i64 + Int64(r * Int32(128) + c4) * Int64(4),
                                up_smem[rb + Int32(0)],
                                up_smem[rb + Int32(1)],
                                up_smem[rb + Int32(2)],
                                up_smem[rb + Int32(3)],
                            )
                        else:
                            st_global_v4_f32(
                                sp_base_i64
                                + Int64(r * Int32(128) + Int32(64) + c4) * Int64(4),
                                gate_smem[rb + Int32(0)],
                                gate_smem[rb + Int32(1)],
                                gate_smem[rb + Int32(2)],
                                gate_smem[rb + Int32(3)],
                            )
                        r += Int32(self.num_warps)
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        f_addr = Int64(fc1_splitk_flags_ptr.toint()) + Int64(
                            task_id
                        ) * Int64(128)
                        prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                        if prev == eff_fc1_sk - Int32(1):
                            _st_relaxed_gpu_i32(f_addr, Int32(0))
                            smem_flag[0] = Int32(1)
                        else:
                            smem_flag[0] = Int32(0)
                    cute.arch.sync_threads()
                    ready_for_act = smem_flag[0]
                    if ready_for_act != Int32(0):
                        task_base_i64 = get_ptr_as_int64(
                            fc1_splitk_f32,
                            Int64(task_id) * Int64(eff_fc1_sk) * Int64(8 * 128),
                        )
                        r = warp
                        while r < group_count:
                            is_g = lane >> Int32(4)
                            c4 = (lane & Int32(15)) * Int32(4)
                            v0, v1, v2, v3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            g_off = is_g * Int32(64) + c4
                            sp = Int32(0)
                            while sp < eff_fc1_sk:
                                off_b = (
                                    Int64(sp) * Int64(8 * 128)
                                    + Int64(r * Int32(128) + g_off)
                                ) * Int64(4)
                                l0, l1, l2, l3 = _ld_global_cg_v4_f32(
                                    task_base_i64 + off_b
                                )
                                v0, v1, v2, v3 = v0 + l0, v1 + l1, v2 + l2, v3 + l3
                                sp += Int32(1)
                            rb = r * Int32(64) + c4
                            if is_g == Int32(0):
                                up_smem[rb + Int32(0)] = v0
                                up_smem[rb + Int32(1)] = v1
                                up_smem[rb + Int32(2)] = v2
                                up_smem[rb + Int32(3)] = v3
                            else:
                                gate_smem[rb + Int32(0)] = v0
                                gate_smem[rb + Int32(1)] = v1
                                gate_smem[rb + Int32(2)] = v2
                                gate_smem[rb + Int32(3)] = v3
                            r += Int32(self.num_warps)
                        cute.arch.sync_threads()

            # SwiGLU + MXFP8 quantize directly into moe_inter_fp8_u32 & moe_inter_sf_u8!
            if ready_for_act != Int32(0):
                r_act = warp
                while r_act < group_count:
                    pair = ld_shared_u32(pair_ids_smem + (r_act << Int32(2))).to(Int32)
                    v0, v1, v2, v3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    amax = Float32(0.0)
                    if lane < Int32(16):
                        c0 = r_act * Int32(64) + lane * Int32(4)
                        for i in cutlass.range_constexpr(4):
                            g_raw = gate_smem[c0 + Int32(i)]
                            u_raw = up_smem[c0 + Int32(i)]
                            gv = Float32((a_scale * g_raw).to(BFloat16))
                            uv = Float32((a_scale * u_raw).to(BFloat16))
                            if const_expr(self.has_swiglu_limit):
                                lim = Float32(self.swiglu_limit)
                                gv = cutlass.min(gv, lim)
                                uv = cutlass.max(cutlass.min(uv, lim), -lim)
                            sig = cute.arch.rcp_approx(
                                Float32(1.0) + cute.math.exp(-gv, fastmath=True)
                            )
                            v = Float32((gv * sig * uv).to(BFloat16))
                            if const_expr(i == 0):
                                v0 = v
                            elif const_expr(i == 1):
                                v1 = v
                            elif const_expr(i == 2):
                                v2 = v
                            else:
                                v3 = v
                            amax = fmax_f32(amax, fabs_f32(v))
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=4))
                    if lane < Int32(16):
                        _, sc_byte = pow2_ceil_ue8m0(
                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if amax == Float32(0.0):
                            sc_byte = Uint32(127)
                        inv_sc = ue8m0_to_output_scale(sc_byte)
                        packed4 = cvt_f32x4_to_e4m3x4(
                            v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc
                        )
                        dst_w = Int64(pair) * Int64(self.inter_pad // 4) + Int64(
                            nt64 * Int32(16) + lane
                        )
                        moe_inter_fp8_u32[dst_w] = packed4
                        if (lane & Int32(7)) == Int32(0):
                            grp = nt64 * Int32(2) + (lane >> Int32(3))
                            moe_inter_sf_u8[
                                Int64(pair) * Int64(self.inter_pad // 32) + Int64(grp)
                            ] = sc_byte.to(Uint8)
                    r_act += Int32(self.num_warps)
                cute.arch.sync_threads()
            if tid == Int32(0):
                smem_flag[0] = ready_for_act
            cute.arch.sync_threads()
        else:
            # 100%-coalesced 4-Spatial x 2-K Direct-to-Register ZERO-A/B-SMEM 8-warp MidM W4A8 FC1!
            # w_sp = warp & 3 owns 32 contiguous rows (0=UP_lo, 1=GATE_lo, 2=UP_hi, 3=GATE_hi) ->
            # uses ALL 16 bytes of every LDG.E.128 (0 duplicate loads, 2x fewer CSF decodes!),
            # while k_half = warp >> 2 splits K in half in-CTA (built-in free 2x split-K!).
            w_sp = warp & Int32(3)
            k_half = warp >> Int32(2)
            is_gate_w = w_sp & Int32(1)
            n32 = w_sp >> Int32(1)
            row_lo_64 = (n32 * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            k_mid = k_begin + (slices_per_split >> Int32(1))
            my_k_begin = k_mid if (k_half != Int32(0)) else k_begin
            my_k_end = k_end if (k_half != Int32(0)) else k_mid
            my_slices = my_k_end - my_k_begin
            sf_base_y = Int64(y_sf_u8.iterator.toint())
            a_scale = Float32(alpha13[Int64(expert)])
            l2_pol = create_l2_evict_first_policy()

            u0_0, u0_1, u0_2, u0_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            g0_0, g0_1, g0_2, g0_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            u1_0, u1_1, u1_2, u1_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            g1_0, g1_1, g1_2, g1_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )

            is_act0 = q < group_count
            has_p1 = group_count > Int32(8)
            is_act1 = (Int32(8) + q) < group_count
            tok0 = (
                ld_shared_u32(tok_ids_smem + (q << Int32(2))).to(Int32)
                if is_act0
                else Int32(0)
            )
            tok1 = (
                ld_shared_u32(tok_ids_smem + ((Int32(8) + q) << Int32(2))).to(Int32)
                if is_act1
                else Int32(0)
            )
            a_row0 = Int64(tok0) * Int64(self.hidden_size // 4)
            a_row1 = Int64(tok1) * Int64(self.hidden_size // 4)
            sf_row0 = sf_base_y + Int64(tok0) * Int64(self.hidden_size // 32)
            sf_row1 = sf_base_y + Int64(tok1) * Int64(self.hidden_size // 32)

            my_w = Int64(0)
            my_sf = Int64(0)
            kb_stride_w = Int64(1024)
            k_stride_w = Int64(4096)
            k_stride_sf = Int64(256)
            if const_expr(self.n64_tail):
                n_rows = (
                    Int32(64)
                    if phys_tile == Int32(self.inter_local // 128)
                    else Int32(128)
                )
                k32_total = self.hidden_size // 32
                kb_stride_w = Int64((n_rows >> Int32(5)) * Int32(128))
                k_stride_w = kb_stride_w * Int64(4)
                k_stride_sf = Int64(n_rows)
                proj_w = Int64(self.inter_local * k32_total * 4)
                proj_sf = Int64(self.inter_local * k32_total // 4)
                my_w = (
                    Int64(expert) * Int64(self.inter_local * k32_total * 8)
                    + Int64(phys_tile) * Int64(128 * k32_total * 4)
                    + Int64(my_k_begin) * k_stride_w
                    + Int64((half * Int32(2) + n32) * Int32(128) + lane * Int32(4))
                    + Int64(is_gate_w) * proj_w
                )
                my_sf = (
                    Int64(expert) * Int64(self.inter_local * k32_total // 2)
                    + Int64(phys_tile) * Int64(128 * k32_total // 4)
                    + Int64(my_k_begin) * k_stride_sf
                    + Int64(half * Int32(64) + row_lo_64)
                    + Int64(is_gate_w) * proj_sf
                )
            else:
                n_tiles_total = (2 * self.inter_local) // 256
                my_gn64 = nt64 + is_gate_w * Int32(self.n_n64_tiles)
                my_pt = my_gn64 >> Int32(2)
                my_q = my_gn64 & Int32(3)
                my_tidx = (Int64(expert) * Int64(n_tiles_total) + Int64(my_pt)) * Int64(
                    self.k_slices_fc1
                ) + Int64(my_k_begin)
                my_w = my_tidx * Int64(4096) + Int64(
                    (my_q * Int32(2) + n32) * Int32(128) + lane * Int32(4)
                )
                my_sf = my_tidx * Int64(256) + Int64(my_q * Int32(64) + row_lo_64)

            if const_expr(self.csf_inline):
                st13 = self.w13_csf_reader.plane.storage
                w0_0, w0_1, w0_2, w0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                w1_0, w1_1, w1_2, w1_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if my_slices > Int32(0):
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w), l2_pol
                    )
                    w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w + kb_stride_w), l2_pol
                    )
                csf_base = Int64(w13_sfb.iterator.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + Int64(st13.source_records)
                my_exp = expert * Int32(2) + is_gate_w
                row_base13 = phys_tile * Int32(128)
                nr13 = (
                    Int32(128)
                    if const_expr(st13.rows % 128 == 0)
                    else cutlass.min(Int32(128), Int32(st13.rows) - row_base13)
                )
                csf_r0 = half * Int32(64) + row_lo_64
                warp_row_lo = half * Int32(64) + n32 * Int32(32)
                base_addr_m = (
                    csf_base
                    + Int64(st13.bases)
                    + Int64(my_exp * Int32(st13.rows) + row_base13 + csf_r0)
                )
                b0_u8 = ld_global_nc_u8(base_addr_m).to(Uint32)
                b1_u8 = ld_global_nc_u8(base_addr_m + Int64(16)).to(Uint32)
                base0_bcast = byte_perm(b0_u8, Uint32(0), Int32(0x0000))
                base1_bcast = byte_perm(b1_u8, Uint32(0), Int32(0x0000))
                my_codes_grp = (
                    csf_base
                    + Int64(st13.codes)
                    + Int64(my_exp) * Int64(st13.code_bytes)
                    + Int64(phys_tile) * Int64(128 * st13.columns // 8)
                )
                fm_lo, em_lo, fm_hi, em_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if const_expr(st13.column_groups <= 64):
                    fm_lo, em_lo, fm_hi, em_hi = _csf_load_bounds_warp64(
                        csf_base,
                        my_exp,
                        phys_tile,
                        lane,
                        column_groups=st13.column_groups,
                        page_bases_off=st13.page_bases,
                        offsets_off=st13.offsets,
                        pages=st13.pages,
                        prefixes=st13.prefixes,
                    )
                cw0, cw1, f_m, e_m, p0_m, v0_m = (
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                asc0, asc1 = Uint32(0), Uint32(0)
                if my_slices > Int32(0):
                    cw0, cw1 = _csf_load_cword_pair32(
                        my_codes_grp,
                        my_k_begin,
                        nr13,
                        csf_r0,
                        is_tail_nc2=False,
                        rows_div_128=(st13.rows % 128 == 0),
                    )
                    if const_expr(st13.column_groups <= 64):
                        f_m, e_m = _csf_get_bounds_warp64(
                            fm_lo,
                            em_lo,
                            fm_hi,
                            em_hi,
                            my_k_begin,
                            column_groups=st13.column_groups,
                        )
                    else:
                        f_m, e_m = csf_group_bounds_nc(
                            csf_base,
                            my_exp,
                            phys_tile * Int32(st13.column_groups) + my_k_begin,
                            page_bases_off=st13.page_bases,
                            offsets_off=st13.offsets,
                            pages=st13.pages,
                            prefixes=st13.prefixes,
                        )
                    if is_act0:
                        asc0 = ld_global_nc_u32(sf_row0 + Int64(my_k_begin * Int32(4)))
                    if is_act1:
                        asc1 = ld_global_nc_u32(sf_row1 + Int64(my_k_begin * Int32(4)))
                    p0_m, v0_m = _csf_prefetch_exc0(
                        src_rec_base, vo_base, f_m, e_m, lane
                    )

                step = Int32(0)
                k_cur = my_k_begin
                while step < my_slices:
                    sfb_lo, sfb_hi = _csf_direct_finish_pair32(
                        src_rec_base,
                        vo_base,
                        base0_bcast,
                        base1_bcast,
                        cw0,
                        cw1,
                        f_m,
                        e_m,
                        p0_m,
                        v0_m,
                        csf_r0,
                        warp_row_lo,
                        lane,
                        is_tail_nc2=False,
                    )
                    ax0_0, ax2_0, ax0_1, ax2_1 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act0:
                        if const_expr(self.canonical_presplit):
                            aw0 = a_row0 + Int64(k_cur * Int32(32)) + Int64(c)
                            ax0_0 = Uint32(y_fp8_u32[aw0])
                            ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(4)])
                            ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                            ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(12)])
                        else:
                            aw0 = (
                                a_row0 + Int64(k_cur * Int32(32)) + Int64(c << Int32(1))
                            )
                            ax0_0 = Uint32(y_fp8_u32[aw0])
                            ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(1)])
                            ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                            ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(9)])
                    if const_expr(self.canonical_presplit):
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_0,
                            ax2_0,
                            sfb_lo,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_0,
                            ax2_0,
                            sfb_hi,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw1 = a_row1 + Int64(k_cur * Int32(32)) + Int64(c)
                                bx0 = Uint32(y_fp8_u32[aw1])
                                bx2 = Uint32(y_fp8_u32[aw1 + Int64(4)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=0,
                                bid_b=0,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=0,
                                bid_b=0,
                            )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_1,
                            ax2_1,
                            sfb_lo,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_1,
                            ax2_1,
                            sfb_hi,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw1 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(8))
                                    + Int64(c)
                                )
                                bx0 = Uint32(y_fp8_u32[aw1])
                                bx2 = Uint32(y_fp8_u32[aw1 + Int64(4)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=1,
                                bid_b=1,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=1,
                                bid_b=1,
                            )
                    else:
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_0,
                            ax2_0,
                            sfb_lo,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_0,
                            ax2_0,
                            sfb_hi,
                            asc0,
                            bid_a=0,
                            bid_b=0,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw1 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32))
                                    + Int64(c << Int32(1))
                                )
                                bx0 = Uint32(y_fp8_u32[aw1])
                                bx2 = Uint32(y_fp8_u32[aw1 + Int64(1)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=0,
                                bid_b=0,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=0,
                                bid_b=0,
                            )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_1,
                            ax2_1,
                            sfb_lo,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_1,
                            ax2_1,
                            sfb_hi,
                            asc0,
                            bid_a=1,
                            bid_b=1,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw1 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(8))
                                    + Int64(c << Int32(1))
                                )
                                bx0 = Uint32(y_fp8_u32[aw1])
                                bx2 = Uint32(y_fp8_u32[aw1 + Int64(1)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=1,
                                bid_b=1,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=1,
                                bid_b=1,
                            )

                    w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w + Int64(2) * kb_stride_w), l2_pol
                    )
                    w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w13_rp, my_w + Int64(3) * kb_stride_w), l2_pol
                    )
                    has_nxt_k = (step + Int32(1)) < my_slices
                    nxt_cw0, nxt_cw1, nxt_f_m, nxt_e_m, nxt_p0_m, nxt_v0_m = (
                        cw0,
                        cw1,
                        f_m,
                        e_m,
                        p0_m,
                        v0_m,
                    )
                    nxt_asc0, nxt_asc1 = asc0, asc1
                    if has_nxt_k:
                        k_nxt = k_cur + Int32(1)
                        if const_expr(st13.column_groups <= 64):
                            nxt_f_m, nxt_e_m = _csf_get_bounds_warp64(
                                fm_lo,
                                em_lo,
                                fm_hi,
                                em_hi,
                                k_nxt,
                                column_groups=st13.column_groups,
                            )
                        else:
                            nxt_f_m, nxt_e_m = csf_group_bounds_nc(
                                csf_base,
                                my_exp,
                                phys_tile * Int32(st13.column_groups) + k_nxt,
                                page_bases_off=st13.page_bases,
                                offsets_off=st13.offsets,
                                pages=st13.pages,
                                prefixes=st13.prefixes,
                            )
                        nxt_cw0, nxt_cw1 = _csf_load_cword_pair32(
                            my_codes_grp,
                            k_nxt,
                            nr13,
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=(st13.rows % 128 == 0),
                        )
                        if is_act0:
                            nxt_asc0 = ld_global_nc_u32(
                                sf_row0 + Int64(k_nxt * Int32(4))
                            )
                        if is_act1:
                            nxt_asc1 = ld_global_nc_u32(
                                sf_row1 + Int64(k_nxt * Int32(4))
                            )
                        nxt_p0_m, nxt_v0_m = _csf_prefetch_exc0(
                            src_rec_base, vo_base, nxt_f_m, nxt_e_m, lane
                        )

                    ax0_2, ax2_2, ax0_3, ax2_3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act0:
                        if const_expr(self.canonical_presplit):
                            aw2 = (
                                a_row0 + Int64(k_cur * Int32(32) + Int32(16)) + Int64(c)
                            )
                            ax0_2 = Uint32(y_fp8_u32[aw2])
                            ax2_2 = Uint32(y_fp8_u32[aw2 + Int64(4)])
                            ax0_3 = Uint32(y_fp8_u32[aw2 + Int64(8)])
                            ax2_3 = Uint32(y_fp8_u32[aw2 + Int64(12)])
                        else:
                            aw2 = (
                                a_row0
                                + Int64(k_cur * Int32(32) + Int32(16))
                                + Int64(c << Int32(1))
                            )
                            ax0_2 = Uint32(y_fp8_u32[aw2])
                            ax2_2 = Uint32(y_fp8_u32[aw2 + Int64(1)])
                            ax0_3 = Uint32(y_fp8_u32[aw2 + Int64(8)])
                            ax2_3 = Uint32(y_fp8_u32[aw2 + Int64(9)])
                    if const_expr(self.canonical_presplit):
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_2,
                            ax2_2,
                            sfb_lo,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_2,
                            ax2_2,
                            sfb_hi,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw3 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(16))
                                    + Int64(c)
                                )
                                bx0 = Uint32(y_fp8_u32[aw3])
                                bx2 = Uint32(y_fp8_u32[aw3 + Int64(4)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=2,
                                bid_b=2,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=2,
                                bid_b=2,
                            )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_3,
                            ax2_3,
                            sfb_lo,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_3,
                            ax2_3,
                            sfb_hi,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw3 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(24))
                                    + Int64(c)
                                )
                                bx0 = Uint32(y_fp8_u32[aw3])
                                bx2 = Uint32(y_fp8_u32[aw3 + Int64(4)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=3,
                                bid_b=3,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=3,
                                bid_b=3,
                            )
                    else:
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_2,
                            ax2_2,
                            sfb_lo,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_2,
                            ax2_2,
                            sfb_hi,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw3 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(16))
                                    + Int64(c << Int32(1))
                                )
                                bx0 = Uint32(y_fp8_u32[aw3])
                                bx2 = Uint32(y_fp8_u32[aw3 + Int64(1)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=2,
                                bid_b=2,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=2,
                                bid_b=2,
                            )
                        wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                        wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                        wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                        wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                        u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            u0_0,
                            u0_1,
                            u0_2,
                            u0_3,
                            wu0,
                            wu1,
                            wu2,
                            wu3,
                            ax0_3,
                            ax2_3,
                            sfb_lo,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            g0_0,
                            g0_1,
                            g0_2,
                            g0_3,
                            wg0,
                            wg1,
                            wg2,
                            wg3,
                            ax0_3,
                            ax2_3,
                            sfb_hi,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        if has_p1:
                            bx0, bx2 = Uint32(0), Uint32(0)
                            if is_act1:
                                aw3 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(24))
                                    + Int64(c << Int32(1))
                                )
                                bx0 = Uint32(y_fp8_u32[aw3])
                                bx2 = Uint32(y_fp8_u32[aw3 + Int64(1)])
                            u1_0, u1_1, u1_2, u1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u1_0,
                                u1_1,
                                u1_2,
                                u1_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                bx0,
                                bx2,
                                sfb_lo,
                                asc1,
                                bid_a=3,
                                bid_b=3,
                            )
                            g1_0, g1_1, g1_2, g1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g1_0,
                                g1_1,
                                g1_2,
                                g1_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                bx0,
                                bx2,
                                sfb_hi,
                                asc1,
                                bid_a=3,
                                bid_b=3,
                            )
                    my_w = my_w + k_stride_w
                    if has_nxt_k:
                        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w), l2_pol
                        )
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w + kb_stride_w), l2_pol
                        )
                    cw0, cw1, f_m, e_m, p0_m, v0_m = (
                        nxt_cw0,
                        nxt_cw1,
                        nxt_f_m,
                        nxt_e_m,
                        nxt_p0_m,
                        nxt_v0_m,
                    )
                    asc0, asc1 = nxt_asc0, nxt_asc1
                    k_cur += Int32(1)
                    step += Int32(1)
            else:
                sfb_lo = (
                    ld_global_nc_u32(get_ptr_as_int64(w13_sfb, my_sf))
                    if my_slices > Int32(0)
                    else Uint32(0)
                )
                sfb_hi = (
                    ld_global_nc_u32(get_ptr_as_int64(w13_sfb, my_sf + Int64(16)))
                    if my_slices > Int32(0)
                    else Uint32(0)
                )
                asc0 = (
                    ld_global_nc_u32(sf_row0 + Int64(my_k_begin * Int32(4)))
                    if (my_slices > Int32(0) and is_act0)
                    else Uint32(0)
                )
                asc1 = (
                    ld_global_nc_u32(sf_row1 + Int64(my_k_begin * Int32(4)))
                    if (my_slices > Int32(0) and is_act1)
                    else Uint32(0)
                )
                step = Int32(0)
                k_cur = my_k_begin
                while step < my_slices:
                    has_nxt_k = (step + Int32(1)) < my_slices
                    nxt_sfb_lo, nxt_sfb_hi = sfb_lo, sfb_hi
                    nxt_asc0, nxt_asc1 = asc0, asc1
                    if has_nxt_k:
                        nxt_sfb_lo = ld_global_nc_u32(
                            get_ptr_as_int64(w13_sfb, my_sf + k_stride_sf)
                        )
                        nxt_sfb_hi = ld_global_nc_u32(
                            get_ptr_as_int64(w13_sfb, my_sf + k_stride_sf + Int64(16))
                        )
                        if is_act0:
                            nxt_asc0 = ld_global_nc_u32(
                                sf_row0 + Int64((k_cur + Int32(1)) * Int32(4))
                            )
                        if is_act1:
                            nxt_asc1 = ld_global_nc_u32(
                                sf_row1 + Int64((k_cur + Int32(1)) * Int32(4))
                            )
                    for kb_p in cutlass.range_constexpr(2):
                        kb0 = kb_p * 2
                        kb1 = kb_p * 2 + 1
                        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w + Int64(kb0) * kb_stride_w),
                            l2_pol,
                        )
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w13_rp, my_w + Int64(kb1) * kb_stride_w),
                            l2_pol,
                        )
                        ax0_0, ax2_0, ax0_1, ax2_1 = (
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        if is_act0:
                            if const_expr(self.canonical_presplit):
                                aw0 = (
                                    a_row0
                                    + Int64(k_cur * Int32(32) + Int32(kb0 * 8))
                                    + Int64(c)
                                )
                                ax0_0 = Uint32(y_fp8_u32[aw0])
                                ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(4)])
                                ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                                ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(12)])
                            else:
                                aw0 = (
                                    a_row0
                                    + Int64(k_cur * Int32(32) + Int32(kb0 * 8))
                                    + Int64(c << Int32(1))
                                )
                                ax0_0 = Uint32(y_fp8_u32[aw0])
                                ax2_0 = Uint32(y_fp8_u32[aw0 + Int64(1)])
                                ax0_1 = Uint32(y_fp8_u32[aw0 + Int64(8)])
                                ax2_1 = Uint32(y_fp8_u32[aw0 + Int64(9)])
                        bx0_0, bx2_0, bx0_1, bx2_1 = (
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        if has_p1 and is_act1:
                            if const_expr(self.canonical_presplit):
                                aw1 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(kb0 * 8))
                                    + Int64(c)
                                )
                                bx0_0 = Uint32(y_fp8_u32[aw1])
                                bx2_0 = Uint32(y_fp8_u32[aw1 + Int64(4)])
                                bx0_1 = Uint32(y_fp8_u32[aw1 + Int64(8)])
                                bx2_1 = Uint32(y_fp8_u32[aw1 + Int64(12)])
                            else:
                                aw1 = (
                                    a_row1
                                    + Int64(k_cur * Int32(32) + Int32(kb0 * 8))
                                    + Int64(c << Int32(1))
                                )
                                bx0_0 = Uint32(y_fp8_u32[aw1])
                                bx2_0 = Uint32(y_fp8_u32[aw1 + Int64(1)])
                                bx0_1 = Uint32(y_fp8_u32[aw1 + Int64(8)])
                                bx2_1 = Uint32(y_fp8_u32[aw1 + Int64(9)])
                        if const_expr(self.canonical_presplit):
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_0,
                                ax2_0,
                                sfb_lo,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            if has_p1:
                                u1_0, u1_1, u1_2, u1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        u1_0,
                                        u1_1,
                                        u1_2,
                                        u1_3,
                                        wu0,
                                        wu1,
                                        wu2,
                                        wu3,
                                        bx0_0,
                                        bx2_0,
                                        sfb_lo,
                                        asc1,
                                        bid_a=kb0,
                                        bid_b=kb0,
                                    )
                                )
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_0,
                                ax2_0,
                                sfb_hi,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            if has_p1:
                                g1_0, g1_1, g1_2, g1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        g1_0,
                                        g1_1,
                                        g1_2,
                                        g1_3,
                                        wg0,
                                        wg1,
                                        wg2,
                                        wg3,
                                        bx0_0,
                                        bx2_0,
                                        sfb_hi,
                                        asc1,
                                        bid_a=kb0,
                                        bid_b=kb0,
                                    )
                                )
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_1,
                                ax2_1,
                                sfb_lo,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                            if has_p1:
                                u1_0, u1_1, u1_2, u1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        u1_0,
                                        u1_1,
                                        u1_2,
                                        u1_3,
                                        wu0,
                                        wu1,
                                        wu2,
                                        wu3,
                                        bx0_1,
                                        bx2_1,
                                        sfb_lo,
                                        asc1,
                                        bid_a=kb1,
                                        bid_b=kb1,
                                    )
                                )
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_1,
                                ax2_1,
                                sfb_hi,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                            if has_p1:
                                g1_0, g1_1, g1_2, g1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        g1_0,
                                        g1_1,
                                        g1_2,
                                        g1_3,
                                        wg0,
                                        wg1,
                                        wg2,
                                        wg3,
                                        bx0_1,
                                        bx2_1,
                                        sfb_hi,
                                        asc1,
                                        bid_a=kb1,
                                        bid_b=kb1,
                                    )
                                )
                        else:
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_0,
                                ax2_0,
                                sfb_lo,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            if has_p1:
                                u1_0, u1_1, u1_2, u1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        u1_0,
                                        u1_1,
                                        u1_2,
                                        u1_3,
                                        wu0,
                                        wu1,
                                        wu2,
                                        wu3,
                                        bx0_0,
                                        bx2_0,
                                        sfb_lo,
                                        asc1,
                                        bid_a=kb0,
                                        bid_b=kb0,
                                    )
                                )
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_0,
                                ax2_0,
                                sfb_hi,
                                asc0,
                                bid_a=kb0,
                                bid_b=kb0,
                            )
                            if has_p1:
                                g1_0, g1_1, g1_2, g1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        g1_0,
                                        g1_1,
                                        g1_2,
                                        g1_3,
                                        wg0,
                                        wg1,
                                        wg2,
                                        wg3,
                                        bx0_0,
                                        bx2_0,
                                        sfb_hi,
                                        asc1,
                                        bid_a=kb0,
                                        bid_b=kb0,
                                    )
                                )
                            wu0, wu2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                            wu1, wu3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                            u0_0, u0_1, u0_2, u0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                u0_0,
                                u0_1,
                                u0_2,
                                u0_3,
                                wu0,
                                wu1,
                                wu2,
                                wu3,
                                ax0_1,
                                ax2_1,
                                sfb_lo,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                            if has_p1:
                                u1_0, u1_1, u1_2, u1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        u1_0,
                                        u1_1,
                                        u1_2,
                                        u1_3,
                                        wu0,
                                        wu1,
                                        wu2,
                                        wu3,
                                        bx0_1,
                                        bx2_1,
                                        sfb_lo,
                                        asc1,
                                        bid_a=kb1,
                                        bid_b=kb1,
                                    )
                                )
                            wg0, wg2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                            wg1, wg3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                            g0_0, g0_1, g0_2, g0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                g0_0,
                                g0_1,
                                g0_2,
                                g0_3,
                                wg0,
                                wg1,
                                wg2,
                                wg3,
                                ax0_1,
                                ax2_1,
                                sfb_hi,
                                asc0,
                                bid_a=kb1,
                                bid_b=kb1,
                            )
                            if has_p1:
                                g1_0, g1_1, g1_2, g1_3 = (
                                    mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        g1_0,
                                        g1_1,
                                        g1_2,
                                        g1_3,
                                        wg0,
                                        wg1,
                                        wg2,
                                        wg3,
                                        bx0_1,
                                        bx2_1,
                                        sfb_hi,
                                        asc1,
                                        bid_a=kb1,
                                        bid_b=kb1,
                                    )
                                )
                    sfb_lo, sfb_hi = nxt_sfb_lo, nxt_sfb_hi
                    asc0, asc1 = nxt_asc0, nxt_asc1
                    my_w = my_w + k_stride_w
                    my_sf = my_sf + k_stride_sf
                    k_cur += Int32(1)
                    step += Int32(1)

            # MidM 16-row epilogue: stage into 16 KiB SMEM, SwiGLU + MXFP8 quantize!
            up_smem = cute.make_tensor(
                cute.make_ptr(
                    Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                ),
                cute.make_layout((16 * 64,)),
            )
            gate_smem = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(16 * 64 * 4),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((16 * 64,)),
            )
            up_smem_k1 = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(2 * 16 * 64 * 4),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((16 * 64,)),
            )
            gate_smem_k1 = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(3 * 16 * 64 * 4),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((16 * 64,)),
            )
            dst_smem_m = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base
                    + (Int32(2 * 16 * 64 * 4) if (k_half != Int32(0)) else Int32(0))
                    + (
                        Int32(16 * 64 * 4)
                        if ((w_sub & Int32(1)) != Int32(0))
                        else Int32(0)
                    ),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((16 * 64,)),
            )
            m0 = c * Int32(2)
            m1 = m0 + Int32(1)
            r0_lo_c = (w_sub >> Int32(1)) * Int32(32) + q
            if m0 < group_count:
                dst_smem_m[m0 * Int32(64) + r0_lo_c] = u0_0
                dst_smem_m[m0 * Int32(64) + r0_lo_c + Int32(8)] = u0_2
                dst_smem_m[m0 * Int32(64) + r0_lo_c + Int32(16)] = g0_0
                dst_smem_m[m0 * Int32(64) + r0_lo_c + Int32(24)] = g0_2
            if m1 < group_count:
                dst_smem_m[m1 * Int32(64) + r0_lo_c] = u0_1
                dst_smem_m[m1 * Int32(64) + r0_lo_c + Int32(8)] = u0_3
                dst_smem_m[m1 * Int32(64) + r0_lo_c + Int32(16)] = g0_1
                dst_smem_m[m1 * Int32(64) + r0_lo_c + Int32(24)] = g0_3
            if has_p1:
                m0_1 = Int32(8) + m0
                m1_1 = m0_1 + Int32(1)
                if m0_1 < group_count:
                    dst_smem_m[m0_1 * Int32(64) + r0_lo_c] = u1_0
                    dst_smem_m[m0_1 * Int32(64) + r0_lo_c + Int32(8)] = u1_2
                    dst_smem_m[m0_1 * Int32(64) + r0_lo_c + Int32(16)] = g1_0
                    dst_smem_m[m0_1 * Int32(64) + r0_lo_c + Int32(24)] = g1_2
                if m1_1 < group_count:
                    dst_smem_m[m1_1 * Int32(64) + r0_lo_c] = u1_1
                    dst_smem_m[m1_1 * Int32(64) + r0_lo_c + Int32(8)] = u1_3
                    dst_smem_m[m1_1 * Int32(64) + r0_lo_c + Int32(16)] = g1_1
                    dst_smem_m[m1_1 * Int32(64) + r0_lo_c + Int32(24)] = g1_3
            cute.arch.sync_threads()

            r_act = warp
            while r_act < group_count:
                pair = ld_shared_u32(pair_ids_smem + (r_act << Int32(2))).to(Int32)
                v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                amax = Float32(0.0)
                if lane < Int32(16):
                    c0 = r_act * Int32(64) + lane * Int32(4)
                    for i in cutlass.range_constexpr(4):
                        g_raw = gate_smem[c0 + Int32(i)] + gate_smem_k1[c0 + Int32(i)]
                        u_raw = up_smem[c0 + Int32(i)] + up_smem_k1[c0 + Int32(i)]
                        gv = Float32((a_scale * g_raw).to(BFloat16))
                        uv = Float32((a_scale * u_raw).to(BFloat16))
                        if const_expr(self.has_swiglu_limit):
                            lim = Float32(self.swiglu_limit)
                            gv = cutlass.min(gv, lim)
                            uv = cutlass.max(cutlass.min(uv, lim), -lim)
                        sig = cute.arch.rcp_approx(
                            Float32(1.0) + cute.math.exp(-gv, fastmath=True)
                        )
                        v = Float32((gv * sig * uv).to(BFloat16))
                        if const_expr(i == 0):
                            v0 = v
                        elif const_expr(i == 1):
                            v1 = v
                        elif const_expr(i == 2):
                            v2 = v
                        else:
                            v3 = v
                        amax = fmax_f32(amax, fabs_f32(v))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=4))
                if lane < Int32(16):
                    _, sc_byte = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
                    if amax == Float32(0.0):
                        sc_byte = Uint32(127)
                    inv_sc = ue8m0_to_output_scale(sc_byte)
                    packed4 = cvt_f32x4_to_e4m3x4(
                        v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc
                    )
                    dst_w = Int64(pair) * Int64(self.inter_pad // 4) + Int64(
                        nt64 * Int32(16) + lane
                    )
                    moe_inter_fp8_u32[dst_w] = packed4
                    if (lane & Int32(7)) == Int32(0):
                        grp = nt64 * Int32(2) + (lane >> Int32(3))
                        moe_inter_sf_u8[
                            Int64(pair) * Int64(self.inter_pad // 32) + Int64(grp)
                        ] = sc_byte.to(Uint8)
                r_act += Int32(self.num_warps)
            cute.arch.sync_threads()
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
            cute.arch.sync_threads()

    @cute.jit
    def _store_fc2_warp_m16_bf16(
        self,
        fc2_base: Int64,
        pair_ids_smem: Int32,
        col_w: Int32,
        group_count: Int32,
        a2_scale: Float32,
        r_off: Int32,
        acc0: Float32,
        acc1: Float32,
        acc2: Float32,
        acc3: Float32,
        lane: Int32,
    ) -> None:
        """Zero-SMEM, zero-sync warp-shuffle coalesced 16B BF16 store for one N16 FC2 tile."""
        q = lane >> Int32(2)
        c = lane & Int32(3)
        m0 = r_off + c * Int32(2)
        m1 = m0 + Int32(1)

        # Row m0: pair (q, q^1) -> bf16x2, gather cols 0..7 into q==0 and cols 8..15 into q==2.
        v0_lo = a2_scale * acc0
        v0_hi = a2_scale * acc2
        v0_lo_n = Float32(cute.arch.shuffle_sync_bfly(v0_lo, offset=4))
        v0_hi_n = Float32(cute.arch.shuffle_sync_bfly(v0_hi, offset=4))
        bf0_lo = pack_f32x2_to_bfloat2(v0_lo, v0_lo_n)
        bf0_hi = pack_f32x2_to_bfloat2(v0_hi, v0_hi_n)
        p0 = Uint32(cute.arch.shuffle_sync(bf0_lo, c))
        p1 = Uint32(cute.arch.shuffle_sync(bf0_lo, c + Int32(8)))
        p2 = Uint32(cute.arch.shuffle_sync(bf0_lo, c + Int32(16)))
        p3 = Uint32(cute.arch.shuffle_sync(bf0_lo, c + Int32(24)))
        q0 = Uint32(cute.arch.shuffle_sync(bf0_hi, c))
        q1 = Uint32(cute.arch.shuffle_sync(bf0_hi, c + Int32(8)))
        q2 = Uint32(cute.arch.shuffle_sync(bf0_hi, c + Int32(16)))
        q3 = Uint32(cute.arch.shuffle_sync(bf0_hi, c + Int32(24)))
        if m0 < group_count:
            pair0 = ld_shared_u32(pair_ids_smem + (m0 << Int32(2))).to(Int32)
            row_addr0 = fc2_base + (
                Int64(pair0) * Int64(self.hidden_size) + Int64(col_w)
            ) * Int64(2)
            if q == Int32(0):
                st_global_v4_u32(row_addr0, p0, p1, p2, p3)
            if q == Int32(2):
                st_global_v4_u32(row_addr0 + Int64(16), q0, q1, q2, q3)

        # Row m1
        v1_lo = a2_scale * acc1
        v1_hi = a2_scale * acc3
        v1_lo_n = Float32(cute.arch.shuffle_sync_bfly(v1_lo, offset=4))
        v1_hi_n = Float32(cute.arch.shuffle_sync_bfly(v1_hi, offset=4))
        bf1_lo = pack_f32x2_to_bfloat2(v1_lo, v1_lo_n)
        bf1_hi = pack_f32x2_to_bfloat2(v1_hi, v1_hi_n)
        r0 = Uint32(cute.arch.shuffle_sync(bf1_lo, c))
        r1 = Uint32(cute.arch.shuffle_sync(bf1_lo, c + Int32(8)))
        r2 = Uint32(cute.arch.shuffle_sync(bf1_lo, c + Int32(16)))
        r3 = Uint32(cute.arch.shuffle_sync(bf1_lo, c + Int32(24)))
        s0 = Uint32(cute.arch.shuffle_sync(bf1_hi, c))
        s1 = Uint32(cute.arch.shuffle_sync(bf1_hi, c + Int32(8)))
        s2 = Uint32(cute.arch.shuffle_sync(bf1_hi, c + Int32(16)))
        s3 = Uint32(cute.arch.shuffle_sync(bf1_hi, c + Int32(24)))
        if m1 < group_count:
            pair1 = ld_shared_u32(pair_ids_smem + (m1 << Int32(2))).to(Int32)
            row_addr1 = fc2_base + (
                Int64(pair1) * Int64(self.hidden_size) + Int64(col_w)
            ) * Int64(2)
            if q == Int32(0):
                st_global_v4_u32(row_addr1, r0, r1, r2, r3)
            if q == Int32(2):
                st_global_v4_u32(row_addr1 + Int64(16), s0, s1, s2, s3)

    @cute.jit
    def _run_fc2_n32_reg_task(
        self,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        alpha2: cute.Tensor,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        expert: Int32,
        tile_t: Int32,
        sub_n32: Int32,  # 0..7 inside 256-col tile_t
        group_count: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """Direct-to-register SmallM 8xN32 W4A8 FC2 with 2-way in-CTA K-split (Draft M=1 -> 480 CTAs!).

        Warps (0, 1) handle even k_slices and warps (2, 3) handle odd k_slices for the
        same 32 output columns (50/50 K balance on both k_slices=5 and k_slices=6!), then
        reduce in 1 KiB SMEM with ZERO global split-K traffic!
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        w_n = warp & Int32(1)
        k_half = warp >> Int32(1)
        l2_policy = create_l2_evict_first_policy()

        sub_n64 = sub_n32 >> Int32(1)
        half_n32 = sub_n32 & Int32(1)
        sub_n128 = sub_n64 >> Int32(1)
        half = sub_n64 & Int32(1)
        n128_tile = tile_t * Int32(2) + sub_n128
        n16_in_64 = half_n32 * Int32(2) + w_n
        n8 = n16_in_64 * Int32(2) + (lane & Int32(1))
        row_in_64 = n8 * Int32(8) + q
        w_in_kb = Int64(half_n32 * Int32(32) + lane) * Int64(4) + Int64(w_n << Int32(1))

        is_act_row = q < group_count
        a_pair = (
            ld_shared_u32(pair_ids_smem + (q << Int32(2))).to(Int32)
            if is_act_row
            else Int32(0)
        )
        a_row_w = Int64(a_pair) * Int64(self.inter_pad // 4)
        sf_row_b = Int64(moe_inter_sf_u8.iterator.toint()) + Int64(a_pair) * Int64(
            self.inter_pad // 32
        )
        a2_scale = Float32(alpha2[Int64(expert)])

        csf_r0 = half * Int32(64) + row_in_64
        warp_row_lo = half * Int32(64) + n16_in_64 * Int32(16)
        csf_base = Int64(0)
        vo_base = Int64(0)
        src_rec_base = Int64(0)
        w2_codes_grp = Int64(0)
        w2_base_bcast = Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            csf_base = Int64(w2_sfb.iterator.toint())
            vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
            src_rec_base = csf_base + Int64(st2.source_records)
            w2_base_u8 = ld_global_nc_u8(
                csf_base
                + Int64(st2.bases)
                + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128) + csf_r0)
            ).to(Uint32)
            w2_base_bcast = byte_perm(w2_base_u8, Uint32(0), Int32(0x0000))
            w2_codes_grp = (
                csf_base
                + Int64(st2.codes)
                + Int64(expert) * Int64(st2.code_bytes)
                + Int64(n128_tile) * Int64(128 * st2.columns // 8)
            )

        total_k32 = self.inter_local // 32
        sf_tile_base = Int64(0)
        sf_tile0 = Int64(0)
        if const_expr(not self.csf_inline):
            if const_expr(self.n64_tail):
                sfb_words_tile = 128 * total_k32 // 4
                sf_tile_base = Int64(expert) * Int64(
                    (self.hidden_size // 128) * sfb_words_tile
                ) + Int64(n128_tile) * Int64(sfb_words_tile)
            else:
                sf_tile0 = (
                    Int64(expert) * Int64(self.num_tiles) + Int64(tile_t)
                ) * Int64(self.k_slices_fc2)

        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        kb_stride = 512 if const_expr(self.n64_tail) else 1024
        fw2_lo, ew2_lo, fw2_hi, ew2_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        cw_c, f_c, e_c, p0_c, v0_c = (
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
        )
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            if const_expr(st2.column_groups <= 64):
                fw2_lo, ew2_lo, fw2_hi, ew2_hi = _csf_load_bounds_warp64(
                    csf_base,
                    expert,
                    n128_tile,
                    lane,
                    column_groups=st2.column_groups,
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )
            if k_half < Int32(self.k_slices_fc2):
                if const_expr(self.n64_tail and self.k_slices_fc2 <= 2):
                    if k_half == Int32(self.k_slices_fc2 - 1):
                        if const_expr(st2.column_groups <= 64):
                            f_c, e_c = _csf_get_bounds_warp64(
                                fw2_lo,
                                ew2_lo,
                                fw2_hi,
                                ew2_hi,
                                k_half,
                                column_groups=st2.column_groups,
                            )
                            cw_c = _csf_load_cword(
                                w2_codes_grp,
                                k_half,
                                Int32(128),
                                csf_r0,
                                is_tail_nc2=True,
                                rows_div_128=True,
                            )
                        else:
                            cw_c, f_c, e_c = _csf_direct_prefetch_slice(
                                csf_base,
                                w2_codes_grp,
                                expert,
                                n128_tile,
                                k_half,
                                Int32(128),
                                csf_r0,
                                is_tail_nc2=True,
                                rows_div_128=True,
                                column_groups=st2.column_groups,
                                page_bases_off=st2.page_bases,
                                offsets_off=st2.offsets,
                                pages=st2.pages,
                                prefixes=st2.prefixes,
                            )
                    else:
                        if const_expr(st2.column_groups <= 64):
                            f_c, e_c = _csf_get_bounds_warp64(
                                fw2_lo,
                                ew2_lo,
                                fw2_hi,
                                ew2_hi,
                                k_half,
                                column_groups=st2.column_groups,
                            )
                            cw_c = _csf_load_cword(
                                w2_codes_grp,
                                k_half,
                                Int32(128),
                                csf_r0,
                                is_tail_nc2=False,
                                rows_div_128=True,
                            )
                        else:
                            cw_c, f_c, e_c = _csf_direct_prefetch_slice(
                                csf_base,
                                w2_codes_grp,
                                expert,
                                n128_tile,
                                k_half,
                                Int32(128),
                                csf_r0,
                                is_tail_nc2=False,
                                rows_div_128=True,
                                column_groups=st2.column_groups,
                                page_bases_off=st2.page_bases,
                                offsets_off=st2.offsets,
                                pages=st2.pages,
                                prefixes=st2.prefixes,
                            )
                else:
                    if const_expr(st2.column_groups <= 64):
                        f_c, e_c = _csf_get_bounds_warp64(
                            fw2_lo,
                            ew2_lo,
                            fw2_hi,
                            ew2_hi,
                            k_half,
                            column_groups=st2.column_groups,
                        )
                        cw_c = _csf_load_cword(
                            w2_codes_grp,
                            k_half,
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=True,
                        )
                    else:
                        cw_c, f_c, e_c = _csf_direct_prefetch_slice(
                            csf_base,
                            w2_codes_grp,
                            expert,
                            n128_tile,
                            k_half,
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=True,
                            column_groups=st2.column_groups,
                            page_bases_off=st2.page_bases,
                            offsets_off=st2.offsets,
                            pages=st2.pages,
                            prefixes=st2.prefixes,
                        )
                p0_c, v0_c = _csf_prefetch_exc0(src_rec_base, vo_base, f_c, e_c, lane)
        for k_cur in cutlass.range_constexpr(self.k_slices_fc2):
            if k_half == Int32(k_cur & 1):
                is_tail_cur = self.n64_tail and (k_cur == self.k_slices_fc2 - 1)
                valid_kb = 2 if is_tail_cur else 4
                sfb0 = Uint32(0)
                if const_expr(self.csf_inline):
                    sfb0 = _csf_direct_finish_slice(
                        src_rec_base,
                        vo_base,
                        w2_base_bcast,
                        cw_c,
                        f_c,
                        e_c,
                        p0_c,
                        v0_c,
                        csf_r0,
                        warp_row_lo,
                        lane,
                        is_tail_nc2=is_tail_cur,
                    )
                    if const_expr(k_cur + 2 < self.k_slices_fc2):
                        nxt_tail = self.n64_tail and (
                            k_cur + 2 == self.k_slices_fc2 - 1
                        )
                        if const_expr(
                            self.w2_csf_reader.plane.storage.column_groups <= 64
                        ):
                            f_c, e_c = _csf_get_bounds_warp64(
                                fw2_lo,
                                ew2_lo,
                                fw2_hi,
                                ew2_hi,
                                Int32(k_cur + 2),
                                column_groups=self.w2_csf_reader.plane.storage.column_groups,
                            )
                            cw_c = _csf_load_cword(
                                w2_codes_grp,
                                Int32(k_cur + 2),
                                Int32(128),
                                csf_r0,
                                is_tail_nc2=nxt_tail,
                                rows_div_128=True,
                            )
                        else:
                            cw_c, f_c, e_c = _csf_direct_prefetch_slice(
                                csf_base,
                                w2_codes_grp,
                                expert,
                                n128_tile,
                                Int32(k_cur + 2),
                                Int32(128),
                                csf_r0,
                                is_tail_nc2=nxt_tail,
                                rows_div_128=True,
                                column_groups=self.w2_csf_reader.plane.storage.column_groups,
                                page_bases_off=self.w2_csf_reader.plane.storage.page_bases,
                                offsets_off=self.w2_csf_reader.plane.storage.offsets,
                                pages=self.w2_csf_reader.plane.storage.pages,
                                prefixes=self.w2_csf_reader.plane.storage.prefixes,
                            )
                        p0_c, v0_c = _csf_prefetch_exc0(
                            src_rec_base, vo_base, f_c, e_c, lane
                        )
                else:
                    if const_expr(self.n64_tail):
                        if const_expr(k_cur == self.k_slices_fc2 - 1):
                            w32 = ld_global_nc_u32(
                                get_ptr_as_int64(
                                    w2_sfb,
                                    sf_tile_base
                                    + Int64(k_cur * 128)
                                    + Int64(half * Int32(32) + (row_in_64 >> Int32(1))),
                                )
                            )
                            sfb0 = (
                                (w32 >> Uint32(16))
                                if ((row_in_64 & Int32(1)) != Int32(0))
                                else (w32 & Uint32(0xFFFF))
                            )
                        else:
                            sfb0 = ld_global_nc_u32(
                                get_ptr_as_int64(
                                    w2_sfb,
                                    sf_tile_base
                                    + Int64(k_cur * 128)
                                    + Int64(half * Int32(64) + row_in_64),
                                )
                            )
                    else:
                        sfb0 = ld_global_nc_u32(
                            get_ptr_as_int64(
                                w2_sfb,
                                (sf_tile0 + Int64(k_cur)) * Int64(256)
                                + Int64(sub_n64 * Int32(64) + row_in_64),
                            )
                        )
                asc0 = Uint32(0)
                if is_act_row:
                    w_a = ld_global_nc_u32(sf_row_b + Int64(k_cur * 4))
                    asc0 = (
                        (w_a & Uint32(0xFFFF))
                        if const_expr(
                            self.n64_tail and (k_cur == self.k_slices_fc2 - 1)
                        )
                        else w_a
                    )

                b_word_base = Int64(0)
                if const_expr(self.n64_tail):
                    total_k32 = self.inter_local // 32
                    b_word_base = (
                        Int64(expert) * Int64(self.hidden_size * total_k32 * 4)
                        + Int64(n128_tile) * Int64(128 * total_k32 * 4)
                        + Int64(k_cur * 4 * 512)
                        + Int64(half * Int32(256))
                        + w_in_kb
                    )
                else:
                    tile_idx = (
                        Int64(expert) * Int64(self.num_tiles) + Int64(tile_t)
                    ) * Int64(self.k_slices_fc2) + Int64(k_cur)
                    b_word_base = (
                        tile_idx * Int64(4096) + Int64(sub_n64 * Int32(256)) + w_in_kb
                    )

                for kb_p in cutlass.range_constexpr(valid_kb // 2):
                    kb0 = kb_p * 2
                    kb1 = kb_p * 2 + 1
                    w_lo0, w_hi0 = _ld_global_nc_l2_evict_v2_u32_ro(
                        get_ptr_as_int64(w2_rp, b_word_base + Int64(kb0 * kb_stride)),
                        l2_policy,
                    )
                    w_lo1, w_hi1 = _ld_global_nc_l2_evict_v2_u32_ro(
                        get_ptr_as_int64(w2_rp, b_word_base + Int64(kb1 * kb_stride)),
                        l2_policy,
                    )
                    ax0_0, ax2_0, ax0_1, ax2_1 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act_row:
                        if const_expr(self.canonical_presplit):
                            aw0 = a_row_w + Int64(k_cur * 32 + kb0 * 8) + Int64(c)
                            ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                            ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(4)])
                            ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                            ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(12)])
                        else:
                            aw0 = (
                                a_row_w
                                + Int64(k_cur * 32 + kb0 * 8)
                                + Int64(c << Int32(1))
                            )
                            ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                            ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(1)])
                            ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                            ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(9)])
                    if const_expr(self.canonical_presplit):
                        w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w_lo0)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w_hi0)
                        a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_0,
                            ax2_0,
                            sfb0,
                            asc0,
                            bid_a=kb0,
                            bid_b=kb0,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w_lo1)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w_hi1)
                        a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_1,
                            ax2_1,
                            sfb0,
                            asc0,
                            bid_a=kb1,
                            bid_b=kb1,
                        )
                    else:
                        w0, w2 = e2m1x8_to_qmma_e2m1x8(w_lo0)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8(w_hi0)
                        a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_0,
                            ax2_0,
                            sfb0,
                            asc0,
                            bid_a=kb0,
                            bid_b=kb0,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8(w_lo1)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8(w_hi1)
                        a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_1,
                            ax2_1,
                            sfb0,
                            asc0,
                            bid_a=kb1,
                            bid_b=kb1,
                        )

        # In-CTA warp-pair reduction (1 KiB SMEM, reuses smem_base after K-loop): warps (2,3) -> warps (0,1)!
        red_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((256,)),
        )
        red_idx = (w_n * Int32(32) + lane) * Int32(4)
        if k_half == Int32(1):
            red_smem[red_idx] = a0
            red_smem[red_idx + Int32(1)] = a1
            red_smem[red_idx + Int32(2)] = a2
            red_smem[red_idx + Int32(3)] = a3
        cute.arch.sync_threads()
        if k_half == Int32(0):
            a0 = a0 + red_smem[red_idx]
            a1 = a1 + red_smem[red_idx + Int32(1)]
            a2 = a2 + red_smem[red_idx + Int32(2)]
            a3 = a3 + red_smem[red_idx + Int32(3)]
            col_w = tile_t * Int32(TILE_COLS) + sub_n32 * Int32(32) + w_n * Int32(16)
            self._store_fc2_warp_m16_bf16(
                Int64(fc2_routes_ptr.toint()),
                pair_ids_smem,
                col_w,
                group_count,
                a2_scale,
                Int32(0),
                a0,
                a1,
                a2,
                a3,
                lane,
            )

    @cute.jit
    def _run_fc2_n128_reg_task(
        self,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        alpha2: cute.Tensor,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        expert: Int32,
        tile_t: Int32,
        sub_n128: Int32,  # 0 or 1
        group_count: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """100%-coalesced LDG.E.128 (v4.u32) ZERO-A/B-SMEM SmallM N128 W4A8 FC2 (Dense & CSF!).

        Each of the 4 warps owns 32 contiguous N-rows (sub_frag 0+1) -> 32.0/32.0 B/sector
        (ZERO excessive global sectors!), 2x fewer LDG instructions, and single-pass CSF decode!
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        n128_tile = tile_t * Int32(2) + sub_n128
        sub_n64_0 = sub_n128 * Int32(2)
        half_w = warp >> Int32(1)
        n32_w = warp & Int32(1)
        row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
        row_hi_64 = row_lo_64 + Int32(16)
        w_in_kb = Int64(half_w * Int32(256) + n32_w * Int32(128) + lane * Int32(4))
        kb_stride = 512 if const_expr(self.n64_tail) else 1024

        def _fc2_b_word_base(k_idx: int) -> Int64:
            if const_expr(self.n64_tail):
                total_k32_l = self.inter_local // 32
                return (
                    Int64(expert) * Int64(self.hidden_size * total_k32_l * 4)
                    + Int64(n128_tile) * Int64(128 * total_k32_l * 4)
                    + Int64(k_idx * 4 * 512)
                    + w_in_kb
                )
            tile_idx_l = (
                Int64(expert) * Int64(self.num_tiles) + Int64(tile_t)
            ) * Int64(self.k_slices_fc2) + Int64(k_idx)
            return tile_idx_l * Int64(4096) + Int64(sub_n64_0 * Int32(256)) + w_in_kb

        # Hoist initial w2_rp DRAM loads BEFORE CSF metadata chase so both overlap 100%!
        b_base0 = _fc2_b_word_base(0)
        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
            get_ptr_as_int64(w2_rp, b_base0), l2_policy
        )
        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
            get_ptr_as_int64(w2_rp, b_base0 + Int64(kb_stride)), l2_policy
        )

        is_act_row = q < group_count
        a_pair = (
            ld_shared_u32(pair_ids_smem + (q << Int32(2))).to(Int32)
            if is_act_row
            else Int32(0)
        )
        a_row_w = Int64(a_pair) * Int64(self.inter_pad // 4)
        sf_row_b = Int64(moe_inter_sf_u8.iterator.toint()) + Int64(a_pair) * Int64(
            self.inter_pad // 32
        )
        a2_scale = Float32(alpha2[Int64(expert)])

        csf_r0 = half_w * Int32(64) + row_lo_64
        warp_row_lo = warp * Int32(32)
        csf_base = Int64(0)
        vo_base = Int64(0)
        src_rec_base = Int64(0)
        w2_codes_grp = Int64(0)
        w2_base0_bcast = Uint32(0)
        w2_base1_bcast = Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            csf_base = Int64(w2_sfb.iterator.toint())
            vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
            src_rec_base = csf_base + Int64(st2.source_records)
            base_grp_addr = (
                csf_base
                + Int64(st2.bases)
                + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128))
            )
            b0_u8 = ld_global_nc_u8(base_grp_addr + Int64(csf_r0)).to(Uint32)
            b1_u8 = ld_global_nc_u8(base_grp_addr + Int64(csf_r0 + Int32(16))).to(
                Uint32
            )
            w2_base0_bcast = byte_perm(b0_u8, Uint32(0), Int32(0x0000))
            w2_base1_bcast = byte_perm(b1_u8, Uint32(0), Int32(0x0000))
            w2_codes_grp = (
                csf_base
                + Int64(st2.codes)
                + Int64(expert) * Int64(st2.code_bytes)
                + Int64(n128_tile) * Int64(128 * st2.columns // 8)
            )

        total_k32 = self.inter_local // 32
        sf_tile_base = Int64(0)
        sf_tile0 = Int64(0)
        if const_expr(not self.csf_inline):
            if const_expr(self.n64_tail):
                sfb_words_tile = 128 * total_k32 // 4
                sf_tile_base = Int64(expert) * Int64(
                    (self.hidden_size // 128) * sfb_words_tile
                ) + Int64(n128_tile) * Int64(sfb_words_tile)
            else:
                sf_tile0 = (
                    Int64(expert) * Int64(self.num_tiles) + Int64(tile_t)
                ) * Int64(self.k_slices_fc2)

        def _ld_sfb_n128(k_idx: int) -> tuple[Uint32, Uint32]:
            if const_expr(self.n64_tail):
                if const_expr(k_idx == self.k_slices_fc2 - 1):
                    w32_0 = ld_global_nc_u32(
                        get_ptr_as_int64(
                            w2_sfb,
                            sf_tile_base
                            + Int64(k_idx * 128)
                            + Int64(half_w * Int32(32) + (row_lo_64 >> Int32(1))),
                        )
                    )
                    w32_1 = ld_global_nc_u32(
                        get_ptr_as_int64(
                            w2_sfb,
                            sf_tile_base
                            + Int64(k_idx * 128)
                            + Int64(half_w * Int32(32) + (row_hi_64 >> Int32(1))),
                        )
                    )
                    is_hi = (row_lo_64 & Int32(1)) != Int32(0)
                    return (
                        (w32_0 >> Uint32(16)) if is_hi else (w32_0 & Uint32(0xFFFF)),
                        (w32_1 >> Uint32(16)) if is_hi else (w32_1 & Uint32(0xFFFF)),
                    )
                return (
                    ld_global_nc_u32(
                        get_ptr_as_int64(
                            w2_sfb,
                            sf_tile_base
                            + Int64(k_idx * 128)
                            + Int64(half_w * Int32(64) + row_lo_64),
                        )
                    ),
                    ld_global_nc_u32(
                        get_ptr_as_int64(
                            w2_sfb,
                            sf_tile_base
                            + Int64(k_idx * 128)
                            + Int64(half_w * Int32(64) + row_hi_64),
                        )
                    ),
                )
            sf_w0 = (sf_tile0 + Int64(k_idx)) * Int64(256) + Int64(
                (sub_n64_0 + half_w) * Int32(64) + row_lo_64
            )
            return (
                ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0)),
                ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0 + Int64(16))),
            )

        def _ld_asc_n128(k_idx: int) -> Uint32:
            v = Uint32(0)
            if is_act_row:
                w = ld_global_nc_u32(sf_row_b + Int64(k_idx * 4))
                v = (
                    (w & Uint32(0xFFFF))
                    if const_expr(self.n64_tail and (k_idx == self.k_slices_fc2 - 1))
                    else w
                )
            return v

        sfb0_cur, sfb1_cur = Uint32(0), Uint32(0)
        cw0_cur, cw1_cur, f_cur, e_cur, p0_cur, v0_cur = (
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
        )
        fw2_lo, ew2_lo, fw2_hi, ew2_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            if const_expr(st2.column_groups <= 64):
                fw2_lo, ew2_lo, fw2_hi, ew2_hi = _csf_load_bounds_warp64(
                    csf_base,
                    expert,
                    n128_tile,
                    lane,
                    column_groups=st2.column_groups,
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )
                f_cur, e_cur = _csf_get_bounds_warp64(
                    fw2_lo,
                    ew2_lo,
                    fw2_hi,
                    ew2_hi,
                    Int32(0),
                    column_groups=st2.column_groups,
                )
            else:
                f_cur, e_cur = csf_group_bounds_nc(
                    csf_base,
                    expert,
                    n128_tile * Int32(st2.column_groups),
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )
            cw0_cur, cw1_cur = _csf_load_cword_pair32(
                w2_codes_grp,
                Int32(0),
                Int32(128),
                csf_r0,
                is_tail_nc2=(self.n64_tail and (0 == self.k_slices_fc2 - 1)),
                rows_div_128=True,
            )
            p0_cur, v0_cur = _csf_prefetch_exc0(
                src_rec_base, vo_base, f_cur, e_cur, lane
            )
        else:
            sfb0_cur, sfb1_cur = _ld_sfb_n128(0)
        asc_cur = _ld_asc_n128(0)

        a0_0, a0_1, a0_2, a0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a1_0, a1_1, a1_2, a1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        for k_cur in cutlass.range_constexpr(self.k_slices_fc2):
            is_tail_cur = self.n64_tail and (k_cur == self.k_slices_fc2 - 1)
            valid_kb = 2 if is_tail_cur else 4
            b_word_base = _fc2_b_word_base(k_cur)
            w2_0, w2_1, w2_2, w2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            w3_0, w3_1, w3_2, w3_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if const_expr(valid_kb == 4):
                w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_word_base + Int64(2 * kb_stride)),
                    l2_policy,
                )
                w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_word_base + Int64(3 * kb_stride)),
                    l2_policy,
                )
            if const_expr(self.csf_inline):
                sfb0, sfb1 = _csf_direct_finish_pair32(
                    src_rec_base,
                    vo_base,
                    w2_base0_bcast,
                    w2_base1_bcast,
                    cw0_cur,
                    cw1_cur,
                    f_cur,
                    e_cur,
                    p0_cur,
                    v0_cur,
                    csf_r0,
                    warp_row_lo,
                    lane,
                    is_tail_nc2=is_tail_cur,
                )
            else:
                sfb0 = sfb0_cur
                sfb1 = sfb1_cur
            asc0 = asc_cur

            ax0_0, ax2_0, ax0_1, ax2_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if is_act_row:
                if const_expr(self.canonical_presplit):
                    aw0 = a_row_w + Int64(k_cur * 32) + Int64(c)
                    ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                    ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(4)])
                    ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                    ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(12)])
                else:
                    aw0 = a_row_w + Int64(k_cur * 32) + Int64(c << Int32(1))
                    ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                    ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(1)])
                    ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                    ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(9)])
            if const_expr(self.canonical_presplit):
                w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_0,
                    ax2_0,
                    sfb0,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_0,
                    ax2_0,
                    sfb1,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_1,
                    ax2_1,
                    sfb0,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_1,
                    ax2_1,
                    sfb1,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
            else:
                w0, w2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_0,
                    ax2_0,
                    sfb0,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                w0, w2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                w1, w3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_0,
                    ax2_0,
                    sfb1,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                w0, w2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_1,
                    ax2_1,
                    sfb0,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                w0, w2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                w1, w3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_1,
                    ax2_1,
                    sfb1,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )

            if const_expr(k_cur + 1 < self.k_slices_fc2):
                b_next = _fc2_b_word_base(k_cur + 1)
                w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_next), l2_policy
                )
                w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_next + Int64(kb_stride)), l2_policy
                )
                if const_expr(self.csf_inline):
                    st2 = self.w2_csf_reader.plane.storage
                    if const_expr(st2.column_groups <= 64):
                        f_cur, e_cur = _csf_get_bounds_warp64(
                            fw2_lo,
                            ew2_lo,
                            fw2_hi,
                            ew2_hi,
                            Int32(k_cur + 1),
                            column_groups=st2.column_groups,
                        )
                    else:
                        f_cur, e_cur = csf_group_bounds_nc(
                            csf_base,
                            expert,
                            n128_tile * Int32(st2.column_groups) + Int32(k_cur + 1),
                            page_bases_off=st2.page_bases,
                            offsets_off=st2.offsets,
                            pages=st2.pages,
                            prefixes=st2.prefixes,
                        )
                    cw0_cur, cw1_cur = _csf_load_cword_pair32(
                        w2_codes_grp,
                        Int32(k_cur + 1),
                        Int32(128),
                        csf_r0,
                        is_tail_nc2=(
                            self.n64_tail and (k_cur + 1 == self.k_slices_fc2 - 1)
                        ),
                        rows_div_128=True,
                    )
                    p0_cur, v0_cur = _csf_prefetch_exc0(
                        src_rec_base, vo_base, f_cur, e_cur, lane
                    )
                else:
                    sfb0_cur, sfb1_cur = _ld_sfb_n128(k_cur + 1)
                asc_cur = _ld_asc_n128(k_cur + 1)

            if const_expr(valid_kb == 4):
                ax0_2, ax2_2, ax0_3, ax2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act_row:
                    if const_expr(self.canonical_presplit):
                        aw2 = a_row_w + Int64(k_cur * 32 + 16) + Int64(c)
                        ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                        ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(4)])
                        ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(12)])
                    else:
                        aw2 = a_row_w + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                        ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                        ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(1)])
                        ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                else:
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )

        fc2_base = Int64(fc2_routes_ptr.toint())
        col0 = tile_t * Int32(TILE_COLS) + sub_n128 * Int32(128) + warp * Int32(32)
        self._store_fc2_warp_m16_bf16(
            fc2_base,
            pair_ids_smem,
            col0,
            group_count,
            a2_scale,
            Int32(0),
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            lane,
        )
        self._store_fc2_warp_m16_bf16(
            fc2_base,
            pair_ids_smem,
            col0 + Int32(16),
            group_count,
            a2_scale,
            Int32(0),
            a1_0,
            a1_1,
            a1_2,
            a1_3,
            lane,
        )

    @cute.jit
    def _run_fc2_n64_k2_reg_task(
        self,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        alpha2: cute.Tensor,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        expert: Int32,
        tile_t: Int32,
        sub_n64: Int32,  # 0..3 inside 256-col tile_t
        group_count: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """100%-coalesced LDG.E.128 (v4.u32) SmallM N64 2-way in-CTA K-split W4A8 FC2!

        Warps (0, 1) handle even k_slices and warps (2, 3) handle odd k_slices across
        2x32 contiguous N-rows (32.0/32.0 B/sector coalescing, 0 global split-K, 2x
        CTA parallelism on M=1 Target [480 CTAs] and Draft M=1 [320 CTAs]!).
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        sub_n128 = sub_n64 >> Int32(1)
        half_w = sub_n64 & Int32(1)
        n128_tile = tile_t * Int32(2) + sub_n128
        sub_n64_0 = sub_n128 * Int32(2)
        n32_w = warp & Int32(1)
        k_half = warp >> Int32(1)
        row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
        row_hi_64 = row_lo_64 + Int32(16)
        w_in_kb = Int64(half_w * Int32(256) + n32_w * Int32(128) + lane * Int32(4))
        kb_stride = 512 if const_expr(self.n64_tail) else 1024

        b_tile_base = Int64(0)
        b_k_stride = Int64(4096)
        if const_expr(self.n64_tail):
            total_k32_l = self.inter_local // 32
            b_tile_base = (
                Int64(expert) * Int64(self.hidden_size * total_k32_l * 4)
                + Int64(n128_tile) * Int64(128 * total_k32_l * 4)
                + w_in_kb
            )
            b_k_stride = Int64(4 * 512)
        else:
            b_tile_base = (
                (Int64(expert) * Int64(self.num_tiles) + Int64(tile_t))
                * Int64(self.k_slices_fc2)
                * Int64(4096)
                + Int64(sub_n64_0 * Int32(256))
                + w_in_kb
            )

        w0_0, w0_1, w0_2, w0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        w1_0, w1_1, w1_2, w1_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if k_half < Int32(self.k_slices_fc2):
            b_base0 = b_tile_base + Int64(k_half) * b_k_stride
            w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w2_rp, b_base0), l2_policy
            )
            w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w2_rp, b_base0 + Int64(kb_stride)), l2_policy
            )

        is_act_row = q < group_count
        a_pair = (
            ld_shared_u32(pair_ids_smem + (q << Int32(2))).to(Int32)
            if is_act_row
            else Int32(0)
        )
        a_row_w = Int64(a_pair) * Int64(self.inter_pad // 4)
        sf_row_b = Int64(moe_inter_sf_u8.iterator.toint()) + Int64(a_pair) * Int64(
            self.inter_pad // 32
        )
        a2_scale = Float32(alpha2[Int64(expert)])

        csf_r0 = half_w * Int32(64) + row_lo_64
        warp_row_lo = half_w * Int32(64) + n32_w * Int32(32)
        csf_base = Int64(0)
        vo_base = Int64(0)
        src_rec_base = Int64(0)
        w2_codes_grp = Int64(0)
        w2_base0_bcast = Uint32(0)
        w2_base1_bcast = Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            csf_base = Int64(w2_sfb.iterator.toint())
            vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
            src_rec_base = csf_base + Int64(st2.source_records)
            base_grp_addr = (
                csf_base
                + Int64(st2.bases)
                + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128))
            )
            b0_u8 = ld_global_nc_u8(base_grp_addr + Int64(csf_r0)).to(Uint32)
            b1_u8 = ld_global_nc_u8(base_grp_addr + Int64(csf_r0 + Int32(16))).to(
                Uint32
            )
            w2_base0_bcast = byte_perm(b0_u8, Uint32(0), Int32(0x0000))
            w2_base1_bcast = byte_perm(b1_u8, Uint32(0), Int32(0x0000))
            w2_codes_grp = (
                csf_base
                + Int64(st2.codes)
                + Int64(expert) * Int64(st2.code_bytes)
                + Int64(n128_tile) * Int64(128 * st2.columns // 8)
            )

        total_k32 = self.inter_local // 32
        sf_tile_base = Int64(0)
        sf_tile0 = Int64(0)
        if const_expr(not self.csf_inline):
            if const_expr(self.n64_tail):
                sfb_words_tile = 128 * total_k32 // 4
                sf_tile_base = Int64(expert) * Int64(
                    (self.hidden_size // 128) * sfb_words_tile
                ) + Int64(n128_tile) * Int64(sfb_words_tile)
            else:
                sf_tile0 = (
                    Int64(expert) * Int64(self.num_tiles) + Int64(tile_t)
                ) * Int64(self.k_slices_fc2)

        sfb0_cur, sfb1_cur = Uint32(0), Uint32(0)
        cw0_cur, cw1_cur, f_cur, e_cur, p0_cur, v0_cur = (
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
        )
        fw2_lo, ew2_lo, fw2_hi, ew2_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        asc_cur = Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            if const_expr(st2.column_groups <= 64):
                fw2_lo, ew2_lo, fw2_hi, ew2_hi = _csf_load_bounds_warp64(
                    csf_base,
                    expert,
                    n128_tile,
                    lane,
                    column_groups=st2.column_groups,
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )
        if k_half < Int32(self.k_slices_fc2):
            if const_expr(self.csf_inline):
                if const_expr(self.w2_csf_reader.plane.storage.column_groups <= 64):
                    f_cur, e_cur = _csf_get_bounds_warp64(
                        fw2_lo,
                        ew2_lo,
                        fw2_hi,
                        ew2_hi,
                        k_half,
                        column_groups=self.w2_csf_reader.plane.storage.column_groups,
                    )
                else:
                    f_cur, e_cur = csf_group_bounds_nc(
                        csf_base,
                        expert,
                        n128_tile
                        * Int32(self.w2_csf_reader.plane.storage.column_groups)
                        + k_half,
                        page_bases_off=self.w2_csf_reader.plane.storage.page_bases,
                        offsets_off=self.w2_csf_reader.plane.storage.offsets,
                        pages=self.w2_csf_reader.plane.storage.pages,
                        prefixes=self.w2_csf_reader.plane.storage.prefixes,
                    )
                if const_expr(self.n64_tail and self.k_slices_fc2 <= 2):
                    if k_half == Int32(self.k_slices_fc2 - 1):
                        cw0_cur, cw1_cur = _csf_load_cword_pair32(
                            w2_codes_grp,
                            k_half,
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=True,
                            rows_div_128=True,
                        )
                    else:
                        cw0_cur, cw1_cur = _csf_load_cword_pair32(
                            w2_codes_grp,
                            k_half,
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=True,
                        )
                else:
                    cw0_cur, cw1_cur = _csf_load_cword_pair32(
                        w2_codes_grp,
                        k_half,
                        Int32(128),
                        csf_r0,
                        is_tail_nc2=False,
                        rows_div_128=True,
                    )
                p0_cur, v0_cur = _csf_prefetch_exc0(
                    src_rec_base, vo_base, f_cur, e_cur, lane
                )
            else:
                if const_expr(self.n64_tail):
                    if const_expr(self.k_slices_fc2 <= 2) and (
                        k_half == Int32(self.k_slices_fc2 - 1)
                    ):
                        w32_0 = ld_global_nc_u32(
                            get_ptr_as_int64(
                                w2_sfb,
                                sf_tile_base
                                + Int64(k_half) * Int64(128)
                                + Int64(half_w * Int32(32) + (row_lo_64 >> Int32(1))),
                            )
                        )
                        w32_1 = ld_global_nc_u32(
                            get_ptr_as_int64(
                                w2_sfb,
                                sf_tile_base
                                + Int64(k_half) * Int64(128)
                                + Int64(half_w * Int32(32) + (row_hi_64 >> Int32(1))),
                            )
                        )
                        is_hi_0 = (row_lo_64 & Int32(1)) != Int32(0)
                        sfb0_cur = (
                            (w32_0 >> Uint32(16))
                            if is_hi_0
                            else (w32_0 & Uint32(0xFFFF))
                        )
                        sfb1_cur = (
                            (w32_1 >> Uint32(16))
                            if is_hi_0
                            else (w32_1 & Uint32(0xFFFF))
                        )
                    else:
                        sfb0_cur = ld_global_nc_u32(
                            get_ptr_as_int64(
                                w2_sfb,
                                sf_tile_base
                                + Int64(k_half) * Int64(128)
                                + Int64(half_w * Int32(64) + row_lo_64),
                            )
                        )
                        sfb1_cur = ld_global_nc_u32(
                            get_ptr_as_int64(
                                w2_sfb,
                                sf_tile_base
                                + Int64(k_half) * Int64(128)
                                + Int64(half_w * Int32(64) + row_hi_64),
                            )
                        )
                else:
                    sf_w0_i = (sf_tile0 + Int64(k_half)) * Int64(256) + Int64(
                        (sub_n64_0 + half_w) * Int32(64) + row_lo_64
                    )
                    sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0_i))
                    sfb1_cur = ld_global_nc_u32(
                        get_ptr_as_int64(w2_sfb, sf_w0_i + Int64(16))
                    )
            if is_act_row:
                w_a0 = ld_global_nc_u32(sf_row_b + Int64(k_half) * Int64(4))
                if const_expr(self.n64_tail and self.k_slices_fc2 <= 2):
                    asc_cur = (
                        (w_a0 & Uint32(0xFFFF))
                        if (k_half == Int32(self.k_slices_fc2 - 1))
                        else w_a0
                    )
                else:
                    asc_cur = w_a0

        a0_0, a0_1, a0_2, a0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a1_0, a1_1, a1_2, a1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        for k_cur in cutlass.range_constexpr(self.k_slices_fc2):
            if k_half == Int32(k_cur & 1):
                is_tail_cur = self.n64_tail and (k_cur == self.k_slices_fc2 - 1)
                valid_kb = 2 if is_tail_cur else 4
                b_word_base = b_tile_base + Int64(k_cur) * b_k_stride
                w2_0, w2_1, w2_2, w2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                w3_0, w3_1, w3_2, w3_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if const_expr(valid_kb == 4):
                    w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp, b_word_base + Int64(2 * kb_stride)),
                        l2_policy,
                    )
                    w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp, b_word_base + Int64(3 * kb_stride)),
                        l2_policy,
                    )
                if const_expr(self.csf_inline):
                    sfb0, sfb1 = _csf_direct_finish_pair32(
                        src_rec_base,
                        vo_base,
                        w2_base0_bcast,
                        w2_base1_bcast,
                        cw0_cur,
                        cw1_cur,
                        f_cur,
                        e_cur,
                        p0_cur,
                        v0_cur,
                        csf_r0,
                        warp_row_lo,
                        lane,
                        is_tail_nc2=is_tail_cur,
                    )
                else:
                    sfb0 = sfb0_cur
                    sfb1 = sfb1_cur
                asc0 = asc_cur

                ax0_0, ax2_0, ax0_1, ax2_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act_row:
                    if const_expr(self.canonical_presplit):
                        aw0 = a_row_w + Int64(k_cur * 32) + Int64(c)
                        ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                        ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(4)])
                        ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                        ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(12)])
                    else:
                        aw0 = a_row_w + Int64(k_cur * 32) + Int64(c << Int32(1))
                        ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                        ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(1)])
                        ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                        ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_0,
                        ax2_0,
                        sfb0,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_0,
                        ax2_0,
                        sfb1,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_1,
                        ax2_1,
                        sfb0,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_1,
                        ax2_1,
                        sfb1,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                else:
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_0,
                        ax2_0,
                        sfb0,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_0,
                        ax2_0,
                        sfb1,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_1,
                        ax2_1,
                        sfb0,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_1,
                        ax2_1,
                        sfb1,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )

                if const_expr(k_cur + 2 < self.k_slices_fc2):
                    nxt_tail = self.n64_tail and (k_cur + 2 == self.k_slices_fc2 - 1)
                    b_next = b_tile_base + Int64(k_cur + 2) * b_k_stride
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp, b_next), l2_policy
                    )
                    w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp, b_next + Int64(kb_stride)), l2_policy
                    )
                    if const_expr(self.csf_inline):
                        if const_expr(
                            self.w2_csf_reader.plane.storage.column_groups <= 64
                        ):
                            f_cur, e_cur = _csf_get_bounds_warp64(
                                fw2_lo,
                                ew2_lo,
                                fw2_hi,
                                ew2_hi,
                                Int32(k_cur + 2),
                                column_groups=self.w2_csf_reader.plane.storage.column_groups,
                            )
                        else:
                            f_cur, e_cur = csf_group_bounds_nc(
                                csf_base,
                                expert,
                                n128_tile
                                * Int32(self.w2_csf_reader.plane.storage.column_groups)
                                + Int32(k_cur + 2),
                                page_bases_off=self.w2_csf_reader.plane.storage.page_bases,
                                offsets_off=self.w2_csf_reader.plane.storage.offsets,
                                pages=self.w2_csf_reader.plane.storage.pages,
                                prefixes=self.w2_csf_reader.plane.storage.prefixes,
                            )
                        cw0_cur, cw1_cur = _csf_load_cword_pair32(
                            w2_codes_grp,
                            Int32(k_cur + 2),
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=nxt_tail,
                            rows_div_128=True,
                        )
                        p0_cur, v0_cur = _csf_prefetch_exc0(
                            src_rec_base, vo_base, f_cur, e_cur, lane
                        )
                    else:
                        sfb0_cur, sfb1_cur = self._ld_sfb_n256_slice(
                            w2_sfb,
                            sf_tile_base,
                            sf_tile0,
                            half_w,
                            sub_n64_0,
                            row_lo_64,
                            row_hi_64,
                            k_idx=k_cur + 2,
                        )
                    if is_act_row:
                        w_an = ld_global_nc_u32(sf_row_b + Int64((k_cur + 2) * 4))
                        asc_cur = (
                            (w_an & Uint32(0xFFFF)) if const_expr(nxt_tail) else w_an
                        )

                if const_expr(valid_kb == 4):
                    ax0_2, ax2_2, ax0_3, ax2_3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act_row:
                        if const_expr(self.canonical_presplit):
                            aw2 = a_row_w + Int64(k_cur * 32 + 16) + Int64(c)
                            ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                            ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(4)])
                            ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                            ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(12)])
                        else:
                            aw2 = (
                                a_row_w + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                            )
                            ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                            ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(1)])
                            ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                            ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(9)])
                    if const_expr(self.canonical_presplit):
                        w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                        a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0_0,
                            a0_1,
                            a0_2,
                            a0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_2,
                            ax2_2,
                            sfb0,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                        a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_2,
                            ax2_2,
                            sfb1,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                        a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0_0,
                            a0_1,
                            a0_2,
                            a0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_3,
                            ax2_3,
                            sfb0,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                        a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_3,
                            ax2_3,
                            sfb1,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                    else:
                        w0, w2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                        a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0_0,
                            a0_1,
                            a0_2,
                            a0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_2,
                            ax2_2,
                            sfb0,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                        a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_2,
                            ax2_2,
                            sfb1,
                            asc0,
                            bid_a=2,
                            bid_b=2,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                        a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a0_0,
                            a0_1,
                            a0_2,
                            a0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_3,
                            ax2_3,
                            sfb0,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )
                        w0, w2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                        w1, w3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                        a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            ax0_3,
                            ax2_3,
                            sfb1,
                            asc0,
                            bid_a=3,
                            bid_b=3,
                        )

        red_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((512,)),
        )
        red_idx = (n32_w * Int32(32) + lane) * Int32(8)
        if k_half == Int32(1):
            red_smem[red_idx + Int32(0)] = a0_0
            red_smem[red_idx + Int32(1)] = a0_1
            red_smem[red_idx + Int32(2)] = a0_2
            red_smem[red_idx + Int32(3)] = a0_3
            red_smem[red_idx + Int32(4)] = a1_0
            red_smem[red_idx + Int32(5)] = a1_1
            red_smem[red_idx + Int32(6)] = a1_2
            red_smem[red_idx + Int32(7)] = a1_3
        cute.arch.sync_threads()
        if k_half == Int32(0):
            a0_0 = a0_0 + red_smem[red_idx + Int32(0)]
            a0_1 = a0_1 + red_smem[red_idx + Int32(1)]
            a0_2 = a0_2 + red_smem[red_idx + Int32(2)]
            a0_3 = a0_3 + red_smem[red_idx + Int32(3)]
            a1_0 = a1_0 + red_smem[red_idx + Int32(4)]
            a1_1 = a1_1 + red_smem[red_idx + Int32(5)]
            a1_2 = a1_2 + red_smem[red_idx + Int32(6)]
            a1_3 = a1_3 + red_smem[red_idx + Int32(7)]
            fc2_base = Int64(fc2_routes_ptr.toint())
            col0 = tile_t * Int32(TILE_COLS) + sub_n64 * Int32(64) + n32_w * Int32(32)
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0,
                group_count,
                a2_scale,
                Int32(0),
                a0_0,
                a0_1,
                a0_2,
                a0_3,
                lane,
            )
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0 + Int32(16),
                group_count,
                a2_scale,
                Int32(0),
                a1_0,
                a1_1,
                a1_2,
                a1_3,
                lane,
            )

    @cute.jit
    def _ld_sfb_n256_slice(
        self,
        w2_sfb: cute.Tensor,
        sf_tile_base: Int64,
        sf_tile0: Int64,
        half_w: Int32,
        sub_n64_0: Int32,
        row_lo_64: Int32,
        row_hi_64: Int32,
        *,
        k_idx: cutlass.Constexpr[int],
    ) -> tuple[Uint32, Uint32]:
        if const_expr(self.n64_tail):
            if const_expr(k_idx == self.k_slices_fc2 - 1):
                w32_0 = ld_global_nc_u32(
                    get_ptr_as_int64(
                        w2_sfb,
                        sf_tile_base
                        + Int64(k_idx * 128)
                        + Int64(half_w * Int32(32) + (row_lo_64 >> Int32(1))),
                    )
                )
                w32_1 = ld_global_nc_u32(
                    get_ptr_as_int64(
                        w2_sfb,
                        sf_tile_base
                        + Int64(k_idx * 128)
                        + Int64(half_w * Int32(32) + (row_hi_64 >> Int32(1))),
                    )
                )
                is_hi = (row_lo_64 & Int32(1)) != Int32(0)
                return (
                    (w32_0 >> Uint32(16)) if is_hi else (w32_0 & Uint32(0xFFFF)),
                    (w32_1 >> Uint32(16)) if is_hi else (w32_1 & Uint32(0xFFFF)),
                )
            return (
                ld_global_nc_u32(
                    get_ptr_as_int64(
                        w2_sfb,
                        sf_tile_base
                        + Int64(k_idx * 128)
                        + Int64(half_w * Int32(64) + row_lo_64),
                    )
                ),
                ld_global_nc_u32(
                    get_ptr_as_int64(
                        w2_sfb,
                        sf_tile_base
                        + Int64(k_idx * 128)
                        + Int64(half_w * Int32(64) + row_hi_64),
                    )
                ),
            )
        sf_w0 = (sf_tile0 + Int64(k_idx)) * Int64(256) + Int64(
            (sub_n64_0 + half_w) * Int32(64) + row_lo_64
        )
        return (
            ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0)),
            ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0 + Int64(16))),
        )

    @cute.jit
    def _ld_asc_n256_slice(
        self,
        sf_row: Int64,
        is_act: cutlass.Boolean,
        *,
        k_idx: cutlass.Constexpr[int],
    ) -> Uint32:
        v = Uint32(0)
        if is_act:
            w = ld_global_nc_u32(sf_row + Int64(k_idx * 4))
            v = (
                (w & Uint32(0xFFFF))
                if const_expr(self.n64_tail and (k_idx == self.k_slices_fc2 - 1))
                else w
            )
        return v

    @cute.jit
    def _run_fc2_n256_midm_reg_task(
        self,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        alpha2: cute.Tensor,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        expert: Int32,
        tile_t: Int32,
        group_count: Int32,  # 1..16
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """100%-coalesced 8-Spatial N256 Direct-to-Register ZERO-SMEM MidM W4A8 FC2!

        Warps 0..3 own sub_n128=0 (cols 0..127), Warps 4..7 own sub_n128=1 (cols 128..255).
        Each warp owns 32 contiguous rows (BOTH sub_frag 0 and 1 -> 100% of every LDG.E.128 used,
        0 duplicate loads, 2x fewer CSF decodes, 2x fewer P4 tasks & tile_arrive atomics!).
        Zero-spill 16-row pass with L2::evict_last weight reuse keeps STACK <= 48 while
        serving up to 16 tokens/expert in a single CTA!
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        sub_n128 = warp >> Int32(2)
        w_sp = warp & Int32(3)
        half_w = w_sp >> Int32(1)
        n32 = w_sp & Int32(1)

        n128_tile = tile_t * Int32(2) + sub_n128
        sub_n64_0 = sub_n128 * Int32(2)
        row_lo_64 = (n32 * Int32(4) + (lane & Int32(1))) * Int32(8) + q
        row_hi_64 = row_lo_64 + Int32(16)
        w_in_kb = Int64(n32 * Int32(32) + lane) * Int64(4)
        sf_base_m = Int64(moe_inter_sf_u8.iterator.toint())
        a2_scale = Float32(alpha2[Int64(expert)])
        fc2_base = Int64(fc2_routes_ptr.toint())
        col0 = tile_t * Int32(TILE_COLS) + warp * Int32(32)

        total_k32 = self.inter_local // 32
        kb_stride = 512 if const_expr(self.n64_tail) else 1024
        k_w_stride = 2048 if const_expr(self.n64_tail) else 4096
        b_base_k0 = Int64(0)
        if const_expr(self.n64_tail):
            b_base_k0 = (
                Int64(expert) * Int64(self.hidden_size * total_k32 * 4)
                + Int64(n128_tile) * Int64(128 * total_k32 * 4)
                + Int64(half_w * Int32(256))
                + w_in_kb
            )
        else:
            b_base_k0 = (
                (Int64(expert) * Int64(self.num_tiles) + Int64(tile_t))
                * Int64(self.k_slices_fc2 * 4096)
                + Int64((sub_n64_0 + half_w) * Int32(256))
                + w_in_kb
            )

        # Hoist CSF headers/bases/warp-bounds ONCE outside the 16-row chunk loop!
        csf_r0 = half_w * Int32(64) + row_lo_64
        warp_row_lo = w_sp * Int32(32)
        csf_base = Int64(0)
        vo_base = Int64(0)
        src_rec_base = Int64(0)
        w2_codes_grp = Int64(0)
        w2_base0_bcast = Uint32(0)
        w2_base1_bcast = Uint32(0)
        fw2_lo, ew2_lo, fw2_hi, ew2_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            csf_base = Int64(w2_sfb.iterator.toint())
            vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
            src_rec_base = csf_base + Int64(st2.source_records)
            base_addr = (
                csf_base
                + Int64(st2.bases)
                + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128) + csf_r0)
            )
            b0_u8 = ld_global_nc_u8(base_addr).to(Uint32)
            b1_u8 = ld_global_nc_u8(base_addr + Int64(16)).to(Uint32)
            w2_base0_bcast = byte_perm(b0_u8, Uint32(0), Int32(0x0000))
            w2_base1_bcast = byte_perm(b1_u8, Uint32(0), Int32(0x0000))
            w2_codes_grp = (
                csf_base
                + Int64(st2.codes)
                + Int64(expert) * Int64(st2.code_bytes)
                + Int64(n128_tile) * Int64(128 * st2.columns // 8)
            )
            if const_expr(st2.column_groups <= 64):
                fw2_lo, ew2_lo, fw2_hi, ew2_hi = _csf_load_bounds_warp64(
                    csf_base,
                    expert,
                    n128_tile,
                    lane,
                    column_groups=st2.column_groups,
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )

        sf_tile_base = Int64(0)
        sf_tile0 = Int64(0)
        if const_expr(not self.csf_inline):
            if const_expr(self.n64_tail):
                sfb_words_tile = 128 * total_k32 // 4
                sf_tile_base = Int64(expert) * Int64(
                    (self.hidden_size // 128) * sfb_words_tile
                ) + Int64(n128_tile) * Int64(sfb_words_tile)
            else:
                sf_tile0 = (
                    Int64(expert) * Int64(self.num_tiles) + Int64(tile_t)
                ) * Int64(self.k_slices_fc2)

        l2_policy = create_l2_evict_first_policy()
        is_act0 = q < group_count
        has_p1 = group_count > Int32(8)
        is_act1 = (Int32(8) + q) < group_count
        a_pair0 = (
            ld_shared_u32(pair_ids_smem + (q << Int32(2))).to(Int32)
            if is_act0
            else Int32(0)
        )
        a_pair1 = (
            ld_shared_u32(pair_ids_smem + ((Int32(8) + q) << Int32(2))).to(Int32)
            if is_act1
            else Int32(0)
        )
        a_row0 = Int64(a_pair0) * Int64(self.inter_pad // 4)
        a_row1 = Int64(a_pair1) * Int64(self.inter_pad // 4)
        sf_row0 = sf_base_m + Int64(a_pair0) * Int64(self.inter_pad // 32)
        sf_row1 = sf_base_m + Int64(a_pair1) * Int64(self.inter_pad // 32)

        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
            get_ptr_as_int64(w2_rp, b_base_k0), l2_policy
        )
        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
            get_ptr_as_int64(w2_rp, b_base_k0 + Int64(kb_stride)), l2_policy
        )

        sfb0_cur, sfb1_cur = Uint32(0), Uint32(0)
        cw0_cur, cw1_cur, f_cur, e_cur, p0_cur, v0_cur = (
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
        )
        if const_expr(self.csf_inline):
            if const_expr(st2.column_groups <= 64):
                f_cur, e_cur = _csf_get_bounds_warp64(
                    fw2_lo,
                    ew2_lo,
                    fw2_hi,
                    ew2_hi,
                    Int32(0),
                    column_groups=st2.column_groups,
                )
            else:
                f_cur, e_cur = csf_group_bounds_nc(
                    csf_base,
                    expert,
                    n128_tile * Int32(st2.column_groups),
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )
            cw0_cur, cw1_cur = _csf_load_cword_pair32(
                w2_codes_grp,
                Int32(0),
                Int32(128),
                csf_r0,
                is_tail_nc2=(self.n64_tail and (0 == self.k_slices_fc2 - 1)),
                rows_div_128=True,
            )
            p0_cur, v0_cur = _csf_prefetch_exc0(
                src_rec_base, vo_base, f_cur, e_cur, lane
            )
        else:
            sfb0_cur, sfb1_cur = self._ld_sfb_n256_slice(
                w2_sfb,
                sf_tile_base,
                sf_tile0,
                half_w,
                sub_n64_0,
                row_lo_64,
                row_hi_64,
                k_idx=0,
            )
        asc0_cur = self._ld_asc_n256_slice(sf_row0, is_act0, k_idx=0)
        asc1_cur = self._ld_asc_n256_slice(sf_row1, is_act1, k_idx=0)

        a0_0, a0_1, a0_2, a0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a1_0, a1_1, a1_2, a1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b0_0, b0_1, b0_2, b0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b1_0, b1_1, b1_2, b1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        for k_cur in cutlass.range_constexpr(self.k_slices_fc2):
            is_tail_cur = self.n64_tail and (k_cur == self.k_slices_fc2 - 1)
            valid_kb = 2 if is_tail_cur else 4
            b_word_base = b_base_k0 + Int64(k_cur * k_w_stride)
            w2_0, w2_1, w2_2, w2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            w3_0, w3_1, w3_2, w3_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if const_expr(valid_kb == 4):
                w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_word_base + Int64(2 * kb_stride)),
                    l2_policy,
                )
                w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_word_base + Int64(3 * kb_stride)),
                    l2_policy,
                )
            if const_expr(self.csf_inline):
                sfb0, sfb1 = _csf_direct_finish_pair32(
                    src_rec_base,
                    vo_base,
                    w2_base0_bcast,
                    w2_base1_bcast,
                    cw0_cur,
                    cw1_cur,
                    f_cur,
                    e_cur,
                    p0_cur,
                    v0_cur,
                    csf_r0,
                    warp_row_lo,
                    lane,
                    is_tail_nc2=is_tail_cur,
                )
            else:
                sfb0, sfb1 = sfb0_cur, sfb1_cur
            asc0, asc1 = asc0_cur, asc1_cur

            ax0_0, ax2_0, ax0_1, ax2_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if is_act0:
                if const_expr(self.canonical_presplit):
                    aw0 = a_row0 + Int64(k_cur * 32) + Int64(c)
                    ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                    ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(4)])
                    ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                    ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(12)])
                else:
                    aw0 = a_row0 + Int64(k_cur * 32) + Int64(c << Int32(1))
                    ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                    ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(1)])
                    ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                    ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(9)])
            if const_expr(self.canonical_presplit):
                w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_0,
                    ax2_0,
                    sfb0,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                w0_b, w2_b = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                w1_b, w3_b = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0_b,
                    w1_b,
                    w2_b,
                    w3_b,
                    ax0_0,
                    ax2_0,
                    sfb1,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                if has_p1:
                    bx0, bx2 = Uint32(0), Uint32(0)
                    if is_act1:
                        aw1 = a_row1 + Int64(k_cur * 32) + Int64(c)
                        bx0 = Uint32(moe_inter_fp8_u32[aw1])
                        bx2 = Uint32(moe_inter_fp8_u32[aw1 + Int64(4)])
                    b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b0_0,
                        b0_1,
                        b0_2,
                        b0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        bx0,
                        bx2,
                        sfb0,
                        asc1,
                        bid_a=0,
                        bid_b=0,
                    )
                    b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b1_0,
                        b1_1,
                        b1_2,
                        b1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        bx0,
                        bx2,
                        sfb1,
                        asc1,
                        bid_a=0,
                        bid_b=0,
                    )
                w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_1,
                    ax2_1,
                    sfb0,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                w0_b, w2_b = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                w1_b, w3_b = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0_b,
                    w1_b,
                    w2_b,
                    w3_b,
                    ax0_1,
                    ax2_1,
                    sfb1,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                if has_p1:
                    bx0, bx2 = Uint32(0), Uint32(0)
                    if is_act1:
                        aw1 = a_row1 + Int64(k_cur * 32 + 8) + Int64(c)
                        bx0 = Uint32(moe_inter_fp8_u32[aw1])
                        bx2 = Uint32(moe_inter_fp8_u32[aw1 + Int64(4)])
                    b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b0_0,
                        b0_1,
                        b0_2,
                        b0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        bx0,
                        bx2,
                        sfb0,
                        asc1,
                        bid_a=1,
                        bid_b=1,
                    )
                    b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b1_0,
                        b1_1,
                        b1_2,
                        b1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        bx0,
                        bx2,
                        sfb1,
                        asc1,
                        bid_a=1,
                        bid_b=1,
                    )
            else:
                w0, w2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_0,
                    ax2_0,
                    sfb0,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                w0_b, w2_b = e2m1x8_to_qmma_e2m1x8(w0_2)
                w1_b, w3_b = e2m1x8_to_qmma_e2m1x8(w0_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0_b,
                    w1_b,
                    w2_b,
                    w3_b,
                    ax0_0,
                    ax2_0,
                    sfb1,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                if has_p1:
                    bx0, bx2 = Uint32(0), Uint32(0)
                    if is_act1:
                        aw1 = a_row1 + Int64(k_cur * 32) + Int64(c << Int32(1))
                        bx0 = Uint32(moe_inter_fp8_u32[aw1])
                        bx2 = Uint32(moe_inter_fp8_u32[aw1 + Int64(1)])
                    b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b0_0,
                        b0_1,
                        b0_2,
                        b0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        bx0,
                        bx2,
                        sfb0,
                        asc1,
                        bid_a=0,
                        bid_b=0,
                    )
                    b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b1_0,
                        b1_1,
                        b1_2,
                        b1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        bx0,
                        bx2,
                        sfb1,
                        asc1,
                        bid_a=0,
                        bid_b=0,
                    )
                w0, w2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                w1, w3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    w0,
                    w1,
                    w2,
                    w3,
                    ax0_1,
                    ax2_1,
                    sfb0,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                w0_b, w2_b = e2m1x8_to_qmma_e2m1x8(w1_2)
                w1_b, w3_b = e2m1x8_to_qmma_e2m1x8(w1_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    w0_b,
                    w1_b,
                    w2_b,
                    w3_b,
                    ax0_1,
                    ax2_1,
                    sfb1,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                if has_p1:
                    bx0, bx2 = Uint32(0), Uint32(0)
                    if is_act1:
                        aw1 = a_row1 + Int64(k_cur * 32 + 8) + Int64(c << Int32(1))
                        bx0 = Uint32(moe_inter_fp8_u32[aw1])
                        bx2 = Uint32(moe_inter_fp8_u32[aw1 + Int64(1)])
                    b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b0_0,
                        b0_1,
                        b0_2,
                        b0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        bx0,
                        bx2,
                        sfb0,
                        asc1,
                        bid_a=1,
                        bid_b=1,
                    )
                    b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        b1_0,
                        b1_1,
                        b1_2,
                        b1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        bx0,
                        bx2,
                        sfb1,
                        asc1,
                        bid_a=1,
                        bid_b=1,
                    )

            if const_expr(k_cur + 1 < self.k_slices_fc2):
                b_next = b_base_k0 + Int64((k_cur + 1) * k_w_stride)
                w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_next), l2_policy
                )
                w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_next + Int64(kb_stride)), l2_policy
                )
                if const_expr(self.csf_inline):
                    if const_expr(st2.column_groups <= 64):
                        f_cur, e_cur = _csf_get_bounds_warp64(
                            fw2_lo,
                            ew2_lo,
                            fw2_hi,
                            ew2_hi,
                            Int32(k_cur + 1),
                            column_groups=st2.column_groups,
                        )
                    else:
                        f_cur, e_cur = csf_group_bounds_nc(
                            csf_base,
                            expert,
                            n128_tile * Int32(st2.column_groups) + Int32(k_cur + 1),
                            page_bases_off=st2.page_bases,
                            offsets_off=st2.offsets,
                            pages=st2.pages,
                            prefixes=st2.prefixes,
                        )
                    cw0_cur, cw1_cur = _csf_load_cword_pair32(
                        w2_codes_grp,
                        Int32(k_cur + 1),
                        Int32(128),
                        csf_r0,
                        is_tail_nc2=(
                            self.n64_tail and (k_cur + 1 == self.k_slices_fc2 - 1)
                        ),
                        rows_div_128=True,
                    )
                    p0_cur, v0_cur = _csf_prefetch_exc0(
                        src_rec_base, vo_base, f_cur, e_cur, lane
                    )
                else:
                    sfb0_cur, sfb1_cur = self._ld_sfb_n256_slice(
                        w2_sfb,
                        sf_tile_base,
                        sf_tile0,
                        half_w,
                        sub_n64_0,
                        row_lo_64,
                        row_hi_64,
                        k_idx=k_cur + 1,
                    )
                asc0_cur = self._ld_asc_n256_slice(sf_row0, is_act0, k_idx=k_cur + 1)
                asc1_cur = self._ld_asc_n256_slice(sf_row1, is_act1, k_idx=k_cur + 1)

            if const_expr(valid_kb == 4):
                ax0_2, ax2_2, ax0_3, ax2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act0:
                    if const_expr(self.canonical_presplit):
                        aw2 = a_row0 + Int64(k_cur * 32 + 16) + Int64(c)
                        ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                        ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(4)])
                        ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(12)])
                    else:
                        aw2 = a_row0 + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                        ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                        ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(1)])
                        ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    w0_b, w2_b = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                    w1_b, w3_b = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    if has_p1:
                        bx0, bx2 = Uint32(0), Uint32(0)
                        if is_act1:
                            aw3 = a_row1 + Int64(k_cur * 32 + 16) + Int64(c)
                            bx0 = Uint32(moe_inter_fp8_u32[aw3])
                            bx2 = Uint32(moe_inter_fp8_u32[aw3 + Int64(4)])
                        b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b0_0,
                            b0_1,
                            b0_2,
                            b0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            bx0,
                            bx2,
                            sfb0,
                            asc1,
                            bid_a=2,
                            bid_b=2,
                        )
                        b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b1_0,
                            b1_1,
                            b1_2,
                            b1_3,
                            w0_b,
                            w1_b,
                            w2_b,
                            w3_b,
                            bx0,
                            bx2,
                            sfb1,
                            asc1,
                            bid_a=2,
                            bid_b=2,
                        )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    w0_b, w2_b = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                    w1_b, w3_b = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    if has_p1:
                        bx0, bx2 = Uint32(0), Uint32(0)
                        if is_act1:
                            aw3 = a_row1 + Int64(k_cur * 32 + 24) + Int64(c)
                            bx0 = Uint32(moe_inter_fp8_u32[aw3])
                            bx2 = Uint32(moe_inter_fp8_u32[aw3 + Int64(4)])
                        b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b0_0,
                            b0_1,
                            b0_2,
                            b0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            bx0,
                            bx2,
                            sfb0,
                            asc1,
                            bid_a=3,
                            bid_b=3,
                        )
                        b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b1_0,
                            b1_1,
                            b1_2,
                            b1_3,
                            w0_b,
                            w1_b,
                            w2_b,
                            w3_b,
                            bx0,
                            bx2,
                            sfb1,
                            asc1,
                            bid_a=3,
                            bid_b=3,
                        )
                else:
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    w0_b, w2_b = e2m1x8_to_qmma_e2m1x8(w2_2)
                    w1_b, w3_b = e2m1x8_to_qmma_e2m1x8(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    if has_p1:
                        bx0, bx2 = Uint32(0), Uint32(0)
                        if is_act1:
                            aw3 = a_row1 + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                            bx0 = Uint32(moe_inter_fp8_u32[aw3])
                            bx2 = Uint32(moe_inter_fp8_u32[aw3 + Int64(1)])
                        b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b0_0,
                            b0_1,
                            b0_2,
                            b0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            bx0,
                            bx2,
                            sfb0,
                            asc1,
                            bid_a=2,
                            bid_b=2,
                        )
                        b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b1_0,
                            b1_1,
                            b1_2,
                            b1_3,
                            w0_b,
                            w1_b,
                            w2_b,
                            w3_b,
                            bx0,
                            bx2,
                            sfb1,
                            asc1,
                            bid_a=2,
                            bid_b=2,
                        )
                    w0, w2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                    w1, w3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        w0,
                        w1,
                        w2,
                        w3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    w0_b, w2_b = e2m1x8_to_qmma_e2m1x8(w3_2)
                    w1_b, w3_b = e2m1x8_to_qmma_e2m1x8(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        w0_b,
                        w1_b,
                        w2_b,
                        w3_b,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    if has_p1:
                        bx0, bx2 = Uint32(0), Uint32(0)
                        if is_act1:
                            aw3 = a_row1 + Int64(k_cur * 32 + 24) + Int64(c << Int32(1))
                            bx0 = Uint32(moe_inter_fp8_u32[aw3])
                            bx2 = Uint32(moe_inter_fp8_u32[aw3 + Int64(1)])
                        b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b0_0,
                            b0_1,
                            b0_2,
                            b0_3,
                            w0,
                            w1,
                            w2,
                            w3,
                            bx0,
                            bx2,
                            sfb0,
                            asc1,
                            bid_a=3,
                            bid_b=3,
                        )
                        b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            b1_0,
                            b1_1,
                            b1_2,
                            b1_3,
                            w0_b,
                            w1_b,
                            w2_b,
                            w3_b,
                            bx0,
                            bx2,
                            sfb1,
                            asc1,
                            bid_a=3,
                            bid_b=3,
                        )

        self._store_fc2_warp_m16_bf16(
            fc2_base,
            pair_ids_smem,
            col0,
            group_count,
            a2_scale,
            Int32(0),
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            lane,
        )
        self._store_fc2_warp_m16_bf16(
            fc2_base,
            pair_ids_smem,
            col0 + Int32(16),
            group_count,
            a2_scale,
            Int32(0),
            a1_0,
            a1_1,
            a1_2,
            a1_3,
            lane,
        )
        if has_p1:
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0,
                group_count,
                a2_scale,
                Int32(8),
                b0_0,
                b0_1,
                b0_2,
                b0_3,
                lane,
            )
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0 + Int32(16),
                group_count,
                a2_scale,
                Int32(8),
                b1_0,
                b1_1,
                b1_2,
                b1_3,
                lane,
            )

    @cute.jit
    def _publish_reg_route_table_cta(
        self,
        topk_ids: cute.Tensor,
        route_meta_u32: cute.Tensor,
        smem_base: Int32,
        reg_eid_smem: Int32,
        reg_mask_smem: Int32,
        reg_mask_hi_smem: Int32,
        smem_flag: cute.Tensor,
        num_pairs: Int32,
        tid: Int32,
    ) -> None:
        """Build compact (num_groups, eid, mask_lo, mask_hi) table ONCE on P2 winner -> L2!"""
        if const_expr(self.experts * 4 <= self.ctrl_offset):
            route_dedup_o1_publish_cta(
                topk_ids,
                route_meta_u32,
                smem_base,
                num_pairs,
                tid,
                num_experts=self.experts,
                max_pairs=self.max_pairs,
                threads=self.threads,
                do_fence=False,
            )
        else:
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            if warp == Int32(0):
                ng_r = route_dedup_registers_warp64(
                    topk_ids,
                    num_pairs,
                    lane,
                    reg_eid_smem,
                    reg_mask_smem,
                    reg_mask_hi_smem,
                    num_experts=self.experts,
                )
                if lane == Int32(0):
                    smem_flag[1] = ng_r
                    route_meta_u32[Int64(0)] = ng_r.to(Uint32)
            cute.arch.sync_threads()
            ng_pub = smem_flag[1]
            if tid < ng_pub:
                route_meta_u32[Int64(1) + Int64(tid)] = ld_shared_u32(
                    reg_eid_smem + (tid << Int32(2))
                )
                route_meta_u32[Int64(1 + self.max_pairs) + Int64(tid)] = ld_shared_u32(
                    reg_mask_smem + (tid << Int32(2))
                )
                route_meta_u32[Int64(1 + 2 * self.max_pairs) + Int64(tid)] = (
                    ld_shared_u32(reg_mask_hi_smem + (tid << Int32(2)))
                )
            cute.arch.sync_threads()
            if tid == Int32(0):
                fence_acq_rel_gpu()

    @cute.jit
    def _combine_mlp_row_warp(
        self,
        fc2_base: Int64,
        sh_base: Int64,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        row: Int32,
        pack_in_row: Int32,
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        """Deterministic router-order weighted FC2 sum + Shared Down for one (row, pack)."""
        boff = Int64(pack_in_row) * Int64(16)
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if const_expr(self.has_shared_expert):
            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                sh_base + Int64(row) * Int64(self.hidden_size * 2) + boff
            )
            a0, a1 = unpack_bf16x2(sw0)
            a2, a3 = unpack_bf16x2(sw1)
            a4, a5 = unpack_bf16x2(sw2)
            a6, a7 = unpack_bf16x2(sw3)

        for k in cutlass.range_constexpr(self.top_k):
            pair = Int64(row) * Int64(self.top_k) + Int64(k)
            eid = Int32(topk_ids[pair])
            wk = Float32(topk_weights[pair])
            if eid >= Int32(0) and eid < Int32(self.experts) and wk != Float32(0.0):
                rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                    fc2_base + pair * Int64(self.hidden_size * 2) + boff
                )
                v0, v1 = unpack_bf16x2(rw0)
                v2, v3 = unpack_bf16x2(rw1)
                v4, v5 = unpack_bf16x2(rw2)
                v6, v7 = unpack_bf16x2(rw3)
                a0, a1 = a0 + wk * v0, a1 + wk * v1
                a2, a3 = a2 + wk * v2, a3 + wk * v3
                a4, a5 = a4 + wk * v4, a5 + wk * v5
                a6, a7 = a6 + wk * v6, a7 + wk * v7

        return (
            pack_f32x2_to_bfloat2(a0, a1),
            pack_f32x2_to_bfloat2(a2, a3),
            pack_f32x2_to_bfloat2(a4, a5),
            pack_f32x2_to_bfloat2(a6, a7),
        )

    @cute.jit
    def _combine_and_push_mlp_tile(
        self,
        fc2_routes_ptr: cute.Pointer,
        shared_out_ptr: cute.Pointer,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        mlp_local_ptr: cute.Pointer,
        slot_table: cute.Pointer,
        region_bytes: Int64,
        shard_packs: Int64,
        bank_off_packs: Int64,
        tile_t: Int32,
        tid: Int32,
        rows: Int32,
        rank: Int32,
    ) -> None:
        """Deterministic router-order weighted sum + Shared Down -> L2 + PCIe MLP-AR push."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row_packs = Int64(self.hidden_size // 8)
        fc2_base = Int64(fc2_routes_ptr.toint())
        sh_base = Int64(shared_out_ptr.toint())
        out_base = Int64(mlp_local_ptr.toint())

        r = warp
        while r < rows:
            pack_in_row = tile_t * Int32(TILE_PACKS) + lane
            boff = Int64(pack_in_row) * Int64(16)
            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if const_expr(self.has_shared_expert):
                sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                    sh_base + Int64(r) * Int64(self.hidden_size * 2) + boff
                )
                a0, a1 = unpack_bf16x2(sw0)
                a2, a3 = unpack_bf16x2(sw1)
                a4, a5 = unpack_bf16x2(sw2)
                a6, a7 = unpack_bf16x2(sw3)

            for k in cutlass.range_constexpr(self.top_k):
                pair = Int64(r) * Int64(self.top_k) + Int64(k)
                eid = Int32(topk_ids[pair])
                wk = Float32(topk_weights[pair])
                if eid >= Int32(0) and eid < Int32(self.experts) and wk != Float32(0.0):
                    rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                        fc2_base + pair * Int64(self.hidden_size * 2) + boff
                    )
                    v0, v1 = unpack_bf16x2(rw0)
                    v2, v3 = unpack_bf16x2(rw1)
                    v4, v5 = unpack_bf16x2(rw2)
                    v6, v7 = unpack_bf16x2(rw3)
                    a0, a1 = a0 + wk * v0, a1 + wk * v1
                    a2, a3 = a2 + wk * v2, a3 + wk * v3
                    a4, a5 = a4 + wk * v4, a5 + wk * v5
                    a6, a7 = a6 + wk * v6, a7 + wk * v7

            p0 = pack_f32x2_to_bfloat2(a0, a1)
            p1 = pack_f32x2_to_bfloat2(a2, a3)
            p2 = pack_f32x2_to_bfloat2(a4, a5)
            p3 = pack_f32x2_to_bfloat2(a6, a7)
            pack_idx = Int64(r) * row_packs + Int64(pack_in_row)
            st_global_v4_u32(out_base + pack_idx * Int64(16), p0, p1, p2, p3)
            if const_expr(self.world_size > 1):
                if const_expr(self.mlp_transport == "oneshot"):
                    tile_ar_push_pack_oneshot(
                        slot_table,
                        region_bytes,
                        shard_packs,
                        bank_off_packs,
                        pack_idx,
                        p0,
                        p1,
                        p2,
                        p3,
                        rank,
                        self.world_size,
                    )
                else:
                    tile_ar_push_pack_rs(
                        slot_table,
                        region_bytes,
                        shard_packs,
                        bank_off_packs,
                        pack_idx,
                        tile_t,
                        p0,
                        p1,
                        p2,
                        p3,
                        rank,
                        self.world_size,
                    )
            r += Int32(self.num_warps)
        cute.arch.sync_threads()

    @cute.jit
    def _combine_push_recv_mhc_mlp_tile(
        self,
        fc2_routes_ptr: cute.Pointer,
        shared_out_ptr: cute.Pointer,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        eff_resid_mid_ptr: cute.Pointer,
        resid_out_ptr: cute.Pointer,
        y_pre_norm_ptr: cute.Pointer,
        tile_sq_ptr: cute.Pointer,
        stream_mean_ptr: cute.Pointer,
        head_hidden_ptr: cute.Pointer,
        ffn_post_t: cute.Tensor,
        ffn_comb_t: cute.Tensor,
        ffn_pre_out_t: cute.Tensor,
        token_scale_t: cute.Tensor,
        slot_table: cute.Pointer,
        region_bytes: Int64,
        shard_packs: Int64,
        bank_off_packs: Int64,
        ag_off_packs: Int64,
        tile_t: Int32,
        tid: Int32,
        rows: Int32,
        rank: Int32,
        *,
        store_y_pre: cutlass.Constexpr[bool] = False,
        stage_y_smem: cutlass.Constexpr[bool] = False,
        smem_base: Int32 = Int32(0),
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        """Zero-roundtrip fused Combine + PCIe Push + Recv + Post-FFN mHC in registers!

        When ``stage_y_smem=True`` (SmallM ``rows <= 8``, 4 warps), pushes BOTH
        row passes (``warp`` and ``warp + 4``) to peers BEFORE polling recv (1 PCIe RTT
        instead of 2 serial RTTs!) and stages both passes' ``y_pre`` into ``smem_base[0..4095]``.
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row_packs = Int64(self.hidden_size // 8)
        fc2_base = Int64(fc2_routes_ptr.toint())
        sh_base = Int64(shared_out_ptr.toint())
        ry0, ry1, ry2, ry3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)

        if const_expr(stage_y_smem and self.num_warps == 4):
            pack_in_row = tile_t * Int32(TILE_PACKS) + lane
            boff = Int64(pack_in_row) * Int64(16)
            r0 = warp
            r1 = warp + Int32(4)
            p0, p1, p2, p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            q0, q1, q2, q3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)

            # Pass A: Combine + Push BOTH r0 and r1 before waiting (1 PCIe RTT for M=5..8!).
            if r0 < rows:
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r0) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)
                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r0) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7
                p0 = pack_f32x2_to_bfloat2(a0, a1)
                p1 = pack_f32x2_to_bfloat2(a2, a3)
                p2 = pack_f32x2_to_bfloat2(a4, a5)
                p3 = pack_f32x2_to_bfloat2(a6, a7)
                if const_expr(self.world_size > 1):
                    pack_idx0 = Int64(r0) * row_packs + Int64(pack_in_row)
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            tile_t,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )

            if r1 < rows:
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r1) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)
                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r1) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7
                q0 = pack_f32x2_to_bfloat2(a0, a1)
                q1 = pack_f32x2_to_bfloat2(a2, a3)
                q2 = pack_f32x2_to_bfloat2(a4, a5)
                q3 = pack_f32x2_to_bfloat2(a6, a7)
                if const_expr(self.world_size > 1):
                    pack_idx1 = Int64(r1) * row_packs + Int64(pack_in_row)
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx1,
                            q0,
                            q1,
                            q2,
                            q3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx1,
                            tile_t,
                            q0,
                            q1,
                            q2,
                            q3,
                            rank,
                            self.world_size,
                        )

            # Pass B: Recv + Post-FFN mHC for r0 then r1, staging y_pre in SMEM[0..4095].
            if r0 < rows:
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r0,
                    tile_t,
                    lane,
                    p0,
                    p1,
                    p2,
                    p3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r0,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=False,
                )
                st_shared_v4_u32(smem_base + (tid << Int32(4)), ry0, ry1, ry2, ry3)

            if r1 < rows:
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r1,
                    tile_t,
                    lane,
                    q0,
                    q1,
                    q2,
                    q3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry1_0, ry1_1, ry1_2, ry1_3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r1,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=False,
                )
                st_shared_v4_u32(
                    smem_base + Int32(2048) + (tid << Int32(4)),
                    ry1_0,
                    ry1_1,
                    ry1_2,
                    ry1_3,
                )
            cute.arch.sync_threads()
        elif const_expr(stage_y_smem and self.num_warps == 8):
            # 1-pass 8-warp Combine + Push + Recv + Post-FFN mHC -> SMEM[0..4095] (rows <= 8, 1 RTT!).
            pack_in_row = tile_t * Int32(TILE_PACKS) + lane
            boff = Int64(pack_in_row) * Int64(16)
            r0 = warp
            if r0 < rows:
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r0) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)
                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r0) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7
                p0 = pack_f32x2_to_bfloat2(a0, a1)
                p1 = pack_f32x2_to_bfloat2(a2, a3)
                p2 = pack_f32x2_to_bfloat2(a4, a5)
                p3 = pack_f32x2_to_bfloat2(a6, a7)
                if const_expr(self.world_size > 1):
                    pack_idx0 = Int64(r0) * row_packs + Int64(pack_in_row)
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            tile_t,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r0,
                    tile_t,
                    lane,
                    p0,
                    p1,
                    p2,
                    p3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r0,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=False,
                )
                st_shared_v4_u32(smem_base + (tid << Int32(4)), ry0, ry1, ry2, ry3)
            cute.arch.sync_threads()
        else:
            r = warp
            while r < rows:
                pack_in_row = tile_t * Int32(TILE_PACKS) + lane
                boff = Int64(pack_in_row) * Int64(16)
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)

                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7

                p0 = pack_f32x2_to_bfloat2(a0, a1)
                p1 = pack_f32x2_to_bfloat2(a2, a3)
                p2 = pack_f32x2_to_bfloat2(a4, a5)
                p3 = pack_f32x2_to_bfloat2(a6, a7)
                pack_idx = Int64(r) * row_packs + Int64(pack_in_row)
                if const_expr(self.world_size > 1):
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx,
                            tile_t,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                # Keep p0..p3 directly in registers -> tile_ar_recv + mhc_post_update!
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r,
                    tile_t,
                    lane,
                    p0,
                    p1,
                    p2,
                    p3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=store_y_pre,
                )
                r += Int32(self.num_warps)
            cute.arch.sync_threads()
        return ry0, ry1, ry2, ry3

    @cute.jit
    def __call__(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _ap20: cute.Pointer,
        _ap21: cute.Pointer,
        _ap22: cute.Pointer,
        _ap23: cute.Pointer,
        _ap24: cute.Pointer,
        _ap25: cute.Pointer,
        _ap26: cute.Pointer,
        _ap27: cute.Pointer,
        _ap28: cute.Pointer,
        _ap29: cute.Pointer,
        _ap30: cute.Pointer,
        _ap31: cute.Pointer,
        _ap32: cute.Pointer,
        _ap33: cute.Pointer,
        _ap34: cute.Pointer,
        _ap35: cute.Pointer,
        _ap36: cute.Pointer,
        _ap37: cute.Pointer,
        _ap38: cute.Pointer,
        _ap39: cute.Pointer,
        _ap40: cute.Pointer,
        _ap41: cute.Pointer,
        _ap42: cute.Pointer,
        _ap43: cute.Pointer,
        _ap44: cute.Pointer,
        _ap45: cute.Pointer,
        _ap46: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        _as4: Int64,
        scratch_ptr: cute.Pointer,
        work_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        active_wo_groups: Int32,
        rank: Int32,
        slot_mode: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _ap20,
            _ap21,
            _ap22,
            _ap23,
            _ap24,
            _ap25,
            _ap26,
            _ap27,
            _ap28,
            _ap29,
            _ap30,
            _ap31,
            _ap32,
            _ap33,
            _ap34,
            _ap35,
            _ap36,
            _ap37,
            _ap38,
            _ap39,
            _ap40,
            _ap41,
            _ap42,
            _ap43,
            _ap44,
            _ap45,
            _ap46,
            _as0,
            _as1,
            _as2,
            _as3,
            _as4,
            scratch_ptr,
            work_ptr,
            routed_scaling_factor,
            rows,
            active_wo_groups,
            rank,
            slot_mode,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.target_ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _ap20: cute.Pointer,
        _ap21: cute.Pointer,
        _ap22: cute.Pointer,
        _ap23: cute.Pointer,
        _ap24: cute.Pointer,
        _ap25: cute.Pointer,
        _ap26: cute.Pointer,
        _ap27: cute.Pointer,
        _ap28: cute.Pointer,
        _ap29: cute.Pointer,
        _ap30: cute.Pointer,
        _ap31: cute.Pointer,
        _ap32: cute.Pointer,
        _ap33: cute.Pointer,
        _ap34: cute.Pointer,
        _ap35: cute.Pointer,
        _ap36: cute.Pointer,
        _ap37: cute.Pointer,
        _ap38: cute.Pointer,
        _ap39: cute.Pointer,
        _ap40: cute.Pointer,
        _ap41: cute.Pointer,
        _ap42: cute.Pointer,
        _ap43: cute.Pointer,
        _ap44: cute.Pointer,
        _ap45: cute.Pointer,
        _ap46: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        _as4: Int64,
        scratch_ptr: cute.Pointer,
        work_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        active_wo_groups: Int32,
        rank: Int32,
        slot_mode: Int32,
    ) -> None:
        args_ptr = (
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _ap20,
            _ap21,
            _ap22,
            _ap23,
            _ap24,
            _ap25,
            _ap26,
            _ap27,
            _ap28,
            _ap29,
            _ap30,
            _ap31,
            _ap32,
            _ap33,
            _ap34,
            _ap35,
            _ap36,
            _ap37,
            _ap38,
            _ap39,
            _ap40,
            _ap41,
            _ap42,
            _ap43,
            _ap44,
            _ap45,
            _ap46,
            _as0,
            _as1,
            _as2,
            _as3,
            _as4,
        )
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        fn_dt = BFloat16 if const_expr(self.fn_is_bf16) else Float32
        norm_dt = BFloat16 if const_expr(self.norm_is_bf16) else Float32
        bias_dt = BFloat16 if const_expr(self.bias_is_bf16) else Float32
        sfb_dt = Uint8 if const_expr(self.csf_inline) else Uint32

        # Single unioned shared memory buffer strictly <= smem_limit!
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class UnionStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(UnionStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_partials = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((2 * self.num_warps * 128,)),
        )
        smem_flag = cute.make_tensor(
            cute.make_ptr(
                Int32,
                smem_base + Int32(self.ctrl_offset),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((16,)),
        )

        # Lazy scratch & DeviceLayerArgs access (0 closures, 0 live ptrs across phases -> 0B lmem!).
        layout = self.scratch_layout()

        # Read local replay epoch, Lamport graph epoch, and dynamic valid row count once on tid==0
        # into SMEM control slots: smem_flag[0]=eff_rows, [8]=base_epoch, [9]=gen, [15]=grid_ctas.
        ar_delta = 1 if const_expr(self.ffn_only) else 2
        if tid == Int32(0):
            eff_rows_init = rows
            if const_expr(self.has_valid_tokens):
                nv_init = Int32(
                    _flat(load_arg_ptr(args_ptr, W4A8_ARG_NUM_VALID, Int32, 4), 8)[
                        Int64(0)
                    ]
                )
                if nv_init < Int32(1):
                    nv_init = Int32(1)
                if nv_init < eff_rows_init:
                    eff_rows_init = nv_init
            smem_flag[0] = eff_rows_init
            smem_flag[8] = ld_global_acquire_i32(
                (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off))
            )
            smem_flag[15] = Int32(gdim)
            gen_init = Uint32(0)
            if const_expr(self.world_size > 1):
                gen_init = tile_ar_read_epoch_only(
                    load_arg_ptr(args_ptr, W4A8_ARG_SIGNAL_PTRS, Int64, 8),
                    rank,
                    slot_mode,
                )
            smem_flag[9] = gen_init.to(Int32)
            # Entry-arrival barrier (128B isolated from epoch_word_off): ensures every CTA
            # has read epoch_word_off and the Lamport epoch before epilogue advances either.
            ent_cnt = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off) + Int64(128)
            )
            ent_sense = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off) + Int64(256)
            )
            prev_ent = _atomic_add_acq_rel_gpu_i32(ent_cnt, Int32(1))
            if prev_ent == Int32(gdim) - Int32(1):
                _st_relaxed_gpu_i32(ent_cnt, Int32(0))
                st_global_release_i32(ent_sense, smem_flag[8] + Int32(1))
        cute.arch.sync_threads()
        rows = smem_flag[0]

        # =====================================================================
        # PHASE 0 & PHASE 1 (Full Layer Only):
        #   Phase 0: invRoPE + WO-A || Background Stage B0 (attn.fn + Sinkhorn)
        #   Phase 1: WO-B (direct PCIe push!) || Tile Attn-AR + Post-Attn mHC + Pre-FFN Norm/MXFP8
        # =====================================================================
        if const_expr(not self.ffn_only):
            grid_ctas_p0 = smem_flag[15]
            wo_n_step = (
                32
                if (
                    self.use_midm_mxfp8_wo_a
                    or (not self.is_small_m)
                    or self.use_smallm_n32_wo_a
                )
                else 16
            )
            wo_n_blocks = self.local_groups * (self.rank_dim // wo_n_step)
            wo_total_tasks = wo_n_blocks * self.wo_a_split_k
            fn0_ctas_eff = self.fn_ctas if self.has_attn_fn else 0
            eff_wo_sk_p0 = Int32(self.wo_a_split_k)
            eff_woa_tasks = Int32(wo_total_tasks)
            if const_expr(self.use_midm_mxfp8_wo_a):
                active_wo_blocks = active_wo_groups * Int32(self.rank_dim // 32)
                eff_woa_tasks = active_wo_blocks * eff_wo_sk_p0
            elif const_expr((not self.is_small_m) or self.use_smallm_n32_wo_a):
                active_wo_blocks = active_wo_groups * Int32(self.rank_dim // 32)
                if const_expr(self.wo_a_split_k > 1):
                    if const_expr(self.is_small_m):
                        if (
                            active_wo_groups < Int32(self.local_groups)
                            and (
                                active_wo_blocks * Int32(8) + Int32(fn0_ctas_eff)
                                <= grid_ctas_p0
                            )
                            and (active_wo_blocks * Int32(8) <= Int32(512))
                        ):
                            eff_wo_sk_p0 = Int32(8)
                        elif (
                            active_wo_groups < Int32(self.local_groups)
                            and (
                                active_wo_blocks * Int32(7) + Int32(fn0_ctas_eff)
                                <= grid_ctas_p0
                            )
                            and (active_wo_blocks * Int32(7) <= Int32(448))
                        ):
                            eff_wo_sk_p0 = Int32(7)
                    else:
                        if (
                            active_wo_groups < Int32(self.local_groups)
                            and (
                                active_wo_blocks * Int32(5) + Int32(fn0_ctas_eff)
                                <= grid_ctas_p0
                            )
                            and (active_wo_blocks * Int32(5) <= Int32(320))
                        ):
                            eff_wo_sk_p0 = Int32(5)
                eff_woa_tasks = active_wo_blocks * eff_wo_sk_p0
            fn_prods_p0 = (
                (
                    cutlass.min(rows, Int32(self.fn_ctas))
                    if rows > Int32(1)
                    else Int32(1)
                )
                if const_expr(self.has_attn_fn)
                else Int32(0)
            )
            wo_b_blocks = (
                (self.hidden_size // 32)
                if self.use_midm_smem_x_wo_b
                else (self.hidden_size // 16)
            )
            wo_b_per_tile = (
                (TILE_COLS // 32) if self.use_midm_smem_x_wo_b else (TILE_COLS // 16)
            )
            inline_p1_recv = (
                (rows <= Int32(4))
                if const_expr(self.is_small_m)
                else cutlass.Boolean(False)
            )
            k_recv_p1 = Int32(1)
            if const_expr(self.is_small_m):
                if rows > Int32(8) and grid_ctas_p0 >= Int32(
                    wo_b_blocks + 4 * self.num_tiles
                ):
                    k_recv_p1 = Int32(4)
                elif rows > Int32(4) and grid_ctas_p0 >= Int32(
                    wo_b_blocks + 2 * self.num_tiles
                ):
                    k_recv_p1 = Int32(2)
            else:
                # 1-Wave MidM WO-B (160 CTAs for N=32): cap k_recv_p1 at 8 so
                # wo_b_blocks (160) + 20*8 (160) = 320 <= 336 keeps midm_ext_p1_recv=True
                # (100% WO-B <-> Attn-AR overlap + pipelined 2-pass push/recv for M=65..128!).
                if rows > Int32(48) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 8 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(8)
                elif rows > Int32(32) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 6 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(6)
                elif rows > Int32(16) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 4 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(4)
                elif rows > Int32(8) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 2 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(2)
                else:
                    k_recv_p1 = Int32(1)
            recv_total_p1 = Int32(self.num_tiles) * k_recv_p1
            p1_non_fn_need = (
                Int32(wo_b_blocks) + (Int32(0) if inline_p1_recv else recv_total_p1)
                if const_expr(self.is_small_m)
                else cutlass.max(Int32(wo_b_blocks), recv_total_p1)
            )
            overlap_attn_ar_p0 = (
                (grid_ctas_p0 >= Int32(wo_b_blocks))
                if const_expr(not self.is_small_m)
                else (grid_ctas_p0 >= Int32(wo_b_blocks + self.num_tiles))
            )
            decouple_attn_fn = (
                (grid_ctas_p0 >= eff_woa_tasks + Int32(self.fn_ctas))
                and (grid_ctas_p0 >= p1_non_fn_need + Int32(self.fn_ctas))
                if const_expr(self.has_attn_fn)
                else cutlass.Boolean(False)
            )
            split_p0 = decouple_attn_fn or (
                grid_ctas_p0 >= eff_woa_tasks + Int32(fn0_ctas_eff)
            )
            fn0_cta_base = (
                (grid_ctas_p0 - Int32(self.fn_ctas))
                if decouple_attn_fn
                else eff_woa_tasks
            )
            is_decoupled_fn0 = decouple_attn_fn and (cta >= fn0_cta_base)

            # Store P0->P1 scalar controls in smem_flag[4..7, 12..14] -> 0 live prologue regs (0B lmem!).
            p0_wo_prods_init = active_wo_groups * Int32(self.rank_dim // wo_n_step)
            p0_prods_init = p0_wo_prods_init + (
                Int32(0) if decouple_attn_fn else fn_prods_p0
            )
            use_wo_a_grp_sync = (
                split_p0
                and overlap_attn_ar_p0
                and (decouple_attn_fn or const_expr(not self.has_attn_fn))
                and const_expr(
                    (self.local_groups <= 8) and ((self.rank_dim % 128) == 0)
                )
            )
            if tid == Int32(0):
                smem_flag[4] = fn0_cta_base
                smem_flag[5] = p0_prods_init
                smem_flag[6] = (
                    Int32(2)
                    if use_wo_a_grp_sync
                    else (Int32(1) if split_p0 else Int32(0))
                )
                smem_flag[7] = fn_prods_p0
                smem_flag[12] = Int32(1) if is_decoupled_fn0 else Int32(0)
                smem_flag[13] = Int32(1) if decouple_attn_fn else Int32(0)
                smem_flag[14] = k_recv_p1
            cute.arch.sync_threads()

            if const_expr(self.use_midm_mxfp8_wo_a):
                if smem_flag[12] == Int32(0):
                    quant_ctas_p0 = (
                        smem_flag[4] if (smem_flag[13] == Int32(1)) else grid_ctas_p0
                    )
                    woa_xfp8_off = layout.fc2_routes_off
                    woa_xsf_off = woa_xfp8_off + align_up(
                        self.max_tokens * self.local_groups * self.group_width,
                        SCRATCH_ALIGN_BYTES,
                    )
                    if cta < quant_ctas_p0:
                        wo_a_inv_rope_quant_mxfp8_cta(
                            load_arg_ptr(args_ptr, W4A8_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, W4A8_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, W4A8_ARG_COS_SIN, Float32),
                            _sptr(work_ptr, Uint8, woa_xfp8_off),
                            _sptr(work_ptr, Uint8, woa_xsf_off),
                            cta,
                            quant_ctas_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, W4A8_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            group_width=self.group_width,
                            fuse_inv_rope=self.fuse_inv_rope,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                        )
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        10,
                        (smem_flag[8] + Int32(1)),
                        cta < quant_ctas_p0,
                        quant_ctas_p0,
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                    )

            is_p0_prod = cutlass.Boolean(False)
            do_wo_a = (smem_flag[12] == Int32(0)) and (
                (cta < eff_woa_tasks) or (smem_flag[6] == Int32(0))
            )
            if do_wo_a:
                t_wo = cta
                while t_wo < eff_woa_tasks:
                    if const_expr(self.is_small_m and self.use_smallm_n32_wo_a):
                        wo_a_smallm_n32_cta(
                            load_arg_ptr(args_ptr, W4A8_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, W4A8_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, W4A8_ARG_COS_SIN, Float32),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            t_wo // eff_wo_sk_p0,
                            t_wo % eff_wo_sk_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, W4A8_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            max_split_k=max(self.wo_a_split_k, 8),
                            fuse_inv_rope=self.fuse_inv_rope,
                            max_tokens=self.max_tokens,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                            flag_stride_bytes=128,
                            eff_split_k=eff_wo_sk_p0,
                            use_mxfp8_mma=self.use_mxfp8_wo_a,
                            emit_mxfp8_out=self.use_mxfp8_wo_b,
                        )
                    elif const_expr(self.is_small_m):
                        wo_a_tile_cta(
                            load_arg_ptr(args_ptr, W4A8_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, W4A8_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, W4A8_ARG_COS_SIN, Float32),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_partials,
                            smem_flag,
                            t_wo // Int32(self.wo_a_split_k),
                            t_wo % Int32(self.wo_a_split_k),
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, W4A8_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            split_k=self.wo_a_split_k,
                            num_warps=self.num_warps,
                            fuse_inv_rope=self.fuse_inv_rope,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                            mt_group=2,
                            flag_stride_bytes=128,
                        )
                    elif const_expr(self.use_midm_mxfp8_wo_a):
                        woa_xfp8_off_w = layout.fc2_routes_off
                        woa_xsf_off_w = woa_xfp8_off_w + align_up(
                            self.max_tokens * self.local_groups * self.group_width,
                            SCRATCH_ALIGN_BYTES,
                        )
                        wo_a_midm_mxfp8_cta(
                            _sptr(work_ptr, Uint8, woa_xfp8_off_w),
                            _sptr(work_ptr, Uint8, woa_xsf_off_w),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            t_wo // eff_wo_sk_p0,
                            t_wo % eff_wo_sk_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            split_k=self.wo_a_split_k,
                            max_tokens=self.max_tokens,
                            flag_stride_bytes=128,
                            eff_split_k=eff_wo_sk_p0,
                            emit_mxfp8_out=self.use_mxfp8_wo_b,
                        )
                    else:
                        wo_a_midm_smem_cta(
                            load_arg_ptr(args_ptr, W4A8_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, W4A8_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, W4A8_ARG_COS_SIN, Float32),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            t_wo // eff_wo_sk_p0,
                            t_wo % eff_wo_sk_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, W4A8_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            split_k=self.wo_a_split_k,
                            fuse_inv_rope=self.fuse_inv_rope,
                            max_tokens=self.max_tokens,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                            flag_stride_bytes=128,
                            eff_split_k=eff_wo_sk_p0,
                            use_mxfp8_mma=self.use_mxfp8_wo_a,
                            emit_mxfp8_out=self.use_mxfp8_wo_b,
                        )
                    if smem_flag[0] != Int32(0):
                        if smem_flag[6] == Int32(2):
                            if tid == Int32(0):
                                n_blk_pg = Int32(self.rank_dim // wo_n_step)
                                g_done = (t_wo // eff_wo_sk_p0) // n_blk_pg
                                gc_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_tree_off)
                                    + Int64(g_done) * Int64(128)
                                )
                                prev_g = _atomic_add_acq_rel_gpu_i32(gc_addr, Int32(1))
                                if prev_g == n_blk_pg - Int32(1):
                                    _st_relaxed_gpu_i32(gc_addr, Int32(0))
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.sync_tree_off + 8 * 128)
                                        + Int64(g_done) * Int64(128),
                                        smem_flag[8] + Int32(1),
                                    )
                        else:
                            is_p0_prod = cutlass.Boolean(True)
                    t_wo = (
                        eff_woa_tasks
                        if (smem_flag[6] != Int32(0))
                        else (t_wo + smem_flag[15])
                    )

            if const_expr(self.has_attn_fn):
                split_p0_f = smem_flag[6] != Int32(0)
                fn0_base_f = smem_flag[4]
                do_fn0 = (
                    (cta >= fn0_base_f and cta < fn0_base_f + Int32(self.fn_ctas))
                    if split_p0_f
                    else (cta < Int32(self.fn_ctas))
                )
                if do_fn0:
                    fi0 = (cta - fn0_base_f) if split_p0_f else cta
                    while fi0 < Int32(self.fn_ctas):
                        mhc_background_fn_sinkhorn_cta(
                            load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16),
                            load_arg_ptr(args_ptr, W4A8_ARG_ATTN_FN, fn_dt),
                            _flat(
                                load_arg_ptr(args_ptr, W4A8_ARG_ATTN_SCALE, Float32, 4),
                                16,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, W4A8_ARG_ATTN_BIAS, Float32, 4),
                                16,
                            ),
                            _flat(
                                _sptr(work_ptr, Float32, layout.fn0_partials_off), 28
                            ),
                            _sptr(work_ptr, Float32, layout.fn0_partials_off),
                            _sptr(scratch_ptr, Int32, layout.fn0_arrive_off),
                            _flat(_sptr(work_ptr, Float32, layout.attn_pre_off), 24),
                            _flat(_sptr(work_ptr, Float32, layout.attn_post_off), 24),
                            _flat(_sptr(work_ptr, Float32, layout.attn_comb_off), 24),
                            smem_partials,
                            smem_flag,
                            fi0,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            fn_ctas=self.fn_ctas,
                            num_warps=self.num_warps,
                            fn_is_bf16=self.fn_is_bf16,
                            rms_eps=self.rms_eps,
                            hc_eps=self.hc_eps,
                            sinkhorn_iters=self.sinkhorn_iters,
                            replay_tag=(
                                (smem_flag[8] + Int32(1)) if split_p0_f else Int32(0)
                            ),
                            stage_resid_smem=True,
                            parallel_sinkhorn_min_tokens=2,
                            do_fence=False,
                        )
                        if smem_flag[0] != Int32(0):
                            if smem_flag[13] != Int32(0):
                                if tid == Int32(0):
                                    fn_p0_r = smem_flag[7]
                                    if fn_p0_r == Int32(1):
                                        st_global_release_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.fn0_arrive_off + 12),
                                            (smem_flag[8] + Int32(1)),
                                        )
                                    else:
                                        prev_f0 = _atomic_add_acq_rel_gpu_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.fn0_arrive_off + 8),
                                            Int32(1),
                                        )
                                        if prev_f0 == fn_p0_r - Int32(1):
                                            _st_relaxed_gpu_i32(
                                                Int64(scratch_ptr.toint())
                                                + Int64(layout.fn0_arrive_off + 8),
                                                Int32(0),
                                            )
                                            st_global_release_i32(
                                                Int64(scratch_ptr.toint())
                                                + Int64(layout.fn0_arrive_off + 12),
                                                (smem_flag[8] + Int32(1)),
                                            )
                            else:
                                is_p0_prod = cutlass.Boolean(True)
                        fi0 = (
                            Int32(self.fn_ctas) if split_p0_f else (fi0 + smem_flag[15])
                        )

            if smem_flag[6] == Int32(1):
                if smem_flag[12] == Int32(0):
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        0,
                        (smem_flag[8] + Int32(1)),
                        is_p0_prod,
                        smem_flag[5],
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                    )
            elif smem_flag[6] == Int32(0):
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    0,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    smem_flag[15],
                    do_fence=False,
                    slot_stride_bytes=128,
                )

            # Phase 1: 320-CTA N16 WO-B || Tile Attn-AR + Post-Attn mHC + Pre-FFN Norm!
            grid_ctas = smem_flag[15]
            shard_p1 = load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS)
            region_b_p1 = load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS) * Int64(16)
            slot_table_attn, bank_off_attn = tile_ar_slot_and_bank_offset(
                load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                smem_flag[9].to(Uint32),
                load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                slot_mode,
                self.num_banks,
            )
            overlap_attn_ar = (
                (grid_ctas >= Int32(wo_b_blocks))
                if const_expr(not self.is_small_m)
                else (grid_ctas >= Int32(wo_b_blocks + self.num_tiles))
            )
            # SmallM M<=2 direct oneshot push overlaps PCIe with WO-B; M>=4 keeps 512B MPS bursts in do_recv_p1.
            wob_direct_push = self.is_small_m and (
                (self.transport == "oneshot" and self.max_tokens <= 2)
                or self.wob_direct_push_rsag
            )
            if overlap_attn_ar:
                do_recv_p1 = cutlass.Boolean(False)
                tile_t_p1 = Int32(0)
                sub_r_p1 = Int32(0)
                if smem_flag[12] == Int32(0):
                    k_recv_p1_l = smem_flag[14]
                    if const_expr(self.is_small_m):
                        if cta < Int32(wo_b_blocks):
                            wo_grp_s_base = (
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_tree_off + 8 * 128)
                                )
                                if (smem_flag[6] == Int32(2))
                                else Int64(0)
                            )
                            if const_expr(self.use_smallm_smem_wo_b):
                                wo_b_smallm_mxfp8_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_base,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                    use_mxfp8_mma=self.use_mxfp8_wo_b,
                                )
                            elif const_expr(self.use_mxfp8_wo_b):
                                wo_b_smallm_reg_mxfp8_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_partials,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                )
                            else:
                                wo_b_tile_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_partials,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    num_warps=self.num_warps,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    mt_group=2,
                                    push_pcie=wob_direct_push,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                )
                            t_id = cta >> Int32(4)
                            need_loc_wob_s = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((t_id % Int32(self.world_size)) == rank)
                            )
                            if inline_p1_recv or need_loc_wob_s:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64((Int32(self.num_tiles) + t_id) * Int32(128))
                                if tid == Int32(0):
                                    r_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(t_id) * Int64(128)
                                    prev_w = _atomic_add_acq_rel_gpu_i32(
                                        r_addr, Int32(1)
                                    )
                                    if prev_w == Int32(wo_b_per_tile - 1):
                                        _st_relaxed_gpu_i32(r_addr, Int32(0))
                                        if inline_p1_recv:
                                            smem_flag[0] = Int32(1)
                                        else:
                                            st_global_release_i32(
                                                s_addr, (smem_flag[8] + Int32(1))
                                            )
                                            smem_flag[0] = Int32(0)
                                    else:
                                        smem_flag[0] = Int32(0)
                                cute.arch.sync_threads()
                                if inline_p1_recv and smem_flag[0] != Int32(0):
                                    do_recv_p1 = cutlass.Boolean(True)
                                    tile_t_p1 = t_id
                                    sub_r_p1 = Int32(0)
                        elif (not inline_p1_recv) and (
                            cta
                            < Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            rel_r = cta - Int32(wo_b_blocks)
                            tile_t_p1 = rel_r % Int32(self.num_tiles)
                            sub_r_p1 = rel_r // Int32(self.num_tiles)
                            need_wait_s = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((tile_t_p1 % Int32(self.world_size)) == rank)
                            )
                            if need_wait_s:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(s_addr, (smem_flag[8] + Int32(1)))
                                cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)
                    else:
                        # MidM 1-Wave 320-CTA WO-B: overlap Attn-AR on idle CTAs [320..320+20*k_recv_p1)
                        # whenever they fit without colliding with decoupled attn.fn (e.g. M <= 16 on 376 CTAs!).
                        cta_p1_lim = (
                            smem_flag[4] if (smem_flag[13] != Int32(0)) else grid_ctas
                        )
                        midm_ext_p1_recv = (
                            Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                            <= cta_p1_lim
                        )
                        if cta < Int32(wo_b_blocks):
                            m_tiles_wob = (rows + Int32(7)) >> Int32(3)
                            wo_grp_s_base = (
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_tree_off + 8 * 128)
                                )
                                if (smem_flag[6] == Int32(2))
                                else Int64(0)
                            )
                            if const_expr(self.use_midm_smem_x_wo_b):
                                wo_b_midm_smem_x_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_base,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                )
                            else:
                                wo_b_midm_smem_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_base,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                    use_mxfp8_mma=self.use_mxfp8_wo_b,
                                )
                            t_id = (
                                (cta >> Int32(3))
                                if const_expr(self.use_midm_smem_x_wo_b)
                                else (cta >> Int32(4))
                            )
                            need_loc_wob_m = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((t_id % Int32(self.world_size)) == rank)
                            )
                            if need_loc_wob_m:
                                if tid == Int32(0):
                                    r_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(t_id) * Int64(128)
                                    s_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(
                                        (Int32(self.num_tiles) + t_id) * Int32(128)
                                    )
                                    prev_w = _atomic_add_acq_rel_gpu_i32(
                                        r_addr, Int32(1)
                                    )
                                    if prev_w == Int32(wo_b_per_tile - 1):
                                        _st_relaxed_gpu_i32(r_addr, Int32(0))
                                        st_global_release_i32(
                                            s_addr, (smem_flag[8] + Int32(1))
                                        )
                                cute.arch.sync_threads()
                            if (not midm_ext_p1_recv) and (
                                cta < Int32(self.num_tiles) * k_recv_p1_l
                            ):
                                tile_t_p1 = cta // k_recv_p1_l
                                sub_r_p1 = cta % k_recv_p1_l
                                need_wait_m = (
                                    True
                                    if const_expr(
                                        (not wob_direct_push)
                                        or (self.world_size == 1)
                                        or (self.transport == "oneshot")
                                    )
                                    else ((tile_t_p1 % Int32(self.world_size)) == rank)
                                )
                                if need_wait_m:
                                    s_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(
                                        (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                    )
                                    if tid == Int32(0):
                                        _spin_wait_eq_i32(
                                            s_addr, (smem_flag[8] + Int32(1))
                                        )
                                    cute.arch.sync_threads()
                                do_recv_p1 = cutlass.Boolean(True)
                        elif (not midm_ext_p1_recv) and (
                            cta < Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            tile_t_p1 = cta // k_recv_p1_l
                            sub_r_p1 = cta % k_recv_p1_l
                            need_wait_m = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((tile_t_p1 % Int32(self.world_size)) == rank)
                            )
                            if need_wait_m:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(s_addr, (smem_flag[8] + Int32(1)))
                                cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)
                        elif midm_ext_p1_recv and (
                            cta
                            < Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            rel_r = cta - Int32(wo_b_blocks)
                            tile_t_p1 = rel_r % Int32(self.num_tiles)
                            sub_r_p1 = rel_r // Int32(self.num_tiles)
                            need_wait_m = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((tile_t_p1 % Int32(self.world_size)) == rank)
                            )
                            if need_wait_m:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(s_addr, (smem_flag[8] + Int32(1)))
                                cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)

                if do_recv_p1:
                    ag_off_p1 = load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS)
                    attn_pre_t = _flat(
                        _sptr(work_ptr, Float32, layout.attn_pre_off)
                        if const_expr(self.has_attn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_ATTN_PRE_IN, Float32, 4),
                        24,
                    )
                    attn_post_t = _flat(
                        _sptr(work_ptr, Float32, layout.attn_post_off)
                        if const_expr(self.has_attn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_ATTN_POST_IN, Float32, 4),
                        24,
                    )
                    attn_comb_t = _flat(
                        _sptr(work_ptr, Float32, layout.attn_comb_off)
                        if const_expr(self.has_attn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_ATTN_COMB_IN, Float32, 4),
                        24,
                    )
                    k_recv_p1_r = smem_flag[14]
                    recv_total_p1_r = Int32(self.num_tiles) * k_recv_p1_r
                    row_packs = Int64(self.hidden_size // 8)
                    wo_loc_base = Int64(work_ptr.toint()) + Int64(layout.wo_local_off)
                    r_stride = k_recv_p1_r * Int32(self.num_warps)
                    need_loc_p1 = (
                        True
                        if const_expr(
                            (not wob_direct_push)
                            or (self.world_size == 1)
                            or (self.transport == "oneshot")
                        )
                        else ((tile_t_p1 % Int32(self.world_size)) == rank)
                    )
                    # Start Attn-AR IMMEDIATELY without waiting for attn.fn (100% overlap of Sinkhorn + PCIe AR!).
                    # Stage up to 2 row passes in SMEM (2x2048B SmallM, 2x4096B MidM) -> ZERO y_pre_norm HBM roundtrip for ALL M <= 128!
                    n_r_iters = (rows + r_stride - Int32(1)) // r_stride
                    smem_row_bytes = (
                        Int32(2048) if const_expr(self.is_small_m) else Int32(4096)
                    )
                    keep_p1_y_smem = n_r_iters <= Int32(2)
                    # Pipeline all P2P RS/oneshot pushes before recv when n_r_iters > 1 (1 PCIe RTT instead of 2!).
                    pipe_p1_push = (n_r_iters > Int32(1)) and need_loc_p1
                    if const_expr((not wob_direct_push) and self.world_size > 1):
                        if pipe_p1_push:
                            r_it_p = Int32(0)
                            while r_it_p < n_r_iters:
                                r_p = (
                                    r_it_p * r_stride
                                    + sub_r_p1 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_p < rows:
                                    pidx_p = Int64(r_p) * row_packs + Int64(
                                        tile_t_p1 * Int32(TILE_PACKS) + lane
                                    )
                                    ps0, ps1, ps2, ps3 = ld_global_v4_u32(
                                        wo_loc_base + pidx_p * Int64(16)
                                    )
                                    if const_expr(self.transport == "oneshot"):
                                        tile_ar_push_pack_oneshot(
                                            slot_table_attn,
                                            region_b_p1,
                                            shard_p1,
                                            bank_off_attn,
                                            pidx_p,
                                            ps0,
                                            ps1,
                                            ps2,
                                            ps3,
                                            rank,
                                            self.world_size,
                                        )
                                    else:
                                        tile_ar_push_pack_rs(
                                            slot_table_attn,
                                            region_b_p1,
                                            shard_p1,
                                            bank_off_attn,
                                            pidx_p,
                                            tile_t_p1,
                                            ps0,
                                            ps1,
                                            ps2,
                                            ps3,
                                            rank,
                                            self.world_size,
                                        )
                                r_it_p += Int32(1)
                    r_it = Int32(0)
                    while r_it < n_r_iters:
                        r = r_it * r_stride + sub_r_p1 * Int32(self.num_warps) + warp
                        x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if r < rows:
                            s0, s1, s2, s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if need_loc_p1:
                                pidx = Int64(r) * row_packs + Int64(
                                    tile_t_p1 * Int32(TILE_PACKS) + lane
                                )
                                if const_expr(
                                    (not wob_direct_push) and self.world_size > 1
                                ):
                                    if not pipe_p1_push:
                                        s0, s1, s2, s3 = ld_global_v4_u32(
                                            wo_loc_base + pidx * Int64(16)
                                        )
                                        if const_expr(self.transport == "oneshot"):
                                            tile_ar_push_pack_oneshot(
                                                slot_table_attn,
                                                region_b_p1,
                                                shard_p1,
                                                bank_off_attn,
                                                pidx,
                                                s0,
                                                s1,
                                                s2,
                                                s3,
                                                rank,
                                                self.world_size,
                                            )
                                        else:
                                            tile_ar_push_pack_rs(
                                                slot_table_attn,
                                                region_b_p1,
                                                shard_p1,
                                                bank_off_attn,
                                                pidx,
                                                tile_t_p1,
                                                s0,
                                                s1,
                                                s2,
                                                s3,
                                                rank,
                                                self.world_size,
                                            )
                                    elif (const_expr(self.transport == "oneshot")) or (
                                        (tile_t_p1 % Int32(self.world_size)) == rank
                                    ):
                                        s0, s1, s2, s3 = ld_global_v4_u32(
                                            wo_loc_base + pidx * Int64(16)
                                        )
                                else:
                                    s0, s1, s2, s3 = ld_global_v4_u32(
                                        wo_loc_base + pidx * Int64(16)
                                    )
                            x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                slot_table_attn,
                                region_b_p1,
                                shard_p1,
                                bank_off_attn,
                                ag_off_p1,
                                r,
                                tile_t_p1,
                                lane,
                                s0,
                                s1,
                                s2,
                                s3,
                                num_tiles=self.num_tiles,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.transport,
                                wire_mode=self.wire_mode,
                            )
                        if smem_flag[13] != Int32(0):
                            if r_it == Int32(0):
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn0_arrive_off + 12),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                cute.arch.sync_threads()
                        if r < rows:
                            if keep_p1_y_smem:
                                p1_y0, p1_y1, p1_y2, p1_y3 = (
                                    mhc_post_update_contract_tile_warp(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_RESID_IN, BFloat16
                                        ),
                                        _sptr(work_ptr, BFloat16, layout.resid_mid_off),
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16
                                        ),
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16
                                        ),
                                        attn_post_t,
                                        attn_comb_t,
                                        attn_pre_t,
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr,
                                                W4A8_ARG_TOKEN_SCALE,
                                                Float32,
                                                4,
                                            ),
                                            20,
                                        ),
                                        r,
                                        tile_t_p1,
                                        lane,
                                        x0,
                                        x1,
                                        x2,
                                        x3,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                                        write_stream_mean=False,
                                        has_token_scale=self.has_token_scale,
                                        store_y_pre=False,
                                    )
                                )
                                st_shared_v4_u32(
                                    smem_base
                                    + r_it * smem_row_bytes
                                    + (tid << Int32(4)),
                                    p1_y0,
                                    p1_y1,
                                    p1_y2,
                                    p1_y3,
                                )
                            else:
                                mhc_post_update_contract_tile_warp(
                                    load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16),
                                    _sptr(work_ptr, BFloat16, layout.resid_mid_off),
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16
                                    ),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16
                                    ),
                                    attn_post_t,
                                    attn_comb_t,
                                    attn_pre_t,
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                        ),
                                        20,
                                    ),
                                    r,
                                    tile_t_p1,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                                    write_stream_mean=False,
                                    has_token_scale=self.has_token_scale,
                                    store_y_pre=True,
                                )
                        r_it += Int32(1)
                    if const_expr(self.is_small_m):
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            sq_cnt_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.wo_tile_ready_off + 2 * self.num_tiles * 128
                            )
                            sq_sense_addr = sq_cnt_addr + Int64(128)
                            prev_sq = _atomic_add_acq_rel_gpu_i32(sq_cnt_addr, Int32(1))
                            if prev_sq == recv_total_p1_r - Int32(1):
                                _st_relaxed_gpu_i32(sq_cnt_addr, Int32(0))
                                st_global_release_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                            else:
                                _spin_wait_eq_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                        cute.arch.sync_threads()
                        if keep_p1_y_smem:
                            r_it_n = Int32(0)
                            while r_it_n < n_r_iters:
                                r_reg = (
                                    r_it_n * r_stride
                                    + sub_r_p1 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_reg < rows:
                                    p1_ry0, p1_ry1, p1_ry2, p1_ry3 = ld_shared_v4_u32(
                                        smem_base
                                        + r_it_n * Int32(2048)
                                        + (tid << Int32(4))
                                    )
                                    rmsnorm_mxfp8_tile_warp(
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_FFN_NORM_W, norm_dt
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_ffn_norm_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint32, layout.y_ffn_fp8_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8
                                            ),
                                            32,
                                        ),
                                        r_reg,
                                        tile_t_p1,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_mxfp8=True,
                                        emit_scale_rows=True,
                                        emit_scale_mma=False,
                                        use_reg_y=True,
                                        reg_y0=p1_ry0,
                                        reg_y1=p1_ry1,
                                        reg_y2=p1_ry2,
                                        reg_y3=p1_ry3,
                                    )
                                r_it_n += Int32(1)
                        else:
                            r_n = sub_r_p1 * Int32(self.num_warps) + warp
                            while r_n < rows:
                                rmsnorm_mxfp8_tile_warp(
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_FFN_NORM_W, norm_dt
                                    ),
                                    _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8
                                        ),
                                        32,
                                    ),
                                    r_n,
                                    tile_t_p1,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_mxfp8=True,
                                    emit_scale_rows=True,
                                    emit_scale_mma=False,
                                )
                                r_n += r_stride
                        if sub_r_p1 == Int32(0) and tid == Int32(0):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.mlp_tile_pushed_off)
                                + Int64(tile_t_p1) * Int64(128),
                                Int32(0),
                            )
                if const_expr(self.is_small_m):
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        2,
                        (smem_flag[8] + Int32(1)),
                        do_recv_p1,
                        Int32(self.num_tiles) * smem_flag[14],
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                        reset_addr0=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        reset_addr1=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                        reset_addr2=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                    )
                else:
                    # MidM: fuse Pre-FFN Norm directly into do_recv_p1 CTAs (ZERO y_pre_norm HBM for M<=64!)
                    if do_recv_p1:
                        k_recv_p1_m = smem_flag[14]
                        recv_total_p1_m = Int32(self.num_tiles) * k_recv_p1_m
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            sq_cnt_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.wo_tile_ready_off + 2 * self.num_tiles * 128
                            )
                            sq_sense_addr = sq_cnt_addr + Int64(128)
                            prev_sq = _atomic_add_acq_rel_gpu_i32(sq_cnt_addr, Int32(1))
                            if prev_sq == recv_total_p1_m - Int32(1):
                                _st_relaxed_gpu_i32(sq_cnt_addr, Int32(0))
                                st_global_release_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                            else:
                                _spin_wait_eq_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                        cute.arch.sync_threads()
                        r_stride_m = k_recv_p1_m * Int32(self.num_warps)
                        n_r_iters_m = (rows + r_stride_m - Int32(1)) // r_stride_m
                        if n_r_iters_m <= Int32(2):
                            r_it_m = Int32(0)
                            while r_it_m < n_r_iters_m:
                                r_reg_m = (
                                    r_it_m * r_stride_m
                                    + sub_r_p1 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_reg_m < rows:
                                    p1_ry0, p1_ry1, p1_ry2, p1_ry3 = ld_shared_v4_u32(
                                        smem_base
                                        + r_it_m * Int32(4096)
                                        + (tid << Int32(4))
                                    )
                                    rmsnorm_mxfp8_tile_warp(
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_FFN_NORM_W, norm_dt
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_ffn_norm_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint32, layout.y_ffn_fp8_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8
                                            ),
                                            32,
                                        ),
                                        r_reg_m,
                                        tile_t_p1,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_mxfp8=True,
                                        emit_scale_rows=True,
                                        emit_scale_mma=False,
                                        use_reg_y=True,
                                        reg_y0=p1_ry0,
                                        reg_y1=p1_ry1,
                                        reg_y2=p1_ry2,
                                        reg_y3=p1_ry3,
                                    )
                                r_it_m += Int32(1)
                        else:
                            r_n = sub_r_p1 * Int32(self.num_warps) + warp
                            while r_n < rows:
                                rmsnorm_mxfp8_tile_warp(
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_FFN_NORM_W, norm_dt
                                    ),
                                    _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8
                                        ),
                                        32,
                                    ),
                                    r_n,
                                    tile_t_p1,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_mxfp8=True,
                                    emit_scale_rows=True,
                                    emit_scale_mma=False,
                                )
                                r_n += r_stride_m
                        if sub_r_p1 == Int32(0) and tid == Int32(0):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.mlp_tile_pushed_off)
                                + Int64(tile_t_p1) * Int64(128),
                                Int32(0),
                            )
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        2,
                        (smem_flag[8] + Int32(1)),
                        do_recv_p1,
                        Int32(self.num_tiles) * smem_flag[14],
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                        reset_addr0=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        reset_addr1=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                        reset_addr2=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                    )
            else:
                # Non-overlapping Green-Context fallback (still 100% deadlock-free).
                nb = cta
                while nb < Int32(wo_b_blocks):
                    if const_expr(self.is_small_m and self.use_smallm_smem_wo_b):
                        wo_b_smallm_mxfp8_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_base,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                            use_mxfp8_mma=self.use_mxfp8_wo_b,
                        )
                    elif const_expr(self.is_small_m and self.use_mxfp8_wo_b):
                        wo_b_smallm_reg_mxfp8_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_partials,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                        )
                    elif const_expr(self.is_small_m):
                        wo_b_tile_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_partials,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            num_warps=self.num_warps,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            mt_group=2,
                            push_pcie=True,
                        )
                    elif const_expr(self.use_midm_smem_x_wo_b):
                        wo_b_midm_smem_x_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_base,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                        )
                    else:
                        wo_b_midm_smem_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_base,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                            use_mxfp8_mma=self.use_mxfp8_wo_b,
                        )
                    nb += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    6,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                ag_off_p1 = load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS)
                attn_pre_t = _flat(
                    _sptr(work_ptr, Float32, layout.attn_pre_off)
                    if const_expr(self.has_attn_fn)
                    else load_arg_ptr(args_ptr, W4A8_ARG_ATTN_PRE_IN, Float32, 4),
                    24,
                )
                attn_post_t = _flat(
                    _sptr(work_ptr, Float32, layout.attn_post_off)
                    if const_expr(self.has_attn_fn)
                    else load_arg_ptr(args_ptr, W4A8_ARG_ATTN_POST_IN, Float32, 4),
                    24,
                )
                attn_comb_t = _flat(
                    _sptr(work_ptr, Float32, layout.attn_comb_off)
                    if const_expr(self.has_attn_fn)
                    else load_arg_ptr(args_ptr, W4A8_ARG_ATTN_COMB_IN, Float32, 4),
                    24,
                )
                row_packs = Int64(self.hidden_size // 8)
                wo_loc_base = Int64(work_ptr.toint()) + Int64(layout.wo_local_off)
                tile_t = cta
                while tile_t < Int32(self.num_tiles):
                    need_loc_fb = (
                        True
                        if const_expr(
                            (self.world_size == 1) or (self.transport == "oneshot")
                        )
                        else ((tile_t % Int32(self.world_size)) == rank)
                    )
                    r = warp
                    while r < rows:
                        s0, s1, s2, s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if need_loc_fb:
                            pidx = Int64(r) * row_packs + Int64(
                                tile_t * Int32(TILE_PACKS) + lane
                            )
                            s0, s1, s2, s3 = ld_global_v4_u32(
                                wo_loc_base + pidx * Int64(16)
                            )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            ag_off_p1,
                            r,
                            tile_t,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            wire_mode=self.wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.resid_mid_off),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                            attn_post_t,
                            attn_comb_t,
                            attn_pre_t,
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                ),
                                20,
                            ),
                            r,
                            tile_t,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                            write_stream_mean=False,
                            has_token_scale=self.has_token_scale,
                        )
                        r += Int32(self.num_warps)
                    tile_t += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    1,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                total_norm_tasks = rows * Int32(self.num_tiles)
                nt_idx = cta * Int32(self.num_warps) + warp
                nt_step = grid_ctas * Int32(self.num_warps)
                while nt_idx < total_norm_tasks:
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_FFN_NORM_W, norm_dt),
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                        _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8), 32
                        ),
                        nt_idx // Int32(self.num_tiles),
                        nt_idx % Int32(self.num_tiles),
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=True,
                        emit_scale_rows=True,
                        emit_scale_mma=False,
                    )
                    nt_idx += nt_step
                if cta == Int32(0):
                    if tid == Int32(0):
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                            Int32(0),
                        )
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                            Int32(0),
                        )
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                            Int32(0),
                        )
                    t_rst0 = tid
                    while t_rst0 < Int32(self.num_tiles):
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.mlp_tile_pushed_off)
                            + Int64(t_rst0) * Int64(128),
                            Int32(0),
                        )
                        t_rst0 += Int32(self.num_warps * 32)
                fence_acq_rel_gpu()
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    2,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    do_fence=False,
                    slot_stride_bytes=128,
                )
        else:
            # FFN-only mode: quantize attn_out_ptr [M, H] BF16 -> y_ffn_fp8 + y_ffn_sf in L2.
            grid_ctas = smem_flag[15]
            total_q_tiles = rows * Int32(self.num_tiles)
            qt = cta * Int32(self.num_warps) + warp
            qt_step = grid_ctas * Int32(self.num_warps)
            src_base = Int64(
                load_arg_ptr(args_ptr, W4A8_ARG_ATTN_OUT, BFloat16).toint()
            )
            y_norm_base = Int64(work_ptr.toint()) + Int64(layout.y_ffn_norm_off)
            y_fp8_u32_f = _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32)
            y_sf_u8_f = _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32)
            while qt < total_q_tiles:
                r_q = qt // Int32(self.num_tiles)
                t_q = qt % Int32(self.num_tiles)
                pack = t_q * Int32(TILE_PACKS) + lane
                boff = Int64(r_q) * Int64(self.hidden_size * 2) + Int64(pack) * Int64(
                    16
                )
                w0, w1, w2, w3 = ld_global_v4_u32(src_base + boff)
                st_global_v4_u32(y_norm_base + boff, w0, w1, w2, w3)
                vals_f = cute.make_rmem_tensor((8,), Float32)
                ws = (w0, w1, w2, w3)
                max_abs = Float32(0.0)
                for wd in cutlass.range_constexpr(4):
                    lo, hi = unpack_bf16x2(ws[wd])
                    vals_f[wd * 2] = lo
                    vals_f[wd * 2 + 1] = hi
                    max_abs = fmax_f32(max_abs, fabs_f32(lo))
                    max_abs = fmax_f32(max_abs, fabs_f32(hi))
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                )
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                )
                _, sc_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
                if max_abs == Float32(0.0):
                    sc_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(sc_byte)
                word_base = Int64(r_q) * Int64(self.hidden_size // 4) + Int64(
                    pack * Int32(2)
                )
                y_fp8_u32_f[word_base] = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                y_fp8_u32_f[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                if (lane & Int32(3)) == Int32(0):
                    y_sf_u8_f[
                        Int64(r_q) * Int64(self.hidden_size // 32)
                        + Int64(pack >> Int32(2))
                    ] = sc_byte.to(Uint8)
                qt += qt_step
            if cta == Int32(0):
                if tid == Int32(0):
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        Int32(0),
                    )
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                        Int32(0),
                    )
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                        Int32(0),
                    )
                t_rst1 = tid
                while t_rst1 < Int32(self.num_tiles):
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.mlp_tile_pushed_off)
                        + Int64(t_rst1) * Int64(128),
                        Int32(0),
                    )
                    t_rst1 += Int32(self.num_warps * 32)
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                2,
                (smem_flag[8] + Int32(1)),
                tid,
                grid_ctas,
                slot_stride_bytes=128,
            )

        # =====================================================================
        # PHASE 2 (Hybrid Optimal Schedule — Proven on GB202 SM120 Silicon!):
        #   - M <= 4 (SmallM): Router (256-CTA sk=2 Draft M=1; 384-CTA DS4.1 M=1..4 w/ inline
        #     multi-row pre_key!) || ShFC1 (top of grid, sh_sk=3/4) || ffn.fn (NEVER blocks FC1!)
        #   - M >= 8 (SmallM M=8,16 & MidM M=32,64): 100% Uncontended Router (480 SmallM /
        #     240 MidM) + parallel 4/8-warp Top-K + LPT! (ShFC1 [sh_sk=1, 0 split-K!] & ffn.fn
        #     run at front of P3 where they finish in first 10-20% of Routed FC1!)
        # =====================================================================
        grid_ctas = smem_flag[15]
        r_n_blocks_16 = (self.experts + 15) // 16
        r_n_blocks = r_n_blocks_16
        r_done_slot = r_n_blocks_16 + 1
        r_done_stride = 128 if self.use_midm_smem_x_router else 4
        router_ctas = r_n_blocks * self.router_split_k
        sh_n_blocks = (
            (self.shared_inter // self.sh_n_step) if self.has_shared_expert else 0
        )
        fn1_ctas_eff = self.fn_ctas if self.run_ffn_fn else 0
        runs_lpt_p2 = (
            cutlass.Boolean(False)
            if const_expr(self.use_register_dispatch)
            else ((rows > Int32(8)) or (rows * Int32(self.top_k) > Int32(64)))
        )
        use_reg_rt_p2 = (
            cutlass.Boolean(True)
            if const_expr(self.use_register_dispatch)
            else ((rows <= Int32(8)) and ((rows * Int32(self.top_k)) <= Int32(64)))
        )
        reg_eid_smem_p2 = smem_base + Int32(self.ctrl_offset + 320)
        reg_mask_smem_p2 = smem_base + Int32(self.ctrl_offset + 576)
        reg_mask_hi_smem_p2 = smem_base + Int32(self.ctrl_offset + 832)
        can_4warp_tk = (
            self.is_small_m
            and (self.num_warps == 4)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 128 == 0)
            and (4 * self.top_k <= 32)
        )
        can_6warp_multi_tk = (
            (not self.is_small_m)
            and (self.num_warps >= 6)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 192 == 0)
            and (6 * self.top_k <= 64)
        )
        can_4warp_multi_tk = (
            (self.num_warps >= 4)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 128 == 0)
            and (4 * self.top_k <= 32)
        )
        use_multiwarp_tk = can_6warp_multi_tk or can_4warp_multi_tk
        tk_warps_per_row = 6 if can_6warp_multi_tk else 4
        can_midm_fast_router = (
            (not self.is_small_m)
            and (not self.use_midm_smem_x_router)
            and (self.num_warps == 8)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 32 == 0)
            and (self.router_split_k > 1)
            and (self.top_k <= 8)
        )
        can_fast_router = (
            self.is_small_m
            and (self.num_warps == 4)
            and (self.hidden_size % 1024 == 0)
            and (self.experts >= 32)
        )
        can_fast_router_epc2 = (
            can_fast_router and (self.experts >= 256) and (self.experts % 2 == 0)
        )
        can_fast_router_sk2 = (
            can_fast_router
            and (self.experts < 256)
            and ((self.hidden_size // 16) % 2 == 0)
        )
        min_sh_ctas = (
            Int32(sh_n_blocks) if const_expr(self.has_shared_expert) else Int32(0)
        )
        use_fast_router_epc2 = (
            (rows == Int32(1))
            and (
                grid_ctas
                >= Int32(self.experts // 2) + min_sh_ctas + Int32(fn1_ctas_eff)
            )
            if const_expr(can_fast_router_epc2)
            else cutlass.Boolean(False)
        )
        use_fast_router_sk2 = (
            (not use_fast_router_epc2)
            and (rows == Int32(1))
            and (grid_ctas >= Int32(self.experts * 2))
            if const_expr(can_fast_router_sk2)
            else cutlass.Boolean(False)
        )
        use_fast_router_sk1 = (
            (not use_fast_router_epc2)
            and (not use_fast_router_sk2)
            and (rows == Int32(1))
            and (grid_ctas >= Int32(self.experts))
            if const_expr(can_fast_router)
            else cutlass.Boolean(False)
        )
        use_fast_router = (
            use_fast_router_epc2 or use_fast_router_sk2 or use_fast_router_sk1
        )
        eff_r_ctas = (
            Int32(self.experts // 2)
            if use_fast_router_epc2
            else (
                Int32(self.experts * 2)
                if use_fast_router_sk2
                else (
                    Int32(self.experts) if use_fast_router_sk1 else Int32(router_ctas)
                )
            )
        )
        # Hybrid P2:
        # - M == 1 (SmallM): ShFC1 inline (full sk=4, ZERO ShDown stall in P4!) + fn1 after r_done.
        # - M >= 2 (SmallM, has_shared_expert): TC Router + immediate ShFC1 + fn1 (full 564 CTAs for P3!).
        # - M >= 2 (SmallM, Draft / no shared expert): uncontended Router -> fn1 wakes after r_done!
        p2_runs_sh_inline = (
            (rows == Int32(1)) and (grid_ctas >= eff_r_ctas + min_sh_ctas)
            if const_expr(self.is_small_m and self.has_shared_expert)
            else cutlass.Boolean(False)
        )
        fn1_ctas_p2 = Int32(fn1_ctas_eff)
        use_par_pk_p2 = (
            can_4warp_tk and (self.router_split_k > 1) and (self.experts % 16 == 0)
        )
        # Inline Zero-Wakeup Half-Warp Compressed Top-K (1-5 u64 regs/lane, 0 spills, 0 bar.sync, 0 ext wakeup!).
        tk_cta_cap = (
            cutlass.max(
                Int32(router_ctas),
                cutlass.min(rows, grid_ctas - fn1_ctas_p2 - min_sh_ctas),
            )
            if (
                const_expr(use_multiwarp_tk)
                and (grid_ctas >= fn1_ctas_p2 + min_sh_ctas + Int32(1))
            )
            else Int32(router_ctas)
        )
        n_tk_ctas = (
            cutlass.min(rows, tk_cta_cap)
            if const_expr(use_multiwarp_tk)
            else cutlass.min(
                (rows + Int32(self.num_warps - 1)) // Int32(self.num_warps),
                Int32(router_ctas),
            )
        )
        r_tk_lim = cutlass.max(eff_r_ctas, n_tk_ctas)
        min_p2_keep = (
            r_tk_lim
            if (use_fast_router or const_expr(not self.is_small_m))
            else n_tk_ctas
        )
        avail_after_r = grid_ctas - min_p2_keep - fn1_ctas_p2
        p2_fn1_only_after_r = (
            (not use_fast_router_epc2)
            and p2_runs_sh_inline
            and const_expr(self.run_ffn_fn)
            and (
                grid_ctas >= eff_r_ctas + fn1_ctas_p2
                or (
                    grid_ctas >= fn1_ctas_p2 + n_tk_ctas
                    and (not use_fast_router or (grid_ctas - fn1_ctas_p2 >= eff_r_ctas))
                )
            )
        )
        p2_after_r = (
            (not p2_runs_sh_inline)
            and (grid_ctas >= r_tk_lim)
            and (avail_after_r >= min_sh_ctas)
            and const_expr(self.has_shared_expert or self.run_ffn_fn)
        )
        p2_did_sh_flag = p2_runs_sh_inline or p2_after_r
        p2_did_fn1_flag = (
            p2_fn1_only_after_r
            or p2_after_r
            or (
                use_fast_router_epc2
                and p2_runs_sh_inline
                and const_expr(self.run_ffn_fn)
            )
        )
        eff_sh_sk_p2 = Int32(1)
        if const_expr(self.has_shared_expert):
            if p2_runs_sh_inline:
                rem_sh_p2 = (
                    grid_ctas
                    - eff_r_ctas
                    - (fn1_ctas_p2 if use_fast_router_epc2 else Int32(0))
                )
                if rem_sh_p2 >= Int32(sh_n_blocks):
                    eff_sh_sk_p2 = cutlass.min(
                        Int32(self.sh_fc1_split_k), rem_sh_p2 // Int32(sh_n_blocks)
                    )
            elif p2_after_r:
                if avail_after_r >= Int32(sh_n_blocks):
                    sh_cap_ar = (
                        Int32(2)
                        if const_expr(not self.is_small_m)
                        else Int32(self.sh_fc1_split_k)
                    )
                    eff_sh_sk_p2 = cutlass.min(
                        sh_cap_ar,
                        cutlass.min(
                            Int32(self.sh_fc1_split_k),
                            avail_after_r // Int32(sh_n_blocks),
                        ),
                    )
        eff_sh_ctas_p2 = (
            (Int32(sh_n_blocks) * eff_sh_sk_p2)
            if (
                (p2_runs_sh_inline or p2_after_r) and const_expr(self.has_shared_expert)
            )
            else Int32(0)
        )
        p2_immediate_sh_fn_ctrl = (
            p2_after_r
            and (r_tk_lim + fn1_ctas_p2 + eff_sh_ctas_p2 <= grid_ctas)
            and (
                cutlass.Boolean(False)
                if const_expr((not self.is_small_m) or (not self.has_shared_expert))
                else (rows >= Int32(2))
            )
        )
        p3_fast_ctas_p2 = (
            (grid_ctas - fn1_ctas_p2)
            if p2_fn1_only_after_r
            else (
                grid_ctas
                if p2_immediate_sh_fn_ctrl
                else (
                    (grid_ctas - eff_sh_ctas_p2 - fn1_ctas_p2)
                    if p2_after_r
                    else grid_ctas
                )
            )
        )
        if tid == Int32(0):
            smem_flag[12] = p3_fast_ctas_p2
            smem_flag[13] = (Int32(1) if p2_did_sh_flag else Int32(0)) | (
                Int32(2) if p2_did_fn1_flag else Int32(0)
            )
        cute.arch.sync_threads()

        if use_fast_router or (grid_ctas >= r_tk_lim):
            sh1_cta_lo = eff_r_ctas
            fn1_cta_lo = eff_r_ctas + eff_sh_ctas_p2
            r_done_addr_p2 = Int64(scratch_ptr.toint()) + Int64(
                layout.router_counter_off + r_done_slot * r_done_stride
            )
            if cta < r_tk_lim:
                corr_bias_p = load_arg_ptr(args_ptr, W4A8_ARG_CORR_BIAS, bias_dt)
                img_bias_p = load_arg_ptr(args_ptr, W4A8_ARG_IMG_BIAS, bias_dt)
                img_mask_t = _flat(
                    load_arg_ptr(args_ptr, W4A8_ARG_IMG_MASK, Uint8, 1), 20
                )
                num_valid_t = _flat(
                    load_arg_ptr(args_ptr, W4A8_ARG_NUM_VALID, Int32, 4), 8
                )
                if const_expr(can_fast_router_epc2):
                    if use_fast_router_epc2 and cta < eff_r_ctas:
                        router_fast_gemv_topk_cta(
                            _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                            _sptr(work_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(work_ptr, Float32, layout.router_logits_off),
                            _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=1,
                            experts_per_cta=2,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                            signal_r_done=True,
                            r_done_sense=(smem_flag[8] + Int32(1)),
                            defer_multi_row_topk=False,
                            do_topk_fence=False,
                        )
                        if smem_flag[0] == Int32(2):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                if const_expr(can_fast_router_sk2):
                    if use_fast_router_sk2 and cta < eff_r_ctas:
                        router_fast_gemv_topk_cta(
                            _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                            _sptr(work_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(work_ptr, Float32, layout.router_logits_off),
                            _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=2,
                            experts_per_cta=1,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                            signal_r_done=True,
                            r_done_sense=(smem_flag[8] + Int32(1)),
                            defer_multi_row_topk=False,
                            do_topk_fence=False,
                        )
                        if smem_flag[0] == Int32(2):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                if const_expr(can_fast_router):
                    if use_fast_router_sk1 and cta < eff_r_ctas:
                        router_fast_gemv_topk_cta(
                            _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                            _sptr(work_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(work_ptr, Float32, layout.router_logits_off),
                            _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=1,
                            experts_per_cta=1,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                            signal_r_done=True,
                            r_done_sense=(smem_flag[8] + Int32(1)),
                            defer_multi_row_topk=False,
                            do_topk_fence=False,
                        )
                        if smem_flag[0] == Int32(2):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                if not use_fast_router:
                    use_par_pk = (
                        (can_4warp_tk or can_midm_fast_router)
                        and (self.router_split_k > 1)
                        and (self.experts % 16 == 0)
                    )
                    r_pk_off = layout.router_partials_off + align_up(
                        max(r_n_blocks * 128, ((self.experts + 31) // 32) * 256)
                        * self.router_split_k
                        * ((self.max_tokens + 7) // 8)
                        * 4,
                        256,
                    )
                    if cta < eff_r_ctas:
                        if const_expr(self.is_small_m):
                            router_gemv_topk_cta(
                                _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                                _sptr(work_ptr, Float32, layout.router_partials_off),
                                _sptr(scratch_ptr, Int32, layout.router_counter_off),
                                _sptr(work_ptr, Float32, layout.router_logits_off),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.router_logits_off),
                                    28,
                                ),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_logits_off), 24
                                ),
                                _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_weights_off),
                                    24,
                                ),
                                corr_bias_p,
                                _flat(corr_bias_p, 20),
                                img_bias_p,
                                _flat(img_bias_p, 20),
                                img_mask_t,
                                num_valid_t,
                                _flat(
                                    _sptr(work_ptr, Int32, layout.route_meta_off), 24
                                ),
                                smem_partials,
                                smem_flag,
                                smem_base,
                                cta // Int32(self.router_split_k),
                                cta % Int32(self.router_split_k),
                                tid,
                                rows,
                                routed_scaling_factor,
                                hidden_size=self.hidden_size,
                                experts=self.experts,
                                top_k=self.top_k,
                                split_k=self.router_split_k,
                                num_warps=self.num_warps,
                                score_func=self.score_func,
                                renormalize=self.renormalize,
                                has_correction_bias=self.has_correction_bias,
                                has_image_bias=self.has_image_bias,
                                has_valid_tokens=self.has_valid_tokens,
                                bias_is_bf16=self.bias_is_bf16,
                                run_lpt_sort=False,
                                max_pairs=self.max_pairs,
                                max_group_rows=self.max_group_rows,
                                defer_topk=True,
                                signal_done=True,
                                inline_small_m_signal=True,
                                use_smem_sense=True,
                                mt_group=2,
                                prekey_ptr=_sptr(work_ptr, Uint8, r_pk_off),
                                use_parallel_prekey=use_par_pk,
                                padded_counters=True,
                                max_fast_rows=8,
                            )
                        elif const_expr(self.use_midm_smem_x_router):
                            router_midm_smem_x_n16_cta(
                                _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                                _sptr(work_ptr, Float32, layout.router_partials_off),
                                _sptr(scratch_ptr, Int32, layout.router_counter_off),
                                _sptr(work_ptr, Float32, layout.router_logits_off),
                                smem_base,
                                smem_flag,
                                cta // Int32(self.router_split_k),
                                cta % Int32(self.router_split_k),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                experts=self.experts,
                                split_k=self.router_split_k,
                                max_tokens=self.max_tokens,
                                signal_done=True,
                                expected_sense=(smem_flag[8] + Int32(1)),
                                done_slot=r_done_slot,
                                counter_stride_bytes=128,
                            )
                        elif const_expr(can_midm_fast_router):
                            if rows <= Int32(8):
                                router_gemv_topk_cta(
                                    _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                                    _sptr(
                                        work_ptr, Float32, layout.router_partials_off
                                    ),
                                    _sptr(
                                        scratch_ptr, Int32, layout.router_counter_off
                                    ),
                                    _sptr(work_ptr, Float32, layout.router_logits_off),
                                    _flat(
                                        _sptr(
                                            work_ptr, Float32, layout.router_logits_off
                                        ),
                                        28,
                                    ),
                                    _flat(
                                        _sptr(
                                            work_ptr, Float32, layout.topk_logits_off
                                        ),
                                        24,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(
                                            work_ptr, Float32, layout.topk_weights_off
                                        ),
                                        24,
                                    ),
                                    corr_bias_p,
                                    _flat(corr_bias_p, 20),
                                    img_bias_p,
                                    _flat(img_bias_p, 20),
                                    img_mask_t,
                                    num_valid_t,
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_partials,
                                    smem_flag,
                                    smem_base,
                                    cta // Int32(self.router_split_k),
                                    cta % Int32(self.router_split_k),
                                    tid,
                                    rows,
                                    routed_scaling_factor,
                                    hidden_size=self.hidden_size,
                                    experts=self.experts,
                                    top_k=self.top_k,
                                    split_k=self.router_split_k,
                                    num_warps=self.num_warps,
                                    score_func=self.score_func,
                                    renormalize=self.renormalize,
                                    has_correction_bias=self.has_correction_bias,
                                    has_image_bias=self.has_image_bias,
                                    has_valid_tokens=self.has_valid_tokens,
                                    bias_is_bf16=self.bias_is_bf16,
                                    run_lpt_sort=False,
                                    max_pairs=self.max_pairs,
                                    max_group_rows=self.max_group_rows,
                                    defer_topk=True,
                                    signal_done=True,
                                    inline_small_m_signal=True,
                                    use_smem_sense=True,
                                    mt_group=2,
                                    prekey_ptr=_sptr(work_ptr, Uint8, r_pk_off),
                                    use_parallel_prekey=use_par_pk,
                                    padded_counters=True,
                                    max_fast_rows=8,
                                )
                            else:
                                router_midm_smem_cta(
                                    _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                                    _sptr(
                                        work_ptr, Float32, layout.router_partials_off
                                    ),
                                    _sptr(
                                        scratch_ptr, Int32, layout.router_counter_off
                                    ),
                                    _sptr(work_ptr, Float32, layout.router_logits_off),
                                    _flat(
                                        _sptr(
                                            work_ptr, Float32, layout.router_logits_off
                                        ),
                                        28,
                                    ),
                                    smem_base,
                                    smem_flag,
                                    cta // Int32(self.router_split_k),
                                    cta % Int32(self.router_split_k),
                                    tid,
                                    rows,
                                    hidden_size=self.hidden_size,
                                    experts=self.experts,
                                    split_k=self.router_split_k,
                                    signal_done=True,
                                    expected_sense=(smem_flag[8] + Int32(1)),
                                )
                        else:
                            router_midm_smem_cta(
                                _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                                _sptr(work_ptr, Float32, layout.router_partials_off),
                                _sptr(scratch_ptr, Int32, layout.router_counter_off),
                                _sptr(work_ptr, Float32, layout.router_logits_off),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.router_logits_off),
                                    28,
                                ),
                                smem_base,
                                smem_flag,
                                cta // Int32(self.router_split_k),
                                cta % Int32(self.router_split_k),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                experts=self.experts,
                                split_k=self.router_split_k,
                                signal_done=True,
                                expected_sense=(smem_flag[8] + Int32(1)),
                            )
                    else:
                        if tid == Int32(0):
                            smem_flag[0] = Int32(0)
                        cute.arch.sync_threads()
                    r_done_addr = Int64(scratch_ptr.toint()) + Int64(
                        layout.router_counter_off + r_done_slot * r_done_stride
                    )
                    inline_tk = (
                        (rows <= Int32(8))
                        if const_expr(use_par_pk)
                        else (
                            (rows <= Int32(4))
                            if const_expr(self.is_small_m)
                            else cutlass.Boolean(False)
                        )
                    )
                    run_tk_cta = (
                        (
                            (cta < eff_r_ctas)
                            and (
                                (smem_flag[0] == Int32(2)) or (smem_flag[0] == Int32(3))
                            )
                        )
                        if inline_tk
                        else (cta < n_tk_ctas)
                    )
                    if run_tk_cta:
                        if not inline_tk:
                            if tid == Int32(0):
                                _spin_wait_eq_i32(
                                    r_done_addr, (smem_flag[8] + Int32(1))
                                )
                            cute.arch.sync_threads()
                        if (not inline_tk) or (smem_flag[0] != Int32(3)):
                            valid_rows_m = rows
                            if const_expr(self.has_valid_tokens):
                                valid_rows_m = Int32(num_valid_t[Int64(0)])
                            did_4warp_tk = cutlass.Boolean(False)
                            if const_expr(can_4warp_tk):
                                if inline_tk and (rows == Int32(1)):
                                    did_4warp_tk = cutlass.Boolean(True)
                                    router_topk_4warp_single_row_cta(
                                        _sptr(
                                            work_ptr, Float32, layout.router_logits_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_logits_off,
                                            ),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_weights_off,
                                            ),
                                            24,
                                        ),
                                        corr_bias_p,
                                        _flat(corr_bias_p, 20),
                                        img_bias_p,
                                        _flat(img_bias_p, 20),
                                        img_mask_t,
                                        smem_base,
                                        valid_rows_m,
                                        tid,
                                        routed_scaling_factor,
                                        experts=self.experts,
                                        top_k=self.top_k,
                                        score_func=self.score_func,
                                        renormalize=self.renormalize,
                                        has_correction_bias=self.has_correction_bias,
                                        has_image_bias=self.has_image_bias,
                                        has_valid_tokens=self.has_valid_tokens,
                                        bias_is_bf16=self.bias_is_bf16,
                                    )
                                    if tid < Int32(self.top_k):
                                        fence_acq_rel_gpu()
                            if const_expr(use_multiwarp_tk):
                                if (not did_4warp_tk) and (not inline_tk):
                                    did_4warp_tk = cutlass.Boolean(True)
                                    r_mw = cta
                                    while r_mw < rows:
                                        router_topk_multiwarp_row_cta(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.router_logits_off,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr,
                                                    Float32,
                                                    layout.topk_logits_off,
                                                ),
                                                24,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr, Int32, layout.topk_ids_off
                                                ),
                                                24,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr,
                                                    Float32,
                                                    layout.topk_weights_off,
                                                ),
                                                24,
                                            ),
                                            corr_bias_p,
                                            _flat(corr_bias_p, 20),
                                            img_bias_p,
                                            _flat(img_bias_p, 20),
                                            img_mask_t,
                                            smem_base,
                                            r_mw,
                                            valid_rows_m,
                                            tid,
                                            routed_scaling_factor,
                                            experts=self.experts,
                                            top_k=self.top_k,
                                            warps_per_row=tk_warps_per_row,
                                            score_func=self.score_func,
                                            renormalize=self.renormalize,
                                            has_correction_bias=self.has_correction_bias,
                                            has_image_bias=self.has_image_bias,
                                            has_valid_tokens=self.has_valid_tokens,
                                            bias_is_bf16=self.bias_is_bf16,
                                        )
                                        r_mw += n_tk_ctas
                            if not did_4warp_tk:
                                # Use ALL warps per CTA (4 warps on SmallM, 8 warps on MidM) for parallel Top-K!
                                r_tk = (
                                    warp
                                    if inline_tk
                                    else (cta * Int32(self.num_warps) + warp)
                                )
                                r_tk_step = (
                                    Int32(self.num_warps)
                                    if inline_tk
                                    else Int32(router_ctas * self.num_warps)
                                )
                                did_tk_w = r_tk < rows
                                while r_tk < rows:
                                    router_topk_single_row_warp(
                                        _sptr(
                                            work_ptr, Float32, layout.router_logits_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_logits_off,
                                            ),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_weights_off,
                                            ),
                                            24,
                                        ),
                                        corr_bias_p,
                                        _flat(corr_bias_p, 20),
                                        img_bias_p,
                                        _flat(img_bias_p, 20),
                                        img_mask_t,
                                        r_tk,
                                        valid_rows_m,
                                        lane,
                                        routed_scaling_factor,
                                        experts=self.experts,
                                        top_k=self.top_k,
                                        score_func=self.score_func,
                                        renormalize=self.renormalize,
                                        has_correction_bias=self.has_correction_bias,
                                        has_image_bias=self.has_image_bias,
                                        has_valid_tokens=self.has_valid_tokens,
                                        bias_is_bf16=self.bias_is_bf16,
                                    )
                                    r_tk += r_tk_step
                                if did_tk_w and lane < Int32(self.top_k):
                                    fence_acq_rel_gpu()
                            cute.arch.sync_threads()
                        if not inline_tk:
                            if tid == Int32(0):
                                tk_cnt_addr = r_done_addr + Int64(r_done_stride)
                                prev_tk = _atomic_add_acq_rel_gpu_i32(
                                    tk_cnt_addr, Int32(1)
                                )
                                if prev_tk == n_tk_ctas - Int32(1):
                                    _st_relaxed_gpu_i32(tk_cnt_addr, Int32(0))
                                    smem_flag[0] = Int32(1)
                                else:
                                    smem_flag[0] = Int32(0)
                            cute.arch.sync_threads()
                        if inline_tk or (smem_flag[0] != Int32(0)):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
            elif (
                const_expr(self.has_shared_expert and self.is_small_m)
                and p2_runs_sh_inline
                and (cta >= sh1_cta_lo and cta < sh1_cta_lo + eff_sh_ctas_p2)
            ):
                sh_t = cta - sh1_cta_lo
                if const_expr(self.use_mxfp8_sh_down):
                    _shared_expert_fc1_mxfp8_n32_smallm_cta(
                        _sptr(work_ptr, Uint8, layout.y_ffn_fp8_off),
                        _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                        load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                        _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                        smem_base,
                        sh_t // eff_sh_sk_p2,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        shared_inter=self.shared_inter,
                        max_tokens=self.max_tokens,
                        max_split_k=self.sh_fc1_split_k,
                        split_k=eff_sh_sk_p2,
                        k_split=sh_t % eff_sh_sk_p2,
                        splitk_scratch_ptr=_sptr(
                            work_ptr, Float32, layout.sh_fc1_splitk_off
                        ),
                        splitk_flags_ptr=_sptr(
                            scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                        ),
                        smem_flag=smem_flag,
                        has_swiglu_limit=self.has_swiglu_limit,
                        swiglu_limit=self.swiglu_limit,
                        do_fence=False,
                    )
                else:
                    _shared_expert_fc1_mxfp8_smallm_cta(
                        _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                        _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                        load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                        load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                        _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                        smem_base,
                        sh_t // eff_sh_sk_p2,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        shared_inter=self.shared_inter,
                        max_split_k=self.sh_fc1_split_k,
                        split_k=eff_sh_sk_p2,
                        k_split=sh_t % eff_sh_sk_p2,
                        splitk_scratch_ptr=_sptr(
                            work_ptr, Float32, layout.sh_fc1_splitk_off
                        ),
                        splitk_flags_ptr=_sptr(
                            scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                        ),
                        smem_flag=smem_flag,
                        has_swiglu_limit=self.has_swiglu_limit,
                        swiglu_limit=self.swiglu_limit,
                        do_fence=False,
                    )
                if smem_flag[0] != Int32(0):
                    if tid == Int32(0):
                        prev_sh = _atomic_add_acq_rel_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                            Int32(1),
                        )
                        if prev_sh == Int32(sh_n_blocks - 1):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                Int32(0),
                            )
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
            elif (
                const_expr(self.run_ffn_fn and self.is_small_m)
                and use_fast_router_epc2
                and p2_runs_sh_inline
                and (not p2_fn1_only_after_r)
                and (cta >= fn1_cta_lo and cta < fn1_cta_lo + Int32(fn1_ctas_eff))
            ):
                eff_resid_mid_p2 = (
                    load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                    if const_expr(self.ffn_only)
                    else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                )
                fn1_prods_p2 = (
                    cutlass.min(rows, Int32(self.fn_ctas))
                    if rows > Int32(1)
                    else Int32(1)
                )
                mhc_background_fn_sinkhorn_cta(
                    eff_resid_mid_p2,
                    load_arg_ptr(args_ptr, W4A8_ARG_FFN_FN, fn_dt),
                    _flat(load_arg_ptr(args_ptr, W4A8_ARG_FFN_SCALE, Float32, 4), 16),
                    _flat(load_arg_ptr(args_ptr, W4A8_ARG_FFN_BIAS, Float32, 4), 16),
                    _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                    _sptr(work_ptr, Float32, layout.fn1_partials_off),
                    _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                    _flat(
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4), 24
                    ),
                    _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                    _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                    smem_partials,
                    smem_flag,
                    cta - fn1_cta_lo,
                    tid,
                    rows,
                    hidden_size=self.hidden_size,
                    fn_ctas=self.fn_ctas,
                    num_warps=self.num_warps,
                    fn_is_bf16=self.fn_is_bf16,
                    rms_eps=self.rms_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.sinkhorn_iters,
                    replay_tag=(smem_flag[8] + Int32(1)),
                    stage_resid_smem=True,
                    parallel_sinkhorn_min_tokens=2,
                    do_fence=False,
                )
                if smem_flag[0] != Int32(0):
                    if tid == Int32(0):
                        if fn1_prods_p2 == Int32(1):
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        else:
                            prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                Int32(1),
                            )
                            if prev_f1 == fn1_prods_p2 - Int32(1):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )

            if p2_fn1_only_after_r:
                fn1_lo_only = grid_ctas - Int32(fn1_ctas_eff)
                if const_expr(self.run_ffn_fn) and (cta >= fn1_lo_only):
                    if tid == Int32(0):
                        _spin_wait_eq_i32(r_done_addr_p2, (smem_flag[8] + Int32(1)))
                    cute.arch.sync_threads()
                    eff_resid_mid_fo = (
                        load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    fn1_prods_fo = (
                        cutlass.min(rows, Int32(self.fn_ctas))
                        if rows > Int32(1)
                        else Int32(1)
                    )
                    mhc_background_fn_sinkhorn_cta(
                        eff_resid_mid_fo,
                        load_arg_ptr(args_ptr, W4A8_ARG_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_FFN_BIAS, Float32, 4), 16
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(work_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4),
                            24,
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                        smem_partials,
                        smem_flag,
                        cta - fn1_lo_only,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=(smem_flag[8] + Int32(1)),
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                        do_fence=False,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods_fo == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods_fo - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )

            # Overlapped post-Router Shadow Pool (M >= 8, SmallM & MidM):
            # Wakes STRICTLY AFTER r_done_addr -> ZERO Router contention, overlaps
            # fn1 + ShFC1(full sh_sk=4!) behind Top-K + LPT! (ShDown runs at front of P3!)
            if p2_after_r:
                sh1_lo_ar = grid_ctas - eff_sh_ctas_p2
                fn1_lo_ar = sh1_lo_ar - fn1_ctas_p2
                p2_immediate_sh_fn = p2_immediate_sh_fn_ctrl
                if const_expr(self.has_shared_expert) and (cta >= sh1_lo_ar):
                    sh_t_ar = cta - sh1_lo_ar
                    if not p2_immediate_sh_fn:
                        if tid == Int32(0):
                            _spin_wait_eq_i32(r_done_addr_p2, (smem_flag[8] + Int32(1)))
                        cute.arch.sync_threads()
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_smallm_cta(
                                _sptr(work_ptr, Uint8, layout.y_ffn_fp8_off),
                                _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smallm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                    else:
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_midm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smem_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            prev_sh = _atomic_add_acq_rel_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                Int32(1),
                            )
                            if prev_sh == Int32(sh_n_blocks - 1):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                elif const_expr(self.run_ffn_fn) and (
                    cta >= fn1_lo_ar and cta < sh1_lo_ar
                ):
                    if not p2_immediate_sh_fn:
                        if tid == Int32(0):
                            _spin_wait_eq_i32(r_done_addr_p2, (smem_flag[8] + Int32(1)))
                        cute.arch.sync_threads()
                    eff_resid_mid_ar = (
                        load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    fn1_prods_ar = (
                        cutlass.min(rows, Int32(self.fn_ctas))
                        if rows > Int32(1)
                        else Int32(1)
                    )
                    mhc_background_fn_sinkhorn_cta(
                        eff_resid_mid_ar,
                        load_arg_ptr(args_ptr, W4A8_ARG_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_FFN_BIAS, Float32, 4), 16
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(work_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4),
                            24,
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                        smem_partials,
                        smem_flag,
                        cta - fn1_lo_ar,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=(smem_flag[8] + Int32(1)),
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                        do_fence=False,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods_ar == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods_ar - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )

            if tid == Int32(0):
                if const_expr(not self.is_small_m):
                    _spin_wait_eq_i32_long(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                        (smem_flag[8] + Int32(1)),
                    )
                else:
                    _spin_wait_eq_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                        (smem_flag[8] + Int32(1)),
                    )
            cute.arch.sync_threads()
        else:
            # Green-context sequential fallback (100% deadlock-free even at grid_ctas=1!).
            if tid == Int32(0):
                smem_flag[12] = grid_ctas
                smem_flag[13] = Int32(0)
            cute.arch.sync_threads()
            corr_bias_p = load_arg_ptr(args_ptr, W4A8_ARG_CORR_BIAS, bias_dt)
            img_bias_p = load_arg_ptr(args_ptr, W4A8_ARG_IMG_BIAS, bias_dt)
            img_mask_t = _flat(load_arg_ptr(args_ptr, W4A8_ARG_IMG_MASK, Uint8, 1), 20)
            num_valid_t = _flat(load_arg_ptr(args_ptr, W4A8_ARG_NUM_VALID, Int32, 4), 8)
            rt_i = cta
            while rt_i < Int32(router_ctas):
                if const_expr(self.is_small_m):
                    router_gemv_topk_cta(
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                        _sptr(work_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(work_ptr, Float32, layout.router_logits_off), 28),
                        _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                        _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.topk_weights_off), 24),
                        corr_bias_p,
                        _flat(corr_bias_p, 20),
                        img_bias_p,
                        _flat(img_bias_p, 20),
                        img_mask_t,
                        num_valid_t,
                        _flat(_sptr(work_ptr, Int32, layout.route_meta_off), 24),
                        smem_partials,
                        smem_flag,
                        smem_base,
                        rt_i // Int32(self.router_split_k),
                        rt_i % Int32(self.router_split_k),
                        tid,
                        rows,
                        routed_scaling_factor,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        top_k=self.top_k,
                        split_k=self.router_split_k,
                        num_warps=self.num_warps,
                        score_func=self.score_func,
                        renormalize=self.renormalize,
                        has_correction_bias=self.has_correction_bias,
                        has_image_bias=self.has_image_bias,
                        has_valid_tokens=self.has_valid_tokens,
                        bias_is_bf16=self.bias_is_bf16,
                        run_lpt_sort=False,
                        max_pairs=self.max_pairs,
                        max_group_rows=self.max_group_rows,
                        defer_topk=True,
                        signal_done=False,
                        inline_small_m_signal=False,
                        mt_group=2,
                    )
                elif const_expr(self.use_midm_smem_x_router):
                    router_midm_smem_x_n16_cta(
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                        _sptr(work_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        smem_base,
                        smem_flag,
                        rt_i // Int32(self.router_split_k),
                        rt_i % Int32(self.router_split_k),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        split_k=self.router_split_k,
                        max_tokens=self.max_tokens,
                        signal_done=False,
                        done_slot=r_done_slot,
                        counter_stride_bytes=128,
                    )
                else:
                    router_midm_smem_cta(
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_ROUTER_W, BFloat16),
                        _sptr(work_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(work_ptr, Float32, layout.router_logits_off), 28),
                        smem_base,
                        smem_flag,
                        rt_i // Int32(self.router_split_k),
                        rt_i % Int32(self.router_split_k),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        split_k=self.router_split_k,
                        signal_done=False,
                    )
                rt_i += grid_ctas
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                8,
                (smem_flag[8] + Int32(1)),
                tid,
                grid_ctas,
                do_fence=False,
                slot_stride_bytes=128,
            )
            valid_rows_m = rows
            if const_expr(self.has_valid_tokens):
                valid_rows_m = Int32(num_valid_t[Int64(0)])
            if warp == Int32(0):
                r_tk = cta
                while r_tk < rows:
                    router_topk_single_row_warp(
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                        _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.topk_weights_off), 24),
                        corr_bias_p,
                        _flat(corr_bias_p, 20),
                        img_bias_p,
                        _flat(img_bias_p, 20),
                        img_mask_t,
                        r_tk,
                        valid_rows_m,
                        lane,
                        routed_scaling_factor,
                        experts=self.experts,
                        top_k=self.top_k,
                        score_func=self.score_func,
                        renormalize=self.renormalize,
                        has_correction_bias=self.has_correction_bias,
                        has_image_bias=self.has_image_bias,
                        has_valid_tokens=self.has_valid_tokens,
                        bias_is_bf16=self.bias_is_bf16,
                    )
                    r_tk += grid_ctas
                if cta < rows and lane < Int32(self.top_k):
                    fence_acq_rel_gpu()
            if use_reg_rt_p2 or runs_lpt_p2:
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    9,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    do_fence=False,
                    slot_stride_bytes=128,
                )
                if cta == Int32(0):
                    if use_reg_rt_p2:
                        self._publish_reg_route_table_cta(
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(_sptr(work_ptr, Uint32, layout.route_meta_off), 24),
                            smem_base,
                            reg_eid_smem_p2,
                            reg_mask_smem_p2,
                            reg_mask_hi_smem_p2,
                            smem_flag,
                            rows * Int32(self.top_k),
                            tid,
                        )
                    elif const_expr(not self.use_register_dispatch):
                        route_lpt_sort_smem_cta(
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.route_meta_off), 24),
                            smem_base,
                            tid,
                            rows * Int32(self.top_k),
                            rows,
                            num_experts=self.experts,
                            max_pairs=self.max_pairs,
                            max_group_rows=self.max_group_rows,
                            threads=self.threads,
                        )
                        fence_acq_rel_gpu()
            if cta == Int32(0) and tid == Int32(0):
                _st_relaxed_gpu_i32(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                    Int32(0),
                )
                _st_relaxed_gpu_i32(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                    Int32(0),
                )
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                3,
                (smem_flag[8] + Int32(1)),
                tid,
                grid_ctas,
                do_fence=False,
                slot_stride_bytes=128,
            )

        # =====================================================================
        # HYBRID EXPERT SCHEDULER RESOLUTION (stored in SMEM ctrl tail -> 0 live regs!):
        # =====================================================================
        use_reg_rt = (
            cutlass.Boolean(True)
            if const_expr(self.use_register_dispatch)
            else ((rows <= Int32(8)) and ((rows * Int32(self.top_k)) <= Int32(64)))
        )
        reg_eid_smem = smem_base + Int32(self.ctrl_offset + 320)
        reg_mask_smem = smem_base + Int32(self.ctrl_offset + 576)
        reg_mask_hi_smem = smem_base + Int32(self.ctrl_offset + 832)
        route_meta_t = _flat(_sptr(work_ptr, Int32, layout.route_meta_off), 24)
        num_groups = Int32(0)
        if use_reg_rt:
            route_meta_u32 = _flat(_sptr(work_ptr, Uint32, layout.route_meta_off), 24)
            num_groups = Uint32(route_meta_u32[Int64(0)]).to(Int32)
            if tid < num_groups:
                st_shared_u32(
                    reg_eid_smem + (tid << Int32(2)),
                    Uint32(route_meta_u32[Int64(1) + Int64(tid)]),
                )
                st_shared_u32(
                    reg_mask_smem + (tid << Int32(2)),
                    Uint32(route_meta_u32[Int64(1 + self.max_pairs) + Int64(tid)]),
                )
                st_shared_u32(
                    reg_mask_hi_smem + (tid << Int32(2)),
                    Uint32(route_meta_u32[Int64(1 + 2 * self.max_pairs) + Int64(tid)]),
                )
            cute.arch.sync_threads()
        else:
            num_groups = Int32(route_meta_t[Int64(0)])

        # =====================================================================
        # PHASE 3 (Hybrid Optimal Pool — ZERO Barrier 4!):
        #   - When P2 ran ShFC1+fn1 (M<=4): Routed FC1 + ShDown (top of grid, 0 ShDown in P4!)
        #   - When P2 ran Router only (M>=8): [fn1 | ShFC1(sk=1) | Routed FC1] dynamic pool!
        # =====================================================================
        pair_ids_smem = smem_base + Int32(self.pair_smem_off)
        tok_ids_smem = smem_base + Int32(self.tok_smem_off)

        grid_ctas = smem_flag[15]
        p3_fast_ctas = smem_flag[12]
        p2_did_sh = (smem_flag[13] & Int32(1)) != Int32(0)
        p2_did_fn1 = (smem_flag[13] & Int32(2)) != Int32(0)
        fc1_n_tiles = Int32(self.n_n64_tiles)
        total_fc1_base = num_groups * fc1_n_tiles
        p3_fn1_tasks = (
            Int32(0)
            if p2_did_fn1
            else (Int32(fn1_ctas_eff) if const_expr(self.run_ffn_fn) else Int32(0))
        )
        p3_sh_fc1_tasks = (
            Int32(0)
            if p2_did_sh
            else (
                Int32(sh_n_blocks) if const_expr(self.has_shared_expert) else Int32(0)
            )
        )

        # Strict 1-wave FC1 split-K saturation (NEVER spill Expert E-1 into Wave 1,
        # which would block all 20 tiles of Phase 4 FC2/MLP-AR!).
        eff_fc1_sk = Int32(1)
        if const_expr(self.fc1_max_split_k > 1):
            if (
                const_expr(self.is_small_m) or rows <= Int32(8)
            ) and total_fc1_base > Int32(0):
                grid_eff_fc1 = grid_ctas - p3_fn1_tasks - p3_sh_fc1_tasks
                if grid_eff_fc1 < Int32(64):
                    grid_eff_fc1 = Int32(64)
                avail_with_sh = grid_eff_fc1 - (
                    Int32(self.num_tiles * 4)
                    if const_expr(self.has_shared_expert)
                    else Int32(0)
                )
                if avail_with_sh < Int32(64):
                    avail_with_sh = Int32(64)
                if const_expr(self.k_slices_fc1 == 40) and (grid_ctas >= Int32(256)):
                    sk_cap_hi = (
                        avail_with_sh
                        if const_expr(not self.is_small_m)
                        else grid_eff_fc1
                    )
                    if total_fc1_base * Int32(10) <= avail_with_sh:
                        eff_fc1_sk = Int32(10)
                    elif total_fc1_base * Int32(8) <= avail_with_sh:
                        eff_fc1_sk = Int32(8)
                    elif total_fc1_base * Int32(6) <= avail_with_sh:
                        eff_fc1_sk = Int32(6)
                    elif total_fc1_base * Int32(5) <= avail_with_sh:
                        eff_fc1_sk = Int32(5)
                    elif total_fc1_base * Int32(4) <= sk_cap_hi:
                        eff_fc1_sk = Int32(4)
                    elif total_fc1_base * Int32(3) <= sk_cap_hi:
                        eff_fc1_sk = Int32(3)
                    elif total_fc1_base * Int32(2) <= sk_cap_hi:
                        eff_fc1_sk = Int32(2)
                    else:
                        eff_fc1_sk = Int32(1)
                    if eff_fc1_sk > Int32(self.fc1_max_split_k):
                        eff_fc1_sk = Int32(self.fc1_max_split_k)
                else:
                    raw_sk = cutlass.min(
                        Int32(self.fc1_max_split_k), avail_with_sh // total_fc1_base
                    )
                    if raw_sk < Int32(1):
                        raw_sk = Int32(1)
                    ceil_sl = (Int32(self.k_slices_fc1) + raw_sk - Int32(1)) // raw_sk
                    eff_fc1_sk = (
                        Int32(self.k_slices_fc1) + ceil_sl - Int32(1)
                    ) // ceil_sl

        total_fc1_tasks = total_fc1_base * eff_fc1_sk
        # Run ShDown in P3 AFTER FC1 whenever ShFC1 already ran in P2 and fits in Wave 0 (zero P3 spill!).
        use_p3_sh_down = (
            (
                p2_did_sh
                and (const_expr(self.is_small_m) or rows <= Int32(8))
                and (total_fc1_base > Int32(0))
                and (grid_ctas >= Int32(256))
                and (
                    total_fc1_tasks + p3_fn1_tasks + Int32(self.num_tiles * 4)
                    <= grid_ctas
                )
            )
            if const_expr(self.has_shared_expert)
            else cutlass.Boolean(False)
        )
        if tid == Int32(0):
            smem_flag[10] = num_groups
            smem_flag[11] = Int32(1) if use_p3_sh_down else Int32(0)
        cute.arch.sync_threads()
        p3_sh_n32 = (
            use_p3_sh_down
            and (
                total_fc1_tasks + p3_fn1_tasks + Int32(self.num_tiles * 8) <= grid_ctas
            )
            if const_expr(self.is_small_m)
            else cutlass.Boolean(False)
        )
        p3_sh_subs = Int32(8) if p3_sh_n32 else Int32(4)
        p3_sh_n16 = Int32(2) if p3_sh_n32 else Int32(4)
        p3_sh_down_tasks = (
            (Int32(self.num_tiles) * p3_sh_subs) if use_p3_sh_down else Int32(0)
        )
        total_p3_tasks = (
            total_fc1_tasks + p3_fn1_tasks + p3_sh_fc1_tasks + p3_sh_down_tasks
        )
        wave0_cnt = cutlass.min(p3_fast_ctas, total_p3_tasks)
        fn1_can_par_sk = grid_ctas >= Int32(self.fn_ctas)
        fn1_prods_p3 = (
            (
                cutlass.min(rows, Int32(self.fn_ctas))
                if (rows > Int32(1) and fn1_can_par_sk)
                else Int32(1)
            )
            if const_expr(self.run_ffn_fn)
            else Int32(0)
        )

        if total_p3_tasks > Int32(0):
            p3_i = total_p3_tasks
            if cta < wave0_cnt:
                # Lock-free immediate Wave-0 dispatch on all [0..p3_fast_ctas) CTAs!
                p3_i = cta
            elif wave0_cnt < total_p3_tasks:
                # Late CTAs (e.g. finished p2_after_r fn1/ShFC1) immediately pull trailing tasks!
                if tid == Int32(0):
                    smem_flag[3] = wave0_cnt + _atomic_add_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        Int32(1),
                    )
                cute.arch.sync_threads()
                p3_i = smem_flag[3]
            while p3_i < total_p3_tasks:
                is_sh_down_t = use_p3_sh_down and (
                    p3_i >= (p3_fn1_tasks + p3_sh_fc1_tasks + total_fc1_tasks)
                )
                is_fn1_t = (not p2_did_fn1) and (p3_i < p3_fn1_tasks)
                is_sh_fc1_t = (not p2_did_sh) and (
                    p3_i >= p3_fn1_tasks and p3_i < p3_fn1_tasks + p3_sh_fc1_tasks
                )
                if const_expr(self.has_shared_expert) and is_sh_down_t:
                    sh_i = p3_i - p3_fn1_tasks - p3_sh_fc1_tasks - total_fc1_tasks
                    sh_tile = sh_i // p3_sh_subs
                    sh_sub = sh_i % p3_sh_subs
                    if tid == Int32(0):
                        _spin_wait_eq_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                            (smem_flag[8] + Int32(1)),
                        )
                    cute.arch.sync_threads()
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_down_n64_mxfp8_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                sh_tile,
                                sh_sub,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                max_tokens=self.max_tokens,
                                n_sub_blocks=p3_sh_n16,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_down_n64_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_partials,
                                sh_tile,
                                sh_sub,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                n_sub_blocks=p3_sh_n16,
                                mt_group=2,
                                do_fence=False,
                            )
                        cute.arch.sync_threads()
                    else:
                        _shared_expert_down_midm_smem_cta(
                            _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                            load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            smem_base,
                            sh_tile,
                            sh_sub,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            use_mxfp8_mma=self.use_mxfp8_sh_down,
                            prequant_mxfp8_in=self.use_mxfp8_sh_down,
                            max_tokens=self.max_tokens,
                        )
                        cute.arch.sync_threads()
                    if tid == Int32(0):
                        sd_c = Int64(scratch_ptr.toint()) + Int64(
                            layout.ffn_dag_ctrl_off + 8 * 128
                        )
                        prev_sd = _atomic_add_acq_rel_gpu_i32(sd_c, Int32(1))
                        if prev_sd == p3_sh_down_tasks - Int32(1):
                            _st_relaxed_gpu_i32(sd_c, Int32(0))
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                    cute.arch.sync_threads()
                elif const_expr(self.run_ffn_fn) and is_fn1_t:
                    eff_resid_mid_p3 = (
                        load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    mhc_background_fn_sinkhorn_cta(
                        eff_resid_mid_p3,
                        load_arg_ptr(args_ptr, W4A8_ARG_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_FFN_BIAS, Float32, 4), 16
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(work_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4),
                            24,
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                        smem_partials,
                        smem_flag,
                        p3_i,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=(
                            (smem_flag[8] + Int32(1)) if fn1_can_par_sk else Int32(0)
                        ),
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                        do_fence=False,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods_p3 == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods_p3 - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                elif const_expr(self.has_shared_expert) and is_sh_fc1_t:
                    sh_t = p3_i - p3_fn1_tasks
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_smallm_cta(
                                _sptr(work_ptr, Uint8, layout.y_ffn_fp8_off),
                                _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smallm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                    else:
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_midm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smem_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            prev_sh = _atomic_add_acq_rel_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                Int32(1),
                            )
                            if prev_sh == Int32(sh_n_blocks - 1):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                else:
                    fc1_i = p3_i - p3_fn1_tasks - p3_sh_fc1_tasks
                    base_task = fc1_i // eff_fc1_sk
                    k_sp = fc1_i % eff_fc1_sk
                    g_idx = base_task // fc1_n_tiles
                    nt_tile = base_task % fc1_n_tiles

                    expert_g = Int32(-1)
                    g_cnt = Int32(0)
                    if use_reg_rt:
                        expert_g = ld_shared_u32(reg_eid_smem + (g_idx << Int32(2))).to(
                            Int32
                        )
                        pmask_lo = ld_shared_u32(reg_mask_smem + (g_idx << Int32(2)))
                        pmask_hi = ld_shared_u32(reg_mask_hi_smem + (g_idx << Int32(2)))
                        if tid == Int32(0):
                            cnt_l = Int32(0)
                            mlo = pmask_lo
                            while mlo != Uint32(0):
                                b = _ctz_u32(mlo)
                                mlo = mlo & (mlo - Uint32(1))
                                if cnt_l < Int32(self.max_group_rows):
                                    st_shared_u32(
                                        pair_ids_smem + (cnt_l << Int32(2)),
                                        b.to(Uint32),
                                    )
                                    st_shared_u32(
                                        tok_ids_smem + (cnt_l << Int32(2)),
                                        (b // Int32(self.top_k)).to(Uint32),
                                    )
                                    cnt_l += Int32(1)
                            mhi = pmask_hi
                            while mhi != Uint32(0):
                                b = _ctz_u32(mhi) + Int32(32)
                                mhi = mhi & (mhi - Uint32(1))
                                if cnt_l < Int32(self.max_group_rows):
                                    st_shared_u32(
                                        pair_ids_smem + (cnt_l << Int32(2)),
                                        b.to(Uint32),
                                    )
                                    st_shared_u32(
                                        tok_ids_smem + (cnt_l << Int32(2)),
                                        (b // Int32(self.top_k)).to(Uint32),
                                    )
                                    cnt_l += Int32(1)
                            smem_flag[2] = cnt_l
                        cute.arch.sync_threads()
                        g_cnt = smem_flag[2]
                    else:
                        expert_g = Int32(route_meta_t[Int64(1) + Int64(g_idx)])
                        g_cnt = Int32(
                            route_meta_t[Int64(1 + self.max_pairs) + Int64(g_idx)]
                        )
                        if tid < g_cnt:
                            p_val = Int32(
                                route_meta_t[
                                    Int64(1 + 2 * self.max_pairs)
                                    + Int64(g_idx) * Int64(self.max_group_rows)
                                    + Int64(tid)
                                ]
                            )
                            st_shared_u32(
                                pair_ids_smem + (tid << Int32(2)), p_val.to(Uint32)
                            )
                            st_shared_u32(
                                tok_ids_smem + (tid << Int32(2)),
                                (p_val // Int32(self.top_k)).to(Uint32),
                            )
                        cute.arch.sync_threads()

                    if expert_g >= Int32(0) and g_cnt > Int32(0):
                        self._run_fc1_paired_n64_task(
                            _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                            _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                            _flat(load_arg_ptr(args_ptr, W4A8_ARG_W13_RP, Uint32), 40),
                            _flat(load_arg_ptr(args_ptr, W4A8_ARG_W13_SFB, sfb_dt), 40),
                            _flat(
                                load_arg_ptr(args_ptr, W4A8_ARG_ALPHA13, Float32, 4), 20
                            ),
                            _flat(
                                _sptr(work_ptr, Uint32, layout.moe_inter_fp8_off), 32
                            ),
                            _flat(_sptr(work_ptr, Uint8, layout.moe_inter_sf_off), 32),
                            _flat(_sptr(work_ptr, Float32, layout.fc1_splitk_off), 32),
                            _sptr(scratch_ptr, Int32, layout.fc1_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            expert_g,
                            nt_tile,
                            k_sp,
                            eff_fc1_sk,
                            base_task,
                            g_cnt,
                            pair_ids_smem,
                            tok_ids_smem,
                            tid,
                        )
                        if smem_flag[0] != Int32(0):
                            if tid == Int32(0):
                                ec_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fc1_exp_cnt_off)
                                ) + Int64(g_idx) * Int64(128)
                                prev_e = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                                if prev_e == fc1_n_tiles - Int32(1):
                                    _st_relaxed_gpu_i32(ec_addr, Int32(0))
                                    st_global_release_i32(
                                        (
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.fc1_exp_sense_off)
                                        )
                                        + Int64(g_idx) * Int64(128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                    else:
                        if tid == Int32(0) and k_sp == Int32(0):
                            ec_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.fc1_exp_cnt_off)
                            ) + Int64(g_idx) * Int64(128)
                            prev_e = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                            if prev_e == fc1_n_tiles - Int32(1):
                                _st_relaxed_gpu_i32(ec_addr, Int32(0))
                                st_global_release_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fc1_exp_sense_off)
                                    )
                                    + Int64(g_idx) * Int64(128),
                                    (smem_flag[8] + Int32(1)),
                                )

                if wave0_cnt >= total_p3_tasks:
                    p3_i = total_p3_tasks
                else:
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        smem_flag[3] = wave0_cnt + _atomic_add_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                            Int32(1),
                        )
                    cute.arch.sync_threads()
                    p3_i = smem_flag[3]

        # =====================================================================
        # PHASE 4 (Zero-Barrier Per-Expert Routed FC2 + Live Background AR/mHC Streamers!):
        # =====================================================================
        grid_ctas = smem_flag[15]
        num_groups_p4 = smem_flag[10]
        use_p3_sh_down_p4 = smem_flag[11] != Int32(0)
        use_reg_rt_p4 = (
            cutlass.Boolean(True)
            if const_expr(self.use_register_dispatch)
            else ((rows <= Int32(8)) and ((rows * Int32(self.top_k)) <= Int32(64)))
        )
        inline_mlp_cap = Int32(self.num_tiles * 4)
        inline_mlp_ar = (
            (num_groups_p4 > Int32(0))
            and (grid_ctas >= Int32(self.num_tiles * 2))
            and (inline_mlp_cap * num_groups_p4 <= grid_ctas)
            and (rows <= Int32(8))
            if const_expr(self.is_small_m)
            else cutlass.Boolean(False)
        )
        p4_sub = Int32(2)
        if inline_mlp_ar:
            # Prefer 100%-coalesced v4.u32 N64 K2 FC2 (p4_sub=4 -> 320 CTAs Draft M=1, 0 idle SMs!)
            # whenever N128 would underfill 188 SMs; keep N128 (240 CTAs) when SMs are already full.
            if Int32(self.num_tiles * 2) * num_groups_p4 < Int32(188):
                if Int32(self.num_tiles * 4) * num_groups_p4 <= grid_ctas:
                    p4_sub = Int32(4)
                elif Int32(self.num_tiles * 8) * num_groups_p4 <= grid_ctas:
                    p4_sub = Int32(8)

        sh_down_tasks = (
            Int32(0)
            if use_p3_sh_down_p4
            else (
                Int32(self.num_tiles * 4)
                if const_expr(self.has_shared_expert)
                else Int32(0)
            )
        )
        sh_tile_arr = (
            Int32(0)
            if use_p3_sh_down_p4
            else (Int32(4) if const_expr(self.has_shared_expert) else Int32(0))
        )

        # True inline overlapped MLP-AR + mHC + SMEM-staged Fused EndNorm for ALL SmallM rows <= 8!
        # At most num_tiles (20) CTAs exit the FC2 loop (1 per tile), leaving >= grid_ctas - 20 CTAs
        # to finish remaining FC2 tiles -> 100% deadlock-free, zero mlp_local / y_pre_norm HBM traffic,
        # and 19/20ths of MLP-AR + Post-FFN mHC overlapped completely behind FC2!
        use_inline_recv_p4 = (
            (not inline_mlp_ar)
            and (rows <= Int32(4))
            and (grid_ctas >= Int32(self.num_tiles * 2))
        )
        use_drain_recv = (
            (not inline_mlp_ar)
            and (not use_inline_recv_p4)
            and (grid_ctas >= Int32(self.num_tiles))
        )
        k_recv_p4 = Int32(1)
        if use_drain_recv:
            if const_expr(self.is_small_m):
                if rows > Int32(8) and grid_ctas >= Int32(self.num_tiles * 4):
                    k_recv_p4 = Int32(4)
                elif rows > Int32(4) and grid_ctas >= Int32(self.num_tiles * 2):
                    k_recv_p4 = Int32(2)
            else:
                if rows > Int32(48) and grid_ctas >= Int32(self.num_tiles * 8):
                    k_recv_p4 = Int32(8)
                elif rows > Int32(32) and grid_ctas >= Int32(self.num_tiles * 6):
                    k_recv_p4 = Int32(6)
                elif rows > Int32(16) and grid_ctas >= Int32(self.num_tiles * 4):
                    k_recv_p4 = Int32(4)
                elif rows > Int32(8) and grid_ctas >= Int32(self.num_tiles * 2):
                    k_recv_p4 = Int32(2)
        recv_ctas_p4 = (
            (Int32(self.num_tiles) * k_recv_p4) if use_drain_recv else Int32(0)
        )
        use_p4_overlapped_drain = use_drain_recv and const_expr(self.num_tiles <= 96)
        can_peel_p4 = use_p4_overlapped_drain and (
            grid_ctas >= recv_ctas_p4 + Int32(32)
        )
        fuse_end_norm = inline_mlp_ar or use_inline_recv_p4 or use_p4_overlapped_drain

        do_fused_end = cutlass.Boolean(False)
        is_fc2_writer = ((lane >> Int32(2)) & Int32(5)) == Int32(0)

        if const_expr(self.is_small_m):
            if inline_mlp_ar:
                total_fc2_t = Int32(self.num_tiles) * num_groups_p4 * p4_sub
                total_p4_t = sh_down_tasks + total_fc2_t
                tile_arr_target = num_groups_p4 * p4_sub + sh_tile_arr
                tasks_per_tile = num_groups_p4 * p4_sub
                # Lock-free static Wave-0 CTA dispatch (0 atomic contention on first wave!):
                use_static_p4 = total_p4_t <= grid_ctas
                p4_t = cta
                while p4_t < total_p4_t:
                    tile_t = Int32(0)
                    if const_expr(self.has_shared_expert) and p4_t >= total_fc2_t:
                        sh_i = p4_t - total_fc2_t
                        tile_t = sh_i >> Int32(2)
                        if tid == Int32(0):
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        cute.arch.sync_threads()
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_down_n64_mxfp8_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                tile_t,
                                sh_i & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                max_tokens=self.max_tokens,
                                n_sub_blocks=4,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_down_n64_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_partials,
                                tile_t,
                                sh_i & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                n_sub_blocks=4,
                                mt_group=2,
                                do_fence=False,
                            )
                    else:
                        fc2_i = p4_t
                        # Tile-outer ordering: tile_t=0 completes first and kicks MLP-AR earlier!
                        tile_t = fc2_i // tasks_per_tile
                        rem_t = fc2_i % tasks_per_tile
                        g_idx = rem_t // p4_sub
                        sub_i = rem_t % p4_sub
                        if tid == Int32(0):
                            _spin_wait_eq_i32(
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fc1_exp_sense_off)
                                )
                                + Int64(g_idx) * Int64(128),
                                (smem_flag[8] + Int32(1)),
                            )
                        cute.arch.sync_threads()

                        expert_g = Int32(-1)
                        g_cnt = Int32(0)
                        if use_reg_rt_p4:
                            expert_g = ld_shared_u32(
                                reg_eid_smem + (g_idx << Int32(2))
                            ).to(Int32)
                            pmask_lo = ld_shared_u32(
                                reg_mask_smem + (g_idx << Int32(2))
                            )
                            pmask_hi = ld_shared_u32(
                                reg_mask_hi_smem + (g_idx << Int32(2))
                            )
                            if tid == Int32(0):
                                cnt_l = Int32(0)
                                mlo = pmask_lo
                                while mlo != Uint32(0):
                                    b = _ctz_u32(mlo)
                                    mlo = mlo & (mlo - Uint32(1))
                                    if cnt_l < Int32(self.max_group_rows):
                                        st_shared_u32(
                                            pair_ids_smem + (cnt_l << Int32(2)),
                                            b.to(Uint32),
                                        )
                                        cnt_l += Int32(1)
                                mhi = pmask_hi
                                while mhi != Uint32(0):
                                    b = _ctz_u32(mhi) + Int32(32)
                                    mhi = mhi & (mhi - Uint32(1))
                                    if cnt_l < Int32(self.max_group_rows):
                                        st_shared_u32(
                                            pair_ids_smem + (cnt_l << Int32(2)),
                                            b.to(Uint32),
                                        )
                                        cnt_l += Int32(1)
                                smem_flag[2] = cnt_l
                            cute.arch.sync_threads()
                            g_cnt = smem_flag[2]
                        else:
                            expert_g = Int32(route_meta_t[Int64(1) + Int64(g_idx)])
                            g_cnt = Int32(
                                route_meta_t[Int64(1 + self.max_pairs) + Int64(g_idx)]
                            )
                            if tid < g_cnt:
                                p_val = Int32(
                                    route_meta_t[
                                        Int64(1 + 2 * self.max_pairs)
                                        + Int64(g_idx) * Int64(self.max_group_rows)
                                        + Int64(tid)
                                    ]
                                )
                                st_shared_u32(
                                    pair_ids_smem + (tid << Int32(2)), p_val.to(Uint32)
                                )
                            cute.arch.sync_threads()

                        if expert_g >= Int32(0) and g_cnt > Int32(0):
                            if p4_sub == Int32(8):
                                self._run_fc2_n32_reg_task(
                                    _flat(
                                        _sptr(
                                            work_ptr, Uint32, layout.moe_inter_fp8_off
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(args_ptr, W4A8_ARG_W2_RP, Uint32),
                                        40,
                                    ),
                                    _flat(
                                        load_arg_ptr(args_ptr, W4A8_ARG_W2_SFB, sfb_dt),
                                        40,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_ALPHA2, Float32, 4
                                        ),
                                        20,
                                    ),
                                    _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                    smem_base,
                                    expert_g,
                                    tile_t,
                                    sub_i,
                                    g_cnt,
                                    pair_ids_smem,
                                    tid,
                                )
                            elif p4_sub == Int32(4):
                                self._run_fc2_n64_k2_reg_task(
                                    _flat(
                                        _sptr(
                                            work_ptr, Uint32, layout.moe_inter_fp8_off
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(args_ptr, W4A8_ARG_W2_RP, Uint32),
                                        40,
                                    ),
                                    _flat(
                                        load_arg_ptr(args_ptr, W4A8_ARG_W2_SFB, sfb_dt),
                                        40,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_ALPHA2, Float32, 4
                                        ),
                                        20,
                                    ),
                                    _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                    smem_base,
                                    expert_g,
                                    tile_t,
                                    sub_i,
                                    g_cnt,
                                    pair_ids_smem,
                                    tid,
                                )
                            else:
                                self._run_fc2_n128_reg_task(
                                    _flat(
                                        _sptr(
                                            work_ptr, Uint32, layout.moe_inter_fp8_off
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(args_ptr, W4A8_ARG_W2_RP, Uint32),
                                        40,
                                    ),
                                    _flat(
                                        load_arg_ptr(args_ptr, W4A8_ARG_W2_SFB, sfb_dt),
                                        40,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_ALPHA2, Float32, 4
                                        ),
                                        20,
                                    ),
                                    _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                    smem_base,
                                    expert_g,
                                    tile_t,
                                    sub_i,
                                    g_cnt,
                                    pair_ids_smem,
                                    tid,
                                )
                        cute.arch.sync_threads()

                    if tid == Int32(0):
                        a_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.fc2_tile_arrive_off)
                        ) + Int64(tile_t) * Int64(128)
                        prev = _atomic_add_acq_rel_gpu_i32(a_addr, Int32(1))
                        if prev == tile_arr_target - Int32(1):
                            _st_relaxed_gpu_i32(a_addr, Int32(0))
                            smem_flag[0] = Int32(1)
                        else:
                            smem_flag[0] = Int32(0)
                    cute.arch.sync_threads()

                    if smem_flag[0] != Int32(0):
                        if use_p3_sh_down_p4 or self.run_ffn_fn:
                            if tid == Int32(0):
                                if use_p3_sh_down_p4:
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                if const_expr(self.run_ffn_fn):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                            cute.arch.sync_threads()
                        gen_p4_i = smem_flag[9].to(Uint32)
                        ep_mlp_i = (
                            gen_p4_i
                            if const_expr(self.ffn_only)
                            else (gen_p4_i + Uint32(1))
                        )
                        slot_table_mlp_i, bank_off_mlp_i = tile_ar_slot_and_bank_offset(
                            load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                            ep_mlp_i,
                            load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                            slot_mode,
                            self.num_banks,
                        )
                        ry0, ry1, ry2, ry3 = self._combine_push_recv_mhc_mlp_tile(
                            _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            (
                                load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                                if const_expr(self.ffn_only)
                                else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                            ),
                            load_arg_ptr(args_ptr, W4A8_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_post_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, W4A8_ARG_FFN_POST_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_comb_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, W4A8_ARG_FFN_COMB_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                ),
                                20,
                            ),
                            slot_table_mlp_i,
                            load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS) * Int64(16),
                            load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS),
                            bank_off_mlp_i,
                            load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS),
                            tile_t,
                            tid,
                            rows,
                            rank,
                            store_y_pre=False,
                            stage_y_smem=True,
                            smem_base=smem_base,
                        )
                        if tid == Int32(0):
                            smem_flag[6] = tile_t
                        cute.arch.sync_threads()
                        do_fused_end = cutlass.Boolean(True)
                        # Exit loop immediately so EXACTLY 20 distinct CTAs own end_tile_t = 0..19!
                        p4_t = total_p4_t
                    else:
                        if use_static_p4:
                            p4_t = total_p4_t
                        else:
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                smem_flag[4] = grid_ctas + _atomic_add_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                                    Int32(1),
                                )
                            cute.arch.sync_threads()
                            p4_t = smem_flag[4]

        if not inline_mlp_ar:
            use_p4_n256 = (
                cutlass.Boolean(True)
                if const_expr(not self.is_small_m)
                else cutlass.Boolean(False)
            )
            batches_per_half = num_groups_p4 if num_groups_p4 > Int32(0) else Int32(0)
            batches_per_tile = (
                batches_per_half if use_p4_n256 else (Int32(2) * batches_per_half)
            )
            total_fc2_batches = Int32(self.num_tiles) * batches_per_tile
            total_p4_batches = sh_down_tasks + total_fc2_batches
            tile_arrive_target = (
                num_groups_p4 if use_p4_n256 else (Int32(2) * num_groups_p4)
            ) + sh_tile_arr

            # Edge case: total_p4_batches == 0 (all tokens invalid & ShDown absent or already done in P2/P3!).
            if total_p4_batches == Int32(0):
                if use_p3_sh_down_p4 or (use_inline_recv_p4 and self.run_ffn_fn):
                    if tid == Int32(0):
                        if use_p3_sh_down_p4:
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        if use_inline_recv_p4 and const_expr(self.run_ffn_fn):
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                    cute.arch.sync_threads()
                gen_p4_z = smem_flag[9].to(Uint32)
                ep_mlp_z = (
                    gen_p4_z if const_expr(self.ffn_only) else (gen_p4_z + Uint32(1))
                )
                slot_table_mlp_z, bank_off_mlp_z = tile_ar_slot_and_bank_offset(
                    load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                    ep_mlp_z,
                    load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                    slot_mode,
                    self.num_banks,
                )
                if use_inline_recv_p4:
                    if cta < Int32(self.num_tiles):
                        self._combine_push_recv_mhc_mlp_tile(
                            _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            (
                                load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                                if const_expr(self.ffn_only)
                                else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                            ),
                            load_arg_ptr(args_ptr, W4A8_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_post_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, W4A8_ARG_FFN_POST_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_comb_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, W4A8_ARG_FFN_COMB_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                ),
                                20,
                            ),
                            slot_table_mlp_z,
                            load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS) * Int64(16),
                            load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS),
                            bank_off_mlp_z,
                            load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS),
                            cta,
                            tid,
                            rows,
                            rank,
                            store_y_pre=False,
                            stage_y_smem=True,
                            smem_base=smem_base,
                        )
                        if tid == Int32(0):
                            smem_flag[6] = cta
                        cute.arch.sync_threads()
                        do_fused_end = cutlass.Boolean(True)
                elif not use_p4_overlapped_drain:
                    t_z = cta
                    while t_z < Int32(self.num_tiles):
                        self._combine_and_push_mlp_tile(
                            _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            _sptr(work_ptr, BFloat16, layout.mlp_local_off),
                            slot_table_mlp_z,
                            load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS) * Int64(16),
                            load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS),
                            bank_off_mlp_z,
                            t_z,
                            tid,
                            rows,
                            rank,
                        )
                        cute.arch.sync_threads()
                        fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        if use_drain_recv and tid == Int32(0):
                            st_global_release_i32(
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.mlp_tile_pushed_off)
                                )
                                + Int64(t_z) * Int64(128),
                                (smem_flag[8] + Int32(1)),
                            )
                        t_z += grid_ctas

            my_rt_p4 = Int32(-1)
            if total_p4_batches > Int32(0):
                # Lock-free static Wave-0 dispatch across all grid_ctas (0 atomic contention on wave 0!).
                p4_t = cta
                while p4_t < total_p4_batches:
                    tile_t = Int32(0)
                    b_cnt = Int32(1)
                    if const_expr(self.has_shared_expert) and p4_t < sh_down_tasks:
                        tile_t = p4_t >> Int32(2)
                        if tid == Int32(0):
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        cute.arch.sync_threads()
                        if const_expr(self.is_small_m):
                            if const_expr(self.use_mxfp8_sh_down):
                                _shared_expert_down_n64_mxfp8_cta(
                                    _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                    smem_base,
                                    tile_t,
                                    p4_t & Int32(3),
                                    tid,
                                    rows,
                                    hidden_size=self.hidden_size,
                                    shared_inter=self.shared_inter,
                                    num_warps=self.num_warps,
                                    max_tokens=self.max_tokens,
                                    n_sub_blocks=4,
                                    do_fence=False,
                                )
                            else:
                                _shared_expert_down_n64_cta(
                                    _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                    load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                    load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                    smem_partials,
                                    tile_t,
                                    p4_t & Int32(3),
                                    tid,
                                    rows,
                                    hidden_size=self.hidden_size,
                                    shared_inter=self.shared_inter,
                                    num_warps=self.num_warps,
                                    n_sub_blocks=4,
                                    mt_group=2,
                                    do_fence=False,
                                )
                        else:
                            _shared_expert_down_midm_smem_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, W4A8_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                tile_t,
                                p4_t & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                use_mxfp8_mma=self.use_mxfp8_sh_down,
                                prequant_mxfp8_in=self.use_mxfp8_sh_down,
                                max_tokens=self.max_tokens,
                            )
                            cute.arch.sync_threads()
                    else:
                        # Tile-outer, expert-inner: overlaps 19/20ths of MLP-AR behind FC2!
                        ft = p4_t - sh_down_tasks
                        tile_t = ft // batches_per_tile
                        rem_t = ft % batches_per_tile
                        b_idx = rem_t if use_p4_n256 else (rem_t >> Int32(1))
                        sub_n128 = Int32(0) if use_p4_n256 else (rem_t & Int32(1))
                        g_start = b_idx
                        g_end = cutlass.min(b_idx + Int32(1), num_groups_p4)
                        b_cnt = g_end - g_start

                        if tid == Int32(0):
                            g_w = g_start
                            while g_w < g_end:
                                _spin_wait_eq_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fc1_exp_sense_off)
                                    )
                                    + Int64(g_w) * Int64(128),
                                    (smem_flag[8] + Int32(1)),
                                )
                                g_w += Int32(1)
                        cute.arch.sync_threads()

                        g_idx = g_start
                        while g_idx < g_end:
                            expert_g = Int32(-1)
                            g_cnt = Int32(0)
                            if use_reg_rt_p4:
                                expert_g = ld_shared_u32(
                                    reg_eid_smem + (g_idx << Int32(2))
                                ).to(Int32)
                                pmask_lo = ld_shared_u32(
                                    reg_mask_smem + (g_idx << Int32(2))
                                )
                                pmask_hi = ld_shared_u32(
                                    reg_mask_hi_smem + (g_idx << Int32(2))
                                )
                                if tid == Int32(0):
                                    cnt_l = Int32(0)
                                    mlo = pmask_lo
                                    while mlo != Uint32(0):
                                        b = _ctz_u32(mlo)
                                        mlo = mlo & (mlo - Uint32(1))
                                        if cnt_l < Int32(self.max_group_rows):
                                            st_shared_u32(
                                                pair_ids_smem + (cnt_l << Int32(2)),
                                                b.to(Uint32),
                                            )
                                            cnt_l += Int32(1)
                                    mhi = pmask_hi
                                    while mhi != Uint32(0):
                                        b = _ctz_u32(mhi) + Int32(32)
                                        mhi = mhi & (mhi - Uint32(1))
                                        if cnt_l < Int32(self.max_group_rows):
                                            st_shared_u32(
                                                pair_ids_smem + (cnt_l << Int32(2)),
                                                b.to(Uint32),
                                            )
                                            cnt_l += Int32(1)
                                    smem_flag[2] = cnt_l
                                cute.arch.sync_threads()
                                g_cnt = smem_flag[2]
                            else:
                                expert_g = Int32(route_meta_t[Int64(1) + Int64(g_idx)])
                                g_cnt = Int32(
                                    route_meta_t[
                                        Int64(1 + self.max_pairs) + Int64(g_idx)
                                    ]
                                )
                                if tid < g_cnt:
                                    p_val = Int32(
                                        route_meta_t[
                                            Int64(1 + 2 * self.max_pairs)
                                            + Int64(g_idx) * Int64(self.max_group_rows)
                                            + Int64(tid)
                                        ]
                                    )
                                    st_shared_u32(
                                        pair_ids_smem + (tid << Int32(2)),
                                        p_val.to(Uint32),
                                    )
                                cute.arch.sync_threads()

                            if expert_g >= Int32(0) and g_cnt > Int32(0):
                                if const_expr(self.is_small_m):
                                    sub_i = Int32(0) if use_p4_n256 else sub_n128
                                    sub_end = (
                                        Int32(2)
                                        if use_p4_n256
                                        else (sub_n128 + Int32(1))
                                    )
                                    while sub_i < sub_end:
                                        self._run_fc2_n128_reg_task(
                                            _flat(
                                                _sptr(
                                                    work_ptr,
                                                    Uint32,
                                                    layout.moe_inter_fp8_off,
                                                ),
                                                32,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr,
                                                    Uint8,
                                                    layout.moe_inter_sf_off,
                                                ),
                                                32,
                                            ),
                                            _flat(
                                                load_arg_ptr(
                                                    args_ptr, W4A8_ARG_W2_RP, Uint32
                                                ),
                                                40,
                                            ),
                                            _flat(
                                                load_arg_ptr(
                                                    args_ptr, W4A8_ARG_W2_SFB, sfb_dt
                                                ),
                                                40,
                                            ),
                                            _flat(
                                                load_arg_ptr(
                                                    args_ptr,
                                                    W4A8_ARG_ALPHA2,
                                                    Float32,
                                                    4,
                                                ),
                                                20,
                                            ),
                                            _sptr(
                                                work_ptr,
                                                BFloat16,
                                                layout.fc2_routes_off,
                                            ),
                                            smem_base,
                                            expert_g,
                                            tile_t,
                                            sub_i,
                                            g_cnt,
                                            pair_ids_smem,
                                            tid,
                                        )
                                        sub_i += Int32(1)
                                else:
                                    self._run_fc2_n256_midm_reg_task(
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Uint32,
                                                layout.moe_inter_fp8_off,
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint8, layout.moe_inter_sf_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_W2_RP, Uint32
                                            ),
                                            40,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_W2_SFB, sfb_dt
                                            ),
                                            40,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_ALPHA2, Float32, 4
                                            ),
                                            20,
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.fc2_routes_off
                                        ),
                                        smem_base,
                                        expert_g,
                                        tile_t,
                                        g_cnt,
                                        pair_ids_smem,
                                        tid,
                                    )
                            g_idx += Int32(1)
                            if g_idx < g_end:
                                cute.arch.sync_threads()

                        cute.arch.sync_threads()

                    if tid == Int32(0):
                        a_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.fc2_tile_arrive_off)
                        ) + Int64(tile_t) * Int64(128)
                        prev = _atomic_add_acq_rel_gpu_i32(a_addr, b_cnt)
                        smem_flag[5] = Int32(-1)
                        if prev + b_cnt == tile_arrive_target:
                            _st_relaxed_gpu_i32(a_addr, Int32(0))
                            if use_p4_overlapped_drain:
                                r_idx = _atomic_add_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(1),
                                )
                                ep24 = (smem_flag[8] + Int32(1)) & Int32(0x00FFFFFF)
                                st_global_release_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                    )
                                    + Int64(r_idx) * Int64(4),
                                    (ep24 << Int32(8)) | tile_t,
                                )
                                _atomic_add_release_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(1),
                                )
                                if can_peel_p4:
                                    # Tile-finishing CTA immediately owns sub_p4=0 (zero overshoot, zero spin!).
                                    smem_flag[5] = r_idx * k_recv_p4
                                smem_flag[0] = Int32(0)
                            else:
                                smem_flag[0] = Int32(1)
                        else:
                            smem_flag[0] = Int32(0)
                        if smem_flag[0] == Int32(0) and smem_flag[5] < Int32(0):
                            if can_peel_p4 and (k_recv_p4 > Int32(1)):
                                n_ready = _ld_global_cg_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128)
                                )
                                if n_ready > Int32(0):
                                    s_probe = n_ready - Int32(1)
                                    h_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.mlp_tile_pushed_off)
                                        + Int64(s_probe) * Int64(128)
                                    )
                                    if _ld_global_cg_i32(h_addr) < (
                                        k_recv_p4 - Int32(1)
                                    ):
                                        h_got = _atomic_add_relaxed_gpu_i32(
                                            h_addr, Int32(1)
                                        )
                                        if h_got < (k_recv_p4 - Int32(1)):
                                            smem_flag[5] = (
                                                s_probe * k_recv_p4 + Int32(1) + h_got
                                            )
                            if smem_flag[5] < Int32(0):
                                if total_p4_batches > grid_ctas:
                                    smem_flag[4] = (
                                        grid_ctas
                                        + _atomic_add_relaxed_gpu_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                                            Int32(1),
                                        )
                                    )
                    cute.arch.sync_threads()
                    did_win_inline_p4 = cutlass.Boolean(False)
                    if smem_flag[5] >= Int32(0):
                        my_rt_p4 = smem_flag[5]
                        did_win_inline_p4 = cutlass.Boolean(True)
                    elif smem_flag[0] != Int32(0):
                        if use_p3_sh_down_p4 or (
                            use_inline_recv_p4 and self.run_ffn_fn
                        ):
                            if tid == Int32(0):
                                if use_p3_sh_down_p4:
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                if use_inline_recv_p4 and const_expr(self.run_ffn_fn):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                            cute.arch.sync_threads()
                        gen_p4_c = smem_flag[9].to(Uint32)
                        ep_mlp_c = (
                            gen_p4_c
                            if const_expr(self.ffn_only)
                            else (gen_p4_c + Uint32(1))
                        )
                        slot_table_mlp_c, bank_off_mlp_c = tile_ar_slot_and_bank_offset(
                            load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                            ep_mlp_c,
                            load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                            slot_mode,
                            self.num_banks,
                        )
                        if use_inline_recv_p4:
                            self._combine_push_recv_mhc_mlp_tile(
                                _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_weights_off),
                                    24,
                                ),
                                (
                                    load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                                    if const_expr(self.ffn_only)
                                    else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                                ),
                                load_arg_ptr(args_ptr, W4A8_ARG_RESID_OUT, BFloat16),
                                _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(work_ptr, Float32, layout.tile_sq_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                                load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.ffn_post_off)
                                    if const_expr(self.run_ffn_fn)
                                    else load_arg_ptr(
                                        args_ptr, W4A8_ARG_FFN_POST_IN, Float32, 4
                                    ),
                                    24,
                                ),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.ffn_comb_off)
                                    if const_expr(self.run_ffn_fn)
                                    else load_arg_ptr(
                                        args_ptr, W4A8_ARG_FFN_COMB_IN, Float32, 4
                                    ),
                                    24,
                                ),
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4
                                    ),
                                    24,
                                ),
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                    ),
                                    20,
                                ),
                                slot_table_mlp_c,
                                load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS)
                                * Int64(16),
                                load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS),
                                bank_off_mlp_c,
                                load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS),
                                tile_t,
                                tid,
                                rows,
                                rank,
                                store_y_pre=False,
                                stage_y_smem=True,
                                smem_base=smem_base,
                            )
                            if tid == Int32(0):
                                smem_flag[6] = tile_t
                            cute.arch.sync_threads()
                            do_fused_end = cutlass.Boolean(True)
                            did_win_inline_p4 = cutlass.Boolean(True)
                        else:
                            self._combine_and_push_mlp_tile(
                                _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_weights_off),
                                    24,
                                ),
                                _sptr(work_ptr, BFloat16, layout.mlp_local_off),
                                slot_table_mlp_c,
                                load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS)
                                * Int64(16),
                                load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS),
                                bank_off_mlp_c,
                                tile_t,
                                tid,
                                rows,
                                rank,
                            )
                            cute.arch.sync_threads()
                            if warp < rows:
                                fence_acq_rel_gpu()
                            cute.arch.sync_threads()
                            if use_drain_recv and tid == Int32(0):
                                st_global_release_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.mlp_tile_pushed_off)
                                    )
                                    + Int64(tile_t) * Int64(128),
                                    (smem_flag[8] + Int32(1)),
                                )

                    if did_win_inline_p4 or (total_p4_batches <= grid_ctas):
                        p4_t = total_p4_batches
                    elif smem_flag[0] != Int32(0):
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            smem_flag[4] = grid_ctas + _atomic_add_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                                Int32(1),
                            )
                        cute.arch.sync_threads()
                        p4_t = smem_flag[4]
                    else:
                        p4_t = smem_flag[4]

            # Zero-HBM Parallel Overlapped Combine+Push+Recv+mHC+SMEM-EndNorm (zero-overshoot per-slot peel)!
            if use_p4_overlapped_drain:
                if my_rt_p4 < Int32(0):
                    if tid == Int32(0):
                        if can_peel_p4 and (total_p4_batches > Int32(0)):
                            found_rt = recv_ctas_p4
                            if k_recv_p4 > Int32(1):
                                s0_d = cta % Int32(self.num_tiles)
                                step_d = Int32(0)
                                while step_d < Int32(self.num_tiles):
                                    s_d = s0_d + step_d
                                    if s_d >= Int32(self.num_tiles):
                                        s_d -= Int32(self.num_tiles)
                                    h_addr_d = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.mlp_tile_pushed_off)
                                        + Int64(s_d) * Int64(128)
                                    )
                                    if _ld_global_cg_i32(h_addr_d) < (
                                        k_recv_p4 - Int32(1)
                                    ):
                                        h_got_d = _atomic_add_relaxed_gpu_i32(
                                            h_addr_d, Int32(1)
                                        )
                                        if h_got_d < (k_recv_p4 - Int32(1)):
                                            found_rt = (
                                                s_d * k_recv_p4 + Int32(1) + h_got_d
                                            )
                                            step_d = Int32(self.num_tiles)
                                    step_d += Int32(1)
                            smem_flag[5] = found_rt
                        else:
                            smem_flag[5] = _atomic_add_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                                Int32(1),
                            )
                    cute.arch.sync_threads()
                    my_rt_p4 = smem_flag[5]
                if my_rt_p4 < recv_ctas_p4:
                    tile_slot = my_rt_p4 // k_recv_p4
                    sub_p4 = my_rt_p4 % k_recv_p4
                    tile_t = tile_slot
                    if total_p4_batches > Int32(0):
                        if tid == Int32(0):
                            ep24_w = (smem_flag[8] + Int32(1)) & Int32(0x00FFFFFF)
                            smem_flag[6] = _spin_wait_ready_tile_u32(
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                )
                                + Int64(tile_slot) * Int64(4),
                                ep24_w,
                            )
                            if use_p3_sh_down_p4:
                                _spin_wait_eq_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                        cute.arch.sync_threads()
                        tile_t = smem_flag[6]
                    else:
                        if use_p3_sh_down_p4:
                            if tid == Int32(0):
                                _spin_wait_eq_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            cute.arch.sync_threads()

                    gen_p4_s = smem_flag[9].to(Uint32)
                    ep_mlp_s = (
                        gen_p4_s
                        if const_expr(self.ffn_only)
                        else (gen_p4_s + Uint32(1))
                    )
                    shard_p4_s = load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS)
                    region_b_p4_s = load_arg_i64(
                        args_ptr, W4A8_ARG_REGION_PACKS
                    ) * Int64(16)
                    ag_off_p4_s = load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS)
                    slot_table_mlp_s, bank_off_mlp_s = tile_ar_slot_and_bank_offset(
                        load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                        ep_mlp_s,
                        load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                        slot_mode,
                        self.num_banks,
                    )
                    eff_resid_mid_s = (
                        load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    ffn_post_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_post_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_FFN_POST_IN, Float32, 4),
                        24,
                    )
                    ffn_comb_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_comb_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_FFN_COMB_IN, Float32, 4),
                        24,
                    )
                    ffn_pre_s = _flat(
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4), 24
                    )
                    topk_ids_s = _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24)
                    topk_w_s = _flat(
                        _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                    )
                    fc2_base_s = Int64(work_ptr.toint()) + Int64(layout.fc2_routes_off)
                    sh_base_s = Int64(work_ptr.toint()) + Int64(layout.shared_out_off)
                    row_packs = Int64(self.hidden_size // 8)
                    pack_in_row_s = tile_t * Int32(TILE_PACKS) + lane
                    r_stride_p4 = k_recv_p4 * Int32(self.num_warps)
                    n_r_iters_p4 = (rows + r_stride_p4 - Int32(1)) // r_stride_p4
                    smem_row_b_p4 = (
                        Int32(2048) if const_expr(self.is_small_m) else Int32(4096)
                    )
                    keep_p4_smem = n_r_iters_p4 <= Int32(2)
                    need_loc_p4 = (
                        True
                        if const_expr(
                            (self.world_size == 1) or (self.mlp_transport == "oneshot")
                        )
                        else ((tile_t % Int32(self.world_size)) == rank)
                    )

                    if keep_p4_smem:
                        if n_r_iters_p4 == Int32(1):
                            r0 = sub_p4 * Int32(self.num_warps) + warp
                            x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if r0 < rows:
                                p0, p1, p2, p3 = self._combine_mlp_row_warp(
                                    fc2_base_s,
                                    sh_base_s,
                                    topk_ids_s,
                                    topk_w_s,
                                    r0,
                                    pack_in_row_s,
                                )
                                if const_expr(self.world_size > 1):
                                    pidx0 = Int64(r0) * row_packs + Int64(pack_in_row_s)
                                    if const_expr(self.mlp_transport == "oneshot"):
                                        tile_ar_push_pack_oneshot(
                                            slot_table_mlp_s,
                                            region_b_p4_s,
                                            shard_p4_s,
                                            bank_off_mlp_s,
                                            pidx0,
                                            p0,
                                            p1,
                                            p2,
                                            p3,
                                            rank,
                                            self.world_size,
                                        )
                                    else:
                                        tile_ar_push_pack_rs(
                                            slot_table_mlp_s,
                                            region_b_p4_s,
                                            shard_p4_s,
                                            bank_off_mlp_s,
                                            pidx0,
                                            tile_t,
                                            p0,
                                            p1,
                                            p2,
                                            p3,
                                            rank,
                                            self.world_size,
                                        )
                                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                    slot_table_mlp_s,
                                    region_b_p4_s,
                                    shard_p4_s,
                                    bank_off_mlp_s,
                                    ag_off_p4_s,
                                    r0,
                                    tile_t,
                                    lane,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    num_tiles=self.num_tiles,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.mlp_transport,
                                    wire_mode=self.mlp_wire_mode,
                                )
                            if const_expr(self.run_ffn_fn):
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                cute.arch.sync_threads()
                            if r0 < rows:
                                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                                    eff_resid_mid_s,
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_RESID_OUT, BFloat16
                                    ),
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16
                                    ),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16
                                    ),
                                    ffn_post_s,
                                    ffn_comb_s,
                                    ffn_pre_s,
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                        ),
                                        20,
                                    ),
                                    r0,
                                    tile_t,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=self.epilogue_mode,
                                    write_stream_mean=self.write_stream_mean,
                                    has_token_scale=False,
                                    store_y_pre=False,
                                )
                                st_shared_v4_u32(
                                    smem_base + (tid << Int32(4)), ry0, ry1, ry2, ry3
                                )
                        else:
                            # Pipelined 2-pass (M=65..128): push BOTH passes before polling PCIe (1 RTT!).
                            r_it_p = Int32(0)
                            while r_it_p < n_r_iters_p4:
                                r_p = (
                                    r_it_p * r_stride_p4
                                    + sub_p4 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_p < rows:
                                    p0, p1, p2, p3 = self._combine_mlp_row_warp(
                                        fc2_base_s,
                                        sh_base_s,
                                        topk_ids_s,
                                        topk_w_s,
                                        r_p,
                                        pack_in_row_s,
                                    )
                                    if const_expr(self.world_size > 1):
                                        pidx_p = Int64(r_p) * row_packs + Int64(
                                            pack_in_row_s
                                        )
                                        if const_expr(self.mlp_transport == "oneshot"):
                                            tile_ar_push_pack_oneshot(
                                                slot_table_mlp_s,
                                                region_b_p4_s,
                                                shard_p4_s,
                                                bank_off_mlp_s,
                                                pidx_p,
                                                p0,
                                                p1,
                                                p2,
                                                p3,
                                                rank,
                                                self.world_size,
                                            )
                                        else:
                                            tile_ar_push_pack_rs(
                                                slot_table_mlp_s,
                                                region_b_p4_s,
                                                shard_p4_s,
                                                bank_off_mlp_s,
                                                pidx_p,
                                                tile_t,
                                                p0,
                                                p1,
                                                p2,
                                                p3,
                                                rank,
                                                self.world_size,
                                            )
                                    if need_loc_p4:
                                        st_shared_v4_u32(
                                            smem_base
                                            + r_it_p * smem_row_b_p4
                                            + (tid << Int32(4)),
                                            p0,
                                            p1,
                                            p2,
                                            p3,
                                        )
                                r_it_p += Int32(1)
                            r_it_r = Int32(0)
                            while r_it_r < n_r_iters_p4:
                                r_r = (
                                    r_it_r * r_stride_p4
                                    + sub_p4 * Int32(self.num_warps)
                                    + warp
                                )
                                x0, x1, x2, x3 = (
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                if r_r < rows:
                                    s0, s1, s2, s3 = (
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                    )
                                    if need_loc_p4:
                                        s0, s1, s2, s3 = ld_shared_v4_u32(
                                            smem_base
                                            + r_it_r * smem_row_b_p4
                                            + (tid << Int32(4))
                                        )
                                    x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                        slot_table_mlp_s,
                                        region_b_p4_s,
                                        shard_p4_s,
                                        bank_off_mlp_s,
                                        ag_off_p4_s,
                                        r_r,
                                        tile_t,
                                        lane,
                                        s0,
                                        s1,
                                        s2,
                                        s3,
                                        num_tiles=self.num_tiles,
                                        rank=rank,
                                        world_size=self.world_size,
                                        transport=self.mlp_transport,
                                        wire_mode=self.mlp_wire_mode,
                                    )
                                if r_it_r == Int32(0) and const_expr(self.run_ffn_fn):
                                    if tid == Int32(0):
                                        _spin_wait_eq_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                            (smem_flag[8] + Int32(1)),
                                        )
                                    cute.arch.sync_threads()
                                if r_r < rows:
                                    ry0, ry1, ry2, ry3 = (
                                        mhc_post_update_contract_tile_warp(
                                            eff_resid_mid_s,
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_RESID_OUT, BFloat16
                                            ),
                                            _sptr(
                                                work_ptr,
                                                BFloat16,
                                                layout.y_pre_norm_off,
                                            ),
                                            _sptr(
                                                work_ptr, Float32, layout.tile_sq_off
                                            ),
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16
                                            ),
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16
                                            ),
                                            ffn_post_s,
                                            ffn_comb_s,
                                            ffn_pre_s,
                                            _flat(
                                                load_arg_ptr(
                                                    args_ptr,
                                                    W4A8_ARG_TOKEN_SCALE,
                                                    Float32,
                                                    4,
                                                ),
                                                20,
                                            ),
                                            r_r,
                                            tile_t,
                                            lane,
                                            x0,
                                            x1,
                                            x2,
                                            x3,
                                            hidden_size=self.hidden_size,
                                            num_tiles=self.num_tiles,
                                            epilogue_mode=self.epilogue_mode,
                                            write_stream_mean=self.write_stream_mean,
                                            has_token_scale=False,
                                            store_y_pre=False,
                                        )
                                    )
                                    st_shared_v4_u32(
                                        smem_base
                                        + r_it_r * smem_row_b_p4
                                        + (tid << Int32(4)),
                                        ry0,
                                        ry1,
                                        ry2,
                                        ry3,
                                    )
                                r_it_r += Int32(1)
                    else:
                        if const_expr(self.run_ffn_fn):
                            if tid == Int32(0):
                                _spin_wait_eq_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            cute.arch.sync_threads()
                        r = sub_p4 * Int32(self.num_warps) + warp
                        while r < rows:
                            p0, p1, p2, p3 = self._combine_mlp_row_warp(
                                fc2_base_s,
                                sh_base_s,
                                topk_ids_s,
                                topk_w_s,
                                r,
                                pack_in_row_s,
                            )
                            if const_expr(self.world_size > 1):
                                pidx = Int64(r) * row_packs + Int64(pack_in_row_s)
                                if const_expr(self.mlp_transport == "oneshot"):
                                    tile_ar_push_pack_oneshot(
                                        slot_table_mlp_s,
                                        region_b_p4_s,
                                        shard_p4_s,
                                        bank_off_mlp_s,
                                        pidx,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                                else:
                                    tile_ar_push_pack_rs(
                                        slot_table_mlp_s,
                                        region_b_p4_s,
                                        shard_p4_s,
                                        bank_off_mlp_s,
                                        pidx,
                                        tile_t,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                            x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                slot_table_mlp_s,
                                region_b_p4_s,
                                shard_p4_s,
                                bank_off_mlp_s,
                                ag_off_p4_s,
                                r,
                                tile_t,
                                lane,
                                p0,
                                p1,
                                p2,
                                p3,
                                num_tiles=self.num_tiles,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.mlp_transport,
                                wire_mode=self.mlp_wire_mode,
                            )
                            mhc_post_update_contract_tile_warp(
                                eff_resid_mid_s,
                                load_arg_ptr(args_ptr, W4A8_ARG_RESID_OUT, BFloat16),
                                _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(work_ptr, Float32, layout.tile_sq_off),
                                load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                                load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                                ffn_post_s,
                                ffn_comb_s,
                                ffn_pre_s,
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                    ),
                                    20,
                                ),
                                r,
                                tile_t,
                                lane,
                                x0,
                                x1,
                                x2,
                                x3,
                                hidden_size=self.hidden_size,
                                num_tiles=self.num_tiles,
                                epilogue_mode=self.epilogue_mode,
                                write_stream_mean=self.write_stream_mean,
                                has_token_scale=False,
                                store_y_pre=True,
                            )
                            r += r_stride_p4

                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        ec_d = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.mlp_tile_pushed_off)
                        ) + Int64(self.num_tiles * 128)
                        es_d = ec_d + Int64(128)
                        prev_d = _atomic_add_acq_rel_gpu_i32(ec_d, Int32(1))
                        if prev_d == recv_ctas_p4 - Int32(1):
                            _st_relaxed_gpu_i32(ec_d, Int32(0))
                            if const_expr(self.world_size > 1):
                                _spin_wait_eq_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.epoch_word_off)
                                    + Int64(256),
                                    smem_flag[8] + Int32(1),
                                )
                                tile_ar_advance_epoch_direct(
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_SIGNAL_PTRS, Int64, 8
                                    ),
                                    rank,
                                    smem_flag[9].to(Uint32),
                                    ar_delta,
                                    slot_mode,
                                )
                            st_global_release_i32(es_d, (smem_flag[8] + Int32(1)))
                        else:
                            _spin_wait_eq_i32(es_d, (smem_flag[8] + Int32(1)))
                    cute.arch.sync_threads()

                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                        emit_mxfp8_out = (
                            self.emit_next_mxfp8
                            and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                        )
                        if keep_p4_smem:
                            r_it_e = Int32(0)
                            while r_it_e < n_r_iters_p4:
                                r_end = (
                                    r_it_e * r_stride_p4
                                    + sub_p4 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_end < rows:
                                    end_ry0, end_ry1, end_ry2, end_ry3 = (
                                        ld_shared_v4_u32(
                                            smem_base
                                            + r_it_e * smem_row_b_p4
                                            + (tid << Int32(4))
                                        )
                                    )
                                    rmsnorm_mxfp8_tile_warp(
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_NORM_W, norm_dt
                                        ),
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_Y_NORM, BFloat16
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_NEXT_Y_FP8, Uint32
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_NEXT_Y_SF_ROWS, Uint8
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8
                                            ),
                                            32,
                                        ),
                                        r_end,
                                        tile_t,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_mxfp8=emit_mxfp8_out,
                                        emit_scale_rows=emit_mxfp8_out,
                                        emit_scale_mma=emit_mxfp8_out,
                                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                        use_reg_y=True,
                                        reg_y0=end_ry0,
                                        reg_y1=end_ry1,
                                        reg_y2=end_ry2,
                                        reg_y3=end_ry3,
                                    )
                                r_it_e += Int32(1)
                        else:
                            r_end = sub_p4 * Int32(self.num_warps) + warp
                            while r_end < rows:
                                rmsnorm_mxfp8_tile_warp(
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_NEXT_NORM_W, norm_dt
                                    ),
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_NEXT_Y_NORM, BFloat16
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_Y_FP8, Uint32
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_Y_SF_ROWS, Uint8
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8
                                        ),
                                        32,
                                    ),
                                    r_end,
                                    tile_t,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_mxfp8=emit_mxfp8_out,
                                    emit_scale_rows=emit_mxfp8_out,
                                    emit_scale_mma=emit_mxfp8_out,
                                    min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                )
                                r_end += r_stride_p4
                    if my_rt_p4 == Int32(0) and tid == Int32(0):
                        _spin_wait_eq_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.epoch_word_off)
                            + Int64(256),
                            smem_flag[8] + Int32(1),
                        )
                        st_global_release_i32(
                            (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off)),
                            (smem_flag[8] + Int32(1)),
                        )
                else:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
            elif use_drain_recv:
                if tid == Int32(0):
                    smem_flag[5] = _atomic_add_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                        Int32(1),
                    )
                cute.arch.sync_threads()
                rt = smem_flag[5]
                if rt < recv_ctas_p4:
                    tile_t = rt // k_recv_p4
                    sub_p4 = rt % k_recv_p4
                    if tid == Int32(0):
                        _spin_wait_eq_i32(
                            (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.mlp_tile_pushed_off)
                            )
                            + Int64(tile_t) * Int64(128),
                            (smem_flag[8] + Int32(1)),
                        )
                        if const_expr(self.run_ffn_fn):
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                    cute.arch.sync_threads()
                    gen_p4_s = smem_flag[9].to(Uint32)
                    ep_mlp_s = (
                        gen_p4_s
                        if const_expr(self.ffn_only)
                        else (gen_p4_s + Uint32(1))
                    )
                    shard_p4_s = load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS)
                    region_b_p4_s = load_arg_i64(
                        args_ptr, W4A8_ARG_REGION_PACKS
                    ) * Int64(16)
                    ag_off_p4_s = load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS)
                    slot_table_mlp_s, bank_off_mlp_s = tile_ar_slot_and_bank_offset(
                        load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                        ep_mlp_s,
                        load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                        slot_mode,
                        self.num_banks,
                    )
                    eff_resid_mid_s = (
                        load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    ffn_post_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_post_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_FFN_POST_IN, Float32, 4),
                        24,
                    )
                    ffn_comb_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_comb_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, W4A8_ARG_FFN_COMB_IN, Float32, 4),
                        24,
                    )
                    ffn_pre_s = _flat(
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4), 24
                    )
                    row_packs = Int64(self.hidden_size // 8)
                    mlp_loc_base = Int64(work_ptr.toint()) + Int64(layout.mlp_local_off)
                    r_stride_p4 = k_recv_p4 * Int32(self.num_warps)
                    r = sub_p4 * Int32(self.num_warps) + warp
                    while r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            tile_t * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            mlp_loc_base + pidx * Int64(16)
                        )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table_mlp_s,
                            region_b_p4_s,
                            shard_p4_s,
                            bank_off_mlp_s,
                            ag_off_p4_s,
                            r,
                            tile_t,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                            wire_mode=self.mlp_wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            eff_resid_mid_s,
                            load_arg_ptr(args_ptr, W4A8_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                            ffn_post_s,
                            ffn_comb_s,
                            ffn_pre_s,
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                ),
                                20,
                            ),
                            r,
                            tile_t,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                        )
                        r += r_stride_p4
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        ec_d = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.mlp_tile_pushed_off)
                        ) + Int64(self.num_tiles * 128)
                        es_d = ec_d + Int64(128)
                        prev_d = _atomic_add_acq_rel_gpu_i32(ec_d, Int32(1))
                        if prev_d == recv_ctas_p4 - Int32(1):
                            _st_relaxed_gpu_i32(ec_d, Int32(0))
                            if const_expr(self.world_size > 1):
                                _spin_wait_eq_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.epoch_word_off)
                                    + Int64(256),
                                    smem_flag[8] + Int32(1),
                                )
                                tile_ar_advance_epoch_direct(
                                    load_arg_ptr(
                                        args_ptr, W4A8_ARG_SIGNAL_PTRS, Int64, 8
                                    ),
                                    rank,
                                    smem_flag[9].to(Uint32),
                                    ar_delta,
                                    slot_mode,
                                )
                            st_global_release_i32(es_d, (smem_flag[8] + Int32(1)))
            elif not use_inline_recv_p4:
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    7,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                gen_p4_f = smem_flag[9].to(Uint32)
                ep_mlp_f = (
                    gen_p4_f if const_expr(self.ffn_only) else (gen_p4_f + Uint32(1))
                )
                shard_p4_f = load_arg_i64(args_ptr, W4A8_ARG_SHARD_PACKS)
                region_b_p4_f = load_arg_i64(args_ptr, W4A8_ARG_REGION_PACKS) * Int64(
                    16
                )
                ag_off_p4_f = load_arg_i64(args_ptr, W4A8_ARG_AG_OFF_PACKS)
                slot_table_mlp_f, bank_off_mlp_f = tile_ar_slot_and_bank_offset(
                    load_arg_ptr(args_ptr, W4A8_ARG_PEER_PTRS, Int64, 8),
                    ep_mlp_f,
                    load_arg_i64(args_ptr, W4A8_ARG_BANK_STRIDE_PACKS),
                    slot_mode,
                    self.num_banks,
                )
                eff_resid_mid_f = (
                    load_arg_ptr(args_ptr, W4A8_ARG_RESID_IN, BFloat16)
                    if const_expr(self.ffn_only)
                    else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                )
                ffn_post_f = _flat(
                    _sptr(work_ptr, Float32, layout.ffn_post_off)
                    if const_expr(self.run_ffn_fn)
                    else load_arg_ptr(args_ptr, W4A8_ARG_FFN_POST_IN, Float32, 4),
                    24,
                )
                ffn_comb_f = _flat(
                    _sptr(work_ptr, Float32, layout.ffn_comb_off)
                    if const_expr(self.run_ffn_fn)
                    else load_arg_ptr(args_ptr, W4A8_ARG_FFN_COMB_IN, Float32, 4),
                    24,
                )
                ffn_pre_f = _flat(
                    load_arg_ptr(args_ptr, W4A8_ARG_NEXT_PRE_MIX, Float32, 4), 24
                )
                row_packs = Int64(self.hidden_size // 8)
                mlp_loc_base = Int64(work_ptr.toint()) + Int64(layout.mlp_local_off)
                tile_t = cta
                while tile_t < Int32(self.num_tiles):
                    r = warp
                    while r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            tile_t * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            mlp_loc_base + pidx * Int64(16)
                        )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table_mlp_f,
                            region_b_p4_f,
                            shard_p4_f,
                            bank_off_mlp_f,
                            ag_off_p4_f,
                            r,
                            tile_t,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                            wire_mode=self.mlp_wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            eff_resid_mid_f,
                            load_arg_ptr(args_ptr, W4A8_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, W4A8_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, W4A8_ARG_HEAD_HIDDEN, BFloat16),
                            ffn_post_f,
                            ffn_comb_f,
                            ffn_pre_f,
                            _flat(
                                load_arg_ptr(
                                    args_ptr, W4A8_ARG_TOKEN_SCALE, Float32, 4
                                ),
                                20,
                            ),
                            r,
                            tile_t,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                        )
                        r += Int32(self.num_warps)
                    tile_t += grid_ctas

        # Unified Fused EndNorm + Zero-Atomic Direct Epoch Advance (zero Barrier 5!) for SmallM M<=8!
        if do_fused_end:
            end_tile_t = smem_flag[6]
            end_bar_target = Int32(self.num_tiles)
            if const_expr(
                (self.epilogue_mode != EPILOGUE_POST_ONLY) or (self.world_size > 1)
            ):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    ec_addr = (
                        Int64(scratch_ptr.toint()) + Int64(layout.mlp_tile_pushed_off)
                    ) + Int64(self.num_tiles * 128)
                    es_addr = ec_addr + Int64(128)
                    prev_e = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                    if prev_e == end_bar_target - Int32(1):
                        _st_relaxed_gpu_i32(ec_addr, Int32(0))
                        # 100% of Lamport slots are now consumed & cleared -> single winning CTA advances EPOCH!
                        if const_expr(self.world_size > 1):
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.epoch_word_off)
                                + Int64(256),
                                smem_flag[8] + Int32(1),
                            )
                            tile_ar_advance_epoch_direct(
                                load_arg_ptr(args_ptr, W4A8_ARG_SIGNAL_PTRS, Int64, 8),
                                rank,
                                smem_flag[9].to(Uint32),
                                ar_delta,
                                slot_mode,
                            )
                        st_global_release_i32(es_addr, (smem_flag[8] + Int32(1)))
                    else:
                        _spin_wait_eq_i32(es_addr, (smem_flag[8] + Int32(1)))
                cute.arch.sync_threads()
            # Early PDL release BEFORE rmsnorm_mxfp8_tile_warp so qkv_a overlaps epilogue!
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                emit_mxfp8_out = (
                    self.emit_next_mxfp8
                    and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                )
                end_ry0, end_ry1, end_ry2, end_ry3 = ld_shared_v4_u32(
                    smem_base + (tid << Int32(4))
                )
                if warp < rows:
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_NORM_W, norm_dt),
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_NORM, BFloat16),
                        _flat(load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_FP8, Uint32), 32),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_ROWS, Uint8), 32
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8), 32
                        ),
                        warp,
                        end_tile_t,
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=emit_mxfp8_out,
                        emit_scale_rows=emit_mxfp8_out,
                        emit_scale_mma=emit_mxfp8_out,
                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                        use_reg_y=True,
                        reg_y0=end_ry0,
                        reg_y1=end_ry1,
                        reg_y2=end_ry2,
                        reg_y3=end_ry3,
                    )
                if const_expr(self.num_warps == 4) and ((warp + Int32(4)) < rows):
                    end1_ry0, end1_ry1, end1_ry2, end1_ry3 = ld_shared_v4_u32(
                        smem_base + Int32(2048) + (tid << Int32(4))
                    )
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_NORM_W, norm_dt),
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_NORM, BFloat16),
                        _flat(load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_FP8, Uint32), 32),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_ROWS, Uint8), 32
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8), 32
                        ),
                        warp + Int32(4),
                        end_tile_t,
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=emit_mxfp8_out,
                        emit_scale_rows=emit_mxfp8_out,
                        emit_scale_mma=emit_mxfp8_out,
                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                        use_reg_y=True,
                        reg_y0=end1_ry0,
                        reg_y1=end1_ry1,
                        reg_y2=end1_ry2,
                        reg_y3=end1_ry3,
                    )
            if end_tile_t == Int32(0) and tid == Int32(0):
                _spin_wait_eq_i32(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.epoch_word_off)
                    + Int64(256),
                    smem_flag[8] + Int32(1),
                )
                st_global_release_i32(
                    (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off)),
                    (smem_flag[8] + Int32(1)),
                )
        elif fuse_end_norm and (not use_p4_overlapped_drain):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        if not fuse_end_norm:
            if use_drain_recv:
                # Zero-Barrier-5 wait: all 20*k_recv_p4 drain receivers finished RS+AG+mHC and
                # winning receiver advanced Lamport epoch directly!
                if tid == Int32(0):
                    es_d = (
                        Int64(scratch_ptr.toint()) + Int64(layout.mlp_tile_pushed_off)
                    ) + Int64((self.num_tiles + 1) * 128)
                    _spin_wait_eq_i32(es_d, (smem_flag[8] + Int32(1)))
                cute.arch.sync_threads()
            else:
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    5,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                if cta == Int32(0) and tid == Int32(0):
                    if const_expr(self.world_size > 1):
                        tile_ar_advance_epoch_direct(
                            load_arg_ptr(args_ptr, W4A8_ARG_SIGNAL_PTRS, Int64, 8),
                            rank,
                            smem_flag[9].to(Uint32),
                            ar_delta,
                            slot_mode,
                        )

            # Early PDL release BEFORE rmsnorm_mxfp8_tile_warp!
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                emit_mxfp8_out = (
                    self.emit_next_mxfp8
                    and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                )
                total_out_tiles = rows * Int32(self.num_tiles)
                ot = cta * Int32(self.num_warps) + warp
                ot_step = grid_ctas * Int32(self.num_warps)
                while ot < total_out_tiles:
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_NORM_W, norm_dt),
                        load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_NORM, BFloat16),
                        _flat(load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_FP8, Uint32), 32),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_ROWS, Uint8), 32
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, W4A8_ARG_NEXT_Y_SF_MMA, Uint8), 32
                        ),
                        ot // Int32(self.num_tiles),
                        ot % Int32(self.num_tiles),
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=emit_mxfp8_out,
                        emit_scale_rows=emit_mxfp8_out,
                        emit_scale_mma=emit_mxfp8_out,
                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                    )
                    ot += ot_step

            if cta == Int32(0) and tid == Int32(0):
                _spin_wait_eq_i32(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.epoch_word_off)
                    + Int64(256),
                    smem_flag[8] + Int32(1),
                )
                st_global_release_i32(
                    (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off)),
                    (smem_flag[8] + Int32(1)),
                )


class W4A8DecodeFfnKernel(W4A8DecodeLayerKernel):
    """Standalone FFN-only persistent W4A8 MXFP4 decode kernel (Phases 2-4)."""

    def __init__(self, **kwargs) -> None:
        kwargs["ffn_only"] = True
        super().__init__(**kwargs)


class _CompiledW4A8DecodeBundle:
    """Cached rank- and phase-independent compiled W4A8 decode cubin bundle."""

    def __init__(self, compiled, kernel, layout, measured_bpsm, resolved_pack):
        self.compiled = compiled
        self.kernel = kernel
        self.layout = layout
        self.measured_bpsm = measured_bpsm
        self.resolved_pack = resolved_pack


@program_cache(scope="preparation")
def _compile_w4a8_decode_cubin(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    inter_local: int = 576,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 4,
    max_tokens: int = 16,
    weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    csf_inline: bool = False,
    transport: str = "oneshot",
    mlp_transport: str | None = None,
    wire_mode: str = "bf16",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    write_stream_mean: bool = False,
    has_token_scale: bool = False,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_is_bf16: bool = False,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    swiglu_limit: float | None = None,
    emit_next_mxfp8: bool = True,
    num_banks: int = LAMPORT_NUM_BANKS,
    ffn_only: bool = False,
    use_pdl: bool = True,
):
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    eff_mlp_transport = transport if mlp_transport is None else str(mlp_transport)
    kernel_cls = W4A8DecodeFfnKernel if ffn_only else W4A8DecodeLayerKernel
    kernel = kernel_cls(
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=world_size,
        rank=0,
        max_tokens=max_tokens,
        weight_pack=resolved_pack,
        csf_inline=csf_inline,
        transport=transport,
        mlp_transport=eff_mlp_transport,
        wire_mode=wire_mode,
        epilogue_mode=epilogue_mode,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        has_token_scale=has_token_scale,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        emit_next_mxfp8=emit_next_mxfp8,
        device_slot_selection=True,
        slot_bias=0,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    fake_args = (
        *(
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
            for _ in range(W4A8_ARG_NUM_PTRS)
        ),
        *(Int64(0) for _ in range(W4A8_ARG_NUM_SCALARS)),
        make_ptr(
            Uint8, 256, cute.AddressSpace.gmem, assumed_align=256
        ),  # scratch (sync)
        make_ptr(
            Uint8, 512, cute.AddressSpace.gmem, assumed_align=256
        ),  # work_scratch (data)
        Float32(1.0),  # routed_scaling_factor
        Int32(1),  # rows
        Int32(local_groups),  # active_wo_groups
        Int32(0),  # rank
        Int32(1),  # slot_mode
        Int32(1),  # grid_ctas
    )
    key = (
        hidden_size,
        inter_local,
        experts,
        top_k,
        local_groups,
        rank_dim,
        group_width,
        shared_inter,
        world_size,
        max_tokens,
        resolved_pack,
        csf_inline,
        transport,
        eff_mlp_transport,
        wire_mode,
        epilogue_mode,
        has_attn_fn,
        run_ffn_fn,
        write_stream_mean,
        has_token_scale,
        fuse_inv_rope,
        head_dim,
        nope_dim,
        rope_dim,
        fn_is_bf16,
        norm_is_bf16,
        score_func,
        renormalize,
        has_correction_bias,
        has_image_bias,
        has_valid_tokens,
        bias_is_bf16,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        swiglu_limit,
        emit_next_mxfp8,
        num_banks,
        ffn_only,
        use_pdl,
    )
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake_args,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "decode.w4a8_ffn" if ffn_only else "decode.w4a8_layer", 103, key
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kernel.max_rregcount}",
        )
    tag_compiled_w4a8_weight_pack(compiled, resolved_pack)
    layout = kernel.scratch_layout()
    measured_bpsm = query_persistent_blocks_per_sm(
        compiled, threads=kernel.threads, dynamic_smem_bytes=0
    )
    bundle = _CompiledW4A8DecodeBundle(
        compiled, kernel, layout, measured_bpsm, resolved_pack
    )
    return attach_programs(bundle, compiled)


@program_cache(scope="preparation")
def compile_w4a8_decode_layer(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    inter_local: int = 576,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 4,
    rank: int = 0,
    max_tokens: int = 16,
    weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    csf_inline: bool = False,
    transport: str = "oneshot",
    mlp_transport: str | None = None,
    wire_mode: str = "bf16",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    write_stream_mean: bool = False,
    has_token_scale: bool = False,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_is_bf16: bool = False,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    swiglu_limit: float | None = None,
    emit_next_mxfp8: bool = True,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
    ffn_only: bool = False,
    use_pdl: bool = True,
):
    """Compile and cache a W4A8 persistent decode layer runner with residency & weight-pack checks."""
    bundle = _compile_w4a8_decode_cubin(
        ordinal,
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
        weight_pack=weight_pack,
        csf_inline=csf_inline,
        transport=transport,
        mlp_transport=mlp_transport,
        wire_mode=wire_mode,
        epilogue_mode=epilogue_mode,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        has_token_scale=has_token_scale,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        emit_next_mxfp8=emit_next_mxfp8,
        num_banks=num_banks,
        ffn_only=ffn_only,
        use_pdl=use_pdl,
    )
    compiled = bundle.compiled
    kernel = bundle.kernel
    layout = bundle.layout
    measured_bpsm = bundle.measured_bpsm
    if measured_bpsm is None and torch.cuda.is_initialized():
        measured_bpsm = query_persistent_blocks_per_sm(
            compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=False
        )
        if measured_bpsm is not None:
            bundle.measured_bpsm = measured_bpsm
    resolved_pack = bundle.resolved_pack
    rank_i32 = int(rank)
    slot_mode_i32 = encode_slot_mode(device_slot_selection, slot_bias)

    def _p(t: torch.Tensor | None, fallback_addr: int) -> int:
        return int(t.data_ptr()) if t is not None else int(fallback_addr)

    def run(
        *,
        attn_out: torch.Tensor,
        resid_in: torch.Tensor,
        resid_out: torch.Tensor,
        w13_rp: torch.Tensor,
        w13_sfb: torch.Tensor,
        alpha13: torch.Tensor,
        w2_rp: torch.Tensor,
        w2_sfb: torch.Tensor,
        alpha2: torch.Tensor,
        router_w: torch.Tensor,
        scratch: torch.Tensor,
        work_scratch: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        cos_sin: torch.Tensor | None = None,
        wo_a_w: torch.Tensor | None = None,
        wo_a_s: torch.Tensor | None = None,
        wo_b_w: torch.Tensor | None = None,
        wo_b_s: torch.Tensor | None = None,
        attn_fn: torch.Tensor | None = None,
        attn_scale: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        attn_post_in: torch.Tensor | None = None,
        attn_comb_in: torch.Tensor | None = None,
        attn_pre_in: torch.Tensor | None = None,
        ffn_norm_w: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        ffn_fn: torch.Tensor | None = None,
        ffn_scale: torch.Tensor | None = None,
        ffn_bias: torch.Tensor | None = None,
        ffn_post_in: torch.Tensor | None = None,
        ffn_comb_in: torch.Tensor | None = None,
        next_norm_w: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        sh_gu_w: torch.Tensor | None = None,
        sh_gu_s: torch.Tensor | None = None,
        sh_down_w: torch.Tensor | None = None,
        sh_down_s: torch.Tensor | None = None,
        next_y_norm: torch.Tensor | None = None,
        next_y_fp8: torch.Tensor | None = None,
        next_y_sf_rows: torch.Tensor | None = None,
        next_y_sf_mma: torch.Tensor | None = None,
        next_pre_mix: torch.Tensor | None = None,
        stream_mean: torch.Tensor | None = None,
        head_hidden: torch.Tensor | None = None,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        slot_mode: int | None = None,
        routed_scaling_factor: float = 1.0,
        active_wo_groups: int | None = None,
        stream=None,
    ) -> None:
        m = int(resid_in.shape[0])
        if m == 0:
            return
        if m > kernel.max_tokens:
            raise ValueError(
                f"batch size {m} exceeds compiled W4A8 decode capacity {kernel.max_tokens}"
            )
        if kernel.world_size > 1 and (
            int(peer_table_address) <= 0
            or int(signal_table_address) <= 0
            or int(shard_packs) <= 0
            or int(region_packs) <= 0
        ):
            raise ValueError(
                "W4A8DecodeLayerKernel with world_size > 1 requires positive "
                "peer_table_address, signal_table_address, shard_packs, and region_packs"
            )
        if work_scratch is None:
            if scratch.numel() * scratch.element_size() < layout.total_bytes:
                raise ValueError(
                    f"decode scratch ({scratch.numel() * scratch.element_size()} B) < "
                    f"required {layout.total_bytes} B"
                )
            work_addr = int(scratch.data_ptr()) + int(layout.sync_bytes)
        else:
            if scratch.numel() * scratch.element_size() < layout.sync_bytes:
                raise ValueError(
                    f"decode sync scratch ({scratch.numel() * scratch.element_size()} B) < "
                    f"required {layout.sync_bytes} B"
                )
            if work_scratch.numel() * work_scratch.element_size() < layout.work_bytes:
                raise ValueError(
                    f"decode work scratch ({work_scratch.numel() * work_scratch.element_size()} B) < "
                    f"required {layout.work_bytes} B"
                )
            work_addr = int(work_scratch.data_ptr())
        measured_bpsm = bundle.measured_bpsm
        if measured_bpsm is None and torch.cuda.is_initialized():
            measured_bpsm = query_persistent_blocks_per_sm(
                compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=True
            )
            if measured_bpsm is not None:
                bundle.measured_bpsm = measured_bpsm
                run.measured_blocks_per_sm = measured_bpsm
        if measured_bpsm == 0:
            raise RuntimeError(
                "W4A8DecodeLayerKernel reported 0 active blocks/SM; refusing persistent launch"
            )
        if (
            measured_bpsm is None
            and torch.cuda.is_initialized()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "W4A8DecodeLayerKernel occupancy is unmeasured during CUDA graph capture; "
                "call load_programs() or run one eager warmup launch before capturing"
            )
        active_sms = get_active_sm_count(ordinal, stream=stream)
        bpsm = (
            min(kernel.target_ctas_per_sm, measured_bpsm)
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )
        grid_ctas = max(1, int(active_sms) * int(bpsm))
        eff_wo_groups = (
            kernel.local_groups if active_wo_groups is None else int(active_wo_groups)
        )
        cs_stride = (
            int(cos_sin.stride(0)) if cos_sin is not None and cos_sin.ndim >= 2 else 0
        )
        fb = work_addr + int(layout.wo_tmp_off)
        fb_pre_mix = work_addr + int(layout.attn_pre_off)
        ptr_addrs = (
            int(peer_table_address),
            int(signal_table_address),
            int(attn_out.data_ptr()),
            _p(positions, fb),
            _p(cos_sin, fb),
            _p(wo_a_w, fb),
            _p(wo_a_s, fb),
            _p(wo_b_w, fb),
            _p(wo_b_s, fb),
            int(resid_in.data_ptr()),
            _p(attn_fn, fb),
            _p(attn_scale, fb),
            _p(attn_bias, fb),
            _p(attn_post_in, fb),
            _p(attn_comb_in, fb),
            _p(attn_pre_in, fb),
            _p(ffn_norm_w, fb),
            _p(token_scale, fb),
            _p(ffn_fn, fb),
            _p(ffn_scale, fb),
            _p(ffn_bias, fb),
            _p(ffn_post_in, fb),
            _p(ffn_comb_in, fb),
            _p(next_norm_w, fb),
            int(router_w.data_ptr()),
            _p(correction_bias, fb),
            _p(image_bias, fb),
            _p(image_mask, fb),
            _p(num_valid_tokens, fb),
            int(w13_rp.data_ptr()),
            int(w13_sfb.data_ptr()),
            int(alpha13.data_ptr()),
            int(w2_rp.data_ptr()),
            int(w2_sfb.data_ptr()),
            int(alpha2.data_ptr()),
            _p(sh_gu_w, fb),
            _p(sh_gu_s, fb),
            _p(sh_down_w, fb),
            _p(sh_down_s, fb),
            int(resid_out.data_ptr()),
            _p(next_y_norm, fb),
            _p(next_y_fp8, fb),
            _p(next_y_sf_rows, fb),
            _p(next_y_sf_mma, fb),
            _p(next_pre_mix, fb_pre_mix),
            _p(stream_mean, fb),
            _p(head_hidden, fb),
        )
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        run_compiled(
            compiled,
            (
                *(
                    make_ptr(Uint8, addr, cute.AddressSpace.gmem, assumed_align=1)
                    for addr in ptr_addrs
                ),
                Int64(shard_packs),
                Int64(region_packs),
                Int64(bank_stride_packs),
                Int64(ag_off_packs),
                Int64(cs_stride),
                make_ptr(
                    Uint8, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=256
                ),
                make_ptr(Uint8, work_addr, cute.AddressSpace.gmem, assumed_align=256),
                Float32(routed_scaling_factor),
                Int32(m),
                Int32(eff_wo_groups),
                Int32(rank_i32),
                Int32(slot_mode_i32 if slot_mode is None else int(slot_mode)),
                Int32(grid_ctas),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    def _refresh_measured_bpsm() -> int | None:
        if not torch.cuda.is_initialized():
            return bundle.measured_bpsm
        bpsm_q = query_persistent_blocks_per_sm(
            compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=False
        )
        if bpsm_q is not None:
            bundle.measured_bpsm = bpsm_q
            run.measured_blocks_per_sm = bpsm_q
        return bundle.measured_bpsm

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = measured_bpsm
    run._refresh_measured_bpsm = _refresh_measured_bpsm
    run.weight_pack = resolved_pack
    tag_compiled_w4a8_weight_pack(run, resolved_pack)
    return attach_programs(run, compiled)


__all__ = [
    "GB202_MID_M_MAX_REGS",
    "GB202_MID_M_MAX_TOKENS",
    "GB202_MID_M_SMEM_LIMIT",
    "GB202_SMALL_M_MAX_REGS",
    "GB202_SMALL_M_MAX_TOKENS",
    "GB202_SMALL_M_SMEM_LIMIT",
    "W4A8DecodeFfnKernel",
    "W4A8DecodeLayerKernel",
    "W4A8DecodeScratchLayout",
    "compile_w4a8_decode_layer",
    "compute_w4a8_decode_scratch_layout",
    "configure_l2_persistence",
    "init_w4a8_decode_scratch",
    "query_persistent_blocks_per_sm",
]
