"""Single-launch SM120 fused BF16 Router GEMV + Top-K with PDL weight prefetch.

For decode, verify, and draft batches (``M <= 32``, ``H % 64 == 0``,
``1 <= E <= 1024``, ``1 <= K <= 32``), fuses the router linear projection
``x @ weight.T`` and Top-K selection (``sigmoid`` / ``softmax`` /
``sqrtsoftplus``, optional ``correction_bias``, ``image_correction_bias`` +
``image_mask``, ``num_valid_tokens``, renormalization, and
``routed_scaling_factor``) into a single CUDA-graph-safe CuTe DSL launch:

1. Launches with SM120 PDL (``use_pdl=True``) and prefetches up to 2 K-chunks
   per warp of the immutable BF16 router weights directly into registers via
   streaming ``ld.global.L1::no_allocate.L2::evict_first`` (256-bit on
   32-byte-aligned weights, 128-bit fallback on 16-byte-aligned views) before
   ``griddepcontrol.wait``. On SM120 with
   DSMEM clusters (``H=5120, E=384, split_k=4`` -> 96 CTAs in 24 4-CTA
   clusters, 10 warps/CTA, ``chunks_per_warp=2``), 100% of the 3.93 MB router
   weight matrix prefetches into registers over idle GDDR7 during the preceding
   ``ClusterMhcAllReducePostYNorm`` spin-wait.
2. After ``griddepcontrol.wait``, reads L2-resident activations via coherent
   ``ld.global.v4.u32``, executes BF16 ``m16n8k16`` Tensor Core MMAs, reduces
   split-K partials in-cluster via DSMEM ``ld_dsm_v4_f32`` (or global scratch
   when DSMEM clusters are unavailable), writes finalized FP32
   ``router_logits`` via 128-bit ``st.global.v4.f32``, and executes a
   deadlock-free GPU-scope release-acquire atomic arrival on a caller-owned
   self-resetting ``arrive_counter``.
3. The last-arriving cluster (1 CTA for ``max_rows <= warps``, or all ``split_k``
   cluster CTAs via DSMEM flag broadcast for ``max_rows > warps``) reads finalized
   ``router_logits`` from L2 across warps in parallel, computes bit-exact
   IEEE-754 descending-ID tie-broken Top-K (matching
   ``b12x.moe._shared.routing.route_topk``), and emits
   ``griddepcontrol.launch_dependents`` for downstream MoE kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs, load_programs, planning
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_f32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_AUTO_CLUSTER_SIZES,
    SM120_DSMEM_CLUSTER_SIZES,
    _is_no_compile_phase,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    CandidateResourceIneligibleError,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparedCall,
)

from ._fused_router_topk_tuning import (
    CHUNK_K as _CHUNK_K,
    DSMEM_MAX_WARPS as _DSMEM_MAX_WARPS,
    FUSED_ROUTER_TOPK_MAX_EXPERTS,
    FUSED_ROUTER_TOPK_MAX_K,
    FUSED_ROUTER_TOPK_MAX_ROWS,
    FusedRouterTopKConfig,
    FusedRouterTopKQuery,
    LANES as _LANES,
    MAX_TUNABLE_WARPS as _MAX_TUNABLE_WARPS,
    MAX_WARPS as _MAX_WARPS,
    TUNING,
    _dsmem_env_disabled,
    _fused_router_dsmem_smem_bytes,
    _fused_router_topk_compile_key,
    _select_warps,
    fused_router_topk_sm_budget,
    fused_router_topk_split_k,
)


@dsl_user_op
def _ld_global_noalloc_evict_first_v8_b32_pinned(addr: Int64, *, loc=None, ip=None):
    """Side-effecting 256-bit streaming global load with L1::no_allocate and L2::evict_first.

    ``has_side_effects=True`` preserves instruction ordering across ``griddepcontrol.wait``
    so Stage 1 prologue loads remain ahead of PDL synchronization and Stage 2 loads stay
    after it.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_noalloc_evict_first_v4_u32_pinned(addr: Int64, *, loc=None, ip=None):
    """Side-effecting 128-bit streaming global load with L1::no_allocate and L2::evict_first."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
        "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], p; }",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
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


@dsl_user_op
def _prefetch_global_l2(addr: Int64, *, loc=None, ip=None) -> None:
    """Prefetch cache line into L2 ahead of griddepcontrol.wait."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Coalesced 128-bit read-only FP32 load (for correction_bias / image_bias)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Coalesced 128-bit L2-coherent FP32 load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    """SM120 PDL wait barrier pinned strictly after prefetched weight loads."""
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;\n\tgriddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    """GPU-scope release-acquire memory fence ordering cross-CTA global stores/loads."""
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_acq_rel_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """GPU-scope release-acquire int32 atomic add; returns previous value."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    """GPU-scope relaxed int32 store (last CTA resets arrive_counter to 0)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _max_u64(a: Uint64, b: Uint64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint64(a).ir_value(loc=loc, ip=ip),
                Uint64(b).ir_value(loc=loc, ip=ip),
            ],
            "max.u64 $0, $1, $2;",
            "=l,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_reduce_max_u64(val: Uint64, *, loc=None, ip=None) -> Uint64:
    """Full 32-lane warp max over unsigned 64-bit packed (key_u32 << 16 | id)."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Uint64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .u64 acc, peer;
                .reg .u32 lo, hi, plo, phi;
                mov.u64 acc, $1;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 16, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 16, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 8, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 8, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 4, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 4, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 2, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 1, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 1, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 $0, acc, peer;
            }""",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_u64_key_id(key_u32: Uint32, expert_id: Int32, *, loc=None, ip=None) -> Uint64:
    """Pack ``(uint64(key_u32) << 16) | uint64(expert_id & 0xFFFF)``."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint32(key_u32).ir_value(loc=loc, ip=ip),
                Int32(expert_id).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u64 hi, lo;
                cvt.u64.u32 hi, $1;
                shl.b64 hi, hi, 16;
                cvt.u64.u32 lo, $2;
                and.b64 lo, lo, 0xffff;
                or.b64 $0, hi, lo;
            }""",
            "=l,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_dsm_i32(
    smem_addr: Int32, peer_rank: Int32, val: Int32, *, loc=None, ip=None
) -> None:
    """Store one int32 scalar into a peer CTA's shared memory via DSMEM."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int32(peer_rank).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .u32 raddr;
            mapa.shared::cluster.u32 raddr, $0, $1;
            st.shared::cluster.s32 [raddr], $2;
        }""",
        "r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _warp_reduce_sum_f32(val: Float32) -> Float32:
    val = val + cute.arch.shuffle_sync_bfly(val, offset=16)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=8)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=4)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=2)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=1)
    return val


@cute.jit
def _warp_reduce_max_f32(val: Float32) -> Float32:
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=16))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=8))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=4))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=2))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=1))
    return val


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(40),)))


def _fused_router_auto_dsmem(
    ordinal: int,
    hidden: int,
    experts: int,
    max_rows: int,
    split_k: int,
    *,
    warps: int | None = None,
) -> bool:
    """Return True when automatic SM120 DSMEM cluster split-K is eligible and single-wave."""
    if get_sm_version(ordinal) != 120:
        return False
    hidden = int(hidden)
    experts = int(experts)
    max_rows = int(max_rows)
    split_k = int(split_k)
    if (
        hidden <= 0
        or hidden % _CHUNK_K != 0
        or experts <= 0
        or max_rows <= 0
        or split_k not in SM120_DSMEM_AUTO_CLUSTER_SIZES
    ):
        return False
    total_chunks = hidden // _CHUNK_K
    if total_chunks % split_k != 0:
        return False
    chunks_per_split = total_chunks // split_k
    if warps is None:
        eff_warps = _select_warps(chunks_per_split, use_dsmem=True)
    else:
        if isinstance(warps, bool) or not isinstance(warps, int):
            return False
        if not 1 <= warps <= _MAX_TUNABLE_WARPS or chunks_per_split % warps != 0:
            return False
        eff_warps = warps
    n_blocks = (experts + 15) // 16
    max_m_tiles = (max_rows + 7) // 8
    experts_per_lane = (experts + 31) // 32
    est_regs = max(48 + 10 * max_m_tiles, 48 + 4 * experts_per_lane)
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=eff_warps,
        max_rows=max_rows,
        n_tiles=1,
        estimated_regs_per_thread=est_regs,
        max_rows_for_split4=None,
        env_var=None,
    )


def fused_router_topk_partials_shape(
    max_rows: int, experts: int, split_k: int
) -> tuple[int, int, int, int]:
    """Return caller-owned FP32 partials shape ``(ceil(E/16), split_k, max_rows, 16)``."""
    return ((int(experts) + 15) // 16, int(split_k), int(max_rows), 16)


def fused_router_topk_counter_shape(experts: int) -> tuple[int]:
    """Return caller-owned zero-initialized int32 counter shape ``(ceil(E/16) + 1,)``."""
    return ((int(experts) + 15) // 16 + 1,)


def supports_fused_router_topk(
    device: torch.device,
    max_rows: int,
    hidden: int,
    experts: int,
    top_k: int,
) -> bool:
    """Return True when SM120 single-launch fused Router GEMV + Top-K is supported."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError):
        return False
    if major < 12:
        return False
    return (
        1 <= int(max_rows) <= FUSED_ROUTER_TOPK_MAX_ROWS
        and int(hidden) >= _CHUNK_K
        and int(hidden) % _CHUNK_K == 0
        and 1 <= int(experts) <= FUSED_ROUTER_TOPK_MAX_EXPERTS
        and 1 <= int(top_k) <= min(FUSED_ROUTER_TOPK_MAX_K, int(experts))
    )


class FusedRouterTopKKernel:
    """SM120 single-launch BF16 TC Router GEMV + DS4.1 Top-K with PDL weight prefetch."""

    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        max_rows: int = 16,
        split_k: int = 5,
        *,
        warps: int | None = None,
        score_func: str = "sigmoid",
        renormalize: bool = True,
        has_correction_bias: bool = True,
        has_image_bias: bool = False,
        has_valid_tokens: bool = False,
        bias_is_bf16: bool = False,
        use_pdl: bool = True,
        use_dsmem: bool = False,
        w_aligned32: bool = True,
    ):
        self.hidden = int(hidden)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_rows = int(max_rows)
        self.split_k = int(split_k)
        if self.hidden <= 0 or self.hidden % _CHUNK_K != 0:
            raise ValueError(
                f"hidden must be a positive multiple of {_CHUNK_K}, got {hidden}"
            )
        if not 1 <= self.experts <= FUSED_ROUTER_TOPK_MAX_EXPERTS:
            raise ValueError(
                f"experts must be in [1, {FUSED_ROUTER_TOPK_MAX_EXPERTS}], got {experts}"
            )
        if not 1 <= self.top_k <= min(FUSED_ROUTER_TOPK_MAX_K, self.experts):
            raise ValueError(
                f"top_k must be in [1, {min(FUSED_ROUTER_TOPK_MAX_K, self.experts)}], got {top_k}"
            )
        if not 1 <= self.max_rows <= FUSED_ROUTER_TOPK_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in [1, {FUSED_ROUTER_TOPK_MAX_ROWS}], got {max_rows}"
            )
        if score_func not in ("sigmoid", "softmax", "sqrtsoftplus"):
            raise ValueError(f"unsupported score_func: {score_func!r}")
        total_chunks = self.hidden // _CHUNK_K
        if self.split_k < 1 or total_chunks % self.split_k != 0:
            raise ValueError(
                f"split_k={self.split_k} must divide hidden//64={total_chunks}"
            )
        self.use_dsmem = bool(use_dsmem)
        self.w_aligned32 = bool(w_aligned32)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        self.chunks_per_split = total_chunks // self.split_k
        if warps is None:
            self.warps = _select_warps(self.chunks_per_split, use_dsmem=self.use_dsmem)
        else:
            if isinstance(warps, bool) or not isinstance(warps, int):
                raise TypeError(f"warps must be an int or None, got {warps!r}")
            if (
                not 1 <= warps <= _MAX_TUNABLE_WARPS
                or self.chunks_per_split % warps != 0
            ):
                raise ValueError(
                    f"warps={warps} must lie in [1, {_MAX_TUNABLE_WARPS}] and divide chunks_per_split={self.chunks_per_split}"
                )
            self.warps = warps
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self.prefetch_chunks = min(2, self.chunks_per_warp)
        self.n_blocks = (self.experts + 15) // 16
        self.total_ctas = self.n_blocks * self.split_k
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.experts_per_lane = (self.experts + 31) // 32
        self.multi_cta_final = self.use_dsmem and (self.max_rows > self.warps)
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        annotations = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "is_last": cute.struct.Align[cute.struct.MemRange[Int32, 1], 4],
        }
        if self.use_dsmem:
            annotations["reduced"] = cute.struct.Align[
                cute.struct.MemRange[Float32, self.max_rows * 16],
                16,
            ]
        SharedStorage.__annotations__ = annotations
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        router_logits_ptr: cute.Pointer,
        topk_logits_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        correction_bias_ptr: cute.Pointer,
        image_bias_ptr: cute.Pointer,
        image_mask_ptr: cute.Pointer,
        num_valid_tokens_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            x_ptr,
            weight_ptr,
            partials_ptr,
            _flat(partials_ptr),
            counter_ptr,
            router_logits_ptr,
            _flat(router_logits_ptr),
            _flat(topk_logits_ptr),
            _flat(topk_ids_ptr),
            _flat(topk_weights_ptr),
            correction_bias_ptr,
            _flat(correction_bias_ptr),
            image_bias_ptr,
            _flat(image_bias_ptr),
            _flat(image_mask_ptr),
            _flat(num_valid_tokens_ptr),
            routed_scaling_factor,
            rows,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=(self.n_blocks, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=(self.n_blocks, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _mma_chunk_64(
        self,
        acc: cute.Tensor,
        wa,
        wb,
        x_base: Int64,
        offset: Int64,
        group: Int32,
        rows: Int32,
    ):
        x_row_bytes = Int64(self.hidden * 2)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            if Int32(mt * 8) < rows:
                token = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = x_base + Int64(token) * x_row_bytes + offset
                if cutlass.const_expr(self.use_pdl):
                    x0, x1, x2, x3 = ld_global_v4_u32(px)
                    x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                else:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                    x4, x5, x6, x7 = ld_global_nc_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                for s in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa[2 * s],
                        wb[2 * s],
                        wa[2 * s + 1],
                        wb[2 * s + 1],
                        xs[2 * s],
                        xs[2 * s + 1],
                    )
                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.jit
    def _load_w8(self, addr: Int64):
        if cutlass.const_expr(self.w_aligned32):
            return _ld_global_noalloc_evict_first_v8_b32_pinned(addr)
        w0, w1, w2, w3 = _ld_global_noalloc_evict_first_v4_u32_pinned(addr)
        w4, w5, w6, w7 = _ld_global_noalloc_evict_first_v4_u32_pinned(addr + Int64(16))
        return (w0, w1, w2, w3, w4, w5, w6, w7)

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        partials_gmem: cute.Tensor,
        counter_ptr: cute.Pointer,
        router_logits_ptr: cute.Pointer,
        router_logits: cute.Tensor,
        topk_logits: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        correction_bias_ptr: cute.Pointer,
        correction_bias: cute.Tensor,
        image_bias_ptr: cute.Pointer,
        image_bias: cute.Tensor,
        image_mask: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        routed_scaling_factor: Float32,
        rows: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        tid = Int32(tid)
        warp = tid // Int32(_LANES)
        lane = tid % Int32(_LANES)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        first_e = Int32(n_tile) * Int32(16)
        row_a = cutlass.min(first_e + group, Int32(self.experts - 1))
        row_b = cutlass.min(first_e + group + Int32(8), Int32(self.experts - 1))
        weight_base = Int64(weight_ptr.toint())
        x_base = Int64(x_ptr.toint())
        w_row_bytes = Int64(self.hidden * 2)
        split_chunk_base = Int32(k_split) * Int32(self.chunks_per_split)

        # Stage 1 (PDL overlap prologue): stream immutable BF16 router weights directly
        # into registers with L1::no_allocate + L2::evict_first while preceding producer runs.
        chunk0 = split_chunk_base + warp * Int32(self.chunks_per_warp)
        off0 = Int64(chunk0) * Int64(128) + Int64(quad * 32)
        pa0 = weight_base + Int64(row_a) * w_row_bytes + off0
        pb0 = weight_base + Int64(row_b) * w_row_bytes + off0
        wa_p0 = self._load_w8(pa0)
        wb_p0 = self._load_w8(pb0)

        if cutlass.const_expr(self.prefetch_chunks >= 2):
            chunk1 = chunk0 + Int32(1)
            off1 = Int64(chunk1) * Int64(128) + Int64(quad * 32)
            pa1 = weight_base + Int64(row_a) * w_row_bytes + off1
            pb1 = weight_base + Int64(row_b) * w_row_bytes + off1
            wa_p1 = self._load_w8(pa1)
            wb_p1 = self._load_w8(pb1)

        # Prefetch correction_bias / image_bias into L2 during PDL prologue (eliminates cold DRAM miss in final CTA).
        if cutlass.const_expr(self.has_correction_bias):
            if Int32(k_split) == Int32(0) and tid == Int32(0):
                cb_elem_bytes = 2 if self.bias_is_bf16 else 4
                _prefetch_global_l2(
                    Int64(correction_bias_ptr.toint())
                    + Int64(first_e) * Int64(cb_elem_bytes)
                )
        if cutlass.const_expr(self.has_image_bias):
            if Int32(k_split) == Int32(0) and tid == Int32(0):
                cb_elem_bytes = 2 if self.bias_is_bf16 else 4
                _prefetch_global_l2(
                    Int64(image_bias_ptr.toint())
                    + Int64(first_e) * Int64(cb_elem_bytes)
                )

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        # Wait for preceding PDL producer (e.g. ClusterMhcAllReducePostYNorm) before reading x.
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        # Stage 2: BF16 m16n8k16 Tensor Core GEMV using register-resident prefetched weights.
        self._mma_chunk_64(acc, wa_p0, wb_p0, x_base, off0, group, rows)
        if cutlass.const_expr(self.prefetch_chunks >= 2):
            self._mma_chunk_64(acc, wa_p1, wb_p1, x_base, off1, group, rows)
        if cutlass.const_expr(self.chunks_per_warp > 2):
            for step in cutlass.range_constexpr(2, self.chunks_per_warp):
                chunk = chunk0 + Int32(step)
                off = Int64(chunk) * Int64(128) + Int64(quad * 32)
                pa = weight_base + Int64(row_a) * w_row_bytes + off
                pb = weight_base + Int64(row_b) * w_row_bytes + off
                wa = self._load_w8(pa)
                wb = self._load_w8(pb)
                self._mma_chunk_64(
                    acc,
                    wa,
                    wb,
                    x_base,
                    off,
                    group,
                    rows,
                )

        # Stage 3: CTA-local transposed SMEM warp reduction -> 100% coalesced stores.
        # Each (lane, e) maps 1-to-1 onto (local_row=0..7, local_e=0..15) per m-tile.
        # Layout [mt, warp, local_row, local_e] gives bank-conflict-free 8-warp parallel
        # reduction and 100% coalesced 16-wide stores into partials[n_tile, k_split, row, local_e].
        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        smem_partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        is_last = storage.is_last.get_tensor(cute.make_layout((1,)))
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            if Int32(mt * 8) < rows:
                w_base = (mt * self.warps + warp) * Int32(128)
                for e in cutlass.range_constexpr(4):
                    local_e = group + Int32(8 if e >= 2 else 0)
                    local_r = quad * Int32(2) + Int32(e % 2)
                    smem_partials[w_base + local_r * Int32(16) + local_e] = acc[mt, e]
        cute.arch.sync_threads()

        # Stage 3 & 4: Split-K reduction + deadlock-free last-CTA election.
        # - split_k == 1: write router_logits directly from SMEM, single n_blocks atomic.
        # - use_dsmem: SM120 hardware cluster=(1, split_k, 1) DSMEM reduction with zero
        #   global partials and a single n_blocks atomic on k_split == 0. When
        #   multi_cta_final holds (max_rows > warps), CTA 0 broadcasts election to peer
        #   CTAs so all split_k * warps warps execute Stage 5 Top-K in one parallel wave.
        # - fallback split_k > 1: two-level global partials reduction.
        counter_base = Int64(counter_ptr.toint())
        logits_base_i64 = Int64(router_logits_ptr.toint())
        total_elems = rows * Int32(16)
        vec4_e = (self.experts % 4 == 0) and (self.experts_per_lane % 4 == 0)
        if cutlass.const_expr(self.split_k == 1):
            elem = tid
            while elem < total_elems:
                r_idx = elem >> Int32(4)
                local_e = elem & Int32(15)
                feat = first_e + local_e
                if feat < Int32(self.experts):
                    mt_idx = r_idx >> Int32(3)
                    lr_idx = r_idx & Int32(7)
                    s_off = (
                        (mt_idx * Int32(self.warps)) * Int32(128)
                        + lr_idx * Int32(16)
                        + local_e
                    )
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(self.warps):
                        total = total + smem_partials[s_off + Int32(w * 128)]
                    router_logits[Int64(r_idx) * Int64(self.experts) + Int64(feat)] = (
                        total
                    )
                elem = elem + Int32(self.warps * _LANES)
            _fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                final_addr = counter_base + Int64(self.n_blocks) * Int64(4)
                prev = _atomic_add_acq_rel_gpu_i32(final_addr, Int32(1))
                if prev == Int32(self.n_blocks - 1):
                    _st_relaxed_gpu_i32(final_addr, Int32(0))
                    is_last[0] = Int32(1)
                else:
                    is_last[0] = Int32(0)
            cute.arch.sync_threads()
        elif cutlass.const_expr(self.use_dsmem):
            smem_reduced = storage.reduced.get_tensor(
                cute.make_layout((self.max_rows * 16,))
            )
            elem = tid
            while elem < total_elems:
                r_idx = elem >> Int32(4)
                local_e = elem & Int32(15)
                mt_idx = r_idx >> Int32(3)
                lr_idx = r_idx & Int32(7)
                s_off = (
                    (mt_idx * Int32(self.warps)) * Int32(128)
                    + lr_idx * Int32(16)
                    + local_e
                )
                total = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps):
                    total = total + smem_partials[s_off + Int32(w * 128)]
                smem_reduced[elem] = total
                elem = elem + Int32(self.warps * _LANES)
            if tid == Int32(0):
                is_last[0] = Int32(0)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            reduced_smem_addr = shared_ptr_to_u32(storage.reduced.data_ptr())
            is_last_smem_addr = shared_ptr_to_u32(storage.is_last.data_ptr())
            if Int32(k_split) == Int32(0):
                total_vecs = rows * Int32(4)
                vec_idx = tid
                while vec_idx < total_vecs:
                    r_idx = vec_idx >> Int32(2)
                    local_e4 = (vec_idx & Int32(3)) * Int32(4)
                    feat = first_e + local_e4
                    dsm_off = reduced_smem_addr + vec_idx * Int32(16)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    s2 = Float32(0.0)
                    s3 = Float32(0.0)
                    for sp in cutlass.range_constexpr(self.split_k):
                        v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                        s0 = s0 + v0
                        s1 = s1 + v1
                        s2 = s2 + v2
                        s3 = s3 + v3
                    if cutlass.const_expr(vec4_e):
                        if feat < Int32(self.experts):
                            st_global_v4_f32(
                                logits_base_i64
                                + (Int64(r_idx) * Int64(self.experts) + Int64(feat))
                                * Int64(4),
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                    else:
                        row_off = Int64(r_idx) * Int64(self.experts)
                        if feat < Int32(self.experts):
                            router_logits[row_off + Int64(feat)] = s0
                        if feat + Int32(1) < Int32(self.experts):
                            router_logits[row_off + Int64(feat + Int32(1))] = s1
                        if feat + Int32(2) < Int32(self.experts):
                            router_logits[row_off + Int64(feat + Int32(2))] = s2
                        if feat + Int32(3) < Int32(self.experts):
                            router_logits[row_off + Int64(feat + Int32(3))] = s3
                    vec_idx = vec_idx + Int32(self.warps * _LANES)
                if cutlass.const_expr(self.multi_cta_final):
                    _fence_acq_rel_gpu()
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        final_addr = counter_base + Int64(self.n_blocks) * Int64(4)
                        prev_n = _atomic_add_acq_rel_gpu_i32(final_addr, Int32(1))
                        win = Int32(0)
                        if prev_n == Int32(self.n_blocks - 1):
                            _st_relaxed_gpu_i32(final_addr, Int32(0))
                            win = Int32(1)
                        is_last[0] = win
                        for peer in cutlass.range_constexpr(1, self.split_k):
                            _st_dsm_i32(is_last_smem_addr, Int32(peer), win)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cutlass.const_expr(not self.multi_cta_final):
                if Int32(k_split) == Int32(0):
                    _fence_acq_rel_gpu()
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        final_addr = counter_base + Int64(self.n_blocks) * Int64(4)
                        prev_n = _atomic_add_acq_rel_gpu_i32(final_addr, Int32(1))
                        if prev_n == Int32(self.n_blocks - 1):
                            _st_relaxed_gpu_i32(final_addr, Int32(0))
                            is_last[0] = Int32(1)
                        else:
                            is_last[0] = Int32(0)
                    cute.arch.sync_threads()
            else:
                cute.arch.sync_threads()
        else:
            tile_partials_base = (
                Int64(n_tile) * Int64(self.split_k) * Int64(rows) * Int64(16)
            )
            split_partials_base = tile_partials_base + Int64(k_split) * Int64(
                rows
            ) * Int64(16)
            elem = tid
            while elem < total_elems:
                r_idx = elem >> Int32(4)
                local_e = elem & Int32(15)
                mt_idx = r_idx >> Int32(3)
                lr_idx = r_idx & Int32(7)
                s_off = (
                    (mt_idx * Int32(self.warps)) * Int32(128)
                    + lr_idx * Int32(16)
                    + local_e
                )
                total = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps):
                    total = total + smem_partials[s_off + Int32(w * 128)]
                partials_gmem[split_partials_base + Int64(elem)] = total
                elem = elem + Int32(self.warps * _LANES)

            _fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                tile_addr = counter_base + Int64(n_tile) * Int64(4)
                prev_k = _atomic_add_acq_rel_gpu_i32(tile_addr, Int32(1))
                if prev_k == Int32(self.split_k - 1):
                    _st_relaxed_gpu_i32(tile_addr, Int32(0))
                    is_last[0] = Int32(1)
                else:
                    is_last[0] = Int32(0)
            cute.arch.sync_threads()

            # Level 1 winner (1 CTA per n_tile, 24 CTAs in parallel): coalesced reduce split_k -> router_logits.
            if is_last[0] != Int32(0):
                _fence_acq_rel_gpu()
                partials_base = Int64(partials_ptr.toint())
                split_stride_elems = Int64(rows) * Int64(16)
                elem = tid
                while elem < total_elems:
                    r_idx = elem >> Int32(4)
                    local_e = elem & Int32(15)
                    feat = first_e + local_e
                    if feat < Int32(self.experts):
                        acc_f = Float32(0.0)
                        for sp in cutlass.range_constexpr(self.split_k):
                            p_off = (
                                tile_partials_base
                                + Int64(sp) * split_stride_elems
                                + Int64(elem)
                            )
                            acc_f = acc_f + ld_global_cg_f32(
                                partials_base + p_off * Int64(4)
                            )
                        router_logits[
                            Int64(r_idx) * Int64(self.experts) + Int64(feat)
                        ] = acc_f
                    elem = elem + Int32(self.warps * _LANES)
                _fence_acq_rel_gpu()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    final_addr = counter_base + Int64(self.n_blocks) * Int64(4)
                    prev_n = _atomic_add_acq_rel_gpu_i32(final_addr, Int32(1))
                    if prev_n == Int32(self.n_blocks - 1):
                        _st_relaxed_gpu_i32(final_addr, Int32(0))
                        is_last[0] = Int32(2)
                    else:
                        is_last[0] = Int32(0)
                cute.arch.sync_threads()

        # Stage 5: Final CTA (or full winning cluster when multi_cta_final) reads
        # finalized router_logits from L2 across warps in parallel and computes
        # IEEE-754 descending-ID tie-broken Top-K matching routing.route_topk.
        is_final = (
            is_last[0] == Int32(1)
            if cutlass.const_expr(self.split_k == 1 or self.use_dsmem)
            else is_last[0] == Int32(2)
        )
        if is_final:
            _fence_acq_rel_gpu()
            logits_base = logits_base_i64
            valid_rows = rows
            if cutlass.const_expr(self.has_valid_tokens):
                valid_rows = Int32(num_valid_tokens[Int64(0)])

            row = (
                Int32(k_split) * Int32(self.warps) + warp
                if cutlass.const_expr(self.multi_cta_final)
                else warp
            )
            row_step = (
                Int32(self.split_k * self.warps)
                if cutlass.const_expr(self.multi_cta_final)
                else Int32(self.warps)
            )
            while row < rows:
                out_row_base = Int64(row) * Int64(self.top_k)
                if cutlass.const_expr(self.has_valid_tokens) and row >= valid_rows:
                    if lane < Int32(self.top_k):
                        topk_logits[out_row_base + Int64(lane)] = Float32(0.0)
                        topk_ids[out_row_base + Int64(lane)] = Int32(-1)
                        topk_weights[out_row_base + Int64(lane)] = Float32(0.0)
                else:
                    logits_reg = cute.make_rmem_tensor(
                        (self.experts_per_lane,), Float32
                    )
                    scores_reg = cute.make_rmem_tensor(
                        (self.experts_per_lane,), Float32
                    )
                    packed_reg = cute.make_rmem_tensor((self.experts_per_lane,), Uint64)

                    # Single coalesced pass over finalized router_logits in L2.
                    # When experts is a multiple of 4 (e.g. 384), load 4 contiguous experts/lane
                    # via 128-bit ld.global.cg.v4.f32 (3 loads instead of 12 for E=384!).
                    row_logit_base = Int64(row) * Int64(self.experts)
                    row_max = Float32(-Float32.inf)
                    if cutlass.const_expr(vec4_e):
                        v4_iters = self.experts_per_lane // 4
                        for vi in cutlass.range_constexpr(v4_iters):
                            e_base = (Int32(vi * _LANES) + lane) * Int32(4)
                            v0 = Float32(-Float32.inf)
                            v1 = Float32(-Float32.inf)
                            v2 = Float32(-Float32.inf)
                            v3 = Float32(-Float32.inf)
                            if e_base < Int32(self.experts):
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                                    logits_base
                                    + (row_logit_base + Int64(e_base)) * Int64(4)
                                )
                                row_max = fmax_f32(
                                    row_max,
                                    fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3)),
                                )
                            logits_reg[vi * 4 + 0] = v0
                            logits_reg[vi * 4 + 1] = v1
                            logits_reg[vi * 4 + 2] = v2
                            logits_reg[vi * 4 + 3] = v3
                    else:
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            e_idx = Int32(ei * _LANES) + lane
                            val = Float32(-Float32.inf)
                            if e_idx < Int32(self.experts):
                                val = ld_global_cg_f32(
                                    logits_base
                                    + (row_logit_base + Int64(e_idx)) * Int64(4)
                                )
                                row_max = fmax_f32(row_max, val)
                            logits_reg[ei] = val

                    # Score function matching routing.py (fastmath=False, log1p, div_rn_f32).
                    if cutlass.const_expr(self.score_func == "sigmoid"):
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            v = logits_reg[ei]
                            scores_reg[ei] = div_rn_f32(
                                Float32(1.0),
                                Float32(1.0) + cute.math.exp(-v, fastmath=False),
                            )
                    elif cutlass.const_expr(self.score_func == "sqrtsoftplus"):
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            v = logits_reg[ei]
                            sp_val = fmax_f32(v, Float32(0.0)) + cute.math.log1p(
                                cute.math.exp(-fabs_f32(v), fastmath=False),
                                fastmath=False,
                            )
                            scores_reg[ei] = cute.math.sqrt(sp_val, fastmath=False)
                    elif cutlass.const_expr(
                        self.has_correction_bias or self.has_image_bias
                    ):
                        row_max = _warp_reduce_max_f32(row_max)
                        finite_max = (row_max > Float32(-Float32.inf)) and (
                            row_max < Float32(Float32.inf)
                        )
                        safe_max = row_max if finite_max else Float32(0.0)
                        exp_sum = Float32(0.0)
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            if cutlass.const_expr(vec4_e):
                                e_idx = (Int32((ei // 4) * _LANES) + lane) * Int32(
                                    4
                                ) + Int32(ei % 4)
                            else:
                                e_idx = Int32(ei * _LANES) + lane
                            ev = Float32(0.0)
                            if e_idx < Int32(self.experts) and finite_max:
                                ev = cute.math.exp(
                                    logits_reg[ei] - safe_max, fastmath=False
                                )
                            scores_reg[ei] = ev
                            exp_sum = exp_sum + ev
                        exp_sum = _warp_reduce_sum_f32(exp_sum)
                        has_pos_sum = exp_sum > Float32(0.0)
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            scores_reg[ei] = (
                                div_rn_f32(scores_reg[ei], exp_sum)
                                if has_pos_sum
                                else Float32(0.0)
                            )
                    else:
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            scores_reg[ei] = logits_reg[ei]

                    # Selection score with optional correction_bias & image_correction_bias,
                    # packed into uint64 (key_u32 << 16 | expert_id) matching routing.py bit-for-bit.
                    is_img = cutlass.Boolean(False)
                    if cutlass.const_expr(self.has_image_bias):
                        is_img = Uint8(image_mask[Int64(row)]) != Uint8(0)

                    vec4_bias = vec4_e and (not self.bias_is_bf16)
                    if cutlass.const_expr(
                        vec4_bias and (self.has_correction_bias or self.has_image_bias)
                    ):
                        cb_base = Int64(correction_bias_ptr.toint())
                        ib_base = Int64(image_bias_ptr.toint())
                        v4_iters = self.experts_per_lane // 4
                        for vi in cutlass.range_constexpr(v4_iters):
                            e_base = (Int32(vi * _LANES) + lane) * Int32(4)
                            b0 = Float32(0.0)
                            b1 = Float32(0.0)
                            b2 = Float32(0.0)
                            b3 = Float32(0.0)
                            if e_base < Int32(self.experts):
                                if cutlass.const_expr(self.has_correction_bias):
                                    b0, b1, b2, b3 = _ld_global_nc_v4_f32(
                                        cb_base + Int64(e_base) * Int64(4)
                                    )
                                if cutlass.const_expr(self.has_image_bias):
                                    if is_img:
                                        b0, b1, b2, b3 = _ld_global_nc_v4_f32(
                                            ib_base + Int64(e_base) * Int64(4)
                                        )
                            bs = (b0, b1, b2, b3)
                            for sub in cutlass.range_constexpr(4):
                                ei = vi * 4 + sub
                                e_idx = e_base + Int32(sub)
                                p_val = Uint64(0)
                                if e_idx < Int32(self.experts):
                                    sel = scores_reg[ei] + bs[sub]
                                    if sel == sel:  # exclude NaN
                                        clean = sel + Float32(0.0)
                                        bits = f32_to_raw_bits(clean)
                                        key_u32 = bits | Uint32(0x80000000)
                                        if (bits & Uint32(0x80000000)) != Uint32(0):
                                            key_u32 = ~bits
                                        p_val = _pack_u64_key_id(key_u32, e_idx)
                                packed_reg[ei] = p_val
                    else:
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            if cutlass.const_expr(vec4_e):
                                e_idx = (Int32((ei // 4) * _LANES) + lane) * Int32(
                                    4
                                ) + Int32(ei % 4)
                            else:
                                e_idx = Int32(ei * _LANES) + lane
                            p_val = Uint64(0)
                            if e_idx < Int32(self.experts):
                                sel = scores_reg[ei]
                                if cutlass.const_expr(self.has_correction_bias):
                                    sel = sel + Float32(correction_bias[Int64(e_idx)])
                                if cutlass.const_expr(self.has_image_bias):
                                    if is_img:
                                        sel = scores_reg[ei] + Float32(
                                            image_bias[Int64(e_idx)]
                                        )
                                if sel == sel:  # exclude NaN
                                    clean = sel + Float32(0.0)
                                    bits = f32_to_raw_bits(clean)
                                    key_u32 = bits | Uint32(0x80000000)
                                    if (bits & Uint32(0x80000000)) != Uint32(0):
                                        key_u32 = ~bits
                                    p_val = _pack_u64_key_id(key_u32, e_idx)
                            packed_reg[ei] = p_val

                    # Select top_k into lanes 0..top_k-1 (zero dynamic rmem indexing!).
                    qnan = u32_as_f32(Uint32(0x7FC00000))
                    slot_id = Int32(-1)
                    slot_logit = qnan
                    slot_score = Float32(0.0)
                    for slot in cutlass.range_constexpr(self.top_k):
                        best_local = Uint64(0)
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            best_local = _max_u64(best_local, packed_reg[ei])
                        best = _warp_reduce_max_u64(best_local)
                        has_best = best != Uint64(0)
                        best_id = (
                            Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
                        )
                        hit_logit = Float32(0.0)
                        hit_score = Float32(0.0)
                        if has_best:
                            for ei in cutlass.range_constexpr(self.experts_per_lane):
                                if packed_reg[ei] == best:
                                    hit_logit = logits_reg[ei]
                                    hit_score = scores_reg[ei]
                                    packed_reg[ei] = Uint64(0)
                        owner_lane = (
                            (best_id >> Int32(2)) & Int32(31)
                            if cutlass.const_expr(vec4_e)
                            else (best_id & Int32(31))
                        )
                        bcast_logit = Float32(
                            cute.arch.shuffle_sync(hit_logit, owner_lane)
                        )
                        bcast_score = Float32(
                            cute.arch.shuffle_sync(hit_score, owner_lane)
                        )
                        if lane == Int32(slot):
                            slot_id = best_id
                            if has_best:
                                slot_logit = bcast_logit
                                slot_score = bcast_score
                            else:
                                slot_logit = qnan
                                slot_score = Float32(0.0)

                    # Finalize top-k weights (matching routing.py lines 98-115).
                    in_topk = lane < Int32(self.top_k)
                    filled = in_topk and (slot_id >= Int32(0))
                    w_val = Float32(0.0)
                    if cutlass.const_expr(
                        self.score_func == "sigmoid"
                        or self.score_func == "sqrtsoftplus"
                    ):
                        w_val = slot_score if filled else Float32(0.0)
                        if cutlass.const_expr(
                            self.renormalize
                            and (self.top_k > 1 or self.score_func == "sigmoid")
                        ):
                            w_sum = _warp_reduce_sum_f32(w_val)
                            w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
                    elif cutlass.const_expr(self.renormalize):
                        ml = slot_logit if filled else Float32(-Float32.inf)
                        m_max = _warp_reduce_max_f32(ml)
                        finite_max = (m_max > Float32(-Float32.inf)) and (
                            m_max < Float32(Float32.inf)
                        )
                        safe_max = m_max if finite_max else Float32(0.0)
                        el = (
                            cute.math.exp(ml - safe_max, fastmath=False)
                            if (filled and finite_max)
                            else Float32(0.0)
                        )
                        el_sum = _warp_reduce_sum_f32(el)
                        w_val = (
                            div_rn_f32(el, el_sum)
                            if (el_sum > Float32(0.0))
                            else Float32(0.0)
                        )
                    else:
                        w_val = slot_logit if filled else Float32(0.0)

                    w_val = w_val * routed_scaling_factor if filled else Float32(0.0)
                    if in_topk:
                        topk_logits[out_row_base + Int64(lane)] = slot_logit
                        topk_ids[out_row_base + Int64(lane)] = slot_id
                        topk_weights[out_row_base + Int64(lane)] = w_val

                row = row + row_step

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def _compile_fused_router_topk_cached(
    ordinal: int,
    hidden: int,
    experts: int,
    top_k: int,
    max_rows: int,
    eff_split_k: int,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
    bias_dtype: torch.dtype,
    use_pdl: bool,
    eff_use_dsmem: bool,
    eff_warps: int,
):
    bias_is_bf16 = bias_dtype == torch.bfloat16
    bias_cute_dt = BFloat16 if bias_is_bf16 else Float32
    kernel_kwargs = dict(
        max_rows=max_rows,
        split_k=eff_split_k,
        warps=eff_warps,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        use_pdl=use_pdl,
        use_dsmem=eff_use_dsmem,
    )
    kernel = FusedRouterTopKKernel(
        hidden, experts, top_k, w_aligned32=True, **kernel_kwargs
    )
    kernel_a16 = FusedRouterTopKKernel(
        hidden, experts, top_k, w_aligned32=False, **kernel_kwargs
    )
    logits_align = 16 if (experts % 4 == 0 and kernel.experts_per_lane % 4 == 0) else 4

    def _fake_args(weight_align: int):
        return (
            make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                BFloat16,
                weight_align,
                cute.AddressSpace.gmem,
                assumed_align=weight_align,
            ),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=logits_align),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(bias_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(bias_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Float32(1.0),
            Int32(1),
        )

    key = _fused_router_topk_compile_key(
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        max_rows=max_rows,
        split_k=eff_split_k,
        warps=kernel.warps,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        use_pdl=use_pdl,
        use_dsmem=eff_use_dsmem,
    )
    with torch.cuda.device(ordinal):
        raw_a32 = b12x_compile(
            kernel,
            *_fake_args(32),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.fused_router_topk", 10, (key, "a32")
            ),
        )
        raw_a16 = b12x_compile(
            kernel_a16,
            *_fake_args(16),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.fused_router_topk", 10, (key, "a16")
            ),
        )

    def _validate_tensor(
        tensor: torch.Tensor,
        name: str,
        dtypes: tuple[torch.dtype, ...],
        *,
        align: int = 1,
        min_numel: int = 1,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype not in dtypes:
            raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.numel() < min_numel:
            raise ValueError(
                f"{name} needs at least {min_numel} elements, got {tensor.numel()}"
            )
        if align > 1 and not hasattr(tensor, "fake_mode") and tensor.data_ptr() % align:
            raise ValueError(f"{name} requires {align}-byte alignment")

    def run(
        x: torch.Tensor,
        weight: torch.Tensor,
        partials: torch.Tensor,
        arrive_counter: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_correction_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
        stream=None,
    ) -> None:
        rows = int(x.shape[0])
        if rows == 0:
            return
        if rows > max_rows:
            raise ValueError(
                f"FusedRouterTopK compiled for max_rows={max_rows}, got {rows}"
            )
        if x.ndim != 2 or int(x.shape[1]) != hidden:
            raise ValueError(
                f"x must have shape (rows, {hidden}), got {tuple(x.shape)}"
            )
        if weight.ndim != 2 or tuple(weight.shape) != (experts, hidden):
            raise ValueError(
                f"weight must have shape ({experts}, {hidden}), got {tuple(weight.shape)}"
            )
        _validate_tensor(x, "x", (torch.bfloat16,), align=16, min_numel=rows * hidden)
        _validate_tensor(
            weight, "weight", (torch.bfloat16,), align=16, min_numel=experts * hidden
        )
        min_partials = (
            kernel.n_blocks * eff_split_k * rows * 16
            if (eff_split_k > 1 and not eff_use_dsmem)
            else 0
        )
        _validate_tensor(
            partials, "partials", (torch.float32,), align=16, min_numel=min_partials
        )
        min_counters = kernel.n_blocks + 1
        _validate_tensor(
            arrive_counter,
            "arrive_counter",
            (torch.int32,),
            align=4,
            min_numel=min_counters,
        )
        if router_logits is None:
            raise ValueError("router_logits buffer [rows, experts] float32 is required")
        _validate_tensor(
            router_logits,
            "router_logits",
            (torch.float32,),
            align=logits_align,
            min_numel=rows * experts,
        )
        _validate_tensor(
            topk_logits,
            "topk_logits",
            (torch.float32,),
            align=4,
            min_numel=rows * top_k,
        )
        _validate_tensor(
            topk_ids, "topk_ids", (torch.int32,), align=4, min_numel=rows * top_k
        )
        _validate_tensor(
            topk_weights,
            "topk_weights",
            (torch.float32,),
            align=4,
            min_numel=rows * top_k,
        )
        bias_align = 16 if (not bias_is_bf16 and logits_align == 16) else 4
        if has_correction_bias:
            if correction_bias is None:
                raise ValueError(
                    "correction_bias is required when compiled with has_correction_bias=True"
                )
            _validate_tensor(
                correction_bias,
                "correction_bias",
                (bias_dtype,),
                align=bias_align,
                min_numel=experts,
            )
            cb_t = correction_bias
        else:
            cb_t = partials
        if has_image_bias:
            if image_correction_bias is None:
                raise ValueError(
                    "image_correction_bias is required when compiled with has_image_bias=True"
                )
            if image_mask is None:
                raise ValueError(
                    "image_mask is required when compiled with has_image_bias=True"
                )
            _validate_tensor(
                image_correction_bias,
                "image_correction_bias",
                (bias_dtype,),
                align=bias_align,
                min_numel=experts,
            )
            _validate_tensor(
                image_mask,
                "image_mask",
                (torch.uint8, torch.bool),
                align=1,
                min_numel=rows,
            )
            ib_t = image_correction_bias
            im_t = image_mask
        else:
            ib_t = partials
            im_t = arrive_counter
        if has_valid_tokens:
            if num_valid_tokens is None:
                raise ValueError(
                    "num_valid_tokens is required when compiled with has_valid_tokens=True"
                )
            _validate_tensor(
                num_valid_tokens,
                "num_valid_tokens",
                (torch.int32,),
                align=4,
                min_numel=1,
            )
            vt_t = num_valid_tokens
        else:
            vt_t = arrive_counter
        rl_t = router_logits
        stream_int = cuda_stream_to_int(stream)
        cs = cuda_stream_from_int_or_current(stream_int)
        w_ptr_int = weight.data_ptr()
        use_a32 = (w_ptr_int & 31) == 0
        run_compiled(
            raw_a32 if use_a32 else raw_a16,
            (
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16,
                    w_ptr_int,
                    cute.AddressSpace.gmem,
                    assumed_align=32 if use_a32 else 16,
                ),
                make_ptr(
                    Float32,
                    partials.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    arrive_counter.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    rl_t.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=logits_align,
                ),
                make_ptr(
                    Float32,
                    topk_logits.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    bias_cute_dt,
                    cb_t.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    bias_cute_dt,
                    ib_t.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint8, im_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=1
                ),
                make_ptr(
                    Int32, vt_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Float32(float(routed_scaling_factor)),
                Int32(rows),
                cs,
            ),
        )

    run.split_k = eff_split_k
    run.warps = kernel.warps
    run.n_blocks = kernel.n_blocks
    run.total_ctas = kernel.total_ctas
    run.use_dsmem = eff_use_dsmem
    return attach_programs(run, raw_a32, raw_a16)


def _resolve_eff_warps(
    hidden: int, split_k: int, *, use_dsmem: bool, warps: int | None
) -> int:
    total_chunks = hidden // _CHUNK_K
    if hidden <= 0 or hidden % _CHUNK_K != 0:
        raise ValueError(
            f"hidden must be a positive multiple of {_CHUNK_K}, got {hidden}"
        )
    if split_k < 1 or total_chunks % split_k != 0:
        raise ValueError(
            f"split_k={split_k} must divide hidden//{_CHUNK_K}={total_chunks}"
        )
    chunks_per_split = total_chunks // split_k
    if warps is None:
        return _select_warps(chunks_per_split, use_dsmem=use_dsmem)
    if isinstance(warps, bool) or not isinstance(warps, int):
        raise TypeError(f"warps must be an int or None, got {warps!r}")
    if not 1 <= warps <= _MAX_TUNABLE_WARPS or chunks_per_split % warps != 0:
        raise ValueError(
            f"warps={warps} must lie in [1, {_MAX_TUNABLE_WARPS}] and divide chunks_per_split={chunks_per_split}"
        )
    return warps


def compile_fused_router_topk(
    ordinal: int,
    hidden: int,
    experts: int,
    top_k: int,
    *,
    max_rows: int = 16,
    split_k: int | None = None,
    warps: int | None = None,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_dtype: torch.dtype = torch.float32,
    use_pdl: bool = True,
    use_dsmem: bool | None = None,
):
    """Compile and cache a single-launch SM120 ``FusedRouterTopKKernel`` runner."""
    hidden = int(hidden)
    experts = int(experts)
    top_k = int(top_k)
    max_rows = int(max_rows)
    score_func = str(score_func)
    renormalize = bool(renormalize)
    has_correction_bias = bool(has_correction_bias)
    has_image_bias = bool(has_image_bias)
    has_valid_tokens = bool(has_valid_tokens)
    use_pdl = bool(use_pdl)
    if bias_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"correction bias dtype must be float32 or bfloat16, got {bias_dtype}"
        )
    if warps is not None and (isinstance(warps, bool) or not isinstance(warps, int)):
        raise TypeError(f"warps must be an int or None, got {warps!r}")
    sm_count = int(get_active_sm_count(ordinal)) if split_k is None else 0
    auto_dsmem = use_dsmem is None
    if split_k is None:
        if use_dsmem is False:
            eff_split_k = fused_router_topk_split_k(
                hidden, experts, sm_count, allow_dsmem=False
            )
            eff_use_dsmem = False
        elif use_dsmem is True:
            eff_split_k = fused_router_topk_split_k(
                hidden, experts, sm_count, allow_dsmem=True
            )
            eff_use_dsmem = True
        else:
            cand_sk = fused_router_topk_split_k(
                hidden, experts, sm_count, allow_dsmem=True
            )
            if _fused_router_auto_dsmem(
                ordinal, hidden, experts, max_rows, cand_sk, warps=warps
            ):
                eff_split_k = cand_sk
                eff_use_dsmem = True
            else:
                eff_split_k = fused_router_topk_split_k(
                    hidden, experts, sm_count, allow_dsmem=False
                )
                eff_use_dsmem = False
    else:
        eff_split_k = int(split_k)
        if auto_dsmem:
            eff_use_dsmem = _fused_router_auto_dsmem(
                ordinal, hidden, experts, max_rows, eff_split_k, warps=warps
            )
        else:
            eff_use_dsmem = bool(use_dsmem)

    if eff_use_dsmem and not auto_dsmem:
        if _dsmem_env_disabled():
            raise ValueError(
                "DSMEM cluster split-K is disabled by B12X_SM120_DSMEM_SPLIT=0"
            )
        if eff_split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {eff_split_k}"
            )
        if not planning() and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=eff_split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={eff_split_k}) is not supported on device {ordinal} / active stream context"
            )

    eff_warps = _resolve_eff_warps(
        hidden, eff_split_k, use_dsmem=eff_use_dsmem, warps=warps
    )
    launcher = _compile_fused_router_topk_cached(
        ordinal,
        hidden,
        experts,
        top_k,
        max_rows,
        eff_split_k,
        score_func,
        renormalize,
        has_correction_bias,
        has_image_bias,
        has_valid_tokens,
        bias_dtype,
        use_pdl,
        eff_use_dsmem,
        eff_warps,
    )
    if eff_use_dsmem:
        n_blocks = (experts + 15) // 16
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=eff_split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=_fused_router_dsmem_smem_bytes(eff_warps, max_rows),
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                fallback_split_k = (
                    fused_router_topk_split_k(
                        hidden, experts, sm_count, allow_dsmem=False
                    )
                    if split_k is None
                    else eff_split_k
                )
                fallback_chunks = (hidden // _CHUNK_K) // fallback_split_k
                fallback_warps = (
                    warps
                    if (warps is not None and fallback_chunks % warps == 0)
                    else _select_warps(fallback_chunks, use_dsmem=False)
                )
                return _compile_fused_router_topk_cached(
                    ordinal,
                    hidden,
                    experts,
                    top_k,
                    max_rows,
                    fallback_split_k,
                    score_func,
                    renormalize,
                    has_correction_bias,
                    has_image_bias,
                    has_valid_tokens,
                    bias_dtype,
                    use_pdl,
                    False,
                    fallback_warps,
                )
            raise CandidateResourceIneligibleError(
                f"Compiled FusedRouterTopKKernel cannot launch cluster_size={eff_split_k} on device {ordinal}"
            )
    return launcher


compile_fused_router_topk.cache_clear = _compile_fused_router_topk_cached.cache_clear
compile_fused_router_topk.cache_info = _compile_fused_router_topk_cached.cache_info


def _prepared_dsmem_context_key(
    _query_payload,
    config_payload,
    ordinal: int,
):
    if not config_payload.get("use_dsmem", False):
        return ()
    disabled = _dsmem_env_disabled()
    if planning():
        return (True, True, 0, False, disabled)
    return (
        True,
        False,
        int(get_active_sm_count(ordinal)),
        _is_no_compile_phase(),
        disabled,
    )


@program_cache(scope="preparation", context_key=_prepared_dsmem_context_key)
def _compile_prepared_fused_router_topk(
    query_payload,
    config_payload,
    ordinal: int,
):
    """Compile a concrete ``FusedRouterTopKConfig`` for ``PreparationSession``."""
    query = FusedRouterTopKQuery(**dict(query_payload))
    config = FusedRouterTopKConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    bias_dtype = torch.bfloat16 if query.bias_dtype == "bfloat16" else torch.float32
    try:
        TUNING.validate_config(query, config, None)
        launcher = compile_fused_router_topk(
            ordinal,
            query.hidden,
            query.experts,
            query.top_k,
            max_rows=query.max_rows,
            split_k=config.split_k,
            warps=config.warps,
            score_func=query.score_func,
            renormalize=query.renormalize,
            has_correction_bias=query.has_correction_bias,
            has_image_bias=query.has_image_bias,
            has_valid_tokens=query.has_valid_tokens,
            bias_dtype=bias_dtype,
            use_pdl=query.use_pdl,
            use_dsmem=config.use_dsmem,
        )
    except ValueError as exc:
        if config.use_dsmem and (
            "not supported" in str(exc) or "disabled by" in str(exc)
        ):
            raise CandidateResourceIneligibleError(str(exc)) from exc
        raise
    return {"router": launcher}


def _partials_nbytes(query: FusedRouterTopKQuery, config: FusedRouterTopKConfig) -> int:
    if config.use_dsmem or config.split_k <= 1:
        return 0
    n_blocks, split_k, max_rows, tile_n = fused_router_topk_partials_shape(
        query.max_rows, query.experts, config.split_k
    )
    return n_blocks * split_k * max_rows * tile_n * 4


@dataclass(frozen=True)
class PreparedFusedRouterTopK:
    """Materialized prepared execution handle for ``FusedRouterTopKKernel``."""

    query: FusedRouterTopKQuery
    config: FusedRouterTopKConfig
    device: torch.device
    runner: object

    @property
    def split_k(self) -> int:
        return self.config.split_k

    @property
    def warps(self) -> int:
        return self.config.warps

    @property
    def use_dsmem(self) -> bool:
        return self.config.use_dsmem

    @property
    def partials_shape(self) -> tuple[int, ...]:
        if self.config.use_dsmem or self.config.split_k <= 1:
            return (0,)
        return fused_router_topk_partials_shape(
            self.query.max_rows, self.query.experts, self.config.split_k
        )

    @property
    def counter_shape(self) -> tuple[int]:
        return fused_router_topk_counter_shape(self.query.experts)

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        partials: torch.Tensor,
        arrive_counter: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_correction_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
        stream=None,
    ) -> None:
        self.runner(
            x,
            weight,
            partials,
            arrive_counter,
            topk_logits,
            topk_ids,
            topk_weights,
            router_logits=router_logits,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=routed_scaling_factor,
            stream=stream,
        )

    def prepare_call(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        partials: torch.Tensor,
        arrive_counter: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_correction_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
    ) -> PreparedCall:
        def _invoke() -> None:
            self.run(
                x,
                weight,
                partials,
                arrive_counter,
                topk_logits,
                topk_ids,
                topk_weights,
                router_logits=router_logits,
                correction_bias=correction_bias,
                image_correction_bias=image_correction_bias,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
                routed_scaling_factor=routed_scaling_factor,
            )

        return PreparedCall(run=_invoke, output=topk_weights, owners=())


class _BenchmarkFixtures:
    """Weak-referenceable bundle of synthetic tensors shared only across live trials."""

    def __init__(self, tensors: dict[str, torch.Tensor | None]) -> None:
        self.tensors = tensors


_BENCHMARK_FIXTURES: weakref.WeakValueDictionary[
    tuple[object, ...], _BenchmarkFixtures
] = weakref.WeakValueDictionary()


def _fused_router_benchmark_call(state: PreparedFusedRouterTopK) -> PreparedCall:
    """Build a self-cleaning representative benchmark call without pinning VRAM."""
    query = state.query
    device = state.device
    bias_dtype = torch.bfloat16 if query.bias_dtype == "bfloat16" else torch.float32
    key = (
        device.type,
        device.index,
        query.hidden,
        query.experts,
        query.top_k,
        query.max_rows,
        query.has_correction_bias,
        query.has_image_bias,
        query.has_valid_tokens,
        query.bias_dtype,
    )
    bundle = _BENCHMARK_FIXTURES.get(key)
    if bundle is None:
        gen = torch.Generator(device=device).manual_seed(2026)
        x_seed = (
            torch.randn((query.max_rows, query.hidden), device=device, generator=gen)
            * 0.25
        ).bfloat16()
        tensors: dict[str, torch.Tensor | None] = {
            "x_seed": x_seed,
            "x": x_seed.clone(),
            "weight": (
                torch.randn((query.experts, query.hidden), device=device, generator=gen)
                * 0.05
            ).bfloat16(),
            "arrive_counter": torch.zeros(
                state.counter_shape, dtype=torch.int32, device=device
            ),
            "router_logits": torch.empty(
                (query.max_rows, query.experts), dtype=torch.float32, device=device
            ),
            "topk_logits": torch.empty(
                (query.max_rows, query.top_k), dtype=torch.float32, device=device
            ),
            "topk_ids": torch.empty(
                (query.max_rows, query.top_k), dtype=torch.int32, device=device
            ),
            "topk_weights": torch.empty(
                (query.max_rows, query.top_k), dtype=torch.float32, device=device
            ),
            "correction_bias": (
                torch.randn(
                    (query.experts,), device=device, generator=gen, dtype=bias_dtype
                )
                * 0.1
                if query.has_correction_bias
                else None
            ),
            "image_correction_bias": (
                torch.randn(
                    (query.experts,), device=device, generator=gen, dtype=bias_dtype
                )
                * 0.1
                if query.has_image_bias
                else None
            ),
            "image_mask": (
                torch.zeros((query.max_rows,), dtype=torch.uint8, device=device)
                if query.has_image_bias
                else None
            ),
            "num_valid_tokens": (
                torch.tensor([query.max_rows], dtype=torch.int32, device=device)
                if query.has_valid_tokens
                else None
            ),
        }
        bundle = _BenchmarkFixtures(tensors)
        _BENCHMARK_FIXTURES[key] = bundle

    partials = torch.empty(state.partials_shape, dtype=torch.float32, device=device)
    live: list[object] = [bundle, partials]

    def _invoke() -> None:
        b = live[0]
        p = live[1]
        assert isinstance(b, _BenchmarkFixtures)
        t = b.tensors
        state.run(
            t["x"],
            t["weight"],
            p,
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
            image_correction_bias=t["image_correction_bias"],
            image_mask=t["image_mask"],
            num_valid_tokens=t["num_valid_tokens"],
            routed_scaling_factor=1.0,
        )

    def _produce() -> None:
        b = live[0]
        assert isinstance(b, _BenchmarkFixtures)
        t = b.tensors
        t["x"].copy_(t["x_seed"])

    def _restore() -> None:
        if live:
            b = live[0]
            if isinstance(b, _BenchmarkFixtures):
                b.tensors["arrive_counter"].zero_()

    def _close() -> None:
        live.clear()

    return PreparedCall(
        run=_invoke,
        output=bundle.tensors["topk_weights"],
        produce=_produce,
        owners=(),
        restore=_restore,
        close=_close,
    )


def plan_fused_router_topk(
    query: FusedRouterTopKQuery,
    *,
    invocation=FrozenMapping(),
    override: FusedRouterTopKConfig | None = None,
) -> Plan:
    """Declare a prepared ``FusedRouterTopKKernel`` plan for ``PreparationSession``."""
    if not isinstance(query, FusedRouterTopKQuery):
        raise TypeError("FusedRouterTopK plan requires FusedRouterTopKQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("FusedRouterTopK has no invocation metadata")
    TUNING.validate_query(query, None)
    compile_query = TUNING.encode_query(
        replace(query, autotune_effort="default", dsmem_allowed=True)
    )

    def compile_jobs(config: FusedRouterTopKConfig, device):
        del device
        return (
            CompileJob.create(
                "b12x.moe._fused_router_topk:_compile_prepared_fused_router_topk",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory_requirements(config: FusedRouterTopKConfig, device):
        nbytes = _partials_nbytes(query, config)
        if nbytes <= 0:
            return MemoryRequirements()
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    "moe.fused_router_topk.partials",
                    nbytes=nbytes,
                    device=torch.device("cuda", device.ordinal),
                    alignment=16,
                ),
            ),
        )

    def materialize(selection, device):
        programs = _compile_prepared_fused_router_topk(
            compile_query,
            TUNING.encode_config(selection.config),
            device.ordinal,
        )
        load_programs(programs)
        launcher = programs["router"]
        if selection.config.use_dsmem:
            n_blocks = (query.experts + 15) // 16
            if not validate_launcher_dsmem_cluster(
                launcher,
                grid_x=n_blocks,
                cluster_size=selection.config.split_k,
                threads_per_block=selection.config.warps * _LANES,
                dynamic_smem_bytes=_fused_router_dsmem_smem_bytes(
                    selection.config.warps, query.max_rows
                ),
                require_single_wave=False,
                ordinal=device.ordinal,
            ):
                raise CandidateResourceIneligibleError(
                    f"Compiled FusedRouterTopKKernel cannot launch cluster_size={selection.config.split_k} on device {device.ordinal}"
                )
        return attach_programs(
            PreparedFusedRouterTopK(
                query=query,
                config=selection.config,
                device=torch.device("cuda", device.ordinal),
                runner=launcher,
            ),
            programs,
        )

    def benchmark_call(state: PreparedFusedRouterTopK) -> PreparedCall:
        return _fused_router_benchmark_call(state)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=True,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory_requirements,
        _materialize=materialize,
        _benchmark_call=benchmark_call,
    )


__all__ = [
    "FUSED_ROUTER_TOPK_MAX_EXPERTS",
    "FUSED_ROUTER_TOPK_MAX_K",
    "FUSED_ROUTER_TOPK_MAX_ROWS",
    "FusedRouterTopKConfig",
    "FusedRouterTopKKernel",
    "FusedRouterTopKQuery",
    "PreparedFusedRouterTopK",
    "TUNING",
    "compile_fused_router_topk",
    "fused_router_topk_counter_shape",
    "fused_router_topk_partials_shape",
    "fused_router_topk_sm_budget",
    "fused_router_topk_split_k",
    "plan_fused_router_topk",
    "supports_fused_router_topk",
]
