# Copyright (c) 2025-2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native one-launch 24-head DSV4.1 BF16 MLA decode kernel for SM120.

Handles all 24 query heads in a single CTA per ``(token, split)`` by staging Q
for all 24 heads, gathering each KV window once (64 or 32 candidates in CW32
2-CTA/SM mode), dequantizing every K/V fragment once, and feeding both head
tiles (heads 0..15 and heads 16..23) in lockstep.

Supports:
- Standard split-K partials + parallel merge (CW64 and 2-CTA/SM CW32)
- Single-split ``EPILOGUE_FINAL_BF16`` direct output with ``attn_sink`` fold
- Lock-free last-CTA-wins atomic register-direct ``FUSED_MERGE`` (S=2, S=3@M>=64)
- Zero-copy ``SPLIT_SWA`` ring-history + staging gather
- Fused tail-64 ``Q_ROPE`` (split ``[rows, 64]`` or interleaved ``[rows, 32, 2]``)
- Weighted balanced SWA/NVFP4 split ranges (DP partition for S=3, S=4)
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import functools
import threading
import weakref
from typing import Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32_offset,
    ld_shared_u32,
    st_shared_f32_offset,
    st_shared_u32,
    store_bf16x2,
    store_v4_bf16x2,
)
from b12x._lib.intrinsics.constants import mma_m16n8k16_f32_bf16
from b12x._lib.intrinsics.math import fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    elem_pointer,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cs_v4_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_cs_v4_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import (
    byte_perm,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    mxfp8_pair_to_bf16x2_sm120,
    nvfp4_pair_to_bf16x2_sm120,
)
from b12x._lib.utils.device import get_active_sm_count
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.attention._shared.cute.ops import LOG2_E
from b12x.attention._shared.mla import decode_math as dm
from b12x.attention._shared.mla.decode_math import (
    EPILOGUE_FINAL_BF16,
    EPILOGUE_PARTIAL_WRITEBACK,
    _NEG_INF,
    _exp2_approx_ftz_f32,
    _log2_approx_ftz_f32,
)
from b12x.attention._shared.mla.kernel import _exit_thread
from b12x.attention._shared.mla.traits import (
    H24_BI as BI,
    H24_FUSED_MERGE_MAX_SPLITS as FUSED_MERGE_MAX_SPLITS,
)

# ---------------------------------------------------------------------------
# DSV4.1 BF16 H24 Geometry & SM120 Policy Constants
# ---------------------------------------------------------------------------
H24_HEADS = 24
HEADS = H24_HEADS
SMEM_LIMIT = 101376 - 1024  # sm_120 opt-in per-block limit minus DSL reserve

CAND_WINDOW = 64
CAND_WINDOW_32 = 32
KV_SMEM_STRIDE = 528  # Bank-conflict-free SWA MXFP8 stride (512B + 16B scales)
KV_SMEM_STRIDE_NVFP4 = 304  # Bank-conflict-free Indexed NVFP4 stride (256B + 32B + 16B)
Q_NOPE_STRIDE = 520
D_NOPE = 512
SM_P_STRIDE = 72
SM_P_STRIDE_32 = 40
N_V_CHUNKS = 8
MATH_THREADS = 256
BLOCK_THREADS = 288
REDUCE_GROUP_BYTES = 2 * 8 * 16 * 4  # 1024 B per head group
REDUCE_WARP_SUM_OFF = 8 * 16 * 4  # 512 B
QK_RED_FLOATS = 6 * 128  # 3072 B SOA split-K=2 QK reduction scratch

C1_CW32_MAX_ROWS = 8
C16_CW32_MIN_ROWS = 47
C16_CW32_MAX_ROWS = 62
C16_CW32_CTAS_PER_SM = 2
DRAFT_C16_SPLIT_MIN_ROWS = 60
DRAFT_C16_SPLIT_MAX_ROWS = 80
SPLIT_SWA_HISTORY_TOKENS = 128
SWA_SPLIT_WEIGHT = 1.8
FUSED_MERGE_S3_MIN_ROWS = 64
FUSED_MERGE_ARRIVE_STRIDE = 4  # 16B per token row to avoid L2 atomic false sharing
FUSED_MERGE_DEFAULT_MAX_ROWS = 512

KERNEL_ID = "attention.mla.sm120.decode_h24"
KERNEL_ID_ROPE = "attention.mla.sm120.decode_h24_rope"
KERNEL_ID_FINAL = "attention.mla.sm120.decode_h24_final"
KERNEL_ID_FINAL_ROPE = "attention.mla.sm120.decode_h24_final_rope"
KERNEL_ID_SPLIT = "attention.mla.sm120.decode_h24_split_swa"
KERNEL_ID_ROPE_SPLIT = "attention.mla.sm120.decode_h24_rope_split_swa"
KERNEL_ID_FINAL_SPLIT = "attention.mla.sm120.decode_h24_final_split_swa"
KERNEL_ID_FINAL_ROPE_SPLIT = "attention.mla.sm120.decode_h24_final_rope_split_swa"
KERNEL_ID_FUSED_MERGE = "attention.mla.sm120.decode_h24_fused_merge"
KERNEL_ID_FUSED_MERGE_ROPE = "attention.mla.sm120.decode_h24_fused_merge_rope"
KERNEL_ID_FUSED_MERGE_SPLIT = "attention.mla.sm120.decode_h24_fused_merge_split_swa"
KERNEL_ID_FUSED_MERGE_ROPE_SPLIT = (
    "attention.mla.sm120.decode_h24_fused_merge_rope_split_swa"
)
KERNEL_ID_CW32 = "attention.mla.sm120.decode_h24_cw32"
KERNEL_ID_ROPE_CW32 = "attention.mla.sm120.decode_h24_rope_cw32"
KERNEL_ID_SPLIT_CW32 = "attention.mla.sm120.decode_h24_split_swa_cw32"
KERNEL_ID_ROPE_SPLIT_CW32 = "attention.mla.sm120.decode_h24_rope_split_swa_cw32"
KERNEL_VERSION = 5

_SPLIT_ARRIVE_CONSTANT = "b12x.attention.mla.h24_decode.split_arrive"


def smem_offsets():
    """(name, offset, bytes) of the H24 CW64 layout, mirrored by storage_cls."""

    def align(value, to):
        return (value + to - 1) // to * to

    regions = (
        ("q", HEADS * Q_NOPE_STRIDE * 2, 128),
        ("kv", 2 * BI * KV_SMEM_STRIDE, 128),
        ("tag", 3 * BI * 4, 16),
        ("mbar", 6 * 8, 16),
        ("reduce", 2 * REDUCE_GROUP_BYTES, 4),
        ("sm_p", 16 * SM_P_STRIDE * 2, 128),
        ("sm_p2", 8 * SM_P_STRIDE * 2, 16),
    )
    out, offset = [], 0
    for name, size, alignment in regions:
        offset = align(offset, alignment)
        out.append((name, offset, size))
        offset += size
    return tuple(out), align(offset, 128)


def smem_offsets_cw32(*, single_buf: bool = False):
    """(name, offset, bytes) of the H24 CW32 layout, mirrored by storage_cls_cw32."""

    def align(value, to):
        return (value + to - 1) // to * to

    kv_bufs = 1 if single_buf else 2
    tag_bufs = 1 if single_buf else 3
    regions = (
        ("q", HEADS * Q_NOPE_STRIDE * 2, 128),
        ("kv", kv_bufs * CAND_WINDOW_32 * KV_SMEM_STRIDE, 128),
        ("tag", tag_bufs * CAND_WINDOW_32 * 4, 16),
        ("mbar", 6 * 8, 16),
        ("reduce", 2 * REDUCE_GROUP_BYTES, 4),
        ("qk_red", QK_RED_FLOATS * 4, 16),
        ("sm_p", 16 * SM_P_STRIDE_32 * 2, 128),
        ("sm_p2", 8 * SM_P_STRIDE_32 * 2, 16),
    )
    out, offset = [], 0
    for name, size, alignment in regions:
        offset = align(offset, alignment)
        out.append((name, offset, size))
        offset += size
    return tuple(out), align(offset, 128)


def check_traits(traits) -> None:
    from b12x.attention._shared.mla.smem import make_smem_layout
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat

    want = dict(
        model_type=ModelType.DSV41,
        compute_mode=ComputeMode.BF16,
        scale_format=ScaleFormat.NVFP4_E4M3,
        d_nope=D_NOPE,
        d_rope=0,
        d_v=512,
        quant_tile=64,
        num_scales=8,
        n_v_chunks=N_V_CHUNKS,
        nt_per_warp_xv=1,
        kv_smem_stride=544,
        q_nope_stride=Q_NOPE_STRIDE,
        bi=BI,
        hpb=16,
        block_threads=BLOCK_THREADS,
        math_threads=MATH_THREADS,
        v_has_rope=False,
        has_extra_cache=True,
        fp8_rope=False,
        latent_scale_per_token=False,
        fp8_internal=False,
    )
    have = {name: getattr(traits, name) for name in want}
    if have != want:
        raise ValueError(f"H24 MLA requires DSV4.1 BF16 traits {want}, got {have}")
    layout = make_smem_layout(traits)
    if (layout.sm_p_full_stride, layout.kv_bufs, layout.token_idx_buf_bytes) != (
        SM_P_STRIDE,
        2,
        BI * 4,
    ):
        raise ValueError("H24 MLA: b12x DSV4.1 shared-memory strides changed")


def compute_balanced_split_ranges(
    num_main_chunks: int,
    num_extra_chunks: int,
    num_splits: int,
    *,
    swa_weight: float = SWA_SPLIT_WEIGHT,
) -> tuple[tuple[int, int], ...]:
    """Partition ``num_main_chunks`` (SWA) + ``num_extra_chunks`` (NVFP4) into ``num_splits`` contiguous ranges.

    Minimizes ``(max_split_weight, boundary_crossings, sum_sq_weight)`` via exact DP so heavy SWA
    chunks (~1.8x per-chunk cost vs NVFP4) are balanced against NVFP4 chunks and SWA->NVFP4
    drain barriers are eliminated whenever possible (e.g., at S=3 on 2 SWA + 8 NVFP4:
    ``((0, 2), (2, 6), (6, 10))``).
    """
    m = int(num_main_chunks)
    e = int(num_extra_chunks)
    s = int(num_splits)
    if m < 0 or e < 0 or s < 1:
        raise ValueError(
            f"invalid split partition inputs: main={m}, extra={e}, splits={s}"
        )
    total = m + e
    if s == 1:
        return ((0, total),)
    if s >= total:
        return tuple((min(i, total), min(i + 1, total)) for i in range(s))
    w_scale = 100
    w_main = int(round(float(swa_weight) * w_scale))
    w_extra = w_scale
    drain_penalty = int(round(0.8 * w_scale))
    prefix = [0] * (total + 1)
    for i in range(total):
        prefix[i + 1] = prefix[i] + (w_main if i < m else w_extra)

    inf_cost = (10**18, 10**18, 10**18)
    dp = [[inf_cost] * (total + 1) for _ in range(s + 1)]
    parent = [[-1] * (total + 1) for _ in range(s + 1)]
    dp[0][0] = (0, 0, 0)
    for k in range(1, s + 1):
        for end in range(k, total - (s - k) + 1):
            best = inf_cost
            best_prev = -1
            for start in range(k - 1, end):
                prev_max, prev_cross, prev_sq = dp[k - 1][start]
                if prev_max >= inf_cost[0]:
                    continue
                cross = 1 if (start < m < end) else 0
                seg_w = prefix[end] - prefix[start] + (drain_penalty if cross else 0)
                cand = (
                    max(prev_max, seg_w),
                    prev_cross + cross,
                    prev_sq + seg_w * seg_w,
                )
                if cand < best:
                    best = cand
                    best_prev = start
            dp[k][end] = best
            parent[k][end] = best_prev

    ranges = []
    cur = total
    for k in range(s, 0, -1):
        prev = parent[k][cur]
        ranges.append((prev, cur))
        cur = prev
    ranges.reverse()
    return tuple(ranges)


def should_use_balanced_splits(num_splits: int, *, all_splits: bool = False) -> bool:
    """Return True when weighted balanced SWA+NVFP4 split bounds should apply.

    Default SM120 policy scopes balanced splits to ``S == 3`` and ``S == 4``
    (eliminating SWA->NVFP4 drain barriers), leaving ``S=5`` and ``S=20`` uniform.
    """
    s = int(num_splits)
    if s <= 1:
        return False
    if all_splits:
        return True
    return s in (3, 4)


def should_use_cw32(
    rows: int,
    *,
    has_extra: bool,
    topk: int,
    extra_topk: int,
    num_splits: int,
    chunks_per_split: int,
    max_chunks_per_row: int,
    direct_output: bool = False,
    return_lse: bool = False,
    enable_c16_cw32: bool = False,
    sm_count: int | None = None,
) -> tuple[bool, int, int]:
    """Return ``(enabled, cw32_main_chunks, cw32_splits)`` for SM120 CW32 H24 decode.

    Dual-cache (``has_extra=True``):
    - C=1 (``1 <= rows <= 8``): doubles maximal single-chunk dual-cache decode
      (``S=10 -> S=20``, ``CAND_WINDOW=32``, ``cps=1``).
    - C=16 (``47 <= rows <= 62``, opt-in ``enable_c16_cw32=True``): 2-CTA/SM
      ``single_buf=True`` at ``S = 2 * num_splits`` (<= ``2 * sm_count`` CTAs).

    SWA-only (``has_extra=False``):
    - C=1 (``1 <= rows <= 8``): single-chunk zero-loop cw32 (``S=4`` / ``S=5``).
    - Draft C=16 (``60 <= rows <= 80``, ``topk > 128``, ``num_splits == 3``):
      2-CTA/SM ``single_buf=True`` cw32 at ``S=3`` (<= ``2 * sm_count`` CTAs).
    """
    if direct_output or return_lse:
        return False, 0, 0
    tk = int(topk)
    if tk <= 0:
        return False, 0, 0
    r = int(rows)
    cw32_main = (tk + CAND_WINDOW_32 - 1) // CAND_WINDOW_32
    if sm_count is not None:
        max_c16_ctas = max(0, int(sm_count)) * C16_CW32_CTAS_PER_SM
    elif torch.cuda.is_available():
        from b12x._lib.utils.device import get_active_sm_count

        max_c16_ctas = (
            int(get_active_sm_count(torch.cuda.current_device())) * C16_CW32_CTAS_PER_SM
        )
    else:
        max_c16_ctas = 0

    if not has_extra:
        if 1 <= r <= C1_CW32_MAX_ROWS:
            if int(chunks_per_split) != 1:
                return False, 0, 0
            expected_cw64_splits = (tk + CAND_WINDOW - 1) // CAND_WINDOW
            if int(num_splits) != expected_cw64_splits:
                return False, 0, 0
            if cw32_main <= int(num_splits) or int(max_chunks_per_row) < cw32_main:
                return False, 0, 0
            return True, cw32_main, cw32_main

        if (
            DRAFT_C16_SPLIT_MIN_ROWS <= r <= DRAFT_C16_SPLIT_MAX_ROWS
            and tk > SPLIT_SWA_HISTORY_TOKENS
        ):
            target_splits = 3
            if (
                int(num_splits) != target_splits
                or cw32_main <= target_splits
                or int(max_chunks_per_row) < target_splits
                or r * target_splits > max_c16_ctas
            ):
                return False, 0, 0
            return True, cw32_main, target_splits

        return False, 0, 0

    etk = int(extra_topk)
    if etk <= 0:
        return False, 0, 0
    cw32_extra = (etk + CAND_WINDOW_32 - 1) // CAND_WINDOW_32
    cw32_total = cw32_main + cw32_extra

    if 1 <= r <= C1_CW32_MAX_ROWS:
        if int(chunks_per_split) != 1:
            return False, 0, 0
        expected_cw64_splits = (tk + CAND_WINDOW - 1) // CAND_WINDOW + (
            etk + CAND_WINDOW - 1
        ) // CAND_WINDOW
        if int(num_splits) != expected_cw64_splits:
            return False, 0, 0
        if cw32_total <= int(num_splits) or int(max_chunks_per_row) < cw32_total:
            return False, 0, 0
        return True, cw32_main, cw32_total

    if enable_c16_cw32 and C16_CW32_MIN_ROWS <= r <= C16_CW32_MAX_ROWS:
        if int(num_splits) < 2:
            return False, 0, 0
        cw32_splits = min(2 * int(num_splits), cw32_total)
        if (
            cw32_splits <= int(num_splits)
            or int(max_chunks_per_row) < cw32_splits
            or r * cw32_splits > max_c16_ctas
        ):
            return False, 0, 0
        return True, cw32_main, cw32_splits

    return False, 0, 0


def should_use_fused_merge(
    rows: int,
    num_splits: int,
    *,
    all_splits: bool = False,
    s3_min_rows: int = FUSED_MERGE_S3_MIN_ROWS,
) -> bool:
    """SM120 gate for H24 last-CTA-wins atomic fused sink-merge."""
    s = int(num_splits)
    if not (2 <= s <= FUSED_MERGE_MAX_SPLITS):
        return False
    if all_splits:
        return True
    return s == 2 or (s == 3 and int(rows) >= int(s3_min_rows))


def is_h24_decode_eligible(
    *,
    q_all: torch.Tensor,
    model_type: int,
    compute_mode: int,
    scale_format: int,
    fp8_rope: bool,
    per_token_len: bool,
    latent_scale_per_token: bool,
    v41_fp8_internal: bool,
    topk: int,
    has_extra: bool,
    extra_topk: int,
    latent_scale: float = 1.0,
) -> bool:
    """Return True when SM120 DSV4.1 BF16 24-head decode should use ``H24DecodeKernel``."""
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat

    if not q_all.is_cuda:
        return False
    if float(latent_scale) != 1.0:
        return False
    if int(q_all.shape[1]) != HEADS or int(q_all.shape[2]) != D_NOPE:
        return False
    if int(q_all.stride(2)) != 1:
        return False
    return bool(
        int(model_type) == int(ModelType.DSV41)
        and int(compute_mode) == int(ComputeMode.BF16)
        and int(scale_format) == int(ScaleFormat.NVFP4_E4M3)
        and not bool(fp8_rope)
        and bool(per_token_len)
        and not bool(latent_scale_per_token)
        and not bool(v41_fp8_internal)
        and int(topk) > 0
        and (not bool(has_extra) or int(extra_topk) > 0)
    )


def shared_split_arrive(
    device,
    *,
    min_rows: int = FUSED_MERGE_DEFAULT_MAX_ROWS,
    like: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a device-keyed zero-initialized 1D int32 arrival counter buffer.

    Each row occupies ``FUSED_MERGE_ARRIVE_STRIDE = 4`` int32 elements (16 B)
    to avoid L2 atomic false sharing. The winning CTA resets its own slot to 0
    on completion so the buffer remains zero between launches and CUDA graph replays.
    """
    from torch._subclasses.fake_tensor import FakeTensor
    from b12x._lib.device_constants import get_device_constant

    rows = max(int(min_rows), FUSED_MERGE_DEFAULT_MAX_ROWS)
    needed = rows * FUSED_MERGE_ARRIVE_STRIDE
    if like is not None and (
        isinstance(like, FakeTensor) or getattr(like, "is_meta", False)
    ):
        return like.new_zeros((needed,), dtype=torch.int32)
    dev = torch.device(device)
    return get_device_constant(
        _SPLIT_ARRIVE_CONSTANT,
        dev,
        lambda d, alloc: alloc((needed,), dtype=torch.int32, device=d).zero_(),
        key=(needed,),
    )


def _normalize_split_arrive(
    split_arrive: torch.Tensor | None, rows: int
) -> torch.Tensor:
    needed = int(rows) * FUSED_MERGE_ARRIVE_STRIDE
    if (
        split_arrive is None
        or split_arrive.ndim != 1
        or split_arrive.dtype != torch.int32
        or not split_arrive.is_contiguous()
        or int(split_arrive.numel()) < needed
    ):
        raise ValueError(
            f"H24 fused merge requires contiguous 1D int32 split_arrive with >={needed} elems, got "
            f"{None if split_arrive is None else (tuple(split_arrive.shape), split_arrive.dtype, split_arrive.stride())}"
        )
    return split_arrive


_H24_DECODE_LAUNCH_META: dict[
    int, tuple[weakref.ReferenceType[object], tuple[bool, bool]]
] = {}
_H24_DECODE_LAUNCH_META_LOCK = threading.RLock()


def _record_h24_decode_meta(
    program: object, *, fuse_rope: bool, split_angles: bool
) -> None:
    meta = (bool(fuse_rope), bool(split_angles))
    prog_id = id(program)

    def _evict(ref: weakref.ReferenceType[object], key: int = prog_id) -> None:
        with _H24_DECODE_LAUNCH_META_LOCK:
            entry = _H24_DECODE_LAUNCH_META.get(key)
            if entry is not None and entry[0] is ref:
                _H24_DECODE_LAUNCH_META.pop(key, None)

    try:
        ref = weakref.ref(program, _evict)
    except TypeError:
        return
    with _H24_DECODE_LAUNCH_META_LOCK:
        _H24_DECODE_LAUNCH_META[prog_id] = (ref, meta)


def _lookup_h24_decode_meta(program: object) -> tuple[bool, bool] | None:
    with _H24_DECODE_LAUNCH_META_LOCK:
        entry = _H24_DECODE_LAUNCH_META.get(id(program))
        if entry is not None and entry[0]() is program:
            return entry[1]
    return None


@dataclass(frozen=True)
class H24DecodeLaunch:
    """Prepared native H24 decode executable handle for direct b12x replay."""

    program: object
    fuse_rope: bool
    split_angles: bool = True

    @property
    def __b12x_programs__(self):
        return getattr(self.program, "__b12x_programs__", ())

    @property
    def __b12x_dependencies__(self):
        return (self.program,)


def _normalize_angles(
    angles: torch.Tensor | None,
    rows: int,
    *,
    require_contiguous: bool = False,
) -> tuple[torch.Tensor | None, bool]:
    """Validate and normalize optional FP32 rotary angles to ``(angles_2d, split_angles)``."""
    if angles is None:
        return None, True
    from torch._subclasses.fake_tensor import FakeTensor

    if angles.dtype != torch.float32 or int(angles.shape[0]) != int(rows):
        raise ValueError(
            f"H24 fused Q-RoPE expects FP32 angles for {rows} rows, got {tuple(angles.shape)} {angles.dtype}"
        )
    if angles.ndim == 2 and int(angles.shape[1]) == 64:
        if require_contiguous:
            if not angles.is_contiguous() or tuple(int(s) for s in angles.stride()) != (
                64,
                1,
            ):
                raise ValueError(
                    "retained H24 angles must be contiguous with "
                    f"shape ({int(rows)}, 64) and stride (64, 1), got "
                    f"shape {tuple(angles.shape)} and stride {tuple(angles.stride())}"
                )
        elif int(angles.stride(1)) != 1 or int(angles.stride(0)) % 4 != 0:
            raise ValueError(
                f"H24 fused Q-RoPE requires 16B-aligned row stride and unit col stride, got {tuple(angles.stride())}"
            )
        angles_2d, split_angles = angles, True
    elif angles.ndim == 3 and tuple(angles.shape[1:]) == (2, 32):
        if not angles.is_contiguous() or (
            require_contiguous and tuple(int(s) for s in angles.stride()) != (64, 32, 1)
        ):
            raise ValueError(
                "retained H24 [rows, 2, 32] angles must be contiguous with "
                f"stride (64, 32, 1), got shape {tuple(angles.shape)} and "
                f"stride {tuple(angles.stride())}"
                if require_contiguous
                else "H24 fused Q-RoPE [rows, 2, 32] angles must be contiguous"
            )
        angles_2d, split_angles = angles.reshape(int(rows), 64), True
    elif angles.ndim == 3 and tuple(angles.shape[1:]) == (32, 2):
        if not angles.is_contiguous() or (
            require_contiguous and tuple(int(s) for s in angles.stride()) != (64, 2, 1)
        ):
            raise ValueError(
                "H24 fused Q-RoPE interleaved [rows, 32, 2] angles must be contiguous"
            )
        angles_2d, split_angles = angles.view(int(rows), 64), False
    else:
        raise ValueError(
            f"H24 fused Q-RoPE expects [rows, 64], [rows, 2, 32], or [rows, 32, 2] FP32 angles, got {tuple(angles.shape)}"
        )
    if not (isinstance(angles_2d, FakeTensor) or getattr(angles_2d, "is_meta", False)):
        if int(angles_2d.data_ptr()) % 16 != 0:
            raise ValueError("H24 fused Q-RoPE requires 16-byte aligned angles storage")
    return angles_2d, split_angles


def _cache_flat_view(cache: torch.Tensor) -> torch.Tensor:
    if cache.is_contiguous():
        return cache.reshape(-1)
    if cache.ndim < 2:
        return cache
    span = 1
    for size, stride in zip(cache.shape, cache.stride(), strict=True):
        span += (int(size) - 1) * int(stride)
    return torch.as_strided(cache, size=(span,), stride=(1,))


def _normalize_split_swa(
    history: torch.Tensor,
    history_rows: torch.Tensor,
    *,
    swa_history_tokens: int = SPLIT_SWA_HISTORY_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate ``(history, history_rows)`` and return ``(history_flat, history_rows, stride_history_block)``."""
    from torch._subclasses.fake_tensor import FakeTensor

    min_bytes = int(swa_history_tokens) * 528
    if (
        history.ndim != 2
        or history.dtype != torch.uint8
        or int(history.stride(1)) != 1
        or int(history.shape[1]) < min_bytes
        or int(history.stride(0)) % 16 != 0
    ):
        raise ValueError(
            f"H24 split-SWA requires uint8 [rows, >={min_bytes}] history with 16B-aligned row stride, "
            f"got shape={tuple(history.shape)} stride={tuple(history.stride())} dtype={history.dtype}"
        )
    if not (isinstance(history, FakeTensor) or getattr(history, "is_meta", False)):
        if int(history.data_ptr()) % 16 != 0:
            raise ValueError("H24 split-SWA requires 16-byte aligned history storage")
    if (
        history_rows.ndim != 1
        or history_rows.dtype != torch.int64
        or not history_rows.is_contiguous()
    ):
        raise ValueError(
            f"H24 split-SWA requires contiguous 1D int64 history_rows, "
            f"got shape={tuple(history_rows.shape)} dtype={history_rows.dtype}"
        )
    return _cache_flat_view(history), history_rows, int(history.stride(0))


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    """GPU-scope acquire-release fence ordering CTA writes before cross-CTA split arrival."""
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    """GPU-scope acquire-release global uint32 atomic add. Returns prior value."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None):
    """GPU-scope relaxed global uint32 store (resets split arrival counter on winning CTA)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_u32(base_ptr: Int64, *, loc=None, ip=None):
    """Load 128 bits (4 x uint32) from global memory at L2 (.cg), bypassing L1."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_cg_u16(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 16 bits from global memory at L2 (.cg), zero-extended into uint32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 tmp; ld.global.cg.u16 tmp, [$1]; cvt.u32.u16 $0, tmp; }",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@functools.lru_cache(maxsize=1)
def storage_cls():
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "q": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, HEADS * Q_NOPE_STRIDE], 128
        ],
        "kv": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, 2 * BI * KV_SMEM_STRIDE], 128
        ],
        "tag": cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 3 * BI], 16],
        "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 6], 16],
        "reduce": cute.struct.MemRange[cutlass.Float32, 2 * REDUCE_GROUP_BYTES // 4],
        "sm_p": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, 16 * SM_P_STRIDE], 128
        ],
        "sm_p2": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, 8 * SM_P_STRIDE], 16
        ],
    }
    storage = cute.struct(SharedStorage)
    expected, total = smem_offsets()
    if dict(storage._offsets) != {name: offset for name, offset, _ in expected}:
        raise ValueError(
            f"H24 SharedStorage offsets {dict(storage._offsets)} diverge from {expected}"
        )
    if int(storage.size_in_bytes()) != total or total > SMEM_LIMIT:
        raise ValueError(
            f"H24 SharedStorage is {int(storage.size_in_bytes())} B (layout {total}, limit {SMEM_LIMIT})"
        )
    return storage


@functools.lru_cache(maxsize=2)
def storage_cls_cw32(single_buf: bool = False):
    class SharedStorageCW32:
        pass

    kv_bufs = 1 if single_buf else 2
    tag_bufs = 1 if single_buf else 3
    SharedStorageCW32.__annotations__ = {
        "q": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, HEADS * Q_NOPE_STRIDE], 128
        ],
        "kv": cute.struct.Align[
            cute.struct.MemRange[
                cutlass.Uint8, kv_bufs * CAND_WINDOW_32 * KV_SMEM_STRIDE
            ],
            128,
        ],
        "tag": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint32, tag_bufs * CAND_WINDOW_32], 16
        ],
        "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 6], 16],
        "reduce": cute.struct.MemRange[cutlass.Float32, 2 * REDUCE_GROUP_BYTES // 4],
        "qk_red": cute.struct.Align[
            cute.struct.MemRange[cutlass.Float32, QK_RED_FLOATS], 16
        ],
        "sm_p": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, 16 * SM_P_STRIDE_32], 128
        ],
        "sm_p2": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, 8 * SM_P_STRIDE_32], 16
        ],
    }
    storage = cute.struct(SharedStorageCW32)
    expected, total = smem_offsets_cw32(single_buf=single_buf)
    if dict(storage._offsets) != {name: offset for name, offset, _ in expected}:
        raise ValueError(
            f"H24 CW32 SharedStorage offsets {dict(storage._offsets)} diverge from {expected}"
        )
    if int(storage.size_in_bytes()) != total or total > SMEM_LIMIT:
        raise ValueError(
            f"H24 CW32 SharedStorage is {int(storage.size_in_bytes())} B (layout {total}, limit {SMEM_LIMIT})"
        )
    return storage


@dsl_user_op
def _rotate_bf16x2(
    pair_u32: Uint32, c: Float32, s: Float32, *, loc=None, ip=None
) -> Uint32:
    """Rotate one packed bf16x2 interleaved pair (a, b) in FP32 and repack to bf16x2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pair_u32).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
                Float32(s).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi;
                .reg .f32 a, b, t0, t1, oa, ob;
                shl.b32 lo, $1, 16;
                and.b32 hi, $1, 0xFFFF0000;
                mov.b32 a, lo;
                mov.b32 b, hi;
                mul.f32 t0, b, $3;
                mul.f32 t1, b, $2;
                neg.f32 t0, t0;
                fma.rn.f32 oa, a, $2, t0;
                fma.rn.f32 ob, a, $3, t1;
                cvt.rn.bf16x2.f32 $0, ob, oa;
            }
            """,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def s0_load_q24(
    q_token: cute.Tensor,
    q_addr: Int32,
    tid: Int32,
    angles_row=None,
    *,
    fuse_rope: cutlass.Constexpr = False,
    split_angles: cutlass.Constexpr = True,
    streaming_q: cutlass.Constexpr = False,
    coherent_loads: cutlass.Constexpr = False,
):
    """Vectorized 128-bit (8x BF16) Q loader for all 24 heads (1536 packs / 256 threads = 6 packs/thread).

    When ``fuse_rope=True``, threads owning dims [448, 512) (``(tid & 63) >= 56``, 32 threads total) load 4 FP32
    (cos, sin) pairs once and rotate each 8x BF16 pack in registers before writing to SMEM across all 6 head steps.
    When ``streaming_q=True`` (prefill), uses ``ld.global.cs.v4.u32`` (evict-first) so one-shot Q rows do not
    evict L2-resident compressed KV pages. When ``coherent_loads=True`` (active SM120 PDL), uses coherent
    ``ld_global_v4_u32`` instead of ``.nc`` so upstream PDL writes cannot be observed stale through the RO cache.
    """
    pack = tid & Int32(63)
    h0 = tid >> Int32(6)
    d = pack * Int32(8)
    if cutlass.const_expr(fuse_rope):
        is_rope = pack >= Int32(56)
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        if is_rope:
            pair0 = (pack - Int32(56)) * Int32(4)
            if cutlass.const_expr(split_angles):
                if cutlass.const_expr(coherent_loads):
                    cu0, cu1, cu2, cu3 = ld_global_v4_u32(
                        (angles_row.iterator + pair0).toint()
                    )
                    su0, su1, su2, su3 = ld_global_v4_u32(
                        (angles_row.iterator + pair0 + Int32(32)).toint()
                    )
                else:
                    cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(
                        (angles_row.iterator + pair0).toint()
                    )
                    su0, su1, su2, su3 = ld_global_nc_v4_u32(
                        (angles_row.iterator + pair0 + Int32(32)).toint()
                    )
                c0, c1, c2, c3 = (
                    u32_as_f32(cu0),
                    u32_as_f32(cu1),
                    u32_as_f32(cu2),
                    u32_as_f32(cu3),
                )
                s0, s1, s2, s3 = (
                    u32_as_f32(su0),
                    u32_as_f32(su1),
                    u32_as_f32(su2),
                    u32_as_f32(su3),
                )
            else:
                if cutlass.const_expr(coherent_loads):
                    a0, a1, a2, a3 = ld_global_v4_u32(
                        (angles_row.iterator + pair0 * Int32(2)).toint()
                    )
                    b0, b1, b2, b3 = ld_global_v4_u32(
                        (angles_row.iterator + pair0 * Int32(2) + Int32(4)).toint()
                    )
                else:
                    a0, a1, a2, a3 = ld_global_nc_v4_u32(
                        (angles_row.iterator + pair0 * Int32(2)).toint()
                    )
                    b0, b1, b2, b3 = ld_global_nc_v4_u32(
                        (angles_row.iterator + pair0 * Int32(2) + Int32(4)).toint()
                    )
                c0, s0, c1, s1 = (
                    u32_as_f32(a0),
                    u32_as_f32(a1),
                    u32_as_f32(a2),
                    u32_as_f32(a3),
                )
                c2, s2, c3, s3 = (
                    u32_as_f32(b0),
                    u32_as_f32(b1),
                    u32_as_f32(b2),
                    u32_as_f32(b3),
                )
        for step in cutlass.range_constexpr((HEADS * (D_NOPE // 8)) // MATH_THREADS):
            h = h0 + Int32(step * 4)
            q_ptr = elem_pointer(q_token, (h, d)).toint()
            if cutlass.const_expr(streaming_q):
                v0, v1, v2, v3 = ld_global_cs_v4_u32(q_ptr)
            elif cutlass.const_expr(coherent_loads):
                v0, v1, v2, v3 = ld_global_v4_u32(q_ptr)
            else:
                v0, v1, v2, v3 = ld_global_nc_v4_u32(q_ptr)
            if is_rope:
                v0 = _rotate_bf16x2(v0, c0, s0)
                v1 = _rotate_bf16x2(v1, c1, s1)
                v2 = _rotate_bf16x2(v2, c2, s2)
                v3 = _rotate_bf16x2(v3, c3, s3)
            st_shared_v4_u32(
                q_addr + (h * Int32(Q_NOPE_STRIDE) + d) * Int32(2), v0, v1, v2, v3
            )
    else:
        for step in cutlass.range_constexpr((HEADS * (D_NOPE // 8)) // MATH_THREADS):
            h = h0 + Int32(step * 4)
            q_ptr = elem_pointer(q_token, (h, d)).toint()
            if cutlass.const_expr(streaming_q):
                v0, v1, v2, v3 = ld_global_cs_v4_u32(q_ptr)
            elif cutlass.const_expr(coherent_loads):
                v0, v1, v2, v3 = ld_global_v4_u32(q_ptr)
            else:
                v0, v1, v2, v3 = ld_global_nc_v4_u32(q_ptr)
            st_shared_v4_u32(
                q_addr + (h * Int32(Q_NOPE_STRIDE) + d) * Int32(2), v0, v1, v2, v3
            )
    cute.arch.barrier(barrier_id=2, number_of_threads=MATH_THREADS)


@cute.jit
def _split_arrive_elect_last(
    split_arrive: cute.Tensor,
    token_idx: Int32,
    num_splits: cutlass.Constexpr,
    is_last_smem_addr: Int32,
    tid: Int32,
) -> Uint32:
    """Lock-free last-CTA-wins split arrival across MATH_THREADS using a dedicated SMEM slot."""
    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
    if tid == Int32(0):
        _fence_acq_rel_gpu()
        arrive_ptr = get_ptr_as_int64(
            split_arrive,
            token_idx.to(Int64) * Int64(FUSED_MERGE_ARRIVE_STRIDE),
        )
        prev = _atom_add_acq_rel_gpu_u32(arrive_ptr, Uint32(1))
        is_last = Uint32(0)
        if prev == Uint32(num_splits - 1):
            _st_relaxed_gpu_u32(arrive_ptr, Uint32(0))
            is_last = Uint32(1)
        st_shared_u32(is_last_smem_addr, is_last)
    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
    return ld_shared_u32(is_last_smem_addr)


@dsl_user_op
def _ue8m0x2_to_bf16x2_sm120(packed16: Uint32, *, loc=None, ip=None) -> Uint32:
    """Convert two packed UE8M0 scale bytes (in low 16 bits) to bf16x2 on SM120a."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(packed16).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 sf;
                cvt.u16.u32 sf, $1;
                cvt.rn.bf16x2.ue8m0x2 $0, sf;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mxfp8_pairs_with_bf16_scale_sm120(
    packed0: Uint32,
    packed1: Uint32,
    scale_pair: Uint32,
    *,
    hi: bool,
    loc=None,
    ip=None,
):
    """Decode two E4M3 pairs and scale by the low or high BF16 lane of ``scale_pair``."""
    sel = "0x3232" if hi else "0x1010"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(packed0).ir_value(loc=loc, ip=ip),
            Uint32(packed1).ir_value(loc=loc, ip=ip),
            Uint32(scale_pair).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 q0, q1;
            .reg .b32 v0, v1, factors;
            cvt.u16.u32 q0, $2;
            cvt.u16.u32 q1, $3;
            cvt.rn.bf16x2.e4m3x2 v0, q0;
            cvt.rn.bf16x2.e4m3x2 v1, q1;
            prmt.b32 factors, $4, $4, {sel};
            mul.bf16x2 $0, v0, factors;
            mul.bf16x2 $1, v1, factors;
        }}
        """,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _nvfp4_pairs_with_bf16_scale_sm120(
    packed0: Uint32,
    packed1: Uint32,
    scale_pair: Uint32,
    *,
    hi: bool,
    loc=None,
    ip=None,
):
    """Decode two E2M1 pairs and scale by the low or high BF16 lane of ``scale_pair``."""
    sel = "0x3232" if hi else "0x1010"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(packed0).ir_value(loc=loc, ip=ip),
            Uint32(packed1).ir_value(loc=loc, ip=ip),
            Uint32(scale_pair).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b8 q0, q1;
            .reg .b32 v0, v1, factors;
            cvt.u8.u32 q0, $2;
            cvt.u8.u32 q1, $3;
            cvt.rn.bf16x2.e2m1x2 v0, q0;
            cvt.rn.bf16x2.e2m1x2 v1, q1;
            prmt.b32 factors, $4, $4, {sel};
            mul.bf16x2 $0, v0, factors;
            mul.bf16x2 $1, v1, factors;
        }}
        """,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_shared_u16_offset_u32(
    smem_addr: Int32, byte_offset: int, *, loc=None, ip=None
) -> Uint32:
    """Load one shared u16 zero-extended to u32 at a compile-time byte displacement."""
    offset = int(byte_offset)
    address = f"[$1+{offset}]" if offset else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            f"ld.shared.u16 $0, {address};",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_u8_offset_u32(
    smem_addr: Int32, byte_offset: int, *, loc=None, ip=None
) -> Uint32:
    """Load one shared u8 zero-extended to u32 at a compile-time byte displacement."""
    offset = int(byte_offset)
    address = f"[$1+{offset}]" if offset else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            f"ld.shared.u8 $0, {address};",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _qk_source_pair(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    valid: cutlass.Boolean,
    *,
    swa: cutlass.Constexpr,
    assume_valid: cutlass.Constexpr = True,
    vec_nvfp4: cutlass.Constexpr = True,
    single_path: cutlass.Constexpr = False,
):
    """DSV41 QK with hoisted vector scale loads (1x v4.u32 SWA, 2x v4.u32 NVFP4) fed to both head tiles.

    Uses bank-conflict-free SMEM row strides: 528 B (+4 banks/row) for SWA MXFP8 and 304 B
    (+12 banks/row) for Indexed NVFP4. Fast path (``assume_valid=True``) is fully unrolled with
    zero branches and hoisted 128-bit scale loads. When ``single_path=True`` (used by
    ``H24DecodeKernel`` to shrink ``.text`` ~45% for cold I-cache parity with ``cc3f2eda``),
    collapses ``all_valid`` and partial into one predicated hoisted-scale path with NaN-safe
    invalid-slot zeroing.
    """
    kv_row_stride = cutlass.const_expr(KV_SMEM_STRIDE if swa else KV_SMEM_STRIDE_NVFP4)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    tid_shift = tid << Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_row2 = Int32(16) + (lane & Int32(7))
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = warp_first_cand + gid
    row = kv_addr + kv_gid_row * Int32(kv_row_stride)
    q_a_base = q_addr + (a_row * Int32(Q_NOPE_STRIDE) + a_col) * Int32(2)
    q_c_base = q_addr + (a_row2 * Int32(Q_NOPE_STRIDE) + a_col) * Int32(2)
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]
    if cutlass.const_expr(assume_valid or single_path):
        if cutlass.const_expr(swa):
            if cutlass.const_expr(single_path):
                sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if valid:
                    sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(512))
            else:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            lane_data_base = row + tid * Int32(2)
            for blk in cutlass.range_constexpr(8):
                s_word = sc_words[blk // 2]
                if cutlass.const_expr((blk & 1) == 0):
                    s_pair = _ue8m0x2_to_bf16x2_sm120(s_word)
                else:
                    s_pair = _ue8m0x2_to_bf16x2_sm120(s_word >> Uint32(16))
                for ks in cutlass.range_constexpr(4):
                    ko_imm = blk * 64 + ks * 16
                    p0 = _ld_shared_u16_offset_u32(lane_data_base, ko_imm)
                    p1 = _ld_shared_u16_offset_u32(lane_data_base, ko_imm + 8)
                    b0, b1 = _mxfp8_pairs_with_bf16_scale_sm120(
                        p0, p1, s_pair, hi=(ks >= 2)
                    )
                    if cutlass.const_expr(single_path):
                        if not valid:
                            b0 = Uint32(0)
                            b1 = Uint32(0)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
        else:
            if cutlass.const_expr(single_path):
                sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                sw4, sw5, sw6, sw7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if valid:
                    sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(256))
                    sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row + Int32(272))
            else:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(256))
                sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            if cutlass.const_expr(vec_nvfp4):
                lane_v2_base = row + tid * Int32(8)
                for blk in cutlass.range_constexpr(8):
                    s01, s23 = fp8x4_e4m3_to_bfloat2x2_native_sm120(sc_words[blk])
                    w0, w1 = ld_shared_v2_u32(lane_v2_base + Int32(blk * 32))
                    for ks in cutlass.range_constexpr(4):
                        ko_imm = blk * 64 + ks * 16
                        w0_ks = cute.arch.shuffle_sync(w0, ks, mask_and_clamp=0x1C03)
                        w1_ks = cute.arch.shuffle_sync(w1, ks, mask_and_clamp=0x1C03)
                        b0, b1 = _nvfp4_pairs_with_bf16_scale_sm120(
                            w0_ks >> tid_shift,
                            w1_ks >> tid_shift,
                            s01 if ks < 2 else s23,
                            hi=((ks & 1) == 1),
                        )
                        if cutlass.const_expr(single_path):
                            if not valid:
                                b0 = Uint32(0)
                                b1 = Uint32(0)
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            q_a_base + Int32(ko_imm * 2)
                        )
                        q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                            q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                        )
                        c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(
                            q_c_base + Int32(ko_imm * 2)
                        )
                        r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                            r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                        )
            else:
                lane_data_base = row + tid
                for blk in cutlass.range_constexpr(8):
                    s01, s23 = fp8x4_e4m3_to_bfloat2x2_native_sm120(sc_words[blk])
                    for ks in cutlass.range_constexpr(4):
                        ko_imm = blk * 64 + ks * 16
                        byte_imm = blk * 32 + ks * 8
                        p0 = _ld_shared_u8_offset_u32(lane_data_base, byte_imm)
                        p1 = _ld_shared_u8_offset_u32(lane_data_base, byte_imm + 4)
                        b0, b1 = _nvfp4_pairs_with_bf16_scale_sm120(
                            p0, p1, s01 if ks < 2 else s23, hi=((ks & 1) == 1)
                        )
                        if cutlass.const_expr(single_path):
                            if not valid:
                                b0 = Uint32(0)
                                b1 = Uint32(0)
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            q_a_base + Int32(ko_imm * 2)
                        )
                        q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                            q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                        )
                        c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(
                            q_c_base + Int32(ko_imm * 2)
                        )
                        r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                            r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                        )
    else:
        for blk in cutlass.range(8, unroll=1):
            blk_i = Int32(blk)
            if cutlass.const_expr(swa):
                s_pair = Uint32(0)
                if valid:
                    s_pair = _ue8m0x2_to_bf16x2_sm120(
                        dm._ld_u16_zext(row, Int32(512) + blk_i * Int32(2))
                    )
                for ks in cutlass.range_constexpr(4):
                    ko = blk_i * Int32(64) + Int32(ks * 16)
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        dim_even = ko + tid * Int32(2)
                        p0 = dm._ld_u16_zext(row, dim_even)
                        p1 = dm._ld_u16_zext(row, dim_even + Int32(8))
                        b0, b1 = _mxfp8_pairs_with_bf16_scale_sm120(
                            p0, p1, s_pair, hi=(ks >= 2)
                        )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + ko * Int32(2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + ko * Int32(2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
            else:
                s01, s23 = Uint32(0), Uint32(0)
                w0, w1 = Uint32(0), Uint32(0)
                if valid:
                    s_word = ld_shared_u32(row + Int32(256) + blk_i * Int32(4))
                    s01, s23 = fp8x4_e4m3_to_bfloat2x2_native_sm120(s_word)
                    if cutlass.const_expr(vec_nvfp4):
                        w0, w1 = ld_shared_v2_u32(
                            row + blk_i * Int32(32) + tid * Int32(8)
                        )
                for ks in cutlass.range_constexpr(4):
                    ko = blk_i * Int32(64) + Int32(ks * 16)
                    if cutlass.const_expr(vec_nvfp4):
                        w0_ks = cute.arch.shuffle_sync(w0, ks, mask_and_clamp=0x1C03)
                        w1_ks = cute.arch.shuffle_sync(w1, ks, mask_and_clamp=0x1C03)
                        b0, b1 = _nvfp4_pairs_with_bf16_scale_sm120(
                            w0_ks >> tid_shift,
                            w1_ks >> tid_shift,
                            s01 if ks < 2 else s23,
                            hi=((ks & 1) == 1),
                        )
                    else:
                        b0, b1 = Uint32(0), Uint32(0)
                        if valid:
                            byte_off = blk_i * Int32(32) + Int32(ks * 8) + tid
                            p0 = dm._ld_u8_zext(row, byte_off)
                            p1 = dm._ld_u8_zext(row, byte_off + Int32(4))
                            b0, b1 = _nvfp4_pairs_with_bf16_scale_sm120(
                                p0, p1, s01 if ks < 2 else s23, hi=((ks & 1) == 1)
                            )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + ko * Int32(2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + ko * Int32(2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
    return q0, q1, q2, q3, r0, r1, r2, r3


@cute.jit
def _qk_source_pair_half(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    valid: cutlass.Boolean,
    k_half: Int32,
    *,
    swa: cutlass.Constexpr,
    vec_nvfp4: cutlass.Constexpr = True,
):
    """Split-K=2 DSV41 QK half (4 blocks = 256 dims per warp) for CAND_WINDOW=32.

    Warps 0..3 compute K-dims [0, 256) (k_half=0) while warps 4..7 compute K-dims [256, 512)
    (k_half=1) on the same 32 candidates so all 8 math warps stay 100% active on SM120's 4
    sub-cores with half the unrolled MMA blocks and half the live scale registers.
    """
    kv_row_stride = cutlass.const_expr(KV_SMEM_STRIDE if swa else KV_SMEM_STRIDE_NVFP4)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    tid_shift = tid << Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_row2 = Int32(16) + (lane & Int32(7))
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = warp_first_cand + gid
    row = kv_addr + kv_gid_row * Int32(kv_row_stride)
    q_half_off = k_half * Int32(512)  # 256 BF16 dims = 512 bytes
    q_a_base = q_addr + (a_row * Int32(Q_NOPE_STRIDE) + a_col) * Int32(2) + q_half_off
    q_c_base = q_addr + (a_row2 * Int32(Q_NOPE_STRIDE) + a_col) * Int32(2) + q_half_off
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]
    if cutlass.const_expr(swa):
        sw0, sw1 = Uint32(0), Uint32(0)
        if valid:
            sw0, sw1 = ld_shared_v2_u32(row + Int32(512) + k_half * Int32(8))
        sc_words = (sw0, sw1)
        lane_data_base = row + k_half * Int32(256) + tid * Int32(2)
        for blk in cutlass.range_constexpr(4):
            s_word = sc_words[blk // 2]
            if cutlass.const_expr((blk & 1) == 0):
                s_pair = _ue8m0x2_to_bf16x2_sm120(s_word)
            else:
                s_pair = _ue8m0x2_to_bf16x2_sm120(s_word >> Uint32(16))
            for ks in cutlass.range_constexpr(4):
                ko_imm = blk * 64 + ks * 16
                p0 = _ld_shared_u16_offset_u32(lane_data_base, ko_imm)
                p1 = _ld_shared_u16_offset_u32(lane_data_base, ko_imm + 8)
                b0, b1 = _mxfp8_pairs_with_bf16_scale_sm120(
                    p0, p1, s_pair, hi=(ks >= 2)
                )
                if not valid:
                    b0 = Uint32(0)
                    b1 = Uint32(0)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                    q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                )
                c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                    r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                )
    else:
        sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if valid:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(256) + k_half * Int32(16))
        sc_words = (sw0, sw1, sw2, sw3)
        if cutlass.const_expr(vec_nvfp4):
            lane_v2_base = row + k_half * Int32(128) + tid * Int32(8)
            for blk in cutlass.range_constexpr(4):
                s01, s23 = fp8x4_e4m3_to_bfloat2x2_native_sm120(sc_words[blk])
                w0, w1 = ld_shared_v2_u32(lane_v2_base + Int32(blk * 32))
                for ks in cutlass.range_constexpr(4):
                    ko_imm = blk * 64 + ks * 16
                    w0_ks = cute.arch.shuffle_sync(w0, ks, mask_and_clamp=0x1C03)
                    w1_ks = cute.arch.shuffle_sync(w1, ks, mask_and_clamp=0x1C03)
                    b0, b1 = _nvfp4_pairs_with_bf16_scale_sm120(
                        w0_ks >> tid_shift,
                        w1_ks >> tid_shift,
                        s01 if ks < 2 else s23,
                        hi=((ks & 1) == 1),
                    )
                    if not valid:
                        b0 = Uint32(0)
                        b1 = Uint32(0)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
        else:
            lane_data_base = row + k_half * Int32(128) + tid
            for blk in cutlass.range_constexpr(4):
                s01, s23 = fp8x4_e4m3_to_bfloat2x2_native_sm120(sc_words[blk])
                for ks in cutlass.range_constexpr(4):
                    ko_imm = blk * 64 + ks * 16
                    byte_imm = blk * 32 + ks * 8
                    p0 = _ld_shared_u8_offset_u32(lane_data_base, byte_imm)
                    p1 = _ld_shared_u8_offset_u32(lane_data_base, byte_imm + 4)
                    b0, b1 = _nvfp4_pairs_with_bf16_scale_sm120(
                        p0, p1, s01 if ks < 2 else s23, hi=((ks & 1) == 1)
                    )
                    if not valid:
                        b0 = Uint32(0)
                        b1 = Uint32(0)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
    return q0, q1, q2, q3, r0, r1, r2, r3


@dsl_user_op
def st_shared_bf16x2_from_f32(
    addr: Int32, f0: Float32, f1: Float32, *, loc=None, ip=None
):
    """Pack two FP32 values to bf16x2 (f0 low, f1 high) and store 32 bits to shared memory."""
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(f0).ir_value(loc=loc, ip=ip),
            Float32(f1).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 packed;
            cvt.rn.bf16x2.f32 packed, $2, $1;
            st.shared.u32 [$0], packed;
        }
        """,
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mxfp8_pv_pair_sel_sm120(
    q0: Uint32,
    q8: Uint32,
    sc0_word: Uint32,
    sc8_word: Uint32,
    prmt_sel: Int32,
    *,
    loc=None,
    ip=None,
):
    """Decode two MXFP8 E4M3 pairs (row0, row8), extracting (sc0, sc8) from packed u32 scale words."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(q0).ir_value(loc=loc, ip=ip),
            Uint32(q8).ir_value(loc=loc, ip=ip),
            Uint32(sc0_word).ir_value(loc=loc, ip=ip),
            Uint32(sc8_word).ir_value(loc=loc, ip=ip),
            Int32(prmt_sel).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 hq0, hq8, sf;
            .reg .b32 v0, v8, sf_pair, s08, f0, f8;
            cvt.u16.u32 hq0, $2;
            cvt.u16.u32 hq8, $3;
            prmt.b32 sf_pair, $4, $5, $6;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.ue8m0x2 s08, sf;
            cvt.rn.bf16x2.e4m3x2 v0, hq0;
            cvt.rn.bf16x2.e4m3x2 v8, hq8;
            prmt.b32 f0, s08, s08, 0x1010;
            prmt.b32 f8, s08, s08, 0x3232;
            mul.bf16x2 $0, v0, f0;
            mul.bf16x2 $1, v8, f8;
        }
        """,
        "=r,=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _nvfp4_pv_pair_sel_sm120(
    q0: Uint32,
    q8: Uint32,
    sc0_word: Uint32,
    sc8_word: Uint32,
    prmt_sel: Int32,
    *,
    loc=None,
    ip=None,
):
    """Decode two NVFP4 E2M1 pairs (row0, row8), extracting (sc0, sc8) from packed u32 scale words."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(q0).ir_value(loc=loc, ip=ip),
            Uint32(q8).ir_value(loc=loc, ip=ip),
            Uint32(sc0_word).ir_value(loc=loc, ip=ip),
            Uint32(sc8_word).ir_value(loc=loc, ip=ip),
            Int32(prmt_sel).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b8 bq0, bq8;
            .reg .b16 sf;
            .reg .b32 v0, v8, sf_pair, s08, f0, f8;
            cvt.u8.u32 bq0, $2;
            cvt.u8.u32 bq8, $3;
            prmt.b32 sf_pair, $4, $5, $6;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.e4m3x2 s08, sf;
            cvt.rn.bf16x2.e2m1x2 v0, bq0;
            cvt.rn.bf16x2.e2m1x2 v8, bq8;
            prmt.b32 f0, s08, s08, 0x1010;
            prmt.b32 f8, s08, s08, 0x3232;
            mul.bf16x2 $0, v0, f0;
            mul.bf16x2 $1, v8, f8;
        }
        """,
        "=r,=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _io_issue_gather_dsv41_decode(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_dst_addr: Int32,
    tag_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    page_block_size: cutlass.Constexpr,
    dsv41_swa: cutlass.Constexpr,
    use_mapping: cutlass.Constexpr = False,
    mapping_page_table=None,
    mapping_table_width: Int32 = Int32(-1),
    mapping_table_offset: Int64 = Int64(0),
    mapping_num_pages: Int64 = Int64(0),
    mapping_page_size: cutlass.Constexpr = 1,
    split_swa: cutlass.Constexpr = False,
    swa_history_tokens: cutlass.Constexpr = 128,
    history_u8=None,
    history_rows=None,
    stride_history_block: Int64 = Int64(0),
    cand_window: cutlass.Constexpr = BI,
):
    """Single-pass DSV41 decode IO gather for 1 IO warp (32 lanes x 1 or 2 entries = 32 or 64 candidates).

    Uses bank-conflict-free SMEM row strides: 528 B (+4 banks/row) for SWA MXFP8 and 304 B
    (+12 banks/row) for Indexed NVFP4, with source tags stored in the separate ``tag`` SMEM array.
    Loads/maps each candidate index once in registers, issues expect_tx + cp.async.bulk FIRST,
    then overlaps source_tag SMEM stores + CTA fence under TMA before arriving on full_mbar_ptr.
    """
    _ios = Int64(528 if dsv41_swa else 288)
    _nope = Int32(528 if dsv41_swa else 288)
    _row_stride = cutlass.const_expr(
        KV_SMEM_STRIDE if dsv41_swa else KV_SMEM_STRIDE_NVFP4
    )
    _valid_tag = Uint32(1 if dsv41_swa else 0)
    _pbs = Int32(page_block_size)
    _two_entries = cutlass.const_expr(cand_window == BI)

    entry0 = io_lane
    cand0 = g_start + entry0
    idx0 = Int32(-1)
    if cand0 < g_end:
        idx0 = Int32(topk_indices[cand0])

    entry1 = io_lane + Int32(32)
    idx1 = Int32(-1)
    if cutlass.const_expr(_two_entries):
        cand1 = g_start + entry1
        if cand1 < g_end:
            idx1 = Int32(topk_indices[cand1])

    if cutlass.const_expr(use_mapping):
        l0 = Int64(idx0)
        idx0 = Int32(-1)
        if l0 >= Int64(0):
            if mapping_table_width < Int32(0):
                idx0 = Int32(l0)
            else:
                p0 = l0 // Int64(mapping_page_size)
                if p0 < Int64(mapping_table_width):
                    pid0 = Int64(mapping_page_table[mapping_table_offset + p0])
                    if (pid0 >= Int64(0)) & (pid0 < mapping_num_pages):
                        slot0 = pid0 * Int64(mapping_page_size) + l0 % Int64(
                            mapping_page_size
                        )
                        if slot0 <= Int64(2147483647):
                            idx0 = Int32(slot0)
        if cutlass.const_expr(_two_entries):
            l1 = Int64(idx1)
            idx1 = Int32(-1)
            if l1 >= Int64(0):
                if mapping_table_width < Int32(0):
                    idx1 = Int32(l1)
                else:
                    p1 = l1 // Int64(mapping_page_size)
                    if p1 < Int64(mapping_table_width):
                        pid1 = Int64(mapping_page_table[mapping_table_offset + p1])
                        if (pid1 >= Int64(0)) & (pid1 < mapping_num_pages):
                            slot1 = pid1 * Int64(mapping_page_size) + l1 % Int64(
                                mapping_page_size
                            )
                            if slot1 <= Int64(2147483647):
                                idx1 = Int32(slot1)

    if io_lane == Int32(0):
        cute.arch.mbarrier_expect_tx(full_mbar_ptr, Int32(cand_window) * _nope)
    cute.arch.sync_warp()

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    row_dst0 = kv_dst_addr + entry0 * Int32(_row_stride)

    c0 = idx0
    if c0 < Int32(0):
        c0 = Int32(0)
    if cutlass.const_expr(split_swa and dsv41_swa):
        _hist_toks = Int32(swa_history_tokens)
        _logical_pbs = Int32(swa_history_tokens + page_block_size)
        blk0 = c0 // _logical_pbs
        loc0 = c0 - blk0 * _logical_pbs
        ptr0 = Int64(0)
        if loc0 < _hist_toks:
            hrow0 = Int64(history_rows[blk0])
            if hrow0 < Int64(0):
                hrow0 = Int64(0)
            ptr0 = get_ptr_as_int64(
                history_u8, hrow0 * stride_history_block + Int64(loc0) * _ios
            )
        else:
            ptr0 = get_ptr_as_int64(
                kv_cache_u8,
                Int64(blk0) * stride_kv_block + Int64(loc0 - _hist_toks) * _ios,
            )
    else:
        blk0 = c0 // _pbs
        loc0 = c0 - blk0 * _pbs
        off0 = Int64(blk0) * stride_kv_block + Int64(loc0) * _ios
        ptr0 = get_ptr_as_int64(kv_cache_u8, off0)
    cp_async_bulk_g2s_mbar(
        row_dst0,
        ptr0,
        _nope,
        full_mbar_u32,
    )

    if cutlass.const_expr(_two_entries):
        row_dst1 = kv_dst_addr + entry1 * Int32(_row_stride)
        c1 = idx1
        if c1 < Int32(0):
            c1 = Int32(0)
        if cutlass.const_expr(split_swa and dsv41_swa):
            _hist_toks = Int32(swa_history_tokens)
            _logical_pbs = Int32(swa_history_tokens + page_block_size)
            blk1 = c1 // _logical_pbs
            loc1 = c1 - blk1 * _logical_pbs
            ptr1 = Int64(0)
            if loc1 < _hist_toks:
                hrow1 = Int64(history_rows[blk1])
                if hrow1 < Int64(0):
                    hrow1 = Int64(0)
                ptr1 = get_ptr_as_int64(
                    history_u8, hrow1 * stride_history_block + Int64(loc1) * _ios
                )
            else:
                ptr1 = get_ptr_as_int64(
                    kv_cache_u8,
                    Int64(blk1) * stride_kv_block + Int64(loc1 - _hist_toks) * _ios,
                )
        else:
            blk1 = c1 // _pbs
            loc1 = c1 - blk1 * _pbs
            off1 = Int64(blk1) * stride_kv_block + Int64(loc1) * _ios
            ptr1 = get_ptr_as_int64(kv_cache_u8, off1)
        cp_async_bulk_g2s_mbar(
            row_dst1,
            ptr1,
            _nope,
            full_mbar_u32,
        )

    tag0 = _valid_tag
    if idx0 < Int32(0):
        tag0 = Uint32(2)
    st_shared_u32(tag_dst_addr + entry0 * Int32(4), tag0)
    if cutlass.const_expr(_two_entries):
        tag1 = _valid_tag
        if idx1 < Int32(0):
            tag1 = Uint32(2)
        st_shared_u32(tag_dst_addr + entry1 * Int32(4), tag1)
    cute.arch.fence_acq_rel_cta()
    cute.arch.sync_warp()
    if io_lane == Int32(0):
        cute.arch.mbarrier_arrive(full_mbar_ptr)


@cute.jit
def s1_pair(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    known_swa: cutlass.Constexpr,
    single_path: cutlass.Constexpr = False,
):
    """Source-specialized DSV41 BF16 QK (528 B SWA / 304 B NVFP4, separate tag SMEM) for both head tiles."""
    gid = lane >> Int32(2)
    kv_gid_row = warp_first_cand + gid
    tag = ld_shared_u32(tag_addr + kv_gid_row * Int32(4)).to(Int32)
    want_tag = Int32(1 if known_swa else 0)
    valid = tag == want_tag
    all_valid = cute.arch.vote_all_sync(valid)
    none_valid = cute.arch.vote_all_sync(not valid)
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]
    if cutlass.const_expr(single_path):
        if not none_valid:
            q0, q1, q2, q3, r0, r1, r2, r3 = _qk_source_pair(
                [q0, q1, q2, q3],
                [r0, r1, r2, r3],
                q_addr,
                kv_addr,
                warp_first_cand,
                lane,
                valid,
                swa=known_swa,
                assume_valid=False,
                single_path=True,
            )
    else:
        if all_valid:
            q0, q1, q2, q3, r0, r1, r2, r3 = _qk_source_pair(
                [q0, q1, q2, q3],
                [r0, r1, r2, r3],
                q_addr,
                kv_addr,
                warp_first_cand,
                lane,
                cutlass.Boolean(True),
                swa=known_swa,
                assume_valid=True,
            )
        elif not none_valid:
            q0, q1, q2, q3, r0, r1, r2, r3 = _qk_source_pair(
                [q0, q1, q2, q3],
                [r0, r1, r2, r3],
                q_addr,
                kv_addr,
                warp_first_cand,
                lane,
                valid,
                swa=known_swa,
                assume_valid=False,
            )
    qk[0], qk[1], qk[2], qk[3] = q0, q1, q2, q3
    qk2[0], qk2[1], qk2[2], qk2[3] = r0, r1, r2, r3
    return qk, qk2, all_valid, tag


@cute.jit
def s1_pair_dispatch(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    known_swa: cutlass.Boolean,
    *,
    single_path: cutlass.Constexpr = False,
):
    """Runtime SWA/indexed dispatch for s1_pair returning (qk, qk2, all_valid, tag)."""
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]
    all_valid = cutlass.Boolean(False)
    tag = Int32(2)
    if known_swa:
        a, b, all_valid, tag = s1_pair(
            [q0, q1, q2, q3],
            [r0, r1, r2, r3],
            q_addr,
            kv_addr,
            tag_addr,
            warp_first_cand,
            lane,
            known_swa=True,
            single_path=single_path,
        )
        q0, q1, q2, q3 = a[0], a[1], a[2], a[3]
        r0, r1, r2, r3 = b[0], b[1], b[2], b[3]
    else:
        a, b, all_valid, tag = s1_pair(
            [q0, q1, q2, q3],
            [r0, r1, r2, r3],
            q_addr,
            kv_addr,
            tag_addr,
            warp_first_cand,
            lane,
            known_swa=False,
            single_path=single_path,
        )
        q0, q1, q2, q3 = a[0], a[1], a[2], a[3]
        r0, r1, r2, r3 = b[0], b[1], b[2], b[3]
    qk[0], qk[1], qk[2], qk[3] = q0, q1, q2, q3
    qk2[0], qk2[1], qk2[2], qk2[3] = r0, r1, r2, r3
    return qk, qk2, all_valid, tag


@cute.jit
def s1_pair_cw32(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    k_half: Int32,
    *,
    known_swa: cutlass.Constexpr,
):
    """Split-K=2 QK half for CAND_WINDOW=32 (4 blocks/warp across all 8 math warps)."""
    gid = lane >> Int32(2)
    kv_gid_row = warp_first_cand + gid
    tag = ld_shared_u32(tag_addr + kv_gid_row * Int32(4)).to(Int32)
    want_tag = Int32(1 if known_swa else 0)
    valid = tag == want_tag
    all_valid = cute.arch.vote_all_sync(valid)
    none_valid = cute.arch.vote_all_sync(not valid)
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]
    if not none_valid:
        q0, q1, q2, q3, r0, r1, r2, r3 = _qk_source_pair_half(
            [q0, q1, q2, q3],
            [r0, r1, r2, r3],
            q_addr,
            kv_addr,
            warp_first_cand,
            lane,
            valid,
            k_half,
            swa=known_swa,
        )
    qk[0], qk[1], qk[2], qk[3] = q0, q1, q2, q3
    qk2[0], qk2[1], qk2[2], qk2[3] = r0, r1, r2, r3
    return qk, qk2, all_valid, tag


@cute.jit
def s1_pair_dispatch_cw32(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    k_half: Int32,
    known_swa: cutlass.Boolean,
):
    """Runtime SWA/indexed dispatch for split-K=2 CAND_WINDOW=32 QK."""
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]
    all_valid = cutlass.Boolean(False)
    tag = Int32(2)
    if known_swa:
        a, b, all_valid, tag = s1_pair_cw32(
            [q0, q1, q2, q3],
            [r0, r1, r2, r3],
            q_addr,
            kv_addr,
            tag_addr,
            warp_first_cand,
            lane,
            k_half,
            known_swa=True,
        )
        q0, q1, q2, q3 = a[0], a[1], a[2], a[3]
        r0, r1, r2, r3 = b[0], b[1], b[2], b[3]
    else:
        a, b, all_valid, tag = s1_pair_cw32(
            [q0, q1, q2, q3],
            [r0, r1, r2, r3],
            q_addr,
            kv_addr,
            tag_addr,
            warp_first_cand,
            lane,
            k_half,
            known_swa=False,
        )
        q0, q1, q2, q3 = a[0], a[1], a[2], a[3]
        r0, r1, r2, r3 = b[0], b[1], b[2], b[3]
    qk[0], qk[1], qk[2], qk[3] = q0, q1, q2, q3
    qk2[0], qk2[1], qk2[2], qk2[3] = r0, r1, r2, r3
    return qk, qk2, all_valid, tag


@cute.jit
def _reduce_qk_split_k2(qk, qk2, qk_red_addr: Int32, warp_id: Int32, lane: Int32):
    """Bank-conflict-free SOA split-K=2 QK combine: warps 4..7 -> warps 0..3."""
    cand_warp = warp_id & Int32(3)
    slot_addr = qk_red_addr + (cand_warp * Int32(32) + lane) * Int32(4)
    if warp_id >= Int32(4):
        st_shared_f32_offset(slot_addr, 0, qk[0])
        st_shared_f32_offset(slot_addr, 512, qk[1])
        st_shared_f32_offset(slot_addr, 1024, qk[2])
        st_shared_f32_offset(slot_addr, 1536, qk[3])
        st_shared_f32_offset(slot_addr, 2048, qk2[0])
        st_shared_f32_offset(slot_addr, 2560, qk2[1])
    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1 = qk2[0], qk2[1]
    if warp_id < Int32(4):
        q0 = q0 + ld_shared_f32_offset(slot_addr, 0)
        q1 = q1 + ld_shared_f32_offset(slot_addr, 512)
        q2 = q2 + ld_shared_f32_offset(slot_addr, 1024)
        q3 = q3 + ld_shared_f32_offset(slot_addr, 1536)
        r0 = r0 + ld_shared_f32_offset(slot_addr, 2048)
        r1 = r1 + ld_shared_f32_offset(slot_addr, 2560)
    qk[0], qk[1], qk[2], qk[3] = q0, q1, q2, q3
    qk2[0], qk2[1] = r0, r1
    return qk, qk2


@cute.jit
def s3_mask_and_scale_tag_pair(
    qk0,
    qk1,
    tag: Int32,
    all_valid: cutlass.Boolean,
    sm_scale_log2: Float32,
    lane: Int32,
):
    """Tag-reusing S3 mask + base-2 prescale for heads 0-15 (qk0[0..3]) and heads 16-23 (qk1[0..1]).

    When ``all_valid`` is True (~95%+ of chunks), skips all index loads and masking (6 FMULs only).
    On partial chunks, shuffles ``tag`` (0/1 valid, 2 invalid) from lanes ``tid*8`` and ``tid*8+4``.
    """
    if not all_valid:
        tid = lane & Int32(3)
        tag0 = cute.arch.shuffle_sync(tag, tid * Int32(8))
        tag1 = cute.arch.shuffle_sync(tag, tid * Int32(8) + Int32(4))
        if tag0 == Int32(2):
            qk0[0] = Float32(-1.0e30)
            qk0[2] = Float32(-1.0e30)
            qk1[0] = Float32(-1.0e30)
        if tag1 == Int32(2):
            qk0[1] = Float32(-1.0e30)
            qk0[3] = Float32(-1.0e30)
            qk1[1] = Float32(-1.0e30)

    qk0[0] = qk0[0] * sm_scale_log2
    qk0[1] = qk0[1] * sm_scale_log2
    qk0[2] = qk0[2] * sm_scale_log2
    qk0[3] = qk0[3] * sm_scale_log2
    qk1[0] = qk1[0] * sm_scale_log2
    qk1[1] = qk1[1] * sm_scale_log2
    return qk0, qk1


@cute.jit
def s5_pair(
    w_pre,
    w_pre2,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    sm_p_stride: cutlass.Constexpr = SM_P_STRIDE,
):
    """Vectorized bf16x2 P stores for 16 + 8 heads (3x st.shared.u32 instead of 6x st.shared.u16)."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    c0 = warp_id * Int32(8) + tid * Int32(2)
    st_shared_bf16x2_from_f32(
        sm_p_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2), w_pre[0], w_pre[1]
    )
    st_shared_bf16x2_from_f32(
        sm_p_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
        w_pre[2],
        w_pre[3],
    )
    st_shared_bf16x2_from_f32(
        sm_p2_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2), w_pre2[0], w_pre2[1]
    )


@cute.jit
def s4_online_softmax_h24(
    qk0,
    qk1,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    reduce_addr: Int32,
    is_first: cutlass.Boolean,
    warp_id: Int32,
    lane: Int32,
    *,
    single_chunk: cutlass.Constexpr = False,
    num_qk_warps: cutlass.Constexpr = 8,
):
    """1-barrier deferred-row-sum online softmax for 16 + 8 heads using all-thread max read.

    Shared by both H24DecodeKernel and H24PrefillKernel: 9 ex2 ops + 24 SMEM loads/chunk (vs 39 ex2
    + 48 SMEM loads in 2-pass online softmax), saving 45 live FP32 registers and finalizing the
    cross-warp row sum once per CTA in ``s4_finalize_row_sum_h24``.
    When ``num_qk_warps == 4`` (``CAND_WINDOW == 32``), only warps 0..3 hold QK scores and write
    row maxima/sums while all 8 math warps read the 4-warp max and rescale their PV accumulators.
    """
    bar_kw = dict(barrier_id=3, number_of_threads=MATH_THREADS)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    lm00 = fmax_f32(qk0[0], qk0[1])
    lm01 = fmax_f32(qk0[2], qk0[3])
    lm10 = fmax_f32(qk1[0], qk1[1])
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
    lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(16) + gid) * Int32(4)
    if cutlass.const_expr(num_qk_warps == 8):
        if tid == Int32(0):
            st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
            st_shared_f32_offset(reduce_warp_head_addr, REDUCE_GROUP_BYTES, lm10)
    else:
        if warp_id < Int32(num_qk_warps):
            if tid == Int32(0):
                st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
                st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
                st_shared_f32_offset(reduce_warp_head_addr, REDUCE_GROUP_BYTES, lm10)
    cute.arch.barrier(**bar_kw)

    reduce_lane_head_addr = reduce_addr + gid * Int32(4)
    bmax00 = Float32(-1e30)
    bmax01 = Float32(-1e30)
    bmax10 = Float32(-1e30)
    for w in cutlass.range_constexpr(num_qk_warps):
        bmax00 = fmax_f32(
            bmax00, ld_shared_f32_offset(reduce_lane_head_addr, w * 16 * 4)
        )
        bmax01 = fmax_f32(
            bmax01, ld_shared_f32_offset(reduce_lane_head_addr, w * 16 * 4 + 8 * 4)
        )
        bmax10 = fmax_f32(
            bmax10,
            ld_shared_f32_offset(
                reduce_lane_head_addr, REDUCE_GROUP_BYTES + w * 16 * 4
            ),
        )

    ngm00 = bmax00
    ngm01 = bmax01
    ngm10 = bmax10
    if cutlass.const_expr(single_chunk):
        gmax0_frag[0] = ngm00
        gmax0_frag[1] = ngm01
        gmax1_frag[0] = ngm10
    elif is_first:
        gmax0_frag[0] = ngm00
        gmax0_frag[1] = ngm01
        gmax1_frag[0] = ngm10
    else:
        old_m00 = gmax0_frag[0]
        old_m01 = gmax0_frag[1]
        old_m10 = gmax1_frag[0]
        ngm00 = fmax_f32(old_m00, bmax00)
        ngm01 = fmax_f32(old_m01, bmax01)
        ngm10 = fmax_f32(old_m10, bmax10)
        alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        gmax0_frag[0] = ngm00
        gmax0_frag[1] = ngm01
        gmax1_frag[0] = ngm10

        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(N_V_CHUNKS):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01

        if alpha10 < Float32(1.0):
            for vc in cutlass.range_constexpr(N_V_CHUNKS):
                acc1_frag[vc * 2 + 0] = acc1_frag[vc * 2 + 0] * alpha10
                acc1_frag[vc * 2 + 1] = acc1_frag[vc * 2 + 1] * alpha10
            gsum1_frag[0] = gsum1_frag[0] * alpha10

    p0_0 = Float32(0.0)
    p0_1 = Float32(0.0)
    p0_2 = Float32(0.0)
    p0_3 = Float32(0.0)
    p1_0 = Float32(0.0)
    p1_1 = Float32(0.0)
    if cutlass.const_expr(num_qk_warps == 8):
        p0_0 = _exp2_approx_ftz_f32(qk0[0] - ngm00)
        p0_1 = _exp2_approx_ftz_f32(qk0[1] - ngm00)
        p0_2 = _exp2_approx_ftz_f32(qk0[2] - ngm01)
        p0_3 = _exp2_approx_ftz_f32(qk0[3] - ngm01)
        p1_0 = _exp2_approx_ftz_f32(qk1[0] - ngm10)
        p1_1 = _exp2_approx_ftz_f32(qk1[1] - ngm10)
        ls00 = p0_0 + p0_1
        ls01 = p0_2 + p0_3
        ls10 = p1_0 + p1_1
        ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=2)
        ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=2)
        ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=2)
        ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=1)
        ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=1)
        ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=1)
        if cutlass.const_expr(single_chunk):
            gsum0_frag[0] = ls00
            gsum0_frag[1] = ls01
            gsum1_frag[0] = ls10
        else:
            gsum0_frag[0] = gsum0_frag[0] + ls00
            gsum0_frag[1] = gsum0_frag[1] + ls01
            gsum1_frag[0] = gsum1_frag[0] + ls10
    else:
        if warp_id < Int32(num_qk_warps):
            p0_0 = _exp2_approx_ftz_f32(qk0[0] - ngm00)
            p0_1 = _exp2_approx_ftz_f32(qk0[1] - ngm00)
            p0_2 = _exp2_approx_ftz_f32(qk0[2] - ngm01)
            p0_3 = _exp2_approx_ftz_f32(qk0[3] - ngm01)
            p1_0 = _exp2_approx_ftz_f32(qk1[0] - ngm10)
            p1_1 = _exp2_approx_ftz_f32(qk1[1] - ngm10)
            ls00 = p0_0 + p0_1
            ls01 = p0_2 + p0_3
            ls10 = p1_0 + p1_1
            ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=2)
            ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=2)
            ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=2)
            ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=1)
            ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=1)
            ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=1)
            if cutlass.const_expr(single_chunk):
                gsum0_frag[0] = ls00
                gsum0_frag[1] = ls01
                gsum1_frag[0] = ls10
            else:
                gsum0_frag[0] = gsum0_frag[0] + ls00
                gsum0_frag[1] = gsum0_frag[1] + ls01
                gsum1_frag[0] = gsum1_frag[0] + ls10
    p0 = [p0_0, p0_1, p0_2, p0_3]
    p1 = [p1_0, p1_1, Float32(0.0), Float32(0.0)]
    return p0, p1


@cute.jit
def s4_finalize_row_sum_h24(
    gs0,
    gs1,
    reduce0_sum_addr: Int32,
    reduce1_sum_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    *,
    num_qk_warps: cutlass.Constexpr = 8,
):
    """1-barrier final cross-warp row-sum reduction for 16 heads (group 0) + 8 heads (group 1)."""
    bar_kw = dict(barrier_id=3, number_of_threads=MATH_THREADS)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    if cutlass.const_expr(num_qk_warps == 8):
        if tid == Int32(0):
            st_shared_f32_offset(
                reduce0_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 0, gs0[0]
            )
            st_shared_f32_offset(
                reduce0_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 8 * 4, gs0[1]
            )
            st_shared_f32_offset(
                reduce1_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 0, gs1[0]
            )
    else:
        if warp_id < Int32(num_qk_warps):
            if tid == Int32(0):
                st_shared_f32_offset(
                    reduce0_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 0, gs0[0]
                )
                st_shared_f32_offset(
                    reduce0_sum_addr + (warp_id * Int32(16) + gid) * Int32(4),
                    8 * 4,
                    gs0[1],
                )
                st_shared_f32_offset(
                    reduce1_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 0, gs1[0]
                )
    cute.arch.barrier(**bar_kw)

    r0_lane = reduce0_sum_addr + gid * Int32(4)
    r1_lane = reduce1_sum_addr + gid * Int32(4)
    s00 = Float32(0.0)
    s01 = Float32(0.0)
    s10 = Float32(0.0)
    for w in cutlass.range_constexpr(num_qk_warps):
        s00 = s00 + ld_shared_f32_offset(r0_lane, w * 16 * 4)
        s01 = s01 + ld_shared_f32_offset(r0_lane, w * 16 * 4 + 8 * 4)
        s10 = s10 + ld_shared_f32_offset(r1_lane, w * 16 * 4)
    gs0[0] = s00
    gs0[1] = s01
    gs1[0] = s10
    return gs0, gs1


@cute.jit
def _pv_pair_hoisted(
    accn: cute.Tensor,
    accn2: cute.Tensor,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    c0: Uint32,
    c1: Uint32,
    c2: Uint32,
    c3: Uint32,
    row0: Int32,
    row8: Int32,
    data_row0: Int32,
    data_row8: Int32,
    v0_ok: cutlass.Boolean,
    v8_ok: cutlass.Boolean,
    pair_selector: Int32,
    sel_even: Int32,
    sel_odd: Int32,
    sel_nvfp4: Int32,
    *,
    known_swa: cutlass.Constexpr,
    predicated: cutlass.Constexpr,
):
    """Hoisted v4.u32 scale-load P.V inner loop shared by fast-path and single-path decode."""
    if cutlass.const_expr(known_swa):
        if cutlass.const_expr(predicated):
            r0_s0, r0_s1, r0_s2, r0_s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            r8_s0, r8_s1, r8_s2, r8_s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if v0_ok:
                r0_s0, r0_s1, r0_s2, r0_s3 = ld_shared_v4_u32(row0 + Int32(512))
            if v8_ok:
                r8_s0, r8_s1, r8_s2, r8_s3 = ld_shared_v4_u32(row8 + Int32(512))
        else:
            r0_s0, r0_s1, r0_s2, r0_s3 = ld_shared_v4_u32(row0 + Int32(512))
            r8_s0, r8_s1, r8_s2, r8_s3 = ld_shared_v4_u32(row8 + Int32(512))
        r0_sc = (r0_s0, r0_s1, r0_s2, r0_s3)
        r8_sc = (r8_s0, r8_s1, r8_s2, r8_s3)
        for vc in cutlass.range_constexpr(N_V_CHUNKS):
            pair0, pair8 = _mxfp8_pv_pair_sel_sm120(
                _ld_shared_u16_offset_u32(data_row0, vc * 64),
                _ld_shared_u16_offset_u32(data_row8, vc * 64),
                r0_sc[vc // 2],
                r8_sc[vc // 2],
                sel_even if cutlass.const_expr((vc & 1) == 0) else sel_odd,
            )
            if cutlass.const_expr(predicated):
                if not v0_ok:
                    pair0 = Uint32(0)
                if not v8_ok:
                    pair8 = Uint32(0)
            peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
            peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
            b0 = byte_perm(pair0, peer0, pair_selector)
            b1 = byte_perm(pair8, peer8, pair_selector)
            accn[vc * 4 + 0], accn[vc * 4 + 1], accn[vc * 4 + 2], accn[vc * 4 + 3] = (
                mma_m16n8k16_f32_bf16(
                    accn[vc * 4 + 0],
                    accn[vc * 4 + 1],
                    accn[vc * 4 + 2],
                    accn[vc * 4 + 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                )
            )
            accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                accn2[vc * 2 + 0],
                accn2[vc * 2 + 1],
                Float32(0.0),
                Float32(0.0),
                c0,
                c1,
                c2,
                c3,
                b0,
                b1,
            )
    else:
        for half in cutlass.range_constexpr(2):
            if cutlass.const_expr(predicated):
                r0_s0, r0_s1, r0_s2, r0_s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                r8_s0, r8_s1, r8_s2, r8_s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if v0_ok:
                    r0_s0, r0_s1, r0_s2, r0_s3 = ld_shared_v4_u32(
                        row0 + Int32(256 + half * 16)
                    )
                if v8_ok:
                    r8_s0, r8_s1, r8_s2, r8_s3 = ld_shared_v4_u32(
                        row8 + Int32(256 + half * 16)
                    )
            else:
                r0_s0, r0_s1, r0_s2, r0_s3 = ld_shared_v4_u32(
                    row0 + Int32(256 + half * 16)
                )
                r8_s0, r8_s1, r8_s2, r8_s3 = ld_shared_v4_u32(
                    row8 + Int32(256 + half * 16)
                )
            r0_sc = (r0_s0, r0_s1, r0_s2, r0_s3)
            r8_sc = (r8_s0, r8_s1, r8_s2, r8_s3)
            for sub in cutlass.range_constexpr(4):
                vc = half * 4 + sub
                pair0, pair8 = _nvfp4_pv_pair_sel_sm120(
                    _ld_shared_u8_offset_u32(data_row0, vc * 32),
                    _ld_shared_u8_offset_u32(data_row8, vc * 32),
                    r0_sc[sub],
                    r8_sc[sub],
                    sel_nvfp4,
                )
                if cutlass.const_expr(predicated):
                    if not v0_ok:
                        pair0 = Uint32(0)
                    if not v8_ok:
                        pair8 = Uint32(0)
                peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                b0 = byte_perm(pair0, peer0, pair_selector)
                b1 = byte_perm(pair8, peer8, pair_selector)
                (
                    accn[vc * 4 + 0],
                    accn[vc * 4 + 1],
                    accn[vc * 4 + 2],
                    accn[vc * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    accn[vc * 4 + 0],
                    accn[vc * 4 + 1],
                    accn[vc * 4 + 2],
                    accn[vc * 4 + 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                )
                accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                    accn2[vc * 2 + 0],
                    accn2[vc * 2 + 1],
                    Float32(0.0),
                    Float32(0.0),
                    c0,
                    c1,
                    c2,
                    c3,
                    b0,
                    b1,
                )


@cute.jit
def _pv_pair_inplace(
    accn: cute.Tensor,
    accn2: cute.Tensor,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    latent_scale: Float32,
    *,
    known_swa: cutlass.Constexpr,
    single_path: cutlass.Constexpr = False,
    cand_window: cutlass.Constexpr = BI,
    sm_p_stride: cutlass.Constexpr = SM_P_STRIDE,
):
    """In-place BF16 P.V for 16 + 8 heads: outer ks (0..cand_window/16-1), inner vc (0..7).

    Uses bank-conflict-free SMEM row strides (528 B SWA / 304 B NVFP4) with separate tag SMEM,
    hoists P ldmatrix (8/chunk for BI=64, 4/chunk for BI=32), source-tag loads, and vectorized
    128-bit scale loads (2x v4.u32 per ks for SWA; 2x2 v4.u32 per ks across 4-vc halves for NVFP4,
    0 bank conflicts on both SWA and NVFP4, <=8 live scale regs), and accumulates directly into accn/accn2.
    When ``single_path=True``, collapses ``all_valid`` and partial loops into one predicated
    hoisted-scale path under a warp-uniform ``none_valid`` skip (``cc3f2eda`` cold I-cache shrink).
    """
    kv_row_stride = cutlass.const_expr(
        KV_SMEM_STRIDE if known_swa else KV_SMEM_STRIDE_NVFP4
    )
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410 if entry_parity == Int32(0) else 0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_row2 = lane & Int32(7)
    a_col = (lane >> Int32(4)) * Int32(8)
    col_warp_lane = warp_id * Int32(8) + (gid & ~Int32(1))
    want_tag = Int32(1 if known_swa else 0)
    swa_scale_lane = warp_id >> Int32(2)
    nvfp4_scale_lane = warp_id >> Int32(1)
    sel_even = Int32(0)
    sel_odd = Int32(0)
    sel_nvfp4 = Int32(0)
    if cutlass.const_expr(known_swa):
        sel_even = Int32(0x0040) + swa_scale_lane * Int32(0x11)
        sel_odd = Int32(0x0062) + swa_scale_lane * Int32(0x11)
        data_off = col_warp_lane
    else:
        sel_nvfp4 = Int32(0x0040) + nvfp4_scale_lane * Int32(0x11)
        data_off = col_warp_lane >> Int32(1)

    for ks in cutlass.range_constexpr(cand_window // 16):
        k_base = Int32(ks * 16)
        ent0 = k_base + tid * Int32(2) + entry_parity
        row0 = kv_addr + ent0 * Int32(kv_row_stride)
        row8 = row0 + Int32(8 * kv_row_stride)
        tag0 = ld_shared_u32(tag_addr + ent0 * Int32(4)).to(Int32)
        tag8 = ld_shared_u32(tag_addr + (ent0 + Int32(8)) * Int32(4)).to(Int32)
        v0_ok = tag0 == want_tag
        v8_ok = tag8 == want_tag
        none_valid = cute.arch.vote_all_sync((not v0_ok) & (not v8_ok))
        if not none_valid:
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                sm_p_addr + (a_row * Int32(sm_p_stride) + (k_base + a_col)) * Int32(2)
            )
            c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(
                sm_p2_addr + (a_row2 * Int32(sm_p_stride) + (k_base + a_col)) * Int32(2)
            )
            data_row0 = row0 + data_off
            data_row8 = row8 + data_off
            if cutlass.const_expr(single_path):
                _pv_pair_hoisted(
                    accn,
                    accn2,
                    a0,
                    a1,
                    a2,
                    a3,
                    c0,
                    c1,
                    c2,
                    c3,
                    row0,
                    row8,
                    data_row0,
                    data_row8,
                    v0_ok,
                    v8_ok,
                    pair_selector,
                    sel_even,
                    sel_odd,
                    sel_nvfp4,
                    known_swa=known_swa,
                    predicated=True,
                )
            else:
                all_valid = cute.arch.vote_all_sync(v0_ok & v8_ok)
                if all_valid:
                    _pv_pair_hoisted(
                        accn,
                        accn2,
                        a0,
                        a1,
                        a2,
                        a3,
                        c0,
                        c1,
                        c2,
                        c3,
                        row0,
                        row8,
                        data_row0,
                        data_row8,
                        v0_ok,
                        v8_ok,
                        pair_selector,
                        sel_even,
                        sel_odd,
                        sel_nvfp4,
                        known_swa=known_swa,
                        predicated=False,
                    )
                else:
                    for vc in cutlass.range_constexpr(N_V_CHUNKS):
                        pair0 = Uint32(0)
                        pair8 = Uint32(0)
                        if cutlass.const_expr(known_swa):
                            sc_off = Int32(512 + vc * 2) + swa_scale_lane
                            if v0_ok:
                                pair0 = mxfp8_pair_to_bf16x2_sm120(
                                    _ld_shared_u16_offset_u32(data_row0, vc * 64),
                                    dm._ld_u8_zext(row0, sc_off),
                                )
                            if v8_ok:
                                pair8 = mxfp8_pair_to_bf16x2_sm120(
                                    _ld_shared_u16_offset_u32(data_row8, vc * 64),
                                    dm._ld_u8_zext(row8, sc_off),
                                )
                        else:
                            sc_off = Int32(256 + vc * 4) + nvfp4_scale_lane
                            if v0_ok:
                                pair0 = nvfp4_pair_to_bf16x2_sm120(
                                    _ld_shared_u8_offset_u32(data_row0, vc * 32),
                                    dm._ld_u8_zext(row0, sc_off),
                                )
                            if v8_ok:
                                pair8 = nvfp4_pair_to_bf16x2_sm120(
                                    _ld_shared_u8_offset_u32(data_row8, vc * 32),
                                    dm._ld_u8_zext(row8, sc_off),
                                )
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)
                        (
                            accn[vc * 4 + 0],
                            accn[vc * 4 + 1],
                            accn[vc * 4 + 2],
                            accn[vc * 4 + 3],
                        ) = mma_m16n8k16_f32_bf16(
                            accn[vc * 4 + 0],
                            accn[vc * 4 + 1],
                            accn[vc * 4 + 2],
                            accn[vc * 4 + 3],
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                        )
                        accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = (
                            mma_m16n8k16_f32_bf16(
                                accn2[vc * 2 + 0],
                                accn2[vc * 2 + 1],
                                Float32(0.0),
                                Float32(0.0),
                                c0,
                                c1,
                                c2,
                                c3,
                                b0,
                                b1,
                            )
                        )


@cute.jit
def s7_epilogue_h24(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0: Float32,
    gmax1: Float32,
    gmax2: Float32,
    gsum0: Float32,
    gsum1: Float32,
    gsum2: Float32,
    out_o: cute.Tensor,
    out_lse: cute.Tensor,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    staging_base_addr: Int32,
    *,
    out_stride_head: cutlass.Constexpr,
    epilogue_mode: cutlass.Constexpr = EPILOGUE_PARTIAL_WRITEBACK,
    has_attn_sink: cutlass.Constexpr = False,
    attn_sink=None,
    fast_rcp: cutlass.Constexpr = False,
    coalesced_output: cutlass.Constexpr = True,
    streaming_output: cutlass.Constexpr = False,
):
    """Single-pass 24-head S7 epilogue: stages all 24 x 512 BF16 (24 KB) in kv_addr with st.shared.u32,
    1 bar.sync (instead of 3), and exact 6 v4 global stores/thread, plus 24-head base-2 LSE writeback.
    When ``streaming_output=True`` (prefill), issues ``st.global.cs.v4.u32`` (evict-first) so O writebacks
    do not pollute L2; decode keeps default ``st_global_v4_u32``.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    inv_g0 = Float32(0.0)
    inv_g1 = Float32(0.0)
    inv_g2 = Float32(0.0)
    sink0 = Float32(0.0)
    sink1 = Float32(0.0)
    sink2 = Float32(0.0)
    if cutlass.const_expr(epilogue_mode == EPILOGUE_FINAL_BF16 and has_attn_sink):
        sink0 = Float32(attn_sink[gid]) * Float32(LOG2_E)
        sink1 = Float32(attn_sink[gid + Int32(8)]) * Float32(LOG2_E)
        sink2 = Float32(attn_sink[gid + Int32(16)]) * Float32(LOG2_E)
        denom0 = gsum0 + _exp2_approx_ftz_f32(sink0 - gmax0)
        denom1 = gsum1 + _exp2_approx_ftz_f32(sink1 - gmax1)
        denom2 = gsum2 + _exp2_approx_ftz_f32(sink2 - gmax2)
        if denom0 != Float32(0.0):
            inv_g0 = (
                rcp_approx_ftz(denom0)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / denom0
            )
        if denom1 != Float32(0.0):
            inv_g1 = (
                rcp_approx_ftz(denom1)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / denom1
            )
        if denom2 != Float32(0.0):
            inv_g2 = (
                rcp_approx_ftz(denom2)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / denom2
            )
    else:
        if gsum0 != Float32(0.0):
            inv_g0 = (
                rcp_approx_ftz(gsum0)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / gsum0
            )
        if gsum1 != Float32(0.0):
            inv_g1 = (
                rcp_approx_ftz(gsum1)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / gsum1
            )
        if gsum2 != Float32(0.0):
            inv_g2 = (
                rcp_approx_ftz(gsum2)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / gsum2
            )

    for vc in cutlass.range_constexpr(N_V_CHUNKS):
        d0 = Int32(vc * 64) + warp_id * Int32(8) + tid * Int32(2)
        if cutlass.const_expr(coalesced_output):
            st_shared_bf16x2_from_f32(
                staging_base_addr + (gid * Int32(D_NOPE) + d0) * Int32(2),
                acc0_frag[vc * 4 + 0] * inv_g0,
                acc0_frag[vc * 4 + 1] * inv_g0,
            )
            st_shared_bf16x2_from_f32(
                staging_base_addr + ((gid + Int32(8)) * Int32(D_NOPE) + d0) * Int32(2),
                acc0_frag[vc * 4 + 2] * inv_g1,
                acc0_frag[vc * 4 + 3] * inv_g1,
            )
            st_shared_bf16x2_from_f32(
                staging_base_addr + ((gid + Int32(16)) * Int32(D_NOPE) + d0) * Int32(2),
                acc1_frag[vc * 2 + 0] * inv_g2,
                acc1_frag[vc * 2 + 1] * inv_g2,
            )
        else:
            store_bf16x2(
                get_ptr_as_int64(out_o, cute.crd2idx((gid, d0), out_o.layout)),
                acc0_frag[vc * 4 + 0] * inv_g0,
                acc0_frag[vc * 4 + 1] * inv_g0,
            )
            store_bf16x2(
                get_ptr_as_int64(
                    out_o, cute.crd2idx((gid + Int32(8), d0), out_o.layout)
                ),
                acc0_frag[vc * 4 + 2] * inv_g1,
                acc0_frag[vc * 4 + 3] * inv_g1,
            )
            store_bf16x2(
                get_ptr_as_int64(
                    out_o, cute.crd2idx((gid + Int32(16), d0), out_o.layout)
                ),
                acc1_frag[vc * 2 + 0] * inv_g2,
                acc1_frag[vc * 2 + 1] * inv_g2,
            )

    if cutlass.const_expr(coalesced_output):
        cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
        pack = tid_flat & Int32(63)
        h0 = tid_flat >> Int32(6)
        d8 = pack * Int32(8)
        for step in cutlass.range_constexpr((HEADS * (D_NOPE // 8)) // MATH_THREADS):
            h = h0 + Int32(step * 4)
            v0, v1, v2, v3 = ld_shared_v4_u32(
                staging_base_addr + (h * Int32(D_NOPE) + d8) * Int32(2)
            )
            out_ptr = get_ptr_as_int64(
                out_o, h.to(Int64) * Int64(out_stride_head) + d8.to(Int64)
            )
            if cutlass.const_expr(streaming_output):
                st_global_cs_v4_u32(out_ptr, v0, v1, v2, v3)
            else:
                st_global_v4_u32(out_ptr, v0, v1, v2, v3)

    if warp_id == Int32(0) and tid == Int32(0):
        lse0 = Float32(_NEG_INF)
        lse1 = Float32(_NEG_INF)
        lse2 = Float32(_NEG_INF)
        if gsum0 != Float32(0.0):
            lse0 = _log2_approx_ftz_f32(gsum0) + gmax0
        if gsum1 != Float32(0.0):
            lse1 = _log2_approx_ftz_f32(gsum1) + gmax1
        if gsum2 != Float32(0.0):
            lse2 = _log2_approx_ftz_f32(gsum2) + gmax2
        if cutlass.const_expr(epilogue_mode == EPILOGUE_FINAL_BF16 and has_attn_sink):
            m0 = fmax_f32(lse0, sink0)
            lse0 = m0 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse0 - m0) + _exp2_approx_ftz_f32(sink0 - m0)
            )
            m1 = fmax_f32(lse1, sink1)
            lse1 = m1 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse1 - m1) + _exp2_approx_ftz_f32(sink1 - m1)
            )
            m2 = fmax_f32(lse2, sink2)
            lse2 = m2 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse2 - m2) + _exp2_approx_ftz_f32(sink2 - m2)
            )
        out_lse[gid] = lse0
        out_lse[gid + Int32(8)] = lse1
        out_lse[gid + Int32(16)] = lse2


@cute.jit
def _fused_register_direct_sink_merge(
    mid_out: cute.Tensor,
    mid_lse: cute.Tensor,
    output: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    has_sink: cutlass.Constexpr,
    static_num_splits: cutlass.Constexpr,
    mid_out_stride_row: cutlass.Constexpr,
    mid_out_stride_head: cutlass.Constexpr,
    mid_out_stride_split: cutlass.Constexpr,
    mid_out_stride_dim: cutlass.Constexpr,
    mid_lse_stride_row: cutlass.Constexpr,
    mid_lse_stride_head: cutlass.Constexpr,
    mid_lse_stride_split: cutlass.Constexpr,
    output_stride_row: cutlass.Constexpr,
    output_stride_head: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
):
    """8-warp (256 math threads) register-direct sink-merge for 24 heads & 2 <= S <= 10.

    Each math warp owns 3 heads (``warp_id + h_step * 8`` for ``h_step in 0..2``), covering all
    24 heads with 0 B extra SMEM, 0 B local memory, and L2-coherent (.cg) reads of ``mid_lse``
    and ``mid_out`` written by peer split CTAs. Exact log-sum-exp and ``attn_sink`` math matches
    ``SparseMLASplitDecodeSinkMergeKernel`` (``_merge_split_partials_reg_direct``).
    """
    s_count = int(static_num_splits)
    red_width = (
        2 if s_count <= 2 else (4 if s_count <= 4 else (8 if s_count <= 8 else 16))
    )
    red_offsets = (
        (1,)
        if red_width == 2
        else (
            (2, 1)
            if red_width == 4
            else ((4, 2, 1) if red_width == 8 else (8, 4, 2, 1))
        )
    )

    dim0 = lane * Int32(8)
    dim1 = (lane + Int32(32)) * Int32(8)
    acc0 = cute.make_rmem_tensor(8, Float32)
    acc1 = cute.make_rmem_tensor(8, Float32)

    tok_mid_base = token_idx.to(Int64) * Int64(mid_out_stride_row)
    tok_lse_base = token_idx.to(Int64) * Int64(mid_lse_stride_row)
    tok_out_base = token_idx.to(Int64) * Int64(output_stride_row)

    for h_step in cutlass.range(3, unroll=1):
        head_idx = warp_id + Int32(h_step) * Int32(8)
        lse_val = Float32(_NEG_INF)
        if lane < Int32(s_count):
            lse_ptr = get_ptr_as_int64(
                mid_lse,
                tok_lse_base
                + head_idx.to(Int64) * Int64(mid_lse_stride_head)
                + lane.to(Int64) * Int64(mid_lse_stride_split),
            )
            lse_val = ld_global_cg_f32(lse_ptr)

        m = lse_val
        for off in cutlass.range_constexpr(len(red_offsets)):
            m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=red_offsets[off]))

        w_lane = Float32(0.0)
        if lane < Int32(s_count) and lse_val != Float32(_NEG_INF):
            w_lane = _exp2_approx_ftz_f32(lse_val - m)

        d = w_lane
        for off in cutlass.range_constexpr(len(red_offsets)):
            d = d + cute.arch.shuffle_sync_bfly(d, offset=red_offsets[off])

        w_norm = Float32(0.0)
        if lane < Int32(s_count) and d != Float32(0.0):
            scale = Float32(0.0)
            if cutlass.const_expr(has_sink):
                sink_m = Float32(attn_sink[head_idx]) * Float32(LOG2_E)
                new_m = fmax_f32(m, sink_m)
                prev_scale = _exp2_approx_ftz_f32(m - new_m)
                sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                scale = prev_scale * cute.arch.rcp_approx(d * prev_scale + sink_scale)
            else:
                scale = cute.arch.rcp_approx(d)
            w_norm = w_lane * scale

        for i in cutlass.range_constexpr(8):
            acc0[i] = Float32(0.0)
            acc1[i] = Float32(0.0)

        head_mid_base = tok_mid_base + head_idx.to(Int64) * Int64(mid_out_stride_head)
        for s in cutlass.range_constexpr(s_count):
            ws = cute.arch.shuffle_sync(w_norm, Int32(s))
            if ws != Float32(0.0):
                split_base = head_mid_base + Int64(s * mid_out_stride_split)
                if cutlass.const_expr(vector_partials):
                    src0 = get_ptr_as_int64(mid_out, split_base + dim0.to(Int64))
                    src1 = get_ptr_as_int64(mid_out, split_base + dim1.to(Int64))
                    x0, x1, x2, x3 = _ld_global_cg_v4_u32(src0)
                    y0, y1, y2, y3 = _ld_global_cg_v4_u32(src1)
                    i = 0
                    for x in (x0, x1, x2, x3):
                        acc0[i] = acc0[i] + ws * u32_as_f32(x << Uint32(16))
                        acc0[i + 1] = acc0[i + 1] + ws * u32_as_f32(
                            x & Uint32(0xFFFF0000)
                        )
                        i += 2
                    i = 0
                    for y in (y0, y1, y2, y3):
                        acc1[i] = acc1[i] + ws * u32_as_f32(y << Uint32(16))
                        acc1[i + 1] = acc1[i + 1] + ws * u32_as_f32(
                            y & Uint32(0xFFFF0000)
                        )
                        i += 2
                else:
                    for i in cutlass.range_constexpr(8):
                        p0 = get_ptr_as_int64(
                            mid_out,
                            split_base
                            + (dim0 + Int32(i)).to(Int64) * Int64(mid_out_stride_dim),
                        )
                        p1 = get_ptr_as_int64(
                            mid_out,
                            split_base
                            + (dim1 + Int32(i)).to(Int64) * Int64(mid_out_stride_dim),
                        )
                        acc0[i] = acc0[i] + ws * u32_as_f32(
                            _ld_global_cg_u16(p0) << Uint32(16)
                        )
                        acc1[i] = acc1[i] + ws * u32_as_f32(
                            _ld_global_cg_u16(p1) << Uint32(16)
                        )

        if cutlass.const_expr(vector_output):
            head_out_base = tok_out_base + head_idx.to(Int64) * Int64(
                output_stride_head
            )
            dst0 = get_ptr_as_int64(output, head_out_base + dim0.to(Int64))
            dst1 = get_ptr_as_int64(output, head_out_base + dim1.to(Int64))
            store_v4_bf16x2(
                dst0,
                acc0[0],
                acc0[1],
                acc0[2],
                acc0[3],
                acc0[4],
                acc0[5],
                acc0[6],
                acc0[7],
            )
            store_v4_bf16x2(
                dst1,
                acc1[0],
                acc1[1],
                acc1[2],
                acc1[3],
                acc1[4],
                acc1[5],
                acc1[6],
                acc1[7],
            )
        else:
            for i in cutlass.range_constexpr(8):
                output[token_idx, head_idx, dim0 + Int32(i)] = acc0[i].to(
                    output.element_type
                )
                output[token_idx, head_idx, dim1 + Int32(i)] = acc1[i].to(
                    output.element_type
                )


class H24DecodeKernel:
    """DSV41 BF16 decode for 24 heads in one CTA per (row, split): SWA-only and dual-cache, optional fused Q-RoPE.

    When ``final_epilogue=True`` (``num_splits == 1``), folds ``attn_sink`` directly in ``s7_epilogue`` with
    ``EPILOGUE_FINAL_BF16`` and ``coalesced_output=True`` (staging via ``kv_addr``), writing final BF16 output
    and bypassing ``mid_out``/``SparseMLASplitDecodeSinkMergeKernel`` completely.
    When ``fused_merge=True`` (``2 <= num_splits <= 10``), each split CTA writes ``mid_out``/``mid_lse`` then
    performs a GPU-scope release fence + atomic increment on ``split_arrive[token_idx * 4]``; only the last
    arriving split CTA resets the counter and runs the 8-warp register-direct sink-merge into ``output``,
    completely eliminating the separate ``SparseMLASplitDecodeSinkMergeKernel`` launch.
    """

    def __init__(
        self,
        traits,
        page_block_size,
        chunks_per_split,
        num_splits,
        topk,
        extra_topk,
        q_stride,
        swa_indices_stride0,
        extra_indices_stride0,
        mid_out_stride,
        mid_lse_stride,
        pbs_extra,
        *,
        has_extra=True,
        angles_stride0=64,
        split_angles=True,
        final_epilogue=False,
        fused_merge=False,
        has_sink=False,
        output_stride=(0, 0, 1),
        use_pdl=False,
        kv_ready_before_pdl=False,
        split_bounds=None,
        swa_history_tokens=128,
        cand_window=CAND_WINDOW,
    ):
        check_traits(traits)
        self.traits = traits
        self.cand_window = int(cand_window)
        if self.cand_window not in (CAND_WINDOW, CAND_WINDOW_32):
            raise ValueError(
                f"H24 decode cand_window must be {CAND_WINDOW} or {CAND_WINDOW_32}, got {cand_window}"
            )
        self.page_block_size = int(page_block_size)
        self.swa_history_tokens = int(swa_history_tokens)
        self.chunks_per_split = int(chunks_per_split)
        self.num_splits = int(num_splits)
        self.split_bounds = (
            None
            if split_bounds is None
            else tuple((int(a), int(b)) for a, b in split_bounds)
        )
        if self.split_bounds is not None and len(self.split_bounds) != self.num_splits:
            raise ValueError(
                f"H24 decode split_bounds length {len(self.split_bounds)} != num_splits {self.num_splits}"
            )
        self.topk = int(topk)
        self.has_extra = bool(has_extra)
        self.extra_topk = int(extra_topk) if self.has_extra else 0
        if self.topk <= 0:
            raise ValueError("H24 decode needs topk > 0")
        if self.has_extra and self.extra_topk <= 0:
            raise ValueError("H24 dual-cache decode needs extra_topk > 0")
        self.q_stride_row, self.q_stride_head, self.q_stride_dim = (
            int(v) for v in q_stride
        )
        self.swa_indices_stride_row = int(swa_indices_stride0)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.final_epilogue = bool(final_epilogue)
        self.fused_merge = bool(fused_merge)
        if self.final_epilogue and self.fused_merge:
            raise ValueError(
                "H24 decode cannot enable both final_epilogue and fused_merge"
            )
        if self.cand_window == CAND_WINDOW_32 and (
            self.final_epilogue or self.fused_merge
        ):
            raise ValueError(
                "H24 decode cand_window=32 does not support final_epilogue or fused_merge"
            )
        if self.fused_merge and not (2 <= self.num_splits <= FUSED_MERGE_MAX_SPLITS):
            raise ValueError(
                f"H24 fused_merge requires 2 <= num_splits <= {FUSED_MERGE_MAX_SPLITS}, got {self.num_splits}"
            )
        self.has_sink = bool(has_sink)
        self.use_pdl = bool(use_pdl)
        self.kv_ready_before_pdl = bool(kv_ready_before_pdl)
        if self.final_epilogue:
            self.output_stride_row, self.output_stride_head, self.output_stride_dim = (
                int(v) for v in output_stride
            )
            self.mid_out_stride_row = self.mid_out_stride_head = (
                self.mid_out_stride_split
            ) = 0
            self.mid_out_stride_dim = 1
        elif self.fused_merge:
            (
                self.mid_out_stride_row,
                self.mid_out_stride_head,
                self.mid_out_stride_split,
                self.mid_out_stride_dim,
            ) = (int(v) for v in mid_out_stride)
            self.output_stride_row, self.output_stride_head, self.output_stride_dim = (
                int(v) for v in output_stride
            )
        else:
            (
                self.mid_out_stride_row,
                self.mid_out_stride_head,
                self.mid_out_stride_split,
                self.mid_out_stride_dim,
            ) = (int(v) for v in mid_out_stride)
            self.output_stride_row = self.output_stride_head = 0
            self.output_stride_dim = 1
        self.mid_lse_stride_row, self.mid_lse_stride_head, self.mid_lse_stride_split = (
            int(v) for v in mid_lse_stride
        )
        self.pbs_extra = int(pbs_extra)
        self.angles_stride_row = int(angles_stride0)
        self.split_angles = bool(split_angles)
        # Wave 29 DN29-3: cw32 always uses single_buf=True (49,152 B SMEM) and targets 2 CTAs/SM
        # (min_blocks_per_mp=2 -> .minnctapersm 2 caps reg <= 112 with 288 threads on SM120).
        self.min_blocks_per_mp = 2 if self.cand_window == CAND_WINDOW_32 else 1

    @cute.jit
    def call_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        # Same runtime argument tuple as b12x UnifiedDecodeKernel.call_pertok.
        self.kernel_pertok(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_rope(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            angles,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_final(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        attn_sink: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_final(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            attn_sink,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_final_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_final_rope(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            angles,
            attn_sink,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        num_tokens: Int32,
        stream,
    ):
        # Same runtime argument tuple as b12x UnifiedDecodeKernel.call_mapped_extra_pertok.
        self.kernel_h24(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        angles: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_rope(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            angles,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_final(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        attn_sink: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_final(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            attn_sink,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_final_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_final_rope(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            angles,
            attn_sink,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_rope_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            angles,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_final_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_final_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_final_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_final_rope_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            angles,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        angles: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_rope_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            angles,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_final_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_final_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_final_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_final_rope_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            angles,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_fused_merge(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_fused_merge(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            output,
            attn_sink,
            split_arrive,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_fused_merge_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_fused_merge_rope(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            angles,
            output,
            attn_sink,
            split_arrive,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_fused_merge_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_fused_merge_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            output,
            attn_sink,
            split_arrive,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok_fused_merge_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_pertok_fused_merge_rope_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            angles,
            output,
            attn_sink,
            split_arrive,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_fused_merge(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_fused_merge(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            output,
            attn_sink,
            split_arrive,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_fused_merge_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_fused_merge_rope(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            angles,
            output,
            attn_sink,
            split_arrive,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_fused_merge_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_fused_merge_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            output,
            attn_sink,
            split_arrive,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok_fused_merge_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_h24_fused_merge_rope_split(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            angles,
            output,
            attn_sink,
            split_arrive,
            history_u8,
            history_rows,
            stride_history_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            q_all,
            mid_lse,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            mid_out,
            topk_length,
            has_extra=False,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_pertok_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            angles,
            mid_lse,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            mid_out,
            topk_length,
            has_extra=False,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_pertok_final(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        attn_sink: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            q_all,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            topk_length,
            has_extra=False,
            fuse_rope=False,
            final_epilogue=True,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_pertok_final_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            angles,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            topk_length,
            has_extra=False,
            fuse_rope=True,
            final_epilogue=True,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_h24(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            q_all,
            mid_lse,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            mid_out,
            topk_length,
            has_extra=True,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_h24_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            angles,
            mid_lse,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            mid_out,
            topk_length,
            has_extra=True,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_h24_final(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        attn_sink: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            q_all,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            topk_length,
            has_extra=True,
            fuse_rope=False,
            final_epilogue=True,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_h24_final_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            angles,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            topk_length,
            has_extra=True,
            fuse_rope=True,
            final_epilogue=True,
            fused_merge=False,
            split_swa=False,
        )

    @cute.kernel
    def kernel_pertok_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            q_all,
            mid_lse,
            history_u8,
            history_rows,
            stride_history_block,
            mid_out,
            topk_length,
            has_extra=False,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_pertok_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            angles,
            mid_lse,
            history_u8,
            history_rows,
            stride_history_block,
            mid_out,
            topk_length,
            has_extra=False,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_pertok_final_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            q_all,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            topk_length,
            has_extra=False,
            fuse_rope=False,
            final_epilogue=True,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_pertok_final_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            angles,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            topk_length,
            has_extra=False,
            fuse_rope=True,
            final_epilogue=True,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_h24_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            q_all,
            mid_lse,
            history_u8,
            history_rows,
            stride_history_block,
            mid_out,
            topk_length,
            has_extra=True,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_h24_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            angles,
            mid_lse,
            history_u8,
            history_rows,
            stride_history_block,
            mid_out,
            topk_length,
            has_extra=True,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_h24_final_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            q_all,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            topk_length,
            has_extra=True,
            fuse_rope=False,
            final_epilogue=True,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_h24_final_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        output: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            output,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            angles,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            topk_length,
            has_extra=True,
            fuse_rope=True,
            final_epilogue=True,
            fused_merge=False,
            split_swa=True,
        )

    @cute.kernel
    def kernel_pertok_fused_merge(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            q_all,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            split_arrive,
            has_extra=False,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=True,
            split_swa=False,
        )

    @cute.kernel
    def kernel_pertok_fused_merge_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            angles,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            split_arrive,
            has_extra=False,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=True,
            split_swa=False,
        )

    @cute.kernel
    def kernel_pertok_fused_merge_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            q_all,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            split_arrive,
            has_extra=False,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=True,
            split_swa=True,
        )

    @cute.kernel
    def kernel_pertok_fused_merge_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            topk_length,
            Int32(0),
            stride_kv_block,
            swa_indices,
            Int32(-1),
            Int64(0),
            Int64(0),
            angles,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            split_arrive,
            has_extra=False,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=True,
            split_swa=True,
        )

    @cute.kernel
    def kernel_h24_fused_merge(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            q_all,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            split_arrive,
            has_extra=True,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=True,
            split_swa=False,
        )

    @cute.kernel
    def kernel_h24_fused_merge_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            angles,
            attn_sink,
            kv_cache_u8,
            topk_length,
            stride_kv_block,
            output,
            split_arrive,
            has_extra=True,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=True,
            split_swa=False,
        )

    @cute.kernel
    def kernel_h24_fused_merge_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            q_all,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            split_arrive,
            has_extra=True,
            fuse_rope=False,
            final_epilogue=False,
            fused_merge=True,
            split_swa=True,
        )

    @cute.kernel
    def kernel_h24_fused_merge_rope_split(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
        output: cute.Tensor,
        attn_sink: cute.Tensor,
        split_arrive: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            mapping_page_table,
            mapping_table_width,
            mapping_table_stride,
            mapping_num_pages,
            angles,
            attn_sink,
            history_u8,
            history_rows,
            stride_history_block,
            output,
            split_arrive,
            has_extra=True,
            fuse_rope=True,
            final_epilogue=False,
            fused_merge=True,
            split_swa=True,
        )

    @cute.jit
    def _kernel_body(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        mapping_page_table: cute.Tensor,
        mapping_table_width: Int32,
        mapping_table_stride: Int64,
        mapping_num_pages: Int64,
        angles: cute.Tensor,
        attn_sink: cute.Tensor,
        history_u8: cute.Tensor,
        history_rows: cute.Tensor,
        stride_history_block: Int64,
        output: cute.Tensor,
        split_arrive: cute.Tensor,
        *,
        has_extra: cutlass.Constexpr,
        fuse_rope: cutlass.Constexpr,
        final_epilogue: cutlass.Constexpr = False,
        fused_merge: cutlass.Constexpr = False,
        split_swa: cutlass.Constexpr = False,
    ):
        t = self.traits
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        token_idx, _head_block, split_idx = cute.arch.block_idx()
        token_idx = Int32(token_idx)
        split_idx = Int32(split_idx)

        cw = cutlass.const_expr(self.cand_window)
        is_cw32 = cutlass.const_expr(cw == CAND_WINDOW_32)
        sm_p_stride = cutlass.const_expr(SM_P_STRIDE_32 if is_cw32 else SM_P_STRIDE)
        num_qk_warps = cutlass.const_expr(4 if is_cw32 else 8)
        max_split_chunks = (
            max((end - start for start, end in self.split_bounds), default=0)
            if self.split_bounds is not None
            else self.chunks_per_split
        )
        single_chunk = cutlass.const_expr(max_split_chunks == 1)

        smem = cutlass_utils.SmemAllocator()
        cw32_single_buf = cutlass.const_expr(is_cw32)
        if cutlass.const_expr(is_cw32):
            # Wave 29 DN29-3: Always use single_buf=True (49,152 B SMEM) for cw32 so 2 CTAs/SM
            # fit SM120's 100 KB SMEM (both C=1 cps=1 and C=16 P=47..62 cps=3..4).
            st = smem.allocate(storage_cls_cw32(single_buf=True))
            qk_red_addr = shared_ptr_to_u32(st.qk_red.data_ptr())
        else:
            st = smem.allocate(storage_cls())
            qk_red_addr = Int32(0)
        q_addr = shared_ptr_to_u32(st.q.data_ptr())
        kv_addr = shared_ptr_to_u32(st.kv.data_ptr())
        tag_addr = shared_ptr_to_u32(st.tag.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(REDUCE_GROUP_BYTES)
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        sm_p2_addr = shared_ptr_to_u32(st.sm_p2.data_ptr())
        is_io = warp_id >= Int32(MATH_THREADS // 32)
        kv_buf_swa = Int32(cw * KV_SMEM_STRIDE)
        kv_buf_extra = Int32(cw * KV_SMEM_STRIDE_NVFP4)
        tag_buf = Int32(cw * 4)
        mbar_base = st.mbar.data_ptr()
        n_buf = 3

        topk_row = cute.make_tensor(
            swa_indices.iterator
            + token_idx.to(Int64) * Int64(self.swa_indices_stride_row),
            cute.make_layout(self.topk),
        )
        if cutlass.const_expr(has_extra):
            extra_row = cute.make_tensor(
                extra_indices.iterator
                + token_idx.to(Int64) * Int64(self.extra_indices_stride_row),
                cute.make_layout(self.extra_topk),
            )
        else:
            extra_row = topk_row
        q_token = cute.make_tensor(
            q_all.iterator + token_idx.to(Int64) * Int64(self.q_stride_row),
            cute.make_layout(
                (HEADS, D_NOPE), stride=(self.q_stride_head, self.q_stride_dim)
            ),
        )
        if cutlass.const_expr(is_cw32):
            warp_first_cand = (warp_id & Int32(3)) * Int32(8)
            k_half = warp_id >> Int32(2)
        else:
            warp_first_cand = warp_id * Int32(8)
            k_half = Int32(0)

        # Hoist mbarrier_init + CTA barrier ahead of PDL wait so SMEM setup overlaps prior grid tail.
        if tid == Int32(0):
            for s in cutlass.range_constexpr(n_buf):
                cute.arch.mbarrier_init(mbar_base + s, Int32(1))
                cute.arch.mbarrier_init(mbar_base + n_buf + s, Int32(1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        # When the caller explicitly guarantees all pure-SWA split-SWA IO inputs
        # (history, compact KV staging, window_indices, window_lengths, history_rows)
        # are already written and fenced before the preceding producer fires PDL
        # launch_dependents() (``kv_ready_before_pdl=True``), defer
        # griddepcontrol_wait() to the math warps (and the empty-split path) so the IO
        # warp immediately issues cp.async.bulk SWA KV loads into SMEM during Q's tail.
        defer_pdl_to_math = cutlass.const_expr(
            self.use_pdl and self.kv_ready_before_pdl and split_swa and not has_extra
        )
        if cutlass.const_expr(self.use_pdl and not defer_pdl_to_math):
            cute.arch.griddepcontrol_wait()

        # Per-token section lengths (b12x _kernel_body, per_token_len).
        section_len = Int32(topk_length[token_idx])
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        extra_section_len = Int32(0)
        if cutlass.const_expr(has_extra):
            extra_section_len = Int32(extra_topk_length[token_idx])
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > Int32(self.extra_topk):
                extra_section_len = Int32(self.extra_topk)

        # Chunk bookkeeping (weighted balanced split bounds when configured, else uniform chunks_per_split).
        if cutlass.const_expr(self.split_bounds is not None):
            split_first_chunk = Int32(0)
            split_last_chunk = Int32(0)
            for s_idx in cutlass.range_constexpr(len(self.split_bounds)):
                if split_idx == Int32(s_idx):
                    split_first_chunk = Int32(self.split_bounds[s_idx][0])
                    split_last_chunk = Int32(self.split_bounds[s_idx][1])
        else:
            cps = Int32(self.chunks_per_split)
            split_first_chunk = split_idx * cps
            split_last_chunk = split_first_chunk + cps
        main_valid_chunks = (section_len + Int32(cw - 1)) // Int32(cw)
        if main_valid_chunks < Int32(0):
            main_valid_chunks = Int32(0)
        max_main_chunks = Int32((self.topk + cw - 1) // cw)
        if main_valid_chunks > max_main_chunks:
            main_valid_chunks = max_main_chunks
        if cutlass.const_expr(has_extra):
            if main_valid_chunks > num_main_chunks:
                main_valid_chunks = num_main_chunks
        main_chunk_end = split_last_chunk
        if main_chunk_end > main_valid_chunks:
            main_chunk_end = main_valid_chunks
        main_chunk_count = main_chunk_end - split_first_chunk
        if main_chunk_count < Int32(0):
            main_chunk_count = Int32(0)
        extra_first_chunk = split_first_chunk
        extra_chunk_count = Int32(0)
        if cutlass.const_expr(has_extra):
            extra_valid_chunks = (extra_section_len + Int32(cw - 1)) // Int32(cw)
            if extra_valid_chunks < Int32(0):
                extra_valid_chunks = Int32(0)
            max_extra_chunks = Int32((self.extra_topk + cw - 1) // cw)
            if extra_valid_chunks > max_extra_chunks:
                extra_valid_chunks = max_extra_chunks
            if extra_first_chunk < num_main_chunks:
                extra_first_chunk = num_main_chunks
            extra_chunk_end = split_last_chunk
            extra_valid_end = num_main_chunks + extra_valid_chunks
            if extra_chunk_end > extra_valid_end:
                extra_chunk_end = extra_valid_end
            extra_chunk_count = extra_chunk_end - extra_first_chunk
            if extra_chunk_count < Int32(0):
                extra_chunk_count = Int32(0)
        active_chunks = main_chunk_count + extra_chunk_count
        if active_chunks == Int32(0):
            if cutlass.const_expr(defer_pdl_to_math):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(final_epilogue):
                if tid < Int32(MATH_THREADS):
                    if cutlass.const_expr(
                        self.output_stride_dim == 1
                        and self.output_stride_head % 8 == 0
                        and self.output_stride_row % 8 == 0
                    ):
                        row_base = token_idx.to(Int64) * Int64(self.output_stride_row)
                        for step in cutlass.range_constexpr(
                            (HEADS * (D_NOPE // 8)) // MATH_THREADS
                        ):
                            idx = Int32(step * MATH_THREADS) + tid
                            h = idx >> Int32(6)
                            d8 = (idx & Int32(63)) * Int32(8)
                            st_global_v4_u32(
                                get_ptr_as_int64(
                                    mid_out,
                                    row_base
                                    + h.to(Int64) * Int64(self.output_stride_head)
                                    + d8.to(Int64),
                                ),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                    else:
                        zero_bf16 = cutlass.BFloat16(0.0)
                        for step in cutlass.range_constexpr(
                            (HEADS * (D_NOPE // 8)) // MATH_THREADS
                        ):
                            idx = Int32(step * MATH_THREADS) + tid
                            h = idx >> Int32(6)
                            d8 = (idx & Int32(63)) * Int32(8)
                            for off in cutlass.range_constexpr(8):
                                mid_out[token_idx, h, d8 + Int32(off)] = zero_bf16
                if tid < Int32(HEADS):
                    if cutlass.const_expr(self.has_sink):
                        mid_lse[token_idx, tid, Int32(0)] = Float32(
                            attn_sink[tid]
                        ) * Float32(LOG2_E)
                    else:
                        mid_lse[token_idx, tid, Int32(0)] = Float32(-Float32.inf)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _exit_thread()
            elif cutlass.const_expr(not fused_merge):
                if tid < Int32(HEADS):
                    mid_lse[token_idx, tid, split_idx] = Float32(-Float32.inf)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _exit_thread()
            else:
                # Fused merge: empty split writes -inf LSE and still participates in last-CTA-wins arrival.
                if tid < Int32(HEADS):
                    mid_lse[token_idx, tid, split_idx] = Float32(-Float32.inf)
        else:
            # Starting mbarrier phase parity for the 3-buf Indexed NVFP4 loop after `main_chunk_count`
            # 2-buf SWA chunks: stage 0 was used ceil(main/2) times, stage 1 floor(main/2) times, stage 2 0 times.
            init_p0 = ((main_chunk_count + Int32(1)) >> Int32(1)) & Int32(1)
            init_p1 = (main_chunk_count >> Int32(1)) & Int32(1)

            if is_io:
                # Single-pass DSV41 decode IO producer: 2-buf SWA (528B stride, 67,584 B) followed by
                # 3-buf Indexed NVFP4 (304B stride, 58,368 B <= 67,584 B) sharing kv_addr with an exact
                # drain barrier at the SWA->Indexed boundary when a split spans both sections.
                io_lane = tid - Int32(MATH_THREADS)
                if cutlass.const_expr(single_chunk):
                    if main_chunk_count > Int32(0):
                        g_start = split_first_chunk * Int32(cw)
                        g_end = g_start + Int32(cw)
                        if g_end > section_len:
                            g_end = section_len
                        _io_issue_gather_dsv41_decode(
                            kv_cache_u8,
                            topk_row,
                            kv_addr,
                            tag_addr,
                            mbar_base,
                            g_start,
                            g_end,
                            stride_kv_block,
                            io_lane,
                            page_block_size=self.page_block_size,
                            dsv41_swa=True,
                            use_mapping=False,
                            split_swa=split_swa,
                            swa_history_tokens=self.swa_history_tokens,
                            history_u8=history_u8,
                            history_rows=history_rows,
                            stride_history_block=stride_history_block,
                            cand_window=cw,
                        )
                    elif cutlass.const_expr(has_extra):
                        cis = extra_first_chunk - num_main_chunks
                        g_start = cis * Int32(cw)
                        g_end = g_start + Int32(cw)
                        if g_end > extra_section_len:
                            g_end = extra_section_len
                        _io_issue_gather_dsv41_decode(
                            extra_kv_cache_u8,
                            extra_row,
                            kv_addr,
                            tag_addr,
                            mbar_base,
                            g_start,
                            g_end,
                            stride_extra_kv_block,
                            io_lane,
                            page_block_size=self.pbs_extra,
                            dsv41_swa=False,
                            use_mapping=True,
                            mapping_page_table=mapping_page_table,
                            mapping_table_width=mapping_table_width,
                            mapping_table_offset=Int64(token_idx)
                            * mapping_table_stride,
                            mapping_num_pages=mapping_num_pages,
                            mapping_page_size=self.pbs_extra,
                            cand_window=cw,
                        )
                elif cutlass.const_expr(cw32_single_buf):
                    # Wave 29 DN29-3: 1-buffer cw32 multi-chunk producer (49,152 B SMEM, 2 CTAs/SM).
                    # Hardware 2-CTA/SM interleaving hides TMA latency with 0 drain barrier & fewer regs.
                    for lc_main in cutlass.range(main_chunk_count, unroll=1):
                        active_idx = Int32(lc_main)
                        ci = split_first_chunk + active_idx
                        if active_idx > Int32(0):
                            cute.arch.mbarrier_wait(
                                mbar_base + Int32(n_buf),
                                phase=(active_idx - Int32(1)) & Int32(1),
                            )
                        g_start = ci * Int32(cw)
                        g_end = g_start + Int32(cw)
                        if g_end > section_len:
                            g_end = section_len
                        _io_issue_gather_dsv41_decode(
                            kv_cache_u8,
                            topk_row,
                            kv_addr,
                            tag_addr,
                            mbar_base,
                            g_start,
                            g_end,
                            stride_kv_block,
                            io_lane,
                            page_block_size=self.page_block_size,
                            dsv41_swa=True,
                            use_mapping=False,
                            split_swa=split_swa,
                            swa_history_tokens=self.swa_history_tokens,
                            history_u8=history_u8,
                            history_rows=history_rows,
                            stride_history_block=stride_history_block,
                            cand_window=cw,
                        )
                    if cutlass.const_expr(has_extra):
                        for lc_extra in cutlass.range(extra_chunk_count, unroll=1):
                            active_idx = main_chunk_count + Int32(lc_extra)
                            cis = (
                                extra_first_chunk + Int32(lc_extra)
                            ) - num_main_chunks
                            if active_idx > Int32(0):
                                cute.arch.mbarrier_wait(
                                    mbar_base + Int32(n_buf),
                                    phase=(active_idx - Int32(1)) & Int32(1),
                                )
                            g_start = cis * Int32(cw)
                            g_end = g_start + Int32(cw)
                            if g_end > extra_section_len:
                                g_end = extra_section_len
                            _io_issue_gather_dsv41_decode(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_addr,
                                tag_addr,
                                mbar_base,
                                g_start,
                                g_end,
                                stride_extra_kv_block,
                                io_lane,
                                page_block_size=self.pbs_extra,
                                dsv41_swa=False,
                                use_mapping=True,
                                mapping_page_table=mapping_page_table,
                                mapping_table_width=mapping_table_width,
                                mapping_table_offset=Int64(token_idx)
                                * mapping_table_stride,
                                mapping_num_pages=mapping_num_pages,
                                mapping_page_size=self.pbs_extra,
                                cand_window=cw,
                            )
                else:
                    for lc_main in cutlass.range(main_chunk_count, unroll=1):
                        active_idx = Int32(lc_main)
                        ci = split_first_chunk + active_idx
                        buf = active_idx & Int32(1)
                        prod_phase = ((active_idx >> Int32(1)) & Int32(1)) ^ Int32(1)
                        cute.arch.mbarrier_wait(
                            mbar_base + Int32(n_buf) + buf, phase=prod_phase
                        )
                        g_start = ci * Int32(cw)
                        g_end = g_start + Int32(cw)
                        if g_end > section_len:
                            g_end = section_len
                        _io_issue_gather_dsv41_decode(
                            kv_cache_u8,
                            topk_row,
                            kv_addr + buf * kv_buf_swa,
                            tag_addr + buf * tag_buf,
                            mbar_base + buf,
                            g_start,
                            g_end,
                            stride_kv_block,
                            io_lane,
                            page_block_size=self.page_block_size,
                            dsv41_swa=True,
                            use_mapping=False,
                            split_swa=split_swa,
                            swa_history_tokens=self.swa_history_tokens,
                            history_u8=history_u8,
                            history_rows=history_rows,
                            stride_history_block=stride_history_block,
                            cand_window=cw,
                        )
                    if cutlass.const_expr(has_extra):
                        if main_chunk_count > Int32(0) and extra_chunk_count > Int32(0):
                            # Drain 2-buf SWA buffers before repurposing kv_addr as 3-buf NVFP4.
                            cute.arch.mbarrier_wait(
                                mbar_base + Int32(n_buf), phase=init_p0 ^ Int32(1)
                            )
                            if main_chunk_count > Int32(1):
                                cute.arch.mbarrier_wait(
                                    mbar_base + Int32(n_buf + 1),
                                    phase=init_p1 ^ Int32(1),
                                )
                        ex_stage = Int32(0)
                        ex_rp = Int32(0)
                        for lc_extra in cutlass.range(extra_chunk_count, unroll=1):
                            cis = (
                                extra_first_chunk + Int32(lc_extra)
                            ) - num_main_chunks
                            init_p = Int32(0)
                            if ex_stage == Int32(0):
                                init_p = init_p0
                            elif ex_stage == Int32(1):
                                init_p = init_p1
                            prod_phase = (init_p ^ ex_rp) ^ Int32(1)
                            cute.arch.mbarrier_wait(
                                mbar_base + Int32(n_buf) + ex_stage, phase=prod_phase
                            )
                            g_start = cis * Int32(cw)
                            g_end = g_start + Int32(cw)
                            if g_end > extra_section_len:
                                g_end = extra_section_len
                            _io_issue_gather_dsv41_decode(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_addr + ex_stage * kv_buf_extra,
                                tag_addr + ex_stage * tag_buf,
                                mbar_base + ex_stage,
                                g_start,
                                g_end,
                                stride_extra_kv_block,
                                io_lane,
                                page_block_size=self.pbs_extra,
                                dsv41_swa=False,
                                use_mapping=True,
                                mapping_page_table=mapping_page_table,
                                mapping_table_width=mapping_table_width,
                                mapping_table_offset=Int64(token_idx)
                                * mapping_table_stride,
                                mapping_num_pages=mapping_num_pages,
                                mapping_page_size=self.pbs_extra,
                                cand_window=cw,
                            )
                            ex_stage = ex_stage + Int32(1)
                            if ex_stage == Int32(3):
                                ex_stage = Int32(0)
                                ex_rp = ex_rp ^ Int32(1)
            else:
                if cutlass.const_expr(defer_pdl_to_math):
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(fuse_rope):
                    angles_row = cute.make_tensor(
                        angles.iterator
                        + token_idx.to(Int64) * Int64(self.angles_stride_row),
                        cute.make_layout(64),
                    )
                    s0_load_q24(
                        q_token,
                        q_addr,
                        tid,
                        angles_row,
                        fuse_rope=True,
                        split_angles=self.split_angles,
                        coherent_loads=self.use_pdl,
                    )
                else:
                    s0_load_q24(q_token, q_addr, tid, coherent_loads=self.use_pdl)
                accn = cute.make_rmem_tensor(N_V_CHUNKS * 4, Float32)
                accn2 = cute.make_rmem_tensor(N_V_CHUNKS * 2, Float32)
                gmax0_frag = cute.make_rmem_tensor(2, Float32)
                gmax1_frag = cute.make_rmem_tensor(1, Float32)
                gsum0_frag = cute.make_rmem_tensor(2, Float32)
                gsum1_frag = cute.make_rmem_tensor(1, Float32)
                for k in cutlass.range_constexpr(N_V_CHUNKS * 4):
                    accn[k] = Float32(0.0)
                for k in cutlass.range_constexpr(N_V_CHUNKS * 2):
                    accn2[k] = Float32(0.0)
                gmax0_frag[0] = Float32(-1e30)
                gmax0_frag[1] = Float32(-1e30)
                gmax1_frag[0] = Float32(-1e30)
                gsum0_frag[0] = Float32(0.0)
                gsum0_frag[1] = Float32(0.0)
                gsum1_frag[0] = Float32(0.0)
                if cutlass.const_expr(single_chunk):
                    # Compile-time specialized single-chunk path (C1..C3): no loop, no S4 rescaling,
                    # and no trailing barrier/mbarrier_arrive (s4_finalize_row_sum_h24 synchronizes
                    # math warps before s7_epilogue_h24 reuses staging SMEM).
                    is_extra = cutlass.Boolean(False)
                    if cutlass.const_expr(has_extra):
                        is_extra = main_chunk_count == Int32(0)
                    cute.arch.mbarrier_wait(mbar_base, phase=Int32(0))
                    qk = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    qk2 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    if cutlass.const_expr(is_cw32):
                        if cutlass.const_expr(has_extra):
                            qk, qk2, all_valid, tag = s1_pair_dispatch_cw32(
                                qk,
                                qk2,
                                q_addr,
                                kv_addr,
                                tag_addr,
                                warp_first_cand,
                                lane,
                                k_half,
                                not is_extra,
                            )
                        else:
                            qk, qk2, all_valid, tag = s1_pair_cw32(
                                qk,
                                qk2,
                                q_addr,
                                kv_addr,
                                tag_addr,
                                warp_first_cand,
                                lane,
                                k_half,
                                known_swa=True,
                            )
                        qk, qk2 = _reduce_qk_split_k2(
                            qk, qk2, qk_red_addr, warp_id, lane
                        )
                    elif cutlass.const_expr(has_extra):
                        qk, qk2, all_valid, tag = s1_pair_dispatch(
                            qk,
                            qk2,
                            q_addr,
                            kv_addr,
                            tag_addr,
                            warp_first_cand,
                            lane,
                            not is_extra,
                            single_path=True,
                        )
                    else:
                        qk, qk2, all_valid, tag = s1_pair(
                            qk,
                            qk2,
                            q_addr,
                            kv_addr,
                            tag_addr,
                            warp_first_cand,
                            lane,
                            known_swa=True,
                            single_path=True,
                        )
                    qk, qk2 = s3_mask_and_scale_tag_pair(
                        qk, qk2, tag, all_valid, sm_scale_log2, lane
                    )
                    w_pre, w_pre2 = s4_online_softmax_h24(
                        qk,
                        qk2,
                        accn,
                        accn2,
                        gmax0_frag,
                        gmax1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        reduce_addr,
                        cutlass.Boolean(True),
                        warp_id,
                        lane,
                        single_chunk=True,
                        num_qk_warps=num_qk_warps,
                    )
                    if cutlass.const_expr(is_cw32):
                        if warp_id < Int32(4):
                            s5_pair(
                                w_pre,
                                w_pre2,
                                sm_p_addr,
                                sm_p2_addr,
                                warp_id,
                                lane,
                                sm_p_stride=sm_p_stride,
                            )
                    else:
                        s5_pair(
                            w_pre,
                            w_pre2,
                            sm_p_addr,
                            sm_p2_addr,
                            warp_id,
                            lane,
                            sm_p_stride=sm_p_stride,
                        )
                    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
                    if cutlass.const_expr(has_extra):
                        if is_extra:
                            _pv_pair_inplace(
                                accn,
                                accn2,
                                sm_p_addr,
                                sm_p2_addr,
                                kv_addr,
                                tag_addr,
                                warp_id,
                                lane,
                                latent_scale,
                                known_swa=False,
                                single_path=True,
                                cand_window=cw,
                                sm_p_stride=sm_p_stride,
                            )
                        else:
                            _pv_pair_inplace(
                                accn,
                                accn2,
                                sm_p_addr,
                                sm_p2_addr,
                                kv_addr,
                                tag_addr,
                                warp_id,
                                lane,
                                latent_scale,
                                known_swa=True,
                                single_path=True,
                                cand_window=cw,
                                sm_p_stride=sm_p_stride,
                            )
                    else:
                        _pv_pair_inplace(
                            accn,
                            accn2,
                            sm_p_addr,
                            sm_p2_addr,
                            kv_addr,
                            tag_addr,
                            warp_id,
                            lane,
                            latent_scale,
                            known_swa=True,
                            single_path=True,
                            cand_window=cw,
                            sm_p_stride=sm_p_stride,
                        )
                else:
                    # Single unified consumer loop: emit S3/S4/S5/barriers once to shrink dual-cache .text ~45%
                    # for cold I-cache latency at small P, dispatching 2-buf SWA vs 3-buf Indexed NVFP4.
                    ex_stage = Int32(0)
                    ex_rp = Int32(0)
                    for lc in cutlass.range(active_chunks, unroll=1):
                        active_idx = Int32(lc)
                        is_extra = cutlass.Boolean(False)
                        if cutlass.const_expr(cw32_single_buf):
                            buf = Int32(0)
                            cons_phase = active_idx & Int32(1)
                            kv_b = kv_addr
                            tag_b = tag_addr
                            if cutlass.const_expr(has_extra):
                                is_extra = active_idx >= main_chunk_count
                        else:
                            buf = active_idx & Int32(1)
                            cons_phase = (active_idx >> Int32(1)) & Int32(1)
                            kv_b = kv_addr + buf * kv_buf_swa
                            tag_b = tag_addr + buf * tag_buf
                            if cutlass.const_expr(has_extra):
                                is_extra = active_idx >= main_chunk_count
                                if is_extra:
                                    buf = ex_stage
                                    init_p = Int32(0)
                                    if ex_stage == Int32(0):
                                        init_p = init_p0
                                    elif ex_stage == Int32(1):
                                        init_p = init_p1
                                    cons_phase = init_p ^ ex_rp
                                    kv_b = kv_addr + ex_stage * kv_buf_extra
                                    tag_b = tag_addr + ex_stage * tag_buf
                                    ex_stage = ex_stage + Int32(1)
                                    if ex_stage == Int32(3):
                                        ex_stage = Int32(0)
                                        ex_rp = ex_rp ^ Int32(1)

                        cute.arch.mbarrier_wait(mbar_base + buf, phase=cons_phase)

                        qk = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                        qk2 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                        if cutlass.const_expr(is_cw32):
                            if cutlass.const_expr(has_extra):
                                qk, qk2, all_valid, tag = s1_pair_dispatch_cw32(
                                    qk,
                                    qk2,
                                    q_addr,
                                    kv_b,
                                    tag_b,
                                    warp_first_cand,
                                    lane,
                                    k_half,
                                    not is_extra,
                                )
                            else:
                                qk, qk2, all_valid, tag = s1_pair_cw32(
                                    qk,
                                    qk2,
                                    q_addr,
                                    kv_b,
                                    tag_b,
                                    warp_first_cand,
                                    lane,
                                    k_half,
                                    known_swa=True,
                                )
                            qk, qk2 = _reduce_qk_split_k2(
                                qk, qk2, qk_red_addr, warp_id, lane
                            )
                        elif cutlass.const_expr(has_extra):
                            qk, qk2, all_valid, tag = s1_pair_dispatch(
                                qk,
                                qk2,
                                q_addr,
                                kv_b,
                                tag_b,
                                warp_first_cand,
                                lane,
                                not is_extra,
                                single_path=True,
                            )
                        else:
                            qk, qk2, all_valid, tag = s1_pair(
                                qk,
                                qk2,
                                q_addr,
                                kv_b,
                                tag_b,
                                warp_first_cand,
                                lane,
                                known_swa=True,
                                single_path=True,
                            )
                        qk, qk2 = s3_mask_and_scale_tag_pair(
                            qk, qk2, tag, all_valid, sm_scale_log2, lane
                        )
                        w_pre, w_pre2 = s4_online_softmax_h24(
                            qk,
                            qk2,
                            accn,
                            accn2,
                            gmax0_frag,
                            gmax1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            reduce_addr,
                            active_idx == Int32(0),
                            warp_id,
                            lane,
                            num_qk_warps=num_qk_warps,
                        )
                        if cutlass.const_expr(is_cw32):
                            if warp_id < Int32(4):
                                s5_pair(
                                    w_pre,
                                    w_pre2,
                                    sm_p_addr,
                                    sm_p2_addr,
                                    warp_id,
                                    lane,
                                    sm_p_stride=sm_p_stride,
                                )
                        else:
                            s5_pair(
                                w_pre,
                                w_pre2,
                                sm_p_addr,
                                sm_p2_addr,
                                warp_id,
                                lane,
                                sm_p_stride=sm_p_stride,
                            )
                        cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
                        if cutlass.const_expr(has_extra):
                            if is_extra:
                                _pv_pair_inplace(
                                    accn,
                                    accn2,
                                    sm_p_addr,
                                    sm_p2_addr,
                                    kv_b,
                                    tag_b,
                                    warp_id,
                                    lane,
                                    latent_scale,
                                    known_swa=False,
                                    single_path=True,
                                    cand_window=cw,
                                    sm_p_stride=sm_p_stride,
                                )
                            else:
                                _pv_pair_inplace(
                                    accn,
                                    accn2,
                                    sm_p_addr,
                                    sm_p2_addr,
                                    kv_b,
                                    tag_b,
                                    warp_id,
                                    lane,
                                    latent_scale,
                                    known_swa=True,
                                    single_path=True,
                                    cand_window=cw,
                                    sm_p_stride=sm_p_stride,
                                )
                        else:
                            _pv_pair_inplace(
                                accn,
                                accn2,
                                sm_p_addr,
                                sm_p2_addr,
                                kv_b,
                                tag_b,
                                warp_id,
                                lane,
                                latent_scale,
                                known_swa=True,
                                single_path=True,
                                cand_window=cw,
                                sm_p_stride=sm_p_stride,
                            )

                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
                        if tid == Int32(0):
                            cute.arch.mbarrier_arrive(mbar_base + Int32(n_buf) + buf)

                final_sum0, final_sum1 = s4_finalize_row_sum_h24(
                    [gsum0_frag[0], gsum0_frag[1]],
                    [gsum1_frag[0], Float32(0.0)],
                    reduce_g0 + Int32(REDUCE_WARP_SUM_OFF),
                    reduce_g1 + Int32(REDUCE_WARP_SUM_OFF),
                    warp_id,
                    lane,
                    tid,
                    num_qk_warps=num_qk_warps,
                )

                # Emit PDL launch_dependents right before s7_epilogue_h24 on non-fused paths; under
                # fused_merge only the last-arriving CTA fires PDL right before the register-direct merge.
                if cutlass.const_expr(self.use_pdl and not fused_merge):
                    cute.arch.griddepcontrol_launch_dependents()

                s7_stage_addr = q_addr if cutlass.const_expr(is_cw32) else kv_addr
                # Single-pass 24-head S7 epilogue (1 barrier instead of 3): either EPILOGUE_FINAL_BF16
                # directly to output (num_splits == 1) or PARTIAL_WRITEBACK into mid_out/mid_lse.
                if cutlass.const_expr(final_epilogue):
                    coalesced = cutlass.const_expr(
                        self.output_stride_dim == 1
                        and self.output_stride_head == t.d_v
                        and self.output_stride_row % 8 == 0
                    )
                    out_o = cute.make_tensor(
                        mid_out.iterator
                        + token_idx.to(Int64) * Int64(self.output_stride_row),
                        cute.make_layout(
                            (HEADS, t.d_v),
                            stride=(self.output_stride_head, self.output_stride_dim),
                        ),
                    )
                    out_lse = cute.make_tensor(
                        mid_lse.iterator
                        + token_idx.to(Int64) * Int64(self.mid_lse_stride_row),
                        cute.make_layout((HEADS,), stride=(self.mid_lse_stride_head,)),
                    )
                    s7_epilogue_h24(
                        accn,
                        accn2,
                        gmax0_frag[0],
                        gmax0_frag[1],
                        gmax1_frag[0],
                        final_sum0[0],
                        final_sum0[1],
                        final_sum1[0],
                        out_o,
                        out_lse,
                        warp_id,
                        lane,
                        tid,
                        s7_stage_addr,
                        out_stride_head=self.output_stride_head,
                        epilogue_mode=EPILOGUE_FINAL_BF16,
                        has_attn_sink=self.has_sink,
                        attn_sink=attn_sink,
                        fast_rcp=True,
                        coalesced_output=coalesced,
                    )
                else:
                    coalesced_split = cutlass.const_expr(
                        self.mid_out_stride_dim == 1
                        and self.mid_out_stride_head % 8 == 0
                        and self.mid_out_stride_split % 8 == 0
                        and self.mid_out_stride_row % 8 == 0
                    )
                    out_o = cute.make_tensor(
                        mid_out.iterator
                        + token_idx.to(Int64) * Int64(self.mid_out_stride_row)
                        + split_idx.to(Int64) * Int64(self.mid_out_stride_split),
                        cute.make_layout(
                            (HEADS, t.d_v),
                            stride=(self.mid_out_stride_head, self.mid_out_stride_dim),
                        ),
                    )
                    out_lse = cute.make_tensor(
                        mid_lse.iterator
                        + token_idx.to(Int64) * Int64(self.mid_lse_stride_row)
                        + split_idx.to(Int64) * Int64(self.mid_lse_stride_split),
                        cute.make_layout((HEADS,), stride=(self.mid_lse_stride_head,)),
                    )
                    s7_epilogue_h24(
                        accn,
                        accn2,
                        gmax0_frag[0],
                        gmax0_frag[1],
                        gmax1_frag[0],
                        final_sum0[0],
                        final_sum0[1],
                        final_sum1[0],
                        out_o,
                        out_lse,
                        warp_id,
                        lane,
                        tid,
                        s7_stage_addr,
                        out_stride_head=self.mid_out_stride_head,
                        epilogue_mode=EPILOGUE_PARTIAL_WRITEBACK,
                        has_attn_sink=False,
                        attn_sink=attn_sink,
                        fast_rcp=True,
                        coalesced_output=coalesced_split,
                    )

        # Wave 22B D7: Lock-free last-CTA-wins atomic register-direct sink-merge (2 <= S <= 10).
        if cutlass.const_expr(fused_merge):
            if not is_io:
                is_last = _split_arrive_elect_last(
                    split_arrive,
                    token_idx,
                    self.num_splits,
                    reduce_addr + Int32(16),
                    tid,
                )
                if is_last != Uint32(0):
                    if cutlass.const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    coalesced_partials = cutlass.const_expr(
                        self.mid_out_stride_dim == 1
                        and self.mid_out_stride_row % 8 == 0
                        and self.mid_out_stride_head % 8 == 0
                        and self.mid_out_stride_split % 8 == 0
                    )
                    coalesced_final = cutlass.const_expr(
                        self.output_stride_dim == 1
                        and self.output_stride_row % 8 == 0
                        and self.output_stride_head % 8 == 0
                    )
                    _fused_register_direct_sink_merge(
                        mid_out,
                        mid_lse,
                        output,
                        attn_sink,
                        token_idx,
                        warp_id,
                        lane,
                        has_sink=self.has_sink,
                        static_num_splits=self.num_splits,
                        mid_out_stride_row=self.mid_out_stride_row,
                        mid_out_stride_head=self.mid_out_stride_head,
                        mid_out_stride_split=self.mid_out_stride_split,
                        mid_out_stride_dim=self.mid_out_stride_dim,
                        mid_lse_stride_row=self.mid_lse_stride_row,
                        mid_lse_stride_head=self.mid_lse_stride_head,
                        mid_lse_stride_split=self.mid_lse_stride_split,
                        output_stride_row=self.output_stride_row,
                        output_stride_head=self.output_stride_head,
                        vector_partials=coalesced_partials,
                        vector_output=coalesced_final,
                    )


def _decode_runtime_args(
    q_all,
    kv_flat,
    swa_indices,
    mid_out,
    mid_lse,
    swa_len_t,
    extra_kv_flat,
    extra_indices_t,
    extra_len_t,
    sm_scale,
    latent_scale,
    num_main_chunks,
    stride_kv_block,
    stride_extra_kv_block,
    indexed_page_table,
    indexed_num_pages,
    *,
    has_extra: bool = True,
    angles_2d: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    split_swa: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    split_arrive: torch.Tensor | None = None,
    fused_merge: bool = False,
):
    from b12x.attention._shared.mla.kernel import _to_cute

    rows = int(q_all.shape[0])
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fused_merge = bool(fused_merge)
    final_epilogue = output is not None and not fused_merge
    out_tensor = output if final_epilogue else mid_out
    base = (
        _to_cute(q_all, cutlass.BFloat16, dynamic_layout=True),
        _to_cute(kv_flat, cutlass.Uint8, align=16),
        _to_cute(swa_indices, cutlass.Int32, align=4, dynamic_layout=True),
        _to_cute(out_tensor, cutlass.BFloat16, align=16, dynamic_layout=True),
        _to_cute(mid_lse, cutlass.Float32, align=4, dynamic_layout=True),
        Float32(float(sm_scale) * LOG2_E),
        Float32(float(latent_scale)),
        _to_cute(swa_len_t, cutlass.Int32, align=4, dynamic_layout=True),
        Int64(stride_kv_block),
    )
    if has_extra:
        if indexed_page_table is None:
            table_flat, table_width, table_stride = extra_indices_t.view(-1), -1, 0
        else:
            table_width = int(indexed_page_table.shape[1])
            table_stride = int(indexed_page_table.stride(0))
            table_flat = (
                extra_indices_t.view(-1)
                if table_width == 0
                else indexed_page_table.as_strided((table_width,), (1,))
                if table_stride == 0
                else indexed_page_table.view(-1)
            )
        args = base + (
            _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
            _to_cute(extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(extra_len_t, cutlass.Int32, align=4, dynamic_layout=True),
            Int32(num_main_chunks),
            Int64(stride_extra_kv_block),
            _to_cute(table_flat, cutlass.Int32, align=4, dynamic_layout=True),
            Int32(table_width),
            Int64(table_stride),
            Int64(indexed_num_pages),
        )
    else:
        args = base
    if angles_2d is not None:
        args = args + (
            _to_cute(angles_2d, cutlass.Float32, align=16, dynamic_layout=True),
        )
    if final_epilogue:
        sink_t = attn_sink if attn_sink is not None else mid_lse[0, :, 0]
        args = args + (
            _to_cute(
                sink_t, cutlass.Float32, align=4, dynamic_layout=(attn_sink is None)
            ),
        )
    elif fused_merge:
        if output is None or split_arrive is None:
            raise ValueError(
                "H24 fused_merge runtime args require both output and split_arrive"
            )
        sink_t = attn_sink if attn_sink is not None else mid_lse[0, :, 0]
        args = args + (
            _to_cute(output, cutlass.BFloat16, align=16, dynamic_layout=True),
            _to_cute(
                sink_t, cutlass.Float32, align=4, dynamic_layout=(attn_sink is None)
            ),
            _to_cute(split_arrive, cutlass.Int32, align=4, dynamic_layout=True),
        )
    if split_swa is not None:
        history_flat, history_rows_t, stride_history_block = split_swa
        args = args + (
            _to_cute(history_flat, cutlass.Uint8, align=16),
            _to_cute(history_rows_t, cutlass.Int64, align=8, dynamic_layout=True),
            Int64(stride_history_block),
        )
    return args + (Int32(rows), stream)


def launch_h24_decode(
    q_all,
    kv_flat,
    swa_indices,
    mid_out,
    mid_lse,
    swa_len_t,
    extra_kv_flat,
    extra_indices_t,
    extra_len_t,
    sm_scale,
    latent_scale,
    swa_page_size,
    topk,
    extra_topk,
    num_main_chunks,
    num_splits,
    chunks_per_split,
    stride_kv_block,
    pbs_extra,
    stride_extra_kv_block,
    indexed_page_table,
    indexed_num_pages,
    *,
    has_extra: bool = True,
    angles: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    use_pdl: bool | None = None,
    kv_ready_before_pdl: bool = False,
    balanced_splits: bool | None = None,
    split_swa: tuple[torch.Tensor, torch.Tensor] | None = None,
    swa_history_tokens: int = SPLIT_SWA_HISTORY_TOKENS,
    split_arrive: torch.Tensor | None = None,
    cand_window: int = CAND_WINDOW,
    _prepared: object | None = None,
):
    """Compile (or replay ``_prepared``) and launch ``H24DecodeKernel``.

    Supports:
    - Standard split-K partials + parallel merge (``output=None``)
    - Single-split ``EPILOGUE_FINAL_BF16`` (``output != None, num_splits == 1``)
    - Last-CTA-wins atomic fused sink-merge (``output != None, 2 <= num_splits <= 10``)
    - 2-CTA/SM ``cand_window=32`` (CW32)
    - Fused Q-RoPE (``angles``) and zero-copy ``split_swa=(history, history_rows)``
    """
    from b12x._lib.compiler import (
        DimKey,
        KernelCompileSpec,
        key_field,
        launch,
        run_compiled,
        tensor_key,
    )
    from b12x.attention._shared.mla.kernel import _topk_bucket
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    rows = int(q_all.shape[0])
    if float(latent_scale) != 1.0:
        raise ValueError(f"H24 decode requires latent_scale == 1.0, got {latent_scale}")
    if tuple(q_all.shape[1:]) != (HEADS, D_NOPE) or int(q_all.stride(2)) != 1:
        raise ValueError(
            f"H24 decode needs q (rows, 24, 512) with unit dim stride, got {tuple(q_all.shape)}"
        )
    has_extra = bool(has_extra)
    cw_i = int(cand_window)
    if cw_i not in (CAND_WINDOW, CAND_WINDOW_32):
        raise ValueError(
            f"H24 decode cand_window must be {CAND_WINDOW} or {CAND_WINDOW_32}, got {cand_window}"
        )
    num_splits_i = int(num_splits)
    final_epilogue = output is not None and num_splits_i == 1
    fused_merge = output is not None and num_splits_i > 1
    if cw_i == CAND_WINDOW_32 and (final_epilogue or fused_merge):
        raise ValueError(
            "H24 decode cand_window=32 uses parallel split merge (not final_epilogue or fused_merge)"
        )
    if fused_merge and not (2 <= num_splits_i <= FUSED_MERGE_MAX_SPLITS):
        raise ValueError(
            f"H24 fused merge requires 2 <= num_splits <= {FUSED_MERGE_MAX_SPLITS}, got {num_splits_i}"
        )
    arrive_t = None
    if fused_merge:
        if split_arrive is None:
            split_arrive = shared_split_arrive(q_all.device, min_rows=rows, like=q_all)
        arrive_t = _normalize_split_arrive(split_arrive, rows)
    from b12x._lib.compile_plan import compile_only_launches_enabled

    retained_angles = _prepared is not None or compile_only_launches_enabled()
    angles_2d, split_angles = _normalize_angles(
        angles, rows, require_contiguous=retained_angles
    )
    fuse_rope = angles_2d is not None
    prepared_program = None
    if _prepared is not None:
        if isinstance(_prepared, H24DecodeLaunch):
            prepared_meta = (_prepared.fuse_rope, _prepared.split_angles)
            prepared_program = _prepared.program
        else:
            prepared_meta = _lookup_h24_decode_meta(_prepared)
            if prepared_meta is None:
                raise ValueError(
                    "H24 decode retained replay requires H24DecodeLaunch or a "
                    "launcher with recorded angle specialization metadata"
                )
            prepared_program = _prepared
        prepared_fuse_rope, prepared_split_angles = prepared_meta
        if prepared_fuse_rope != fuse_rope:
            raise ValueError(
                "H24 decode replay q_angles presence differs from prepared plan"
            )
        if fuse_rope and prepared_split_angles != split_angles:
            raise ValueError(
                "H24 decode replay q_angles layout differs from prepared plan"
            )
    split_swa_args = (
        None
        if split_swa is None
        else _normalize_split_swa(
            split_swa[0], split_swa[1], swa_history_tokens=swa_history_tokens
        )
    )
    use_split_swa = split_swa_args is not None

    args = _decode_runtime_args(
        q_all,
        kv_flat,
        swa_indices,
        mid_out,
        mid_lse,
        swa_len_t,
        extra_kv_flat,
        extra_indices_t,
        extra_len_t,
        sm_scale,
        latent_scale,
        num_main_chunks,
        stride_kv_block,
        stride_extra_kv_block,
        indexed_page_table,
        indexed_num_pages,
        has_extra=has_extra,
        angles_2d=angles_2d,
        output=output,
        attn_sink=attn_sink,
        split_swa=split_swa_args,
        split_arrive=arrive_t,
        fused_merge=fused_merge,
    )
    if _prepared is not None:
        return run_compiled(prepared_program, args)

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    has_sink = (final_epilogue or fused_merge) and attn_sink is not None
    use_pdl = (
        bool(sm120_consumer_pdl_enabled(q_all.device, env_var="B12X_MLA_DECODE_PDL"))
        if use_pdl is None
        else bool(use_pdl)
    )
    use_balanced_splits = (
        should_use_balanced_splits(num_splits_i)
        if balanced_splits is None
        else bool(balanced_splits)
    )
    split_bounds = None
    if has_extra and num_splits_i > 1 and use_balanced_splits:
        num_extra_chunks = (int(extra_topk) + cw_i - 1) // cw_i
        candidate_bounds = compute_balanced_split_ranges(
            int(num_main_chunks), num_extra_chunks, num_splits_i
        )
        cps_i = int(chunks_per_split)
        total_chunks = int(num_main_chunks) + num_extra_chunks
        uniform_bounds = tuple(
            (min(s * cps_i, total_chunks), min((s + 1) * cps_i, total_chunks))
            for s in range(num_splits_i)
        )
        if candidate_bounds != uniform_bounds:
            split_bounds = candidate_bounds

    extra_stride0 = (
        int(extra_indices_t.stride(0))
        if has_extra and extra_indices_t is not None
        else 0
    )
    kernel = H24DecodeKernel(
        traits,
        int(swa_page_size),
        int(chunks_per_split),
        num_splits_i,
        int(topk),
        int(extra_topk) if has_extra else 0,
        tuple(q_all.stride()),
        int(swa_indices.stride(0)),
        extra_stride0,
        tuple(mid_out.stride()),
        tuple(mid_lse.stride()),
        int(pbs_extra) if has_extra else 1,
        has_extra=has_extra,
        angles_stride0=int(angles_2d.stride(0)) if fuse_rope else 64,
        split_angles=split_angles,
        final_epilogue=final_epilogue,
        fused_merge=fused_merge,
        has_sink=has_sink,
        output_stride=tuple(output.stride())
        if (final_epilogue or fused_merge)
        else (0, 0, 1),
        use_pdl=use_pdl,
        kv_ready_before_pdl=bool(kv_ready_before_pdl),
        split_bounds=split_bounds,
        swa_history_tokens=int(swa_history_tokens),
        cand_window=cw_i,
    )
    spec_fields = [
        key_field("has_extra", int(has_extra)),
        key_field("use_pdl", int(use_pdl)),
        key_field("kv_ready_before_pdl", int(bool(kv_ready_before_pdl))),
        key_field("balanced_splits", int(split_bounds is not None)),
        key_field(
            "split_bounds",
            ""
            if split_bounds is None
            else ",".join(f"{a}:{b}" for a, b in split_bounds),
        ),
        key_field("num_splits", num_splits_i),
        key_field("chunks_per_split", int(chunks_per_split)),
        key_field("page_block_size", int(swa_page_size)),
        key_field("topk", int(topk)),
        key_field("topk_bucket", _topk_bucket(topk)),
        key_field("latent_scale_identity", int(float(latent_scale) == 1.0)),
        tensor_key(
            "q_all",
            q_all,
            dims=(DimKey.dynamic(), DimKey.exact(HEADS), DimKey.exact(D_NOPE)),
        ),
        tensor_key(
            "swa_indices", swa_indices, dims=(DimKey.dynamic(), DimKey.bucket(topk))
        ),
        tensor_key(
            "mid_lse",
            mid_lse,
            dims=(DimKey.dynamic(), DimKey.exact(HEADS), DimKey.bucket(num_splits_i)),
        ),
        tensor_key("topk_length", swa_len_t, dims=(DimKey.dynamic(),)),
    ]
    if final_epilogue:
        spec_fields.extend(
            [
                key_field("final_epilogue", 1),
                key_field("has_sink", int(has_sink)),
                tensor_key(
                    "output",
                    output,
                    dims=(DimKey.dynamic(), DimKey.exact(HEADS), DimKey.exact(512)),
                ),
            ]
        )
    elif fused_merge:
        spec_fields.extend(
            [
                key_field("fused_merge", 1),
                key_field("has_sink", int(has_sink)),
                tensor_key(
                    "mid_out",
                    mid_out,
                    dims=(
                        DimKey.dynamic(),
                        DimKey.exact(HEADS),
                        DimKey.bucket(num_splits_i),
                        DimKey.exact(512),
                    ),
                ),
                tensor_key(
                    "output",
                    output,
                    dims=(DimKey.dynamic(), DimKey.exact(HEADS), DimKey.exact(512)),
                ),
                tensor_key("split_arrive", arrive_t, dims=(DimKey.dynamic(),)),
            ]
        )
    else:
        spec_fields.append(
            tensor_key(
                "mid_out",
                mid_out,
                dims=(
                    DimKey.dynamic(),
                    DimKey.exact(HEADS),
                    DimKey.bucket(num_splits_i),
                    DimKey.exact(512),
                ),
            )
        )
    if has_extra:
        spec_fields.extend(
            [
                key_field("pbs_extra", int(pbs_extra)),
                key_field("extra_topk", int(extra_topk)),
                tensor_key(
                    "extra_indices",
                    extra_indices_t,
                    dims=(DimKey.dynamic(), DimKey.bucket(max(extra_topk, 1))),
                ),
                tensor_key("extra_topk_length", extra_len_t, dims=(DimKey.dynamic(),)),
            ]
        )
    if fuse_rope:
        spec_fields.extend(
            [
                key_field("split_angles", int(split_angles)),
                tensor_key(
                    "angles", angles_2d, dims=(DimKey.dynamic(), DimKey.exact(64))
                ),
            ]
        )
    if use_split_swa:
        spec_fields.extend(
            [
                key_field("split_swa", 1),
                key_field("swa_history_tokens", int(swa_history_tokens)),
                tensor_key("history_rows", split_swa_args[1], dims=(DimKey.dynamic(),)),
            ]
        )
    if cw_i == CAND_WINDOW_32:
        spec_fields.append(key_field("cand_window", cw_i))
        spec_fields.append(key_field("min_blocks_per_mp", 2))

    if final_epilogue:
        if use_split_swa:
            kernel_id = (
                KERNEL_ID_FINAL_ROPE_SPLIT if fuse_rope else KERNEL_ID_FINAL_SPLIT
            )
        else:
            kernel_id = KERNEL_ID_FINAL_ROPE if fuse_rope else KERNEL_ID_FINAL
    elif fused_merge:
        if use_split_swa:
            kernel_id = (
                KERNEL_ID_FUSED_MERGE_ROPE_SPLIT
                if fuse_rope
                else KERNEL_ID_FUSED_MERGE_SPLIT
            )
        else:
            kernel_id = (
                KERNEL_ID_FUSED_MERGE_ROPE if fuse_rope else KERNEL_ID_FUSED_MERGE
            )
    elif cw_i == CAND_WINDOW_32:
        if use_split_swa:
            kernel_id = KERNEL_ID_ROPE_SPLIT_CW32 if fuse_rope else KERNEL_ID_SPLIT_CW32
        else:
            kernel_id = KERNEL_ID_ROPE_CW32 if fuse_rope else KERNEL_ID_CW32
    elif use_split_swa:
        kernel_id = KERNEL_ID_ROPE_SPLIT if fuse_rope else KERNEL_ID_SPLIT
    else:
        kernel_id = KERNEL_ID_ROPE if fuse_rope else KERNEL_ID

    spec = KernelCompileSpec.from_fields(kernel_id, KERNEL_VERSION, *spec_fields)
    if final_epilogue:
        if has_extra:
            if use_split_swa:
                entry = (
                    kernel.call_mapped_extra_pertok_final_rope_split
                    if fuse_rope
                    else kernel.call_mapped_extra_pertok_final_split
                )
            else:
                entry = (
                    kernel.call_mapped_extra_pertok_final_rope
                    if fuse_rope
                    else kernel.call_mapped_extra_pertok_final
                )
        elif use_split_swa:
            entry = (
                kernel.call_pertok_final_rope_split
                if fuse_rope
                else kernel.call_pertok_final_split
            )
        else:
            entry = (
                kernel.call_pertok_final_rope if fuse_rope else kernel.call_pertok_final
            )
    elif fused_merge:
        if has_extra:
            if use_split_swa:
                entry = (
                    kernel.call_mapped_extra_pertok_fused_merge_rope_split
                    if fuse_rope
                    else kernel.call_mapped_extra_pertok_fused_merge_split
                )
            else:
                entry = (
                    kernel.call_mapped_extra_pertok_fused_merge_rope
                    if fuse_rope
                    else kernel.call_mapped_extra_pertok_fused_merge
                )
        elif use_split_swa:
            entry = (
                kernel.call_pertok_fused_merge_rope_split
                if fuse_rope
                else kernel.call_pertok_fused_merge_split
            )
        else:
            entry = (
                kernel.call_pertok_fused_merge_rope
                if fuse_rope
                else kernel.call_pertok_fused_merge
            )
    elif has_extra:
        if use_split_swa:
            entry = (
                kernel.call_mapped_extra_pertok_rope_split
                if fuse_rope
                else kernel.call_mapped_extra_pertok_split
            )
        else:
            entry = (
                kernel.call_mapped_extra_pertok_rope
                if fuse_rope
                else kernel.call_mapped_extra_pertok
            )
    elif use_split_swa:
        entry = kernel.call_pertok_rope_split if fuse_rope else kernel.call_pertok_split
    else:
        entry = kernel.call_pertok_rope if fuse_rope else kernel.call_pertok
    compiled = launch(entry, compile_spec=spec, compile_args=args, runtime_args=args)
    if compile_only_launches_enabled():
        _record_h24_decode_meta(
            compiled,
            fuse_rope=fuse_rope,
            split_angles=split_angles,
        )
        return H24DecodeLaunch(
            program=compiled,
            fuse_rope=fuse_rope,
            split_angles=split_angles,
        )
    return compiled


def run_h24_decode(
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_topk_lengths: torch.Tensor,
    *,
    sm_scale: float,
    swa_page_size: int = 64,
    latent_scale: float = 1.0,
    indexed_k_cache: torch.Tensor | None = None,
    indexed_indices: torch.Tensor | None = None,
    indexed_topk_lengths: torch.Tensor | None = None,
    indexed_page_size: int | None = None,
    indexed_page_table: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    lse_scale: Literal["base2", "natural"] = "base2",
    q_angles: torch.Tensor | None = None,
    swa_history: torch.Tensor | None = None,
    swa_history_rows: torch.Tensor | None = None,
    swa_history_tokens: int = SPLIT_SWA_HISTORY_TOKENS,
    split_arrive: torch.Tensor | None = None,
    num_splits: int | None = None,
    cand_window: int | None = None,
    balanced_splits: bool | None = None,
    fused_merge: bool | None = None,
    use_pdl: bool | None = None,
    kv_ready_before_pdl: bool = False,
):
    """High-level typed eager entrypoint for native SM120 24-head DSV4.1 BF16 MLA decode."""
    import math
    from b12x.attention._shared.mla.kernel import (
        _cache_base_tensor,
        _cache_block_stride_bytes,
        plan_unified_decode_splits,
    )
    from b12x.attention._shared.mla.merge import run_sparse_mla_split_decode_merge
    from b12x.attention._shared.mla.traits import ModelType

    if lse_scale not in ("base2", "natural"):
        raise ValueError(f"lse_scale must be 'base2' or 'natural', got {lse_scale!r}")
    rows, heads, d_qk = map(int, q.shape)
    if heads != HEADS or d_qk != D_NOPE:
        raise ValueError(
            f"run_h24_decode expects q [rows, 24, 512], got {tuple(q.shape)}"
        )
    has_extra = indexed_k_cache is not None
    if has_extra and (
        indexed_indices is None
        or indexed_topk_lengths is None
        or indexed_page_size is None
    ):
        raise ValueError(
            "indexed_k_cache requires indexed_indices, indexed_topk_lengths, and indexed_page_size"
        )
    split_swa = None
    if swa_history is not None or swa_history_rows is not None:
        if swa_history is None or swa_history_rows is None:
            raise ValueError(
                "swa_history and swa_history_rows must be provided together"
            )
        split_swa = (swa_history, swa_history_rows)

    topk = int(swa_indices.shape[1])
    extra_topk = int(indexed_indices.shape[1]) if has_extra else 0
    sm_count = int(get_active_sm_count(q.device))

    cw_i = CAND_WINDOW if cand_window is None else int(cand_window)
    if num_splits is None:
        _, planned_splits, planned_cps = plan_unified_decode_splits(
            topk=topk,
            extra_topk=extra_topk,
            max_chunks=32,
            num_tokens=rows,
            h_blocks=1,
            sm_count=sm_count,
        )
        if cand_window is None:
            auto_cw32, _, cw32_splits = should_use_cw32(
                rows,
                has_extra=has_extra,
                topk=topk,
                extra_topk=extra_topk,
                num_splits=planned_splits,
                chunks_per_split=planned_cps,
                max_chunks_per_row=32,
                direct_output=(planned_splits == 1),
                return_lse=return_lse,
                sm_count=sm_count,
            )
            if auto_cw32:
                cw_i = CAND_WINDOW_32
                splits_i = cw32_splits
            else:
                splits_i = planned_splits
        else:
            splits_i = planned_splits
    else:
        splits_i = int(num_splits)

    num_main_chunks = (topk + cw_i - 1) // cw_i
    num_extra_chunks = (extra_topk + cw_i - 1) // cw_i if has_extra else 0
    total_chunks = num_main_chunks + num_extra_chunks
    cps_i = max(1, (total_chunks + splits_i - 1) // splits_i)

    output = (
        torch.empty((rows, HEADS, D_NOPE), dtype=torch.bfloat16, device=q.device)
        if out is None
        else out
    )
    use_final = splits_i == 1 and cw_i == CAND_WINDOW
    use_fused = (
        not use_final
        and cw_i == CAND_WINDOW
        and not return_lse
        and (
            should_use_fused_merge(rows, splits_i)
            if fused_merge is None
            else bool(fused_merge)
        )
    )
    mid_out = (
        output.unsqueeze(2)
        if use_final
        else torch.empty(
            (rows, HEADS, splits_i, D_NOPE), dtype=torch.bfloat16, device=q.device
        )
    )
    mid_lse = torch.empty((rows, HEADS, splits_i), dtype=torch.float32, device=q.device)

    stride_kv_block = _cache_block_stride_bytes(
        swa_k_cache,
        page_size=int(swa_page_size),
        model_type=int(ModelType.DSV41),
        record_bytes=528,
    )
    kv_flat = _cache_base_tensor(swa_k_cache)
    if has_extra:
        pbs_extra = int(indexed_page_size)
        stride_extra_kv_block = _cache_block_stride_bytes(
            indexed_k_cache,
            page_size=pbs_extra,
            model_type=int(ModelType.DSV41),
            record_bytes=288,
        )
        extra_kv_flat = _cache_base_tensor(indexed_k_cache)
        extra_indices_t = indexed_indices.contiguous()
        extra_len_t = indexed_topk_lengths.to(
            device=q.device, dtype=torch.int32
        ).contiguous()
        indexed_num_pages = int(indexed_k_cache.shape[0])
    else:
        pbs_extra = 1
        stride_extra_kv_block = 0
        extra_kv_flat = kv_flat
        extra_indices_t = swa_indices
        extra_len_t = swa_topk_lengths
        indexed_num_pages = 0

    swa_len_t = swa_topk_lengths.to(device=q.device, dtype=torch.int32).contiguous()
    launch_h24_decode(
        q.contiguous(),
        kv_flat,
        swa_indices.contiguous(),
        mid_out,
        mid_lse,
        swa_len_t,
        extra_kv_flat,
        extra_indices_t,
        extra_len_t,
        float(sm_scale),
        float(latent_scale),
        int(swa_page_size),
        topk,
        extra_topk,
        num_main_chunks,
        splits_i,
        cps_i,
        int(stride_kv_block),
        pbs_extra,
        int(stride_extra_kv_block),
        indexed_page_table,
        indexed_num_pages,
        has_extra=has_extra,
        angles=q_angles,
        output=output if (use_final or use_fused) else None,
        attn_sink=attn_sink if (use_final or use_fused) else None,
        use_pdl=use_pdl,
        kv_ready_before_pdl=bool(kv_ready_before_pdl),
        balanced_splits=balanced_splits,
        split_swa=split_swa,
        swa_history_tokens=swa_history_tokens,
        split_arrive=split_arrive,
        cand_window=cw_i,
    )

    if use_final:
        if not return_lse:
            return output
        lse = mid_lse[:, :, 0]
        if lse_scale == "natural":
            lse = lse * math.log(2.0)
        return output, lse

    if use_fused:
        return output

    num_chunks_ptr = torch.full((1,), splits_i, dtype=torch.int32, device=q.device)
    run_sparse_mla_split_decode_merge(
        tmp_output=mid_out,
        tmp_lse=mid_lse,
        num_chunks_ptr=num_chunks_ptr,
        output=output,
        num_chunks=splits_i,
        attn_sink=attn_sink,
    )
    if not return_lse:
        return output
    ln2 = math.log(2.0)
    lse = torch.logsumexp(mid_lse.to(torch.float32) * ln2, dim=-1)
    if attn_sink is not None:
        lse = torch.logaddexp(lse, attn_sink.view(1, HEADS))
    if lse_scale == "base2":
        lse = lse / ln2
    return output, lse


__all__ = [
    "H24_HEADS",
    "HEADS",
    "CAND_WINDOW",
    "CAND_WINDOW_32",
    "SPLIT_SWA_HISTORY_TOKENS",
    "SWA_SPLIT_WEIGHT",
    "FUSED_MERGE_MAX_SPLITS",
    "FUSED_MERGE_S3_MIN_ROWS",
    "FUSED_MERGE_ARRIVE_STRIDE",
    "H24DecodeKernel",
    "check_traits",
    "smem_offsets",
    "smem_offsets_cw32",
    "compute_balanced_split_ranges",
    "should_use_balanced_splits",
    "should_use_cw32",
    "should_use_fused_merge",
    "is_h24_decode_eligible",
    "shared_split_arrive",
    "launch_h24_decode",
    "run_h24_decode",
]
