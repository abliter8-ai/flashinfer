# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fusion of QK-RMSNorm, RoPE, NVFP4 KV quantization,
and paged KV-cache append.

Eliminates three intermediate HBM round-trips and three kernel launches per
attention layer during decode (``B=1..64``) and speculative verification
(``W=1..16``):

  1. Per-head QK-RMSNorm (optional, BF16 or FP32 weights, optional unit offset)
     computed in registers via sub-warp butterfly reduction (zero shared memory).
  2. RoPE (NeoX half-split or interleaved pairs, full or partial ``rope_dim``,
     arbitrary ``inv_freq`` schedule including NTK-aware and YaRN scaling with
     runtime ``mscale``) computed in registers via convergent warp shuffles (NeoX)
     or intra-thread pairs (interleaved).
  3. Block-16 NVFP4 quantization matching ``b12x.attention.paged_kv_write`` /
     ``b12x.attention.paged_decode`` / ``b12x.attention.paged_nvfp4`` layout:
     exact 4-or-6 L1 MAE block scale selection for K and ``max / 6`` (or optional
     4-or-6 MAE) for V, storing 8 packed E2M1 bytes (``st_global_v2_u32``) into
     ``[pages, P, Hkv, D // 2]`` and 1 UE4M3 scale byte (``st_global_u8``) into
     ``[pages, P, Hkv, D // 16]``.
  4. Optional SM120 Programmatic Dependent Launch (PDL) overlap via
     ``griddepcontrol_wait`` before dynamic input reads and
     ``griddepcontrol_launch_dependents`` after stores.

Grid decomposition uses 1 warp (32 threads) per CTA with strictly warp-uniform
Q / K / V partitions:
  - ``D = 128``: 8 lanes per head (1 lane = 1 block-16), 4 heads per warp.
  - ``D = 256``: 16 lanes per head (1 lane = 1 block-16), 2 heads per warp.
All page, slot, token, and head address calculations use Int64.

Scope note:
  - This experimental flat module intentionally lives outside ``b12x._api._OPS``
    and ``b12x.attention._OP_MODULES``, so ``b12x.clear_all_caches()`` does not
    enumerate it directly. Its ``_PROGRAM_CACHE`` is registered with
    ``b12x._lib.program_cache.register_program_cache(...)`` for process-wide
    snapshot/eviction, and callers may also invoke ``clear_caches()`` directly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass.cute.runtime import from_dlpack, make_fake_tensor
import torch
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

from b12x.preparation._tracing import safe_data_ptr, unwrap_tracing_tensor

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    load_programs,
    planning,
)
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import (
    register_program_cache,
    retain_program_carriers,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention.paged_decode._kv_write import (
    _block16_mae,
    _quant_block16_nvfp4,
    _unpack_bf16x2,
)

FUSED_ROPE_NVFP4_KV_COMPILE_ID = "attention.fused_rope_nvfp4_kv"
FUSED_ROPE_NVFP4_KV_COMPILE_VERSION = 1
FUSED_ROPE_NVFP4_KV_THREADS = 32
SUPPORTED_HEAD_DIMS = (128, 256)
SUPPORTED_PAGE_SIZES = (64, 128)


def _fadd(a, b):
    return a + b


@cute.jit
def _unpack_bf16x16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    b2: Uint32,
    b3: Uint32,
):
    x0, x1 = _unpack_bf16x2(a0)
    x2, x3 = _unpack_bf16x2(a1)
    x4, x5 = _unpack_bf16x2(a2)
    x6, x7 = _unpack_bf16x2(a3)
    x8, x9 = _unpack_bf16x2(b0)
    x10, x11 = _unpack_bf16x2(b1)
    x12, x13 = _unpack_bf16x2(b2)
    x14, x15 = _unpack_bf16x2(b3)
    return (
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
    )


def validate_geometry(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    rope_interleaved: bool,
) -> None:
    """Validate static kernel geometry for fused QK-RMSNorm + RoPE + NVFP4 KV write."""
    for name, value in (
        ("num_q_heads", num_q_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("rope_dim", rope_dim),
        ("page_size", page_size),
    ):
        if type(value) is not int or not (0 < value < 2**31):
            raise ValueError(f"{name} must be a positive Int32 integer, got {value!r}")
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {head_dim}"
        )
    if page_size not in SUPPORTED_PAGE_SIZES:
        raise ValueError(
            f"page_size must be one of {SUPPORTED_PAGE_SIZES}, got {page_size}"
        )
    if rope_dim > head_dim or rope_dim % 2 != 0:
        raise ValueError(
            f"rope_dim must be an even integer in (0, {head_dim}], got {rope_dim}"
        )
    if not rope_interleaved and rope_dim != 16 and rope_dim % 32 != 0:
        raise ValueError(
            f"NeoX rope_dim must be 16 or a multiple of 32 (up to {head_dim}), got {rope_dim}"
        )
    group_size = head_dim // 16
    heads_per_warp = 32 // group_size
    q_tiles = (num_q_heads + heads_per_warp - 1) // heads_per_warp
    k_tiles = (num_kv_heads + heads_per_warp - 1) // heads_per_warp
    grid_y = q_tiles + 2 * k_tiles
    if grid_y > 65535:
        raise ValueError(
            f"Derived CUDA grid.y={grid_y} (q_tiles={q_tiles}, k_tiles={k_tiles}) "
            "exceeds CUDA 65535 grid.y limit"
        )


def make_rope_inv_freq(
    rope_dim: int,
    *,
    base: float = 10000.0,
    scaling_type: str = "none",
    factor: float = 1.0,
    original_max_position_embeddings: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    attention_factor: float | None = None,
    mscale_coeff: float = 0.1,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, float]:
    """Build ``float32[rope_dim // 2]`` inverse frequencies and ``mscale``.

    Supports:
      - ``"none"``: standard RoPE (``mscale = 1.0``).
      - ``"ntk"``: NTK-aware base scaling (``scaled_base = base * factor**(d/(d-2))``).
      - ``"yarn"``: YaRN NTK-by-parts ramp interpolation + ``mscale = 0.1 * ln(factor) + 1.0``.
    """
    if type(rope_dim) is not int or rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a positive even integer, got {rope_dim!r}")
    if base <= 1.0 or not math.isfinite(base):
        raise ValueError(f"RoPE base must be finite and > 1.0, got {base!r}")
    if factor < 1.0 or not math.isfinite(factor):
        raise ValueError(
            f"RoPE scaling factor must be finite and >= 1.0, got {factor!r}"
        )
    if scaling_type not in ("none", "ntk", "yarn"):
        raise ValueError(
            f"scaling_type must be one of ('none', 'ntk', 'yarn'), got {scaling_type!r}"
        )

    idx = torch.arange(0, rope_dim, 2, dtype=torch.float64)
    if scaling_type == "none":
        inv_freq = 1.0 / (float(base) ** (idx / float(rope_dim)))
        mscale = 1.0 if attention_factor is None else float(attention_factor)
    elif scaling_type == "ntk":
        exp = float(rope_dim) / float(rope_dim - 2) if rope_dim > 2 else 1.0
        scaled_base = float(base) * (float(factor) ** exp)
        inv_freq = 1.0 / (scaled_base ** (idx / float(rope_dim)))
        mscale = 1.0 if attention_factor is None else float(attention_factor)
    else:
        if original_max_position_embeddings <= 0:
            raise ValueError("original_max_position_embeddings must be positive")
        if beta_fast <= 0.0 or beta_slow <= 0.0:
            raise ValueError("YaRN beta_fast and beta_slow must be positive")
        pos_freqs = float(base) ** (idx / float(rope_dim))
        inv_freq_extrap = 1.0 / pos_freqs
        inv_freq_interp = 1.0 / (float(factor) * pos_freqs)

        def _corr_dim(num_rotations: float) -> float:
            return (
                float(rope_dim)
                * math.log(
                    float(original_max_position_embeddings)
                    / (float(num_rotations) * 2.0 * math.pi)
                )
                / (2.0 * math.log(float(base)))
            )

        half = rope_dim // 2
        low = max(math.floor(_corr_dim(beta_fast)), 0)
        high = min(math.ceil(_corr_dim(beta_slow)), rope_dim - 1)
        span = float(high - low) if high > low else 1e-3
        ramp = torch.clamp(
            (torch.arange(half, dtype=torch.float64) - float(low)) / span,
            0.0,
            1.0,
        )
        extrap_mask = 1.0 - ramp
        inv_freq = inv_freq_interp * (1.0 - extrap_mask) + inv_freq_extrap * extrap_mask
        if attention_factor is not None:
            mscale = float(attention_factor)
        elif factor <= 1.0:
            mscale = 1.0
        else:
            mscale = float(mscale_coeff) * math.log(float(factor)) + 1.0

    return inv_freq.to(dtype=torch.float32, device=device).contiguous(), mscale


class FusedQkNormRopeNvfp4KvWriteKernel:
    """Single-launch SM120 CuTe-DSL kernel for QK-RMSNorm + RoPE + NVFP4 paged KV write.

    Grid: ``(num_tokens, q_tiles + 2 * k_tiles, 1)``, Block: ``(32, 1, 1)``.
    Each warp processes ``heads_per_warp`` heads of the same kind (all Q, all K,
    or all V), keeping every warp-level reduction and NeoX shuffle 100%
    convergent with zero shared memory and zero cross-warp barriers.
    """

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_dim: int,
        page_size: int,
        rope_interleaved: bool = False,
        has_qk_norm: bool = True,
        norm_weight_bf16: bool = True,
        norm_unit_offset: bool = False,
        kv_4o6_v: bool = False,
        use_pdl: bool = False,
    ):
        validate_geometry(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            page_size=page_size,
            rope_interleaved=rope_interleaved,
        )
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rope_dim = int(rope_dim)
        self.page_size = int(page_size)
        self.rope_interleaved = bool(rope_interleaved)
        self.has_qk_norm = bool(has_qk_norm)
        self.norm_weight_bf16 = bool(norm_weight_bf16)
        self.norm_unit_offset = bool(norm_unit_offset)
        self.kv_4o6_v = bool(kv_4o6_v)
        self.use_pdl = bool(use_pdl)

        self.group_size = self.head_dim // 16  # 8 (D=128) or 16 (D=256)
        self.heads_per_warp = 32 // self.group_size  # 4 (D=128) or 2 (D=256)
        self.q_tiles = (
            self.num_q_heads + self.heads_per_warp - 1
        ) // self.heads_per_warp
        self.k_tiles = (
            self.num_kv_heads + self.heads_per_warp - 1
        ) // self.heads_per_warp
        self.grid_y = self.q_tiles + 2 * self.k_tiles
        self.half_rope = self.rope_dim // 2
        self.neox_intra_lane = (not self.rope_interleaved) and (self.rope_dim == 16)
        self.neox_half_blocks = self.half_rope // 16

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,  # [T, Hq, D] bf16
        key: cute.Tensor,  # [T, Hkv, D] bf16
        value: cute.Tensor,  # [T, Hkv, D] bf16
        q_out: cute.Tensor,  # [T, Hq, D] bf16
        k_cache: cute.Tensor,  # [pages, P, Hkv, D//2] u8
        k_scales: cute.Tensor,  # [pages, P, Hkv, D//16] u8
        v_cache: cute.Tensor,  # [pages, P, Hkv, D//2] u8
        v_scales: cute.Tensor,  # [pages, P, Hkv, D//16] u8
        slot_mapping: cute.Tensor,  # [T] int64
        positions: cute.Tensor,  # [T] int64
        inv_freq: cute.Tensor,  # [rope_dim // 2] f32
        q_norm_weight: cute.Tensor,  # [D] bf16/f32 (or dummy f32 when !has_qk_norm)
        k_norm_weight: cute.Tensor,  # [D] bf16/f32 (or dummy f32 when !has_qk_norm)
        eps: Float32,
        mscale: Float32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            query,
            key,
            value,
            q_out,
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            slot_mapping,
            positions,
            inv_freq,
            q_norm_weight,
            k_norm_weight,
            eps,
            mscale,
        ).launch(
            grid=(num_tokens, self.grid_y, 1),
            block=[FUSED_ROPE_NVFP4_KV_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_norm_weights(self, weight: cute.Tensor, blk: Int32):
        w_base = get_ptr_as_int64(weight, 0)
        if const_expr(self.norm_weight_bf16):
            addr = w_base + Int64(blk) * Int64(32)
            a0, a1, a2, a3 = ld_global_v4_u32(addr)
            b0, b1, b2, b3 = ld_global_v4_u32(addr + Int64(16))
            ws = _unpack_bf16x16(a0, a1, a2, a3, b0, b1, b2, b3)
        else:
            addr = w_base + Int64(blk) * Int64(64)
            f0, f1, f2, f3 = ld_global_v4_f32(addr)
            f4, f5, f6, f7 = ld_global_v4_f32(addr + Int64(16))
            f8, f9, f10, f11 = ld_global_v4_f32(addr + Int64(32))
            f12, f13, f14, f15 = ld_global_v4_f32(addr + Int64(48))
            ws = (
                f0,
                f1,
                f2,
                f3,
                f4,
                f5,
                f6,
                f7,
                f8,
                f9,
                f10,
                f11,
                f12,
                f13,
                f14,
                f15,
            )
        if const_expr(self.norm_unit_offset):
            return tuple(ws[i] + Float32(1.0) for i in range(16))
        return ws

    @cute.jit
    def _apply_rmsnorm(
        self,
        xs,
        weight: cute.Tensor,
        blk: Int32,
        eps: Float32,
    ):
        local_ss = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            local_ss = local_ss + xs[i] * xs[i]
        head_ss = warp_reduce(local_ss, _fadd, width=self.group_size)
        inv_rms = div_rn_f32(
            Float32(1.0),
            cute.math.sqrt(
                head_ss * Float32(1.0 / float(self.head_dim)) + eps,
                fastmath=False,
            ),
        )
        ws = self._load_norm_weights(weight, blk)
        return tuple(xs[i] * inv_rms * ws[i] for i in range(16))

    @cute.jit
    def _apply_rope(
        self,
        xs,
        pos_f32: Float32,
        inv_freq: cute.Tensor,
        mscale: Float32,
        blk: Int32,
        lane_base: Int32,
    ):
        ys = cute.make_rmem_tensor((16,), Float32)
        for i in cutlass.range_constexpr(16):
            ys[i] = xs[i]

        if const_expr(self.rope_interleaved):
            for j in cutlass.range_constexpr(8):
                ch = blk * Int32(16) + Int32(2 * j)
                if ch < Int32(self.rope_dim):
                    freq_idx = blk * Int32(8) + Int32(j)
                    angle = pos_f32 * Float32(inv_freq[freq_idx])
                    c = mscale * cute.math.cos(angle, fastmath=False)
                    s = mscale * cute.math.sin(angle, fastmath=False)
                    x0 = xs[2 * j]
                    x1 = xs[2 * j + 1]
                    ys[2 * j] = x0 * c - x1 * s
                    ys[2 * j + 1] = x0 * s + x1 * c
        elif const_expr(self.neox_intra_lane):
            if blk == Int32(0):
                for j in cutlass.range_constexpr(8):
                    angle = pos_f32 * Float32(inv_freq[j])
                    c = mscale * cute.math.cos(angle, fastmath=False)
                    s = mscale * cute.math.sin(angle, fastmath=False)
                    x0 = xs[j]
                    x1 = xs[j + 8]
                    ys[j] = x0 * c - x1 * s
                    ys[j + 8] = x0 * s + x1 * c
        else:
            half_b = Int32(self.neox_half_blocks)
            two_half_b = Int32(2 * self.neox_half_blocks)
            first_half = blk < half_b
            in_rope = blk < two_half_b
            partner_blk = Int32(
                cutlass.select_(
                    first_half,
                    blk + half_b,
                    Int32(cutlass.select_(in_rope, blk - half_b, blk)),
                )
            )
            partner_lane = lane_base + partner_blk
            # All 32 lanes participate unconditionally in shuffle_sync (full-warp mask).
            ps = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                ps[i] = Float32(cute.arch.shuffle_sync(xs[i], partner_lane))
            if in_rope:
                freq_base = Int32(
                    cutlass.select_(first_half, blk, blk - half_b)
                ) * Int32(16)
                for i in cutlass.range_constexpr(16):
                    angle = pos_f32 * Float32(inv_freq[freq_base + Int32(i)])
                    c = mscale * cute.math.cos(angle, fastmath=False)
                    s = mscale * cute.math.sin(angle, fastmath=False)
                    xv = xs[i]
                    pv = ps[i]
                    ys[i] = Float32(
                        cutlass.select_(
                            first_half,
                            xv * c - pv * s,
                            pv * s + xv * c,
                        )
                    )

        return (
            ys[0],
            ys[1],
            ys[2],
            ys[3],
            ys[4],
            ys[5],
            ys[6],
            ys[7],
            ys[8],
            ys[9],
            ys[10],
            ys[11],
            ys[12],
            ys[13],
            ys[14],
            ys[15],
        )

    @cute.jit
    def _quant_and_store_nvfp4(
        self,
        dst_cache: Int64,
        dst_scale: Int64,
        xs,
        amax: Float32,
        use_4o6: cutlass.Constexpr[bool],
    ):
        w0, w1, sf_u32 = _quant_block16_nvfp4(xs, amax, Float32(1.0 / 6.0))
        if const_expr(use_4o6):
            w0_4, w1_4, sf_4 = _quant_block16_nvfp4(xs, amax, Float32(1.0 / 4.0))
            use4 = _block16_mae(xs, w0_4, w1_4, sf_4) < _block16_mae(xs, w0, w1, sf_u32)
            w0 = Uint32(cutlass.select_(use4, w0_4, w0))
            w1 = Uint32(cutlass.select_(use4, w1_4, w1))
            sf_u32 = Uint32(cutlass.select_(use4, sf_4, sf_u32))
        st_global_v2_u32(dst_cache, w0, w1)
        st_global_u8(dst_scale, Uint8(sf_u32))

    @cute.kernel
    def kernel(
        self,
        query: cute.Tensor,
        key: cute.Tensor,
        value: cute.Tensor,
        q_out: cute.Tensor,
        k_cache: cute.Tensor,
        k_scales: cute.Tensor,
        v_cache: cute.Tensor,
        v_scales: cute.Tensor,
        slot_mapping: cute.Tensor,
        positions: cute.Tensor,
        inv_freq: cute.Tensor,
        q_norm_weight: cute.Tensor,
        k_norm_weight: cute.Tensor,
        eps: Float32,
        mscale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_idx, tile_idx, _ = cute.arch.block_idx()

        lane = Int32(tidx)
        group_size = Int32(self.group_size)
        head_in_warp = lane // group_size
        blk = lane - head_in_warp * group_size
        lane_base = head_in_warp * group_size
        token = Int64(token_idx)
        tile = Int32(tile_idx)
        col_bytes_bf16 = Int64(blk) * Int64(32)

        # Under PDL, wait for prior producer stores before any dynamic global load or store.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if tile < Int32(self.q_tiles):
            # Warp-uniform Q path: QK-RMSNorm + RoPE -> BF16 q_out.
            q_head = tile * Int32(self.heads_per_warp) + head_in_warp
            head_valid = q_head < Int32(self.num_q_heads)
            safe_head = cutlass.min(q_head, Int32(self.num_q_heads - 1))
            src = (
                get_ptr_as_int64(query, 0)
                + (
                    token * Int64(query.stride[0])
                    + Int64(safe_head) * Int64(query.stride[1])
                )
                * Int64(2)
                + col_bytes_bf16
            )
            a0, a1, a2, a3 = ld_global_v4_u32(src)
            b0, b1, b2, b3 = ld_global_v4_u32(src + Int64(16))
            xs = _unpack_bf16x16(a0, a1, a2, a3, b0, b1, b2, b3)
            if const_expr(self.has_qk_norm):
                xs = self._apply_rmsnorm(xs, q_norm_weight, blk, eps)
            pos_f32 = Float32(Int64(positions[token_idx]))
            ys = self._apply_rope(xs, pos_f32, inv_freq, mscale, blk, lane_base)
            if head_valid:
                dst = (
                    get_ptr_as_int64(q_out, 0)
                    + (
                        token * Int64(q_out.stride[0])
                        + Int64(q_head) * Int64(q_out.stride[1])
                    )
                    * Int64(2)
                    + col_bytes_bf16
                )
                st_global_v4_u32(
                    dst,
                    pack_f32x2_to_bf16x2(ys[0], ys[1]),
                    pack_f32x2_to_bf16x2(ys[2], ys[3]),
                    pack_f32x2_to_bf16x2(ys[4], ys[5]),
                    pack_f32x2_to_bf16x2(ys[6], ys[7]),
                )
                st_global_v4_u32(
                    dst + Int64(16),
                    pack_f32x2_to_bf16x2(ys[8], ys[9]),
                    pack_f32x2_to_bf16x2(ys[10], ys[11]),
                    pack_f32x2_to_bf16x2(ys[12], ys[13]),
                    pack_f32x2_to_bf16x2(ys[14], ys[15]),
                )
        elif tile < Int32(self.q_tiles + self.k_tiles):
            # Warp-uniform K path: QK-RMSNorm + RoPE + NVFP4 (4-or-6 MAE) -> paged k_cache/k_scales.
            slot = Int64(slot_mapping[token_idx])
            capacity = Int64(k_cache.shape[0]) * Int64(self.page_size)
            if (slot >= Int64(0)) & (slot < capacity):
                k_tile = tile - Int32(self.q_tiles)
                kv_head = k_tile * Int32(self.heads_per_warp) + head_in_warp
                head_valid = kv_head < Int32(self.num_kv_heads)
                safe_head = cutlass.min(kv_head, Int32(self.num_kv_heads - 1))
                src = (
                    get_ptr_as_int64(key, 0)
                    + (
                        token * Int64(key.stride[0])
                        + Int64(safe_head) * Int64(key.stride[1])
                    )
                    * Int64(2)
                    + col_bytes_bf16
                )
                a0, a1, a2, a3 = ld_global_v4_u32(src)
                b0, b1, b2, b3 = ld_global_v4_u32(src + Int64(16))
                xs = _unpack_bf16x16(a0, a1, a2, a3, b0, b1, b2, b3)
                if const_expr(self.has_qk_norm):
                    xs = self._apply_rmsnorm(xs, k_norm_weight, blk, eps)
                pos_f32 = Float32(Int64(positions[token_idx]))
                ys = self._apply_rope(xs, pos_f32, inv_freq, mscale, blk, lane_base)
                if head_valid:
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(16):
                        amax = fmax_f32(amax, fabs_f32(ys[i]))
                    page = slot // Int64(self.page_size)
                    offset = slot - page * Int64(self.page_size)
                    head64 = Int64(kv_head)
                    blk64 = Int64(blk)
                    dst_cache = (
                        get_ptr_as_int64(k_cache, 0)
                        + page * Int64(k_cache.stride[0])
                        + offset * Int64(k_cache.stride[1])
                        + head64 * Int64(k_cache.stride[2])
                        + blk64 * Int64(8)
                    )
                    dst_scale = (
                        get_ptr_as_int64(k_scales, 0)
                        + page * Int64(k_scales.stride[0])
                        + offset * Int64(k_scales.stride[1])
                        + head64 * Int64(k_scales.stride[2])
                        + blk64
                    )
                    self._quant_and_store_nvfp4(
                        dst_cache, dst_scale, ys, amax, use_4o6=True
                    )
        else:
            # Warp-uniform V path: direct NVFP4 (max/6 or optional 4-or-6 MAE) -> paged v_cache/v_scales.
            slot = Int64(slot_mapping[token_idx])
            capacity = Int64(v_cache.shape[0]) * Int64(self.page_size)
            if (slot >= Int64(0)) & (slot < capacity):
                v_tile = tile - Int32(self.q_tiles + self.k_tiles)
                kv_head = v_tile * Int32(self.heads_per_warp) + head_in_warp
                if kv_head < Int32(self.num_kv_heads):
                    src = (
                        get_ptr_as_int64(value, 0)
                        + (
                            token * Int64(value.stride[0])
                            + Int64(kv_head) * Int64(value.stride[1])
                        )
                        * Int64(2)
                        + col_bytes_bf16
                    )
                    a0, a1, a2, a3 = ld_global_v4_u32(src)
                    b0, b1, b2, b3 = ld_global_v4_u32(src + Int64(16))
                    m01 = bfloat2_hmax2(bfloat2_habs2(a0), bfloat2_habs2(a1))
                    m23 = bfloat2_hmax2(bfloat2_habs2(a2), bfloat2_habs2(a3))
                    m45 = bfloat2_hmax2(bfloat2_habs2(b0), bfloat2_habs2(b1))
                    m67 = bfloat2_hmax2(bfloat2_habs2(b2), bfloat2_habs2(b3))
                    amax = bfloat2_hmax_to_f32(
                        bfloat2_hmax2(bfloat2_hmax2(m01, m23), bfloat2_hmax2(m45, m67))
                    )
                    xs = _unpack_bf16x16(a0, a1, a2, a3, b0, b1, b2, b3)
                    page = slot // Int64(self.page_size)
                    offset = slot - page * Int64(self.page_size)
                    head64 = Int64(kv_head)
                    blk64 = Int64(blk)
                    dst_cache = (
                        get_ptr_as_int64(v_cache, 0)
                        + page * Int64(v_cache.stride[0])
                        + offset * Int64(v_cache.stride[1])
                        + head64 * Int64(v_cache.stride[2])
                        + blk64 * Int64(8)
                    )
                    dst_scale = (
                        get_ptr_as_int64(v_scales, 0)
                        + page * Int64(v_scales.stride[0])
                        + offset * Int64(v_scales.stride[1])
                        + head64 * Int64(v_scales.stride[2])
                        + blk64
                    )
                    self._quant_and_store_nvfp4(
                        dst_cache, dst_scale, xs, amax, use_4o6=self.kv_4o6_v
                    )

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedRopeNvfp4KvKey:
    device_ordinal: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    page_size: int
    rope_interleaved: bool
    has_qk_norm: bool
    norm_weight_bf16: bool
    norm_unit_offset: bool
    kv_4o6_v: bool
    use_pdl: bool


_PROGRAM_CACHE: dict[FusedRopeNvfp4KvKey, object] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled fused RoPE + NVFP4 KV write programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def is_supported(device: torch.device | str | None = None) -> bool:
    """Return True when the target device supports SM120/SM121 b12x kernels."""
    return default_is_supported(device=device)


def fused_rope_nvfp4_kv_operands(
    *, has_qk_norm: bool, norm_weight_bf16: bool
) -> tuple[tuple[str, int, object, int], ...]:
    """Canonical 13-tensor operand table for ``FusedQkNormRopeNvfp4KvWriteKernel``."""
    weight_dtype = (
        cutlass.BFloat16 if (has_qk_norm and norm_weight_bf16) else cutlass.Float32
    )
    weight_align = 16 if has_qk_norm else 4
    return (
        ("query", 3, cutlass.BFloat16, 16),
        ("key", 3, cutlass.BFloat16, 16),
        ("value", 3, cutlass.BFloat16, 16),
        ("q_out", 3, cutlass.BFloat16, 16),
        ("k_cache", 4, cutlass.Uint8, 8),
        ("k_scales", 4, cutlass.Uint8, 1),
        ("v_cache", 4, cutlass.Uint8, 8),
        ("v_scales", 4, cutlass.Uint8, 1),
        ("slot_mapping", 1, cutlass.Int64, 8),
        ("positions", 1, cutlass.Int64, 8),
        ("inv_freq", 1, cutlass.Float32, 4),
        ("q_norm_weight", 1, weight_dtype, weight_align),
        ("k_norm_weight", 1, weight_dtype, weight_align),
    )


def compile_fused_rope_nvfp4_kv_write(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    rope_interleaved: bool = False,
    has_qk_norm: bool = True,
    norm_weight_bf16: bool = True,
    norm_unit_offset: bool = False,
    kv_4o6_v: bool = False,
    use_pdl: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
):
    """Compile and cache ``FusedQkNormRopeNvfp4KvWriteKernel`` for a static geometry."""
    validate_geometry(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        page_size=page_size,
        rope_interleaved=rope_interleaved,
    )
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        raise ValueError(f"CUDA device required for compilation, got {dev!r}")

    eff_bf16 = bool(norm_weight_bf16) if has_qk_norm else False
    eff_unit = bool(norm_unit_offset) if has_qk_norm else False
    key = FusedRopeNvfp4KvKey(
        device_ordinal=int(dev.index),
        num_q_heads=int(num_q_heads),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
        rope_dim=int(rope_dim),
        page_size=int(page_size),
        rope_interleaved=bool(rope_interleaved),
        has_qk_norm=bool(has_qk_norm),
        norm_weight_bf16=eff_bf16,
        norm_unit_offset=eff_unit,
        kv_4o6_v=bool(kv_4o6_v),
        use_pdl=bool(use_pdl),
    )
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
    if cached is not None:
        retain_program_carriers(cached)
        return cached

    with torch.cuda.device(dev):
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing and stream is not None:
            res, status = cuda.cuStreamIsCapturing(stream)
            if (
                res != cuda.CUresult.CUDA_SUCCESS
                or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
            ):
                capturing = True
        if capturing:
            raise RuntimeError(
                "fused_qk_norm_rope_nvfp4_kv_write encountered a compile cache miss during "
                "CUDA Graph capture; pre-compile via compile_fused_rope_nvfp4_kv_write(...) "
                "before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        fake_args = tuple(
            make_fake_tensor(
                dtype,
                tuple(cute.sym_int(32) for _ in range(rank)),
                tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
                assumed_align=align,
            )
            for _, rank, dtype, align in fused_rope_nvfp4_kv_operands(
                has_qk_norm=bool(has_qk_norm),
                norm_weight_bf16=eff_bf16,
            )
        )
        program = b12x_compile(
            FusedQkNormRopeNvfp4KvWriteKernel(
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_dim=rope_dim,
                page_size=page_size,
                rope_interleaved=rope_interleaved,
                has_qk_norm=has_qk_norm,
                norm_weight_bf16=eff_bf16,
                norm_unit_offset=eff_unit,
                kv_4o6_v=kv_4o6_v,
                use_pdl=use_pdl,
            ),
            *fake_args,
            Float32(1e-6),
            Float32(1.0),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_ROPE_NVFP4_KV_COMPILE_ID,
                FUSED_ROPE_NVFP4_KV_COMPILE_VERSION,
                (
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    rope_dim,
                    page_size,
                    bool(rope_interleaved),
                    bool(has_qk_norm),
                    eff_bf16,
                    eff_unit,
                    bool(kv_4o6_v),
                    bool(use_pdl),
                ),
            ),
        )
        if not planning() and not isinstance(program, DeferredCuTeKernel):
            load_programs(program)

    if not planning() and not isinstance(program, DeferredCuTeKernel):
        with _PROGRAM_CACHE_LOCK:
            _PROGRAM_CACHE[key] = program
    retain_program_carriers(program)
    return program


def _check_tensor_layout(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    align: int,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tensor.ndim != rank:
        raise ValueError(
            f"{name} must have rank {rank}, got shape {tuple(tensor.shape)}"
        )
    if any(size >= 2**31 for size in tensor.shape):
        raise ValueError(f"{name} shape {tuple(tensor.shape)} exceeds Int32 domain")
    if tensor.numel() == 0:
        return
    if tensor.shape[-1] > 1 and tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must have unit inner stride, got stride {tensor.stride()}"
        )
    ptr = safe_data_ptr(tensor)
    if ptr is not None and ptr % align != 0:
        raise ValueError(f"{name} base pointer must be {align}-byte aligned")
    elem_bytes = tensor.element_size()
    for axis in range(rank - 1):
        if tensor.shape[axis] > 1 and (tensor.stride(axis) * elem_bytes) % align != 0:
            raise ValueError(
                f"{name} axis-{axis} byte stride {tensor.stride(axis) * elem_bytes} "
                f"must be a multiple of {align}"
            )
    span = 1
    for size, stride in sorted(zip(tensor.shape, tensor.stride()), key=lambda x: x[1]):
        if size > 1:
            if stride < span:
                raise ValueError(f"{name} must have nonoverlapping positive strides")
            span += (size - 1) * stride


def _resolve_concrete_int(value: object) -> int | None:
    if not isinstance(value, torch.SymInt):
        return int(value)
    node = getattr(value, "node", None)
    expr = getattr(node, "expr", None)
    if isinstance(expr, int) or getattr(expr, "is_Integer", False):
        return int(expr)
    return None


def _concrete_byte_span(
    start: int,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    elem_bytes: int,
) -> tuple[int, int]:
    end = start + elem_bytes
    for dim, stride in zip(shape, strides, strict=True):
        if dim > 1:
            end += (dim - 1) * stride * elem_bytes
    return (start, end)


def _relative_tensor_layout(
    t: torch.Tensor,
) -> tuple[int, tuple[int, ...], tuple[int, ...], int] | None:
    offset = _resolve_concrete_int(t.storage_offset())
    if offset is None:
        return None
    raw_shape = tuple(_resolve_concrete_int(dim) for dim in t.shape)
    raw_strides = tuple(_resolve_concrete_int(stride) for stride in t.stride())
    if any(dim is None for dim in raw_shape) or any(
        stride is None for stride in raw_strides
    ):
        return None
    shape = tuple(dim for dim in raw_shape if dim is not None)
    strides = tuple(stride for stride in raw_strides if stride is not None)
    elem_bytes = int(t.element_size())
    return (offset * elem_bytes, shape, strides, elem_bytes)


def _tensor_byte_span(
    t: torch.Tensor, *, unwrapped: bool = False
) -> tuple[int, int] | None:
    if not unwrapped:
        t = unwrap_tracing_tensor(t)
    if any(_resolve_concrete_int(dim) == 0 for dim in t.shape):
        return None
    start = safe_data_ptr(t, unwrapped=True)
    if start is None:
        return None
    return _concrete_byte_span(
        start,
        tuple(int(dim) for dim in t.shape),
        tuple(int(stride) for stride in t.stride()),
        int(t.element_size()),
    )


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    a = unwrap_tracing_tensor(a)
    b = unwrap_tracing_tensor(b)
    if any(_resolve_concrete_int(dim) == 0 for dim in a.shape) or any(
        _resolve_concrete_int(dim) == 0 for dim in b.shape
    ):
        return False
    # Compare absolute virtual address spans first; distinct PyTorch Storage wrappers
    # (e.g. torch.from_dlpack of an interior slice) can alias the same physical memory.
    span_a = _tensor_byte_span(a, unwrapped=True)
    span_b = _tensor_byte_span(b, unwrapped=True)
    if span_a is not None and span_b is not None:
        if not _spans_overlap(span_a, span_b):
            return False
        ptr_a, ptr_b = span_a[0], span_b[0]
        shape_a = tuple(int(dim) for dim in a.shape)
        strides_a = tuple(int(stride) for stride in a.stride())
        elem_a = int(a.element_size())
        shape_b = tuple(int(dim) for dim in b.shape)
        strides_b = tuple(int(stride) for stride in b.stride())
        elem_b = int(b.element_size())
    elif span_a is not None or span_b is not None:
        return False
    else:
        if not torch._C._is_alias_of(a, b):
            return False
        rel_a = _relative_tensor_layout(a)
        rel_b = _relative_tensor_layout(b)
        if rel_a is None or rel_b is None:
            # Fail closed when aliased pointerless tensors carry symbolic offsets or shapes.
            return True
        ptr_a, shape_a, strides_a, elem_a = rel_a
        ptr_b, shape_b, strides_b, elem_b = rel_b
        rel_span_a = _concrete_byte_span(ptr_a, shape_a, strides_a, elem_a)
        rel_span_b = _concrete_byte_span(ptr_b, shape_b, strides_b, elem_b)
        if not _spans_overlap(rel_span_a, rel_span_b):
            return False

    # Exact check for disjoint slices of a shared fused-QKV [T, ...] or hybrid KV [pages, ...] buffer.
    if (
        len(shape_a) == len(shape_b)
        and len(shape_a) in (3, 4)
        and shape_a[0] == shape_b[0]
    ):

        def _trailing_contiguous(
            shape: tuple[int, ...], strides: tuple[int, ...], elem: int
        ) -> tuple[bool, int]:
            expected = 1
            for dim, stride in zip(
                reversed(shape[1:]), reversed(strides[1:]), strict=True
            ):
                if dim > 1 and stride != expected:
                    return False, 0
                expected *= dim
            return True, expected * elem

        ok_a, row_bytes_a = _trailing_contiguous(shape_a, strides_a, elem_a)
        ok_b, row_bytes_b = _trailing_contiguous(shape_b, strides_b, elem_b)
        if ok_a and ok_b:
            row_stride_a = strides_a[0] * elem_a
            row_stride_b = strides_b[0] * elem_b
            if (
                row_stride_a == row_stride_b
                and row_stride_a > 0
                and row_bytes_a <= row_stride_a
                and row_bytes_b <= row_stride_a
            ):
                diff = ptr_b - ptr_a
                if diff >= 0 and diff < row_stride_a:
                    if row_bytes_a <= diff and diff + row_bytes_b <= row_stride_a:
                        return False
                elif diff < 0 and -diff < row_stride_a:
                    if row_bytes_b <= -diff and -diff + row_bytes_a <= row_stride_a:
                        return False
        if (
            len(shape_a) == 3
            and strides_a[0] == strides_b[0]
            and strides_a[1] == strides_b[1]
            and (shape_a[2] <= 1 or strides_a[2] == 1)
            and (shape_b[2] <= 1 or strides_b[2] == 1)
            and elem_a == elem_b
        ):
            elem = elem_a
            s0 = strides_a[0] * elem
            s1 = strides_a[1] * elem
            w_a = shape_a[2] * elem
            w_b = shape_b[2] * elem
            if (
                s1 > 0
                and (shape_a[0] <= 1 or s0 >= max(shape_a[1], shape_b[1]) * s1)
                and w_a <= s1
                and w_b <= s1
            ):
                diff = ptr_b - ptr_a
                if 0 <= diff < s1 and w_a <= diff and diff + w_b <= s1:
                    return False
                if 0 < -diff < s1 and w_b <= -diff and -diff + w_a <= s1:
                    return False
    return True


_MUTABLE_OPERAND_NAMES = ("q_out", "k_cache", "k_scales", "v_cache", "v_scales")


def _validate_scalar_params(
    eps: float,
    mscale: float,
    *,
    allow_symbolic: bool = False,
) -> None:
    if isinstance(eps, bool):
        raise TypeError(f"eps must be a real number, got bool {eps!r}")
    if isinstance(mscale, bool):
        raise TypeError(f"mscale must be a real number, got bool {mscale!r}")
    if not (allow_symbolic and isinstance(eps, torch.SymFloat)):
        eps_f = float(eps)
        if not math.isfinite(eps_f) or eps_f < 0.0:
            raise ValueError(f"eps must be finite and >= 0.0, got {eps!r}")
    if not (allow_symbolic and isinstance(mscale, torch.SymFloat)):
        mscale_f = float(mscale)
        if not math.isfinite(mscale_f):
            raise ValueError(f"mscale must be finite, got {mscale!r}")


def _check_autograd_contract(
    tensors: dict[str, torch.Tensor | None],
) -> None:
    for name in _MUTABLE_OPERAND_NAMES:
        t = tensors.get(name)
        if t is not None and t.requires_grad:
            raise RuntimeError(
                f"fused_rope_nvfp4_kv_write cannot mutate {name} with "
                "requires_grad=True; detach mutable outputs first"
            )
    if torch.is_grad_enabled():
        for name, t in tensors.items():
            if t is not None and t.requires_grad:
                raise RuntimeError(
                    f"fused_rope_nvfp4_kv_write is inference-only and does not "
                    f"support autograd on {name}; run under torch.no_grad() or "
                    "torch.inference_mode(), or detach tensors requiring grad"
                )


def _to_dlpack_args(
    tensors: dict[str, torch.Tensor],
    ops: tuple[tuple[str, int, object, int], ...],
) -> list:
    dl_args = []
    for name, _, dtype, align in ops:
        t = tensors[name].detach()
        if t.numel() > 0 and t.shape[-1] == 1 and t.stride(-1) != 1:
            t = t.as_strided(t.shape, (*t.stride()[:-1], 1))
        converted = from_dlpack(t, assumed_align=align)
        converted.element_type = dtype
        dl_args.append(converted.mark_layout_dynamic(leading_dim=t.ndim - 1))
    return dl_args


def _validate_fake_operands(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    eps: float,
    mscale: float,
    plan=None,
) -> None:
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3 or q_out.ndim != 3:
        raise ValueError(
            "query, key, value, and q_out must be rank-3 [T, H, D] tensors"
        )
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_scales.ndim != 4
        or v_scales.ndim != 4
    ):
        raise ValueError(
            "k_cache, v_cache, k_scales, and v_scales must be rank-4 [pages, P, Hkv, ...] tensors"
        )
    if slot_mapping.ndim != 1 or positions.ndim != 1 or inv_freq.ndim != 1:
        raise ValueError("slot_mapping, positions, and inv_freq must be rank-1 tensors")
    if (q_norm_weight is None) != (k_norm_weight is None):
        raise ValueError(
            "q_norm_weight and k_norm_weight must either both be provided or both be None"
        )
    _validate_scalar_params(eps, mscale, allow_symbolic=True)

    device = query.device
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"CUDA or Meta device required, got {device!r}")

    has_qk_norm = q_norm_weight is not None
    tokens, num_q_heads, head_dim = query.shape
    num_kv_heads = key.shape[1]
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]

    if plan is not None:
        q = plan.query
        if has_qk_norm != q.has_qk_norm:
            raise ValueError(f"prepared has_qk_norm={q.has_qk_norm}, got {has_qk_norm}")
        if (
            device.type != "meta"
            and plan._device is not None
            and device != plan._device
        ):
            raise ValueError(
                f"operands must be on planned device {plan._device}, got {device}"
            )
        if (
            (type(num_q_heads) is int and num_q_heads != q.num_q_heads)
            or (type(num_kv_heads) is int and num_kv_heads != q.num_kv_heads)
            or (type(head_dim) is int and head_dim != q.head_dim)
        ):
            raise ValueError("query/key/value/q_out shapes differ from plan")
        if type(page_size) is int and page_size != q.page_size:
            raise ValueError(
                f"page_size {page_size} differs from planned page_size {q.page_size}"
            )
        if type(inv_freq.shape[0]) is int and inv_freq.shape[0] != q.rope_dim // 2:
            raise ValueError(
                f"inv_freq shape {tuple(inv_freq.shape)} does not match ({q.rope_dim // 2},)"
            )
    else:
        if type(num_q_heads) is int and num_q_heads <= 0:
            raise ValueError(f"num_q_heads must be positive, got {num_q_heads}")
        if type(num_kv_heads) is int and num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if type(head_dim) is int and head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {head_dim}"
            )
        if type(page_size) is int and page_size not in SUPPORTED_PAGE_SIZES:
            raise ValueError(
                f"page_size must be one of {SUPPORTED_PAGE_SIZES}, got {page_size}"
            )
    if statically_known_false(head_dim % 16 == 0):
        raise ValueError(f"head_dim must be a multiple of 16, got {head_dim}")
    if not statically_known_true(head_dim % 16 == 0):
        torch._check(
            head_dim % 16 == 0,
            lambda: f"head_dim must be a multiple of 16, got {head_dim}",
        )
    for actual, expected, msg in (
        (
            key.shape,
            (tokens, num_kv_heads, head_dim),
            "query/key/value/q_out shapes do not match",
        ),
        (
            value.shape,
            (tokens, num_kv_heads, head_dim),
            "query/key/value/q_out shapes do not match",
        ),
        (
            q_out.shape,
            (tokens, num_q_heads, head_dim),
            "query/key/value/q_out shapes do not match",
        ),
        (
            k_cache.shape,
            (num_pages, page_size, num_kv_heads, head_dim // 2),
            "NVFP4 KV cache/scale shapes do not match",
        ),
        (
            v_cache.shape,
            (num_pages, page_size, num_kv_heads, head_dim // 2),
            "NVFP4 KV cache/scale shapes do not match",
        ),
        (
            k_scales.shape,
            (num_pages, page_size, num_kv_heads, head_dim // 16),
            "NVFP4 KV cache/scale shapes do not match",
        ),
        (
            v_scales.shape,
            (num_pages, page_size, num_kv_heads, head_dim // 16),
            "NVFP4 KV cache/scale shapes do not match",
        ),
        (
            slot_mapping.shape,
            (tokens,),
            "slot_mapping and positions must match token count",
        ),
        (
            positions.shape,
            (tokens,),
            "slot_mapping and positions must match token count",
        ),
    ):
        for a_dim, e_dim in zip(actual, expected, strict=True):
            eq = a_dim == e_dim
            if statically_known_false(eq):
                raise ValueError(msg)
            if not statically_known_true(eq):
                torch._check(eq, lambda _msg=msg: _msg)
    inv_ok = (inv_freq.shape[0] > 0) & (inv_freq.shape[0] * 2 <= head_dim)
    if statically_known_false(inv_ok):
        raise ValueError(f"invalid inv_freq shape {tuple(inv_freq.shape)}")
    if not statically_known_true(inv_ok):
        torch._check(inv_ok, lambda: f"invalid inv_freq shape {tuple(inv_freq.shape)}")

    checks: list[tuple[str, torch.Tensor, tuple[torch.dtype, ...]]] = [
        ("query", query, (torch.bfloat16,)),
        ("key", key, (torch.bfloat16,)),
        ("value", value, (torch.bfloat16,)),
        ("q_out", q_out, (torch.bfloat16,)),
        ("k_cache", k_cache, (torch.uint8,)),
        ("v_cache", v_cache, (torch.uint8,)),
        ("k_scales", k_scales, (torch.uint8, torch.float8_e4m3fn)),
        ("v_scales", v_scales, (torch.uint8, torch.float8_e4m3fn)),
        ("slot_mapping", slot_mapping, (torch.int64,)),
        ("positions", positions, (torch.int64,)),
        ("inv_freq", inv_freq, (torch.float32,)),
    ]
    if has_qk_norm:
        assert q_norm_weight is not None and k_norm_weight is not None
        if q_norm_weight.ndim != 1 or k_norm_weight.ndim != 1:
            raise ValueError("q_norm_weight and k_norm_weight must be rank-1 tensors")
        if tuple(q_norm_weight.shape) != (head_dim,) or tuple(k_norm_weight.shape) != (
            head_dim,
        ):
            raise ValueError(
                f"q_norm_weight and k_norm_weight must have shape ({head_dim},)"
            )
        if q_norm_weight.dtype != k_norm_weight.dtype:
            raise ValueError(
                "q_norm_weight and k_norm_weight must share the same dtype"
            )
        if plan is not None:
            w_dtypes = (
                (torch.bfloat16,) if plan.query.norm_weight_bf16 else (torch.float32,)
            )
        else:
            w_dtypes = (torch.bfloat16, torch.float32)
        checks.append(("q_norm_weight", q_norm_weight, w_dtypes))
        checks.append(("k_norm_weight", k_norm_weight, w_dtypes))

    for name, tensor, dtypes in checks:
        if tensor.device != device:
            raise ValueError(f"{name} must be on {device}, got {tensor.device}")
        if tensor.dtype not in dtypes:
            raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
        if any(type(dim) is int and (dim < 0 or dim >= 2**31) for dim in tensor.shape):
            raise ValueError(f"{name} shape {tuple(tensor.shape)} exceeds Int32 domain")
        if not any(type(dim) is int and dim == 0 for dim in tensor.shape):
            last_stride = tensor.stride(-1)
            last_dim = tensor.shape[-1]
            stride_ok = (last_dim <= 1) | (last_stride == 1)
            if statically_known_false(stride_ok):
                raise ValueError(
                    f"{name} must have unit inner stride, got stride {tensor.stride()}"
                )
            if not statically_known_true(stride_ok):
                torch._check(
                    stride_ok,
                    lambda _name=name, _t=tensor: (
                        f"{_name} must have unit inner stride, got stride {_t.stride()}"
                    ),
                )

    _check_autograd_contract({name: tensor for name, tensor, _ in checks})


def _check_no_illegal_aliasing(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
) -> None:
    """Allow exact in-place ``q_out`` == ``query``, forbid partial or cross-buffer aliasing."""
    if _tensors_overlap(query, q_out):
        q_raw = unwrap_tracing_tensor(query)
        qo_raw = unwrap_tracing_tensor(q_out)
        q_ptr = safe_data_ptr(q_raw, unwrapped=True)
        qo_ptr = safe_data_ptr(qo_raw, unwrapped=True)
        if q_ptr is not None and qo_ptr is not None:
            same_inplace = (
                q_ptr == qo_ptr
                and q_raw.shape == qo_raw.shape
                and q_raw.stride() == qo_raw.stride()
                and q_raw.element_size() == qo_raw.element_size()
            )
        elif q_ptr is None and qo_ptr is None and torch._C._is_alias_of(q_raw, qo_raw):
            q_layout = _relative_tensor_layout(q_raw)
            qo_layout = _relative_tensor_layout(qo_raw)
            same_inplace = (
                q_layout is not None and qo_layout is not None and q_layout == qo_layout
            )
        else:
            same_inplace = False
        if not same_inplace:
            raise ValueError(
                "q_out may alias query only with identical base pointer, shape, and strides"
            )
    read_tensors: list[tuple[str, torch.Tensor]] = [
        ("query", query),
        ("key", key),
        ("value", value),
    ]
    for meta_name, meta_t in (
        ("slot_mapping", slot_mapping),
        ("positions", positions),
        ("inv_freq", inv_freq),
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
    ):
        if meta_t is not None:
            read_tensors.append((meta_name, meta_t))
    write_tensors = (
        ("q_out", q_out),
        ("k_cache", k_cache),
        ("k_scales", k_scales),
        ("v_cache", v_cache),
        ("v_scales", v_scales),
    )
    for w_name, w_t in write_tensors:
        for r_name, r_t in read_tensors:
            if w_name == "q_out" and r_name == "query":
                continue
            if _tensors_overlap(w_t, r_t):
                raise ValueError(f"Output {w_name} must not overlap input {r_name}")
    for i in range(len(write_tensors)):
        for j in range(i + 1, len(write_tensors)):
            if _tensors_overlap(write_tensors[i][1], write_tensors[j][1]):
                raise ValueError(
                    f"Outputs {write_tensors[i][0]} and {write_tensors[j][0]} must not overlap"
                )


def fused_qk_norm_rope_nvfp4_kv_write(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    mscale: float = 1.0,
    rope_interleaved: bool = False,
    norm_unit_offset: bool = False,
    kv_4o6_v: bool = False,
    use_pdl: bool = False,
) -> None:
    """Execute fused QK-RMSNorm + RoPE + NVFP4 block-16 quantization + paged KV write.

    Preconditions:
      - Capture-safe for CUDA Graphs once the static specialization is pre-compiled
        via ``compile_fused_rope_nvfp4_kv_write(...)`` (zero allocations and zero
        device-to-host syncs; capture-time cache misses fail closed).
      - Live (in-range) entries in ``slot_mapping`` must be unique across tokens to
        avoid concurrent writes to the same KV slot (repeated negative or
        out-of-capacity padding slots are skipped safely).
      - Supports non-contiguous outer strides on ``query``, ``key``, ``value``, and
        ``q_out`` (for example, equal-stride token-major views of a shared fused QKV
        GEMM buffer) as well as exact in-place ``q_out`` aliasing ``query``.
      - Inference-only (non-differentiable): mutable outputs must not require grad,
        and calling with grad-requiring inputs requires ``torch.no_grad()`` or
        ``torch.inference_mode()``.
      - ``positions`` are converted to FP32 for angle computation (exact for
        positions up to ``2**24 = 16,777,216``).
    """
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3 or q_out.ndim != 3:
        raise ValueError(
            "query, key, value, and q_out must be rank-3 [T, H, D] tensors"
        )
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_scales.ndim != 4
        or v_scales.ndim != 4
    ):
        raise ValueError(
            "k_cache, v_cache, k_scales, and v_scales must be rank-4 [pages, P, Hkv, ...] tensors"
        )
    if slot_mapping.ndim != 1 or positions.ndim != 1 or inv_freq.ndim != 1:
        raise ValueError("slot_mapping, positions, and inv_freq must be rank-1 tensors")

    tokens, num_q_heads, head_dim = query.shape
    num_kv_heads = key.shape[1]
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
    rope_dim = int(inv_freq.shape[0]) * 2

    if key.shape != (tokens, num_kv_heads, head_dim):
        raise ValueError(
            f"key shape {tuple(key.shape)} does not match (T={tokens}, Hkv={num_kv_heads}, D={head_dim})"
        )
    if value.shape != (tokens, num_kv_heads, head_dim):
        raise ValueError(
            f"value shape {tuple(value.shape)} does not match (T={tokens}, Hkv={num_kv_heads}, D={head_dim})"
        )
    if q_out.shape != (tokens, num_q_heads, head_dim):
        raise ValueError(
            f"q_out shape {tuple(q_out.shape)} does not match query shape {tuple(query.shape)}"
        )
    if k_cache.shape != (num_pages, page_size, num_kv_heads, head_dim // 2):
        raise ValueError(
            f"k_cache shape {tuple(k_cache.shape)} does not match "
            f"({num_pages}, {page_size}, {num_kv_heads}, {head_dim // 2})"
        )
    if v_cache.shape != (num_pages, page_size, num_kv_heads, head_dim // 2):
        raise ValueError(
            f"v_cache shape {tuple(v_cache.shape)} does not match "
            f"({num_pages}, {page_size}, {num_kv_heads}, {head_dim // 2})"
        )
    if k_scales.shape != (num_pages, page_size, num_kv_heads, head_dim // 16):
        raise ValueError(
            f"k_scales shape {tuple(k_scales.shape)} does not match "
            f"({num_pages}, {page_size}, {num_kv_heads}, {head_dim // 16})"
        )
    if v_scales.shape != (num_pages, page_size, num_kv_heads, head_dim // 16):
        raise ValueError(
            f"v_scales shape {tuple(v_scales.shape)} does not match "
            f"({num_pages}, {page_size}, {num_kv_heads}, {head_dim // 16})"
        )
    if slot_mapping.shape != (tokens,) or positions.shape != (tokens,):
        raise ValueError(
            f"slot_mapping {tuple(slot_mapping.shape)} and positions {tuple(positions.shape)} "
            f"must match token count {tokens}"
        )

    validate_geometry(
        num_q_heads=int(num_q_heads),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
        rope_dim=rope_dim,
        page_size=int(page_size),
        rope_interleaved=bool(rope_interleaved),
    )

    if (q_norm_weight is None) != (k_norm_weight is None):
        raise ValueError(
            "q_norm_weight and k_norm_weight must either both be provided or both be None"
        )
    has_qk_norm = q_norm_weight is not None
    if has_qk_norm:
        assert q_norm_weight is not None and k_norm_weight is not None
        if q_norm_weight.shape != (head_dim,) or k_norm_weight.shape != (head_dim,):
            raise ValueError(
                f"q_norm_weight and k_norm_weight must have shape ({head_dim},)"
            )
        if q_norm_weight.dtype != k_norm_weight.dtype:
            raise ValueError(
                f"q_norm_weight ({q_norm_weight.dtype}) and k_norm_weight ({k_norm_weight.dtype}) "
                "must share the same dtype"
            )
        if q_norm_weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"QK norm weights must be bfloat16 or float32, got {q_norm_weight.dtype}"
            )
        norm_weight_bf16 = q_norm_weight.dtype == torch.bfloat16
    else:
        norm_weight_bf16 = False

    _validate_scalar_params(eps, mscale)

    device = query.device
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")

    _check_tensor_layout(
        "query", query, device=device, rank=3, align=16, dtypes=(torch.bfloat16,)
    )
    _check_tensor_layout(
        "key", key, device=device, rank=3, align=16, dtypes=(torch.bfloat16,)
    )
    _check_tensor_layout(
        "value", value, device=device, rank=3, align=16, dtypes=(torch.bfloat16,)
    )
    _check_tensor_layout(
        "q_out", q_out, device=device, rank=3, align=16, dtypes=(torch.bfloat16,)
    )
    _check_tensor_layout(
        "k_cache", k_cache, device=device, rank=4, align=8, dtypes=(torch.uint8,)
    )
    _check_tensor_layout(
        "v_cache", v_cache, device=device, rank=4, align=8, dtypes=(torch.uint8,)
    )
    _check_tensor_layout(
        "k_scales",
        k_scales,
        device=device,
        rank=4,
        align=1,
        dtypes=(torch.uint8, torch.float8_e4m3fn),
    )
    _check_tensor_layout(
        "v_scales",
        v_scales,
        device=device,
        rank=4,
        align=1,
        dtypes=(torch.uint8, torch.float8_e4m3fn),
    )
    _check_tensor_layout(
        "slot_mapping",
        slot_mapping,
        device=device,
        rank=1,
        align=8,
        dtypes=(torch.int64,),
    )
    _check_tensor_layout(
        "positions", positions, device=device, rank=1, align=8, dtypes=(torch.int64,)
    )
    _check_tensor_layout(
        "inv_freq", inv_freq, device=device, rank=1, align=4, dtypes=(torch.float32,)
    )
    if has_qk_norm:
        assert q_norm_weight is not None and k_norm_weight is not None
        w_dtypes = (torch.bfloat16,) if norm_weight_bf16 else (torch.float32,)
        _check_tensor_layout(
            "q_norm_weight",
            q_norm_weight,
            device=device,
            rank=1,
            align=16,
            dtypes=w_dtypes,
        )
        _check_tensor_layout(
            "k_norm_weight",
            k_norm_weight,
            device=device,
            rank=1,
            align=16,
            dtypes=w_dtypes,
        )

    _check_no_illegal_aliasing(
        query=query,
        key=key,
        value=value,
        q_out=q_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
    )

    _check_autograd_contract(
        {
            "query": query,
            "key": key,
            "value": value,
            "q_out": q_out,
            "k_cache": k_cache,
            "k_scales": k_scales,
            "v_cache": v_cache,
            "v_scales": v_scales,
            "slot_mapping": slot_mapping,
            "positions": positions,
            "inv_freq": inv_freq,
            "q_norm_weight": q_norm_weight,
            "k_norm_weight": k_norm_weight,
        }
    )

    if tokens == 0:
        return

    program = compile_fused_rope_nvfp4_kv_write(
        num_q_heads=int(num_q_heads),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
        rope_dim=rope_dim,
        page_size=int(page_size),
        rope_interleaved=bool(rope_interleaved),
        has_qk_norm=has_qk_norm,
        norm_weight_bf16=norm_weight_bf16,
        norm_unit_offset=bool(norm_unit_offset),
        kv_4o6_v=bool(kv_4o6_v),
        use_pdl=bool(use_pdl),
        device=device,
    )

    tensors = {
        "query": query,
        "key": key,
        "value": value,
        "q_out": q_out,
        "k_cache": k_cache,
        "k_scales": k_scales.view(torch.uint8),
        "v_cache": v_cache,
        "v_scales": v_scales.view(torch.uint8),
        "slot_mapping": slot_mapping,
        "positions": positions,
        "inv_freq": inv_freq,
        "q_norm_weight": q_norm_weight if has_qk_norm else inv_freq,
        "k_norm_weight": k_norm_weight if has_qk_norm else inv_freq,
    }
    ops = fused_rope_nvfp4_kv_operands(
        has_qk_norm=has_qk_norm,
        norm_weight_bf16=norm_weight_bf16,
    )
    dl_args = _to_dlpack_args(tensors, ops)

    with torch.cuda.device(device):
        run_compiled(
            program,
            (
                *dl_args,
                Float32(eps),
                Float32(mscale),
                Int32(tokens),
                current_cuda_stream(),
            ),
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch bit-exact / analytical reference (CPU & GPU)
# ---------------------------------------------------------------------------

_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_LUT_CONSTANT = "attention.fused_rope_nvfp4_kv_e2m1_lut"


def _get_e2m1_lut(device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    if dev.type != "cuda":
        return torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=dev)
    from b12x._lib.device_constants import (
        copy_to_device_constant,
        get_device_constant,
    )

    cpu_lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32)
    return get_device_constant(
        _E2M1_LUT_CONSTANT,
        dev,
        lambda target_dev, alloc: copy_to_device_constant(
            cpu_lut, target_dev, allocate=alloc
        ),
    )


def _quantize_e2m1_nibbles(scaled: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to 4-bit E2M1 nibbles (IEEE round-to-nearest-even)."""
    sign = torch.signbit(scaled).to(torch.uint8) << 3
    a = scaled.abs()
    # Exact tie-to-even thresholds between representable magnitudes:
    # 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 -> midpoints 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    # Even codes: 0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0)
    code = torch.zeros_like(sign)
    code = torch.where(a > 0.25, torch.full_like(code, 1), code)
    code = torch.where(a >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(a > 1.25, torch.full_like(code, 3), code)
    code = torch.where(a >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(a > 2.5, torch.full_like(code, 5), code)
    code = torch.where(a >= 3.5, torch.full_like(code, 6), code)
    code = torch.where(a > 5.0, torch.full_like(code, 7), code)
    return sign | code


def _dequantize_e2m1_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    lut = _get_e2m1_lut(nibbles.device)
    mag = lut[(nibbles & 0x7).long()]
    sign = torch.where((nibbles & 0x8) != 0, -1.0, 1.0)
    return sign * mag


def quantize_nvfp4_block16_reference(
    x_f32: torch.Tensor, *, use_4o6: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference block-16 NVFP4 quantization matching ``PagedKVWriteKernel``."""
    orig_shape = x_f32.shape
    assert orig_shape[-1] % 16 == 0
    blocks = x_f32.float().reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)

    def _encode(denom: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sf_e4m3 = (amax * denom).clamp(max=448.0).to(torch.float8_e4m3fn)
        sf_u8 = sf_e4m3.view(torch.uint8).clone()
        underflow = (amax > 0.0) & ((sf_u8 & 0x7F) == 0)
        sf_u8 = torch.where(underflow, torch.ones_like(sf_u8), sf_u8)
        sf_f32 = sf_u8.view(torch.float8_e4m3fn).float()
        inv_sf = torch.where(sf_f32 > 0.0, 1.0 / sf_f32, torch.zeros_like(sf_f32))
        nibs = _quantize_e2m1_nibbles(blocks * inv_sf)
        recon = _dequantize_e2m1_nibbles(nibs) * sf_f32
        mae = (blocks - recon).abs().sum(dim=-1, keepdim=True)
        return nibs, sf_u8.squeeze(-1), mae

    nibs, sf_u8, mae6 = _encode(1.0 / 6.0)
    if use_4o6:
        nibs4, sf4_u8, mae4 = _encode(1.0 / 4.0)
        use4 = mae4 < mae6
        nibs = torch.where(use4, nibs4, nibs)
        sf_u8 = torch.where(use4.squeeze(-1), sf4_u8, sf_u8)

    lo = nibs[..., 0::2]
    hi = nibs[..., 1::2]
    packed = (
        (lo | (hi << 4)).reshape(*orig_shape[:-1], orig_shape[-1] // 2).contiguous()
    )
    return packed, sf_u8.contiguous()


def dequantize_nvfp4_paged_kv(
    cache: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Dequantize ``[pages, P, Hkv, D//2]`` + ``[pages, P, Hkv, D//16]`` to FP32."""
    lo = cache & 0x0F
    hi = (cache >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(
        *cache.shape[:-1], cache.shape[-1] * 2
    )
    vals = _dequantize_e2m1_nibbles(nibbles)
    sf = scales.view(torch.uint8).view(torch.float8_e4m3fn).float()
    return (vals.reshape(*sf.shape, 16) * sf.unsqueeze(-1)).reshape(*vals.shape)


def fused_qk_norm_rope_nvfp4_kv_write_reference(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    mscale: float = 1.0,
    rope_interleaved: bool = False,
    norm_unit_offset: bool = False,
    kv_4o6_v: bool = False,
    unfused_bf16_intermediates: bool = False,
) -> None:
    """Reference implementation matching both fused FP32 registers and unfused BF16 staging."""
    tokens = query.shape[0]
    _check_autograd_contract(
        {
            "query": query,
            "key": key,
            "value": value,
            "q_out": q_out,
            "k_cache": k_cache,
            "k_scales": k_scales,
            "v_cache": v_cache,
            "v_scales": v_scales,
            "slot_mapping": slot_mapping,
            "positions": positions,
            "inv_freq": inv_freq,
            "q_norm_weight": q_norm_weight,
            "k_norm_weight": k_norm_weight,
        }
    )

    if tokens == 0:
        return
    rope_dim = int(inv_freq.shape[0]) * 2
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
    capacity = num_pages * page_size

    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        wf = w.float() + (1.0 if norm_unit_offset else 0.0)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = xf * inv_rms * wf
        return out.to(torch.bfloat16).float() if unfused_bf16_intermediates else out

    def _rope(x_f32: torch.Tensor) -> torch.Tensor:
        angles = positions.to(torch.float32)[:, None] * inv_freq.float()[None, :]
        cos = (float(mscale) * torch.cos(angles))[:, None, :]
        sin = (float(mscale) * torch.sin(angles))[:, None, :]
        x_rot = x_f32[..., :rope_dim]
        x_pass = x_f32[..., rope_dim:]
        if rope_interleaved:
            x0 = x_rot[..., 0::2]
            x1 = x_rot[..., 1::2]
            y0 = x0 * cos - x1 * sin
            y1 = x0 * sin + x1 * cos
            y_rot = torch.stack((y0, y1), dim=-1).reshape_as(x_rot)
        else:
            half = rope_dim // 2
            x0 = x_rot[..., :half]
            x1 = x_rot[..., half:]
            y_rot = torch.cat((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1)
        out = (
            torch.cat((y_rot, x_pass), dim=-1) if rope_dim < x_f32.shape[-1] else y_rot
        )
        return out.to(torch.bfloat16).float() if unfused_bf16_intermediates else out

    qf = _rmsnorm(query, q_norm_weight) if q_norm_weight is not None else query.float()
    kf = _rmsnorm(key, k_norm_weight) if k_norm_weight is not None else key.float()
    q_rot = _rope(qf)
    k_rot = _rope(kf)
    q_out.copy_(q_rot.to(torch.bfloat16))

    k_packed, k_sf = quantize_nvfp4_block16_reference(k_rot, use_4o6=True)
    v_packed, v_sf = quantize_nvfp4_block16_reference(value.float(), use_4o6=kv_4o6_v)

    valid = (slot_mapping >= 0) & (slot_mapping < capacity)
    if valid.any():
        valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        valid_slots = slot_mapping[valid_idx]
        pages = torch.div(valid_slots, page_size, rounding_mode="floor")
        offsets = valid_slots - pages * page_size
        k_cache[pages, offsets] = k_packed[valid_idx]
        k_scales.view(torch.uint8)[pages, offsets] = k_sf[valid_idx]
        v_cache[pages, offsets] = v_packed[valid_idx]
        v_scales.view(torch.uint8)[pages, offsets] = v_sf[valid_idx]


__all__ = [
    "FUSED_ROPE_NVFP4_KV_COMPILE_ID",
    "FUSED_ROPE_NVFP4_KV_COMPILE_VERSION",
    "FUSED_ROPE_NVFP4_KV_THREADS",
    "FusedQkNormRopeNvfp4KvWriteKernel",
    "SUPPORTED_HEAD_DIMS",
    "SUPPORTED_PAGE_SIZES",
    "clear_caches",
    "compile_fused_rope_nvfp4_kv_write",
    "dequantize_nvfp4_paged_kv",
    "fused_qk_norm_rope_nvfp4_kv_write",
    "fused_qk_norm_rope_nvfp4_kv_write_reference",
    "fused_rope_nvfp4_kv_operands",
    "is_supported",
    "make_rope_inv_freq",
    "quantize_nvfp4_block16_reference",
    "validate_geometry",
]
