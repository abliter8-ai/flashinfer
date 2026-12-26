"""Bit-exact lossless BF12 dense + CSR outlier weight container and codec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

BF12_TILE_N = 16
BF12_CHUNK_K = 128
BF12_CHUNK_BYTES = 3072
BF12_MAX_K = 65535
BF12_LUT_SIZE = 16
BF12_OUTLIER_CODE = 15
MAX_SINGLE_LAUNCH_M = 128
BF12_MAX_WARPS_PER_CTA = 32
BF12_SMEM_BYTES_PER_WARP_M_TILE = 32 * 4 * 4
BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP = 17
BF12_MAX_STATIC_SMEM_BYTES = 49152
_PACK_CHUNK_TARGET_ELEMENTS = 4 * 1024 * 1024

VALID_SCHEDULES: tuple[tuple[int, int, int], ...] = (
    (24, 1, 2),
    (8, 1, 4),
    (3, 4, 2),
    (2, 4, 2),
    (1, 6, 1),
)


def select_schedule(max_rows: int) -> tuple[int, int, int]:
    """Return default ``(warps_per_n, n_groups, smem_m_tiles)`` for ``max_rows``."""
    rows = min(int(max_rows), MAX_SINGLE_LAUNCH_M)
    if rows <= 16:
        return VALID_SCHEDULES[0]
    if rows <= 32:
        return VALID_SCHEDULES[1]
    if rows <= 64:
        return VALID_SCHEDULES[2]
    if rows <= 96:
        return VALID_SCHEDULES[3]
    return VALID_SCHEDULES[4]


def effective_schedule(
    max_rows: int,
    in_features: int,
    warps_per_n: int,
    n_groups: int,
    smem_m_tiles: int,
) -> tuple[int, int, int]:
    """Return the kernel-effective ``(warps_per_n, n_groups, smem_m_tiles)`` after clamping."""
    capped_rows = min(int(max_rows), MAX_SINGLE_LAUNCH_M)
    max_m_tiles = (capped_rows + 7) // 8
    chunks = int(in_features) // BF12_CHUNK_K
    eff_wpn = min(int(warps_per_n), chunks)
    eff_smt = 1 if eff_wpn == 1 else min(int(smem_m_tiles), max_m_tiles)
    return (eff_wpn, int(n_groups), eff_smt)


def schedule_smem_bytes(
    max_rows: int,
    in_features: int,
    warps_per_n: int,
    n_groups: int,
    smem_m_tiles: int,
) -> int:
    """Return shared-memory bytes required by ``BF12CSRGemvKernel``."""
    eff_wpn, eff_ng, eff_smt = effective_schedule(
        max_rows, in_features, warps_per_n, n_groups, smem_m_tiles
    )
    if eff_wpn <= 1:
        return 0
    partials_bytes = eff_ng * eff_wpn * eff_smt * BF12_SMEM_BYTES_PER_WARP_M_TILE
    row_ptr_bytes = (
        ((eff_ng * BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP * 4 + 15) // 16) * 16
        if stage1_reduction_groups(eff_wpn) > 1
        else 0
    )
    return partials_bytes + row_ptr_bytes


def stage1_reduction_groups(warps_per_n: int) -> int:
    """Return the Stage-1 warp group count for SMEM reduction over ``warps_per_n`` warps.

    Returns ``1`` for ``warps_per_n <= 4`` (single-stage, one-barrier reduction).
    For ``warps_per_n > 4``, selects ``G`` in ``[2, warps_per_n - 1]`` minimizing
    the two-stage critical-path SMEM add count ``ceil(W / G) + G - 2``, preferring
    exact divisors of ``W`` (no Stage-1 tail guard) and larger ``G`` (distinct
    Stage-2 owner warps across ``smem_m_tiles``).
    """
    w = int(warps_per_n)
    if w <= 4:
        return 1
    best_g = 2
    best_key = (w, 1, 0)
    for g in range(2, w):
        cost = ((w + g - 1) // g - 1) + (g - 1)
        key = (cost, 0 if w % g == 0 else 1, -g)
        if key < best_key:
            best_key = key
            best_g = g
    return best_g


def _pack_chunk_rows(n: int, k: int) -> int:
    """Return a ``BF12_TILE_N``-aligned row chunk size capping temporary packing RAM."""
    target_tiles = max(1, _PACK_CHUNK_TARGET_ELEMENTS // (int(k) * BF12_TILE_N))
    return min(int(n), target_tiles * BF12_TILE_N)


_MAX_INT32 = (1 << 31) - 1


def _normalize_exp_lut(exp_lut: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
    if isinstance(exp_lut, torch.Tensor):
        if exp_lut.ndim != 1 or exp_lut.numel() != BF12_LUT_SIZE:
            raise ValueError(
                f"exp_lut tensor must have shape ({BF12_LUT_SIZE},), got {tuple(exp_lut.shape)}"
            )
        values = tuple(int(v) for v in exp_lut.detach().cpu().tolist())
    else:
        values = tuple(int(v) for v in exp_lut)
    if len(values) != BF12_LUT_SIZE:
        raise ValueError(f"exp_lut must have length {BF12_LUT_SIZE}, got {len(values)}")
    for idx, entry in enumerate(values):
        if not 0 <= entry <= 255:
            raise ValueError(f"exp_lut[{idx}] must be in [0, 255], got {entry}")
    if values[BF12_OUTLIER_CODE] != 0:
        raise ValueError(
            f"exp_lut[{BF12_OUTLIER_CODE}] must be 0 for zero/outlier slot decoding, "
            f"got {values[BF12_OUTLIER_CODE]}"
        )
    return values


def pack_exp_lut_u32(
    exp_lut: Sequence[int] | torch.Tensor,
) -> tuple[int, int, int, int]:
    """Pack a 16-byte exponent lookup table into four little-endian uint32 words."""
    values = _normalize_exp_lut(exp_lut)
    return (
        values[0] | (values[1] << 8) | (values[2] << 16) | (values[3] << 24),
        values[4] | (values[5] << 8) | (values[6] << 16) | (values[7] << 24),
        values[8] | (values[9] << 8) | (values[10] << 16) | (values[11] << 24),
        values[12] | (values[13] << 8) | (values[14] << 16) | (values[15] << 24),
    )


def validate_weight_geometry(out_features: int, in_features: int) -> tuple[int, int]:
    """Validate `(N, K)` constraints for BF12 + CSR storage and kernel execution."""
    n = int(out_features)
    k = int(in_features)
    if n <= 0 or n % BF12_TILE_N != 0:
        raise ValueError(
            f"out_features (N) must be positive and divisible by {BF12_TILE_N}, got {n}"
        )
    if k <= 0 or k % BF12_CHUNK_K != 0 or k > BF12_MAX_K:
        raise ValueError(
            f"in_features (K) must be positive, divisible by {BF12_CHUNK_K}, "
            f"and <= {BF12_MAX_K}, got {k}"
        )
    return n, k


@dataclass(frozen=True)
class BF12CSRWeight:
    """Lossless packed BF12 dense + CSR outlier representation of a BF16 weight.

    Layout of ``packed_dense`` (``uint8 [N // 16, K // 128, 3072]``) per
    ``16 x 128`` tile, arranged for three 256-bit ``ld.global.nc`` warp loads:

    - bytes ``[0, 1024)``: ``sm_lo`` (rows ``0..7`` sign+mantissa, 8 groups x 4 quads x 32 B)
    - bytes ``[1024, 2048)``: ``sm_hi`` (rows ``8..15`` sign+mantissa, 8 groups x 4 quads x 32 B)
    - bytes ``[2048, 3072)``: ``exp_lh`` (packed 4-bit exponent codes, 8 groups x 4 quads x (16 B lo | 16 B hi))

    CSR outlier arrays store elements whose BF16 exponent is not in ``exp_lut[:15]``
    (excluding ``+0.0``, which decodes directly from ``code == 15, sm == 0``):

    - ``csr_row_ptr``: ``int32 [N + 1]`` row offsets
    - ``csr_col_val``: ``uint32 [nnz]`` packed as ``(bf16_bits << 16) | col_idx``
    """

    packed_dense: torch.Tensor
    csr_row_ptr: torch.Tensor
    csr_col_val: torch.Tensor
    exp_lut: tuple[int, ...]
    out_features: int
    in_features: int

    def __post_init__(self) -> None:
        n, k = validate_weight_geometry(self.out_features, self.in_features)
        lut = _normalize_exp_lut(self.exp_lut)
        object.__setattr__(self, "out_features", n)
        object.__setattr__(self, "in_features", k)
        object.__setattr__(self, "exp_lut", lut)

        if not isinstance(self.packed_dense, torch.Tensor):
            raise TypeError("packed_dense must be a torch.Tensor")
        if not isinstance(self.csr_row_ptr, torch.Tensor):
            raise TypeError("csr_row_ptr must be a torch.Tensor")
        if not isinstance(self.csr_col_val, torch.Tensor):
            raise TypeError("csr_col_val must be a torch.Tensor")

        expected_packed_shape = (n // BF12_TILE_N, k // BF12_CHUNK_K, BF12_CHUNK_BYTES)
        if self.packed_dense.dtype != torch.uint8:
            raise ValueError(
                f"packed_dense must have dtype uint8, got {self.packed_dense.dtype}"
            )
        if tuple(self.packed_dense.shape) != expected_packed_shape:
            raise ValueError(
                f"packed_dense shape must be {expected_packed_shape}, "
                f"got {tuple(self.packed_dense.shape)}"
            )
        if not self.packed_dense.is_contiguous():
            raise ValueError("packed_dense must be contiguous")

        if self.csr_row_ptr.dtype != torch.int32:
            raise ValueError(
                f"csr_row_ptr must have dtype int32, got {self.csr_row_ptr.dtype}"
            )
        if tuple(self.csr_row_ptr.shape) != (n + 1,):
            raise ValueError(
                f"csr_row_ptr shape must be {(n + 1,)}, got {tuple(self.csr_row_ptr.shape)}"
            )
        if not self.csr_row_ptr.is_contiguous():
            raise ValueError("csr_row_ptr must be contiguous")
        if self.csr_row_ptr.device != self.packed_dense.device:
            raise ValueError(
                "csr_row_ptr must reside on the same device as packed_dense"
            )

        if self.csr_col_val.dtype != torch.uint32:
            raise ValueError(
                f"csr_col_val must have dtype uint32, got {self.csr_col_val.dtype}"
            )
        if self.csr_col_val.ndim != 1:
            raise ValueError(
                f"csr_col_val must be 1-D, got shape {tuple(self.csr_col_val.shape)}"
            )
        if not self.csr_col_val.is_contiguous():
            raise ValueError("csr_col_val must be contiguous")
        if self.csr_col_val.device != self.packed_dense.device:
            raise ValueError(
                "csr_col_val must reside on the same device as packed_dense"
            )
        if self.csr_col_val.numel() > _MAX_INT32:
            raise ValueError(
                f"csr_col_val length exceeds int32 row_ptr capacity: {self.csr_col_val.numel()}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.packed_dense.device

    @property
    def nnz(self) -> int:
        return int(self.csr_col_val.numel())

    @property
    def total_bytes(self) -> int:
        return (
            int(self.packed_dense.numel())
            + int(self.csr_row_ptr.numel()) * 4
            + int(self.csr_col_val.numel()) * 4
        )

    @property
    def lut_u32(self) -> tuple[int, int, int, int]:
        return pack_exp_lut_u32(self.exp_lut)

    def tensors(self) -> dict[str, torch.Tensor]:
        """Return plain tensor storage dictionary for external serializers."""
        return {
            "packed_dense": self.packed_dense,
            "csr_row_ptr": self.csr_row_ptr,
            "csr_col_val": self.csr_col_val,
        }

    def metadata(self) -> dict[str, object]:
        """Return JSON-serializable weight metadata."""
        return {
            "exp_lut": list(self.exp_lut),
            "out_features": self.out_features,
            "in_features": self.in_features,
        }

    @classmethod
    def from_tensors(
        cls,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        *,
        exp_lut: Sequence[int] | torch.Tensor,
        out_features: int | None = None,
        in_features: int | None = None,
    ) -> "BF12CSRWeight":
        """Reconstruct a :class:`BF12CSRWeight` from raw tensors and exponent LUT."""
        if packed_dense.ndim != 3:
            raise ValueError(
                f"packed_dense must be 3-D, got shape {tuple(packed_dense.shape)}"
            )
        inferred_n = int(packed_dense.shape[0]) * BF12_TILE_N
        inferred_k = int(packed_dense.shape[1]) * BF12_CHUNK_K
        return cls(
            packed_dense=packed_dense,
            csr_row_ptr=csr_row_ptr,
            csr_col_val=csr_col_val,
            exp_lut=_normalize_exp_lut(exp_lut),
            out_features=inferred_n if out_features is None else int(out_features),
            in_features=inferred_k if in_features is None else int(in_features),
        )

    def to(self, device: torch.device | str) -> "BF12CSRWeight":
        """Return a copy with storage tensors placed on ``device``."""
        target = torch.device(device)
        return BF12CSRWeight(
            packed_dense=self.packed_dense.to(target),
            csr_row_ptr=self.csr_row_ptr.to(target),
            csr_col_val=self.csr_col_val.to(target),
            exp_lut=self.exp_lut,
            out_features=self.out_features,
            in_features=self.in_features,
        )


@torch.no_grad()
def pack_bf12_csr_weight(weight: torch.Tensor) -> BF12CSRWeight:
    """Losslessly pack a contiguous ``[N, K]`` BF16 weight into BF12 + CSR format.

    Streams in ``BF12_TILE_N``-aligned row chunks so peak temporary storage stays
    bounded regardless of matrix size on both CPU and CUDA. Preserves every
    16-bit BF16 pattern bit-for-bit on round-trip through
    :func:`unpack_bf12_csr_weight`, including ``+0.0``, ``-0.0``, subnormals,
    normals, infinities, and NaN payloads.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must have dtype bfloat16, got {weight.dtype}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D [N, K], got shape {tuple(weight.shape)}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")

    n, k = validate_weight_geometry(weight.shape[0], weight.shape[1])
    device = weight.device
    chunk_rows = _pack_chunk_rows(n, k)

    # Pass 1: accumulate exact exponent histogram over row chunks.
    # Code 15 with sm == 0 always decodes to +0.0 (exp_lut[15] == 0), so +0.0
    # never needs a LUT slot or a CSR entry. Non-+0.0 exponent-0 values
    # (-0.0 and subnormals) remain counted at exponent 0.
    counts = torch.zeros(256, dtype=torch.int64, device=device)
    pos_zero_count = torch.zeros((), dtype=torch.int64, device=device)
    for row_start in range(0, n, chunk_rows):
        row_end = min(row_start + chunk_rows, n)
        u16_chunk = weight[row_start:row_end].view(torch.uint16).to(torch.int32)
        pos_zero_count += (u16_chunk == 0).sum()
        u16_chunk.bitwise_right_shift_(7).bitwise_and_(0xFF)
        counts += torch.bincount(u16_chunk.reshape(-1), minlength=256)
        del u16_chunk

    counts[0] = counts[0] - pos_zero_count
    _, top_idx = torch.sort(counts, descending=True, stable=True)
    top15 = torch.sort(top_idx[:15]).values.to(torch.uint8)

    lut = torch.zeros(BF12_LUT_SIZE, dtype=torch.uint8, device=device)
    lut[:15] = top15
    lut[BF12_OUTLIER_CODE] = 0

    inv = torch.full((256,), BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    inv[top15.to(torch.int64)] = torch.arange(15, dtype=torch.uint8, device=device)

    # Pass 2: stream dense packing directly into pre-allocated packed_dense and
    # collect CSR outliers per chunk.
    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    packed_dense = torch.empty(
        (nt, kc, BF12_CHUNK_BYTES), dtype=torch.uint8, device=device
    )
    row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
    outlier_code = torch.tensor(BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    col_val_chunks: list[torch.Tensor] = []
    total_nnz = 0

    for row_start in range(0, n, chunk_rows):
        row_end = min(row_start + chunk_rows, n)
        chunk_n = row_end - row_start
        chunk_nt = chunk_n // BF12_TILE_N
        tile_start = row_start // BF12_TILE_N
        tile_end = row_end // BF12_TILE_N

        u16 = weight[row_start:row_end].view(torch.uint16).to(torch.int32)
        exps = (u16 >> 7) & 0xFF
        pos_zero = u16 == 0

        codes = inv[exps]
        del exps
        codes = torch.where(pos_zero, outlier_code, codes)
        is_outlier = (codes == BF12_OUTLIER_CODE) & (~pos_zero)
        del pos_zero

        sign = ((u16 >> 15) & 1).to(torch.uint8)
        mant = (u16 & 0x7F).to(torch.uint8)
        sm = torch.where(is_outlier, torch.zeros_like(mant), (sign << 7) | mant)
        del sign, mant

        sm_t = sm.view(chunk_nt, 2, 8, kc, 4, 32).permute(0, 3, 1, 2, 4, 5)
        packed_dense[tile_start:tile_end, :, :1024].view(chunk_nt, kc, 8, 4, 32).copy_(
            sm_t[:, :, 0]
        )
        packed_dense[tile_start:tile_end, :, 1024:2048].view(
            chunk_nt, kc, 8, 4, 32
        ).copy_(sm_t[:, :, 1])
        del sm, sm_t

        exp_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        del codes
        packed_dense[tile_start:tile_end, :, 2048:].view(
            chunk_nt, kc, 8, 4, 2, 16
        ).copy_(exp_packed.view(chunk_nt, 2, 8, kc, 4, 16).permute(0, 3, 2, 4, 1, 5))
        del exp_packed

        out_rows, out_cols = torch.nonzero(is_outlier, as_tuple=True)
        del is_outlier
        chunk_nnz = int(out_rows.numel())
        if chunk_nnz > 0:
            if total_nnz + chunk_nnz > _MAX_INT32:
                raise ValueError(
                    f"outlier count {total_nnz + chunk_nnz} exceeds int32 CSR row_ptr capacity"
                )
            out_vals = u16[out_rows, out_cols].to(torch.int64)
            col_val_chunks.append(
                ((out_vals << 16) | out_cols.to(torch.int64))
                .to(torch.uint32)
                .contiguous()
            )
            row_counts = torch.bincount(out_rows, minlength=chunk_n)
            row_ptr[row_start + 1 : row_end + 1] = (
                torch.cumsum(row_counts, dim=0) + total_nnz
            ).to(torch.int32)
            total_nnz += chunk_nnz
            del out_vals, row_counts
        elif total_nnz > 0:
            row_ptr[row_start + 1 : row_end + 1].fill_(total_nnz)
        del u16, out_rows, out_cols

    if not col_val_chunks:
        col_val = torch.empty((0,), dtype=torch.uint32, device=device)
    elif len(col_val_chunks) == 1:
        col_val = col_val_chunks[0]
    else:
        col_val = torch.cat(col_val_chunks, dim=0).contiguous()
    del col_val_chunks

    exp_lut = tuple(int(v) for v in lut.cpu().tolist())
    return BF12CSRWeight(
        packed_dense=packed_dense,
        csr_row_ptr=row_ptr,
        csr_col_val=col_val,
        exp_lut=exp_lut,
        out_features=n,
        in_features=k,
    )


@torch.no_grad()
def unpack_bf12_csr_weight(weight: BF12CSRWeight) -> torch.Tensor:
    """Reconstruct the bit-exact ``[N, K]`` BF16 weight matrix from ``weight``."""
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")

    n, k = weight.shape
    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    device = weight.device

    sm_lo = weight.packed_dense[:, :, :1024].reshape(nt, kc, 1, 8, 4, 32)
    sm_hi = weight.packed_dense[:, :, 1024:2048].reshape(nt, kc, 1, 8, 4, 32)
    sm = (
        torch.cat([sm_lo, sm_hi], dim=2)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(n, k)
    )

    exp_lh = (
        weight.packed_dense[:, :, 2048:]
        .reshape(nt, kc, 8, 4, 2, 16)
        .permute(0, 4, 2, 1, 3, 5)
        .contiguous()
        .reshape(n, k // 2)
    )

    codes = torch.empty((n, k), dtype=torch.uint8, device=device)
    codes[:, 0::2] = exp_lh & 0x0F
    codes[:, 1::2] = (exp_lh >> 4) & 0x0F

    lut_tensor = torch.tensor(weight.exp_lut, dtype=torch.uint8, device=device)
    exps = lut_tensor[codes.to(torch.int64)].to(torch.int32)
    sm_i = sm.to(torch.int32)
    u16 = (((sm_i & 0x80) << 8) | (exps << 7) | (sm_i & 0x7F)).to(torch.uint16)

    if weight.nnz > 0:
        row_counts = (weight.csr_row_ptr[1:] - weight.csr_row_ptr[:-1]).to(torch.int64)
        out_rows = torch.repeat_interleave(
            torch.arange(n, device=device, dtype=torch.int64), row_counts
        )
        cv = weight.csr_col_val.to(torch.int64)
        out_cols = cv & 0xFFFF
        out_vals = ((cv >> 16) & 0xFFFF).to(torch.uint16)
        u16.view(torch.int16)[out_rows, out_cols] = out_vals.view(torch.int16)

    return u16.view(torch.bfloat16)


__all__ = [
    "BF12CSRWeight",
    "BF12_CHUNK_BYTES",
    "BF12_CHUNK_K",
    "BF12_LUT_SIZE",
    "BF12_MAX_K",
    "BF12_MAX_STATIC_SMEM_BYTES",
    "BF12_MAX_WARPS_PER_CTA",
    "BF12_OUTLIER_CODE",
    "BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP",
    "BF12_SMEM_BYTES_PER_WARP_M_TILE",
    "BF12_TILE_N",
    "effective_schedule",
    "pack_bf12_csr_weight",
    "pack_exp_lut_u32",
    "schedule_smem_bytes",
    "stage1_reduction_groups",
    "unpack_bf12_csr_weight",
    "validate_weight_geometry",
]
