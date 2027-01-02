"""t256 tail-biting ring window geometry shared by the W4A16 and W4A8 kernels.

One ``trellis_t256`` tile packs 256 codes into a ring of ``8*bits`` uint32
words (``256*bits`` bits total). Weight ``j`` of lane ``l`` occupies the
16-bit window ending at bit ``(8*l + j + 257) * bits``, taken modulo the
ring; consecutive weights overlap by ``16 - bits`` bits. The geometry
depends only on the lane id, the weight span, and the bitrate, so callers
hoist it out of their decode loops and feed the resulting word indices to a
64-bit funnel shift.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32


@dataclass(frozen=True)
class TrellisRateDescriptor:
    """A trellis rate as symbol bits and operands emitted per symbol."""

    symbol_bits: int
    operands_per_symbol: int

    def __post_init__(self) -> None:
        if (
            type(self.symbol_bits) is not int
            or type(self.operands_per_symbol) is not int
            or (self.symbol_bits, self.operands_per_symbol)
            not in ((2, 1), (3, 1), (4, 1), (5, 1), (5, 2))
        ):
            raise ValueError(
                "TrellisRateDescriptor supports only scalar K2..K5 or pair25 (5, 2); "
                f"got ({self.symbol_bits!r}, {self.operands_per_symbol!r})"
            )

    @classmethod
    def scalar(cls, bits: int) -> "TrellisRateDescriptor":
        from b12x.moe._shared.trellis_codebooks import normalize_trellis_bits

        try:
            canonical = int(normalize_trellis_bits(bits, allowed=(2, 3, 4, 5)))
        except ValueError as exc:
            raise ValueError(
                f"scalar trellis rate must be K2..K5; got {bits!r}"
            ) from exc
        return cls(canonical, 1)

    @classmethod
    def pair25(cls) -> "TrellisRateDescriptor":
        return cls(5, 2)

    @property
    def tile_u32(self) -> int:
        return 256 * self.symbol_bits // (32 * self.operands_per_symbol)


TRELLIS_RATE_P25 = TrellisRateDescriptor.pair25()


@cute.jit
def trellis256_lane_geom_bits(
    lane: Int32,
    weight_offset: cutlass.Constexpr[int],
    weight_count: cutlass.Constexpr[int],
    bits: cutlass.Constexpr[int],
):
    """Ring geometry for ``weight_count`` weights starting at ``weight_offset``.

    Returns ``(ia, ib, s2, span)``: the ring word indices of the first and
    last 32-bit words covering the lane's windows, the funnel shift that
    aligns the merged 64-bit read on the final window, and the word span
    ``i2 - i0`` before ring wrap-around.
    """

    from b12x.moe._shared.trellis_codebooks import (
        TRELLIS256_INTEGER_BITS,
        normalize_trellis_bits,
    )

    canonical_bits = int(normalize_trellis_bits(bits, allowed=(1,) + TRELLIS256_INTEGER_BITS))
    bits_i32 = Int32(canonical_bits)
    ring_u32 = Int32(8 * canonical_bits)
    t_offset = Int32(8) * lane + Int32(weight_offset)
    b1 = (t_offset + Int32(257)) * bits_i32
    b0 = b1 - Int32(16)
    b2 = b1 + Int32((int(weight_count) - 1) * canonical_bits)
    i0 = b0 >> Int32(5)
    i2 = (b2 - Int32(1)) >> Int32(5)
    ia = i0 - ring_u32 * (i0 >= ring_u32).to(Int32)
    ib = i2 - ring_u32 * (i2 >= ring_u32).to(Int32)
    s2 = (i2 + Int32(1)) * Int32(32) - b2
    return ia, ib, s2, i2 - i0


def _exact_trellis_int(value: object, *, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an exact integer, got {value!r}")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be an exact integer, got {value!r}")
        return int(value)
    if isinstance(value, numbers.Rational):
        if value.denominator != 1:
            raise ValueError(f"{name} must be an exact integer, got {value!r}")
        return int(value.numerator)
    raise ValueError(f"{name} must be an exact integer, got {value!r}")


@cute.jit
def trellis256_half_lane_geom_bits(
    lane: Int32,
    weight_offset: cutlass.Constexpr[int],
    half_bits: cutlass.Constexpr[int],
):
    """Ring geometry for four half-bit weights starting at ``weight_offset``.

    ExLlamaV3 half-bit ``trellis_t256`` tiles (``K = KA + 0.5`` with
    ``KA in {1, 2, 3}`` and ``half_bits = 2 * KA + 1 in {3, 5, 7}``) alternate
    ``KA`` bits on even code indices and ``KA + 1`` bits on odd code indices
    across a ring of ``4 * half_bits`` uint32 words (``128 * half_bits`` bits).
    Each four-weight group at ``weight_offset in (0, 4)`` spans ``18 + 3 * KA``
    bits (at most 27 bits), so two consecutive ring words always cover all four
    16-bit windows.

    Returns ``(ia, ib, s2)``: the wrapped ring word indices of the first and
    last 32-bit words covering the group, and the funnel shift aligning the
    merged 64-bit read on the final window (``w3`` or ``w7``).
    """

    wo = cutlass.const_expr(
        _exact_trellis_int(weight_offset, name="half-bit trellis weight_offset")
    )
    if cutlass.const_expr(wo not in (0, 4)):
        raise ValueError(
            f"half-bit trellis weight_offset must be 0 or 4; got {weight_offset!r}"
        )
    hb = cutlass.const_expr(
        _exact_trellis_int(half_bits, name="half-bit trellis half_bits")
    )
    if cutlass.const_expr(hb not in (3, 5, 7)):
        raise ValueError(
            f"half-bit trellis half_bits must be 3, 5, or 7; got {half_bits!r}"
        )
    ka = hb // 2
    gspan = 18 + 3 * ka
    ring_u32 = Int32(4 * hb)
    pair_end_offset = 2 if wo == 0 else 4
    e = (Int32(4) * lane + Int32(pair_end_offset + 128)) * Int32(hb)
    i0 = (e - Int32(gspan)) >> Int32(5)
    i2 = (e - Int32(1)) >> Int32(5)
    ia = i0 - ring_u32 * (i0 >= ring_u32).to(Int32)
    ib = i2 - ring_u32 * (i2 >= ring_u32).to(Int32)
    s2 = (i2 + Int32(1)) * Int32(32) - e
    return ia, ib, s2


@cute.jit
def trellis256_half_lane_geom_pair(
    lane: Int32,
    half_bits: cutlass.Constexpr[int],
):
    """Two-word ring geometry covering all eight weights for 1.5 or 2.5 bpw.

    At ``half_bits in {3, 5}`` (``1.5`` or ``2.5`` bpw), all eight 16-bit
    decode windows owned by one lane span 27 or 34 bits and never cross more
    than one 32-bit word boundary across all 32 lanes (including ring wrap).
    Returning ``(prev, last, s_late)`` lets the caller load two uint32 words
    instead of four and extract the late (``wo=4``) and early (``wo=0``)
    streams via shifts ``s_late`` and ``s_late + 2 * half_bits`` (at most 38,
    leaving at least ``gspan`` valid bits below bit 64).
    """

    hb = cutlass.const_expr(
        _exact_trellis_int(half_bits, name="half-bit trellis half_bits")
    )
    if cutlass.const_expr(hb not in (3, 5)):
        raise ValueError(
            f"two-word half-bit trellis pair geometry requires half_bits in (3, 5); got {half_bits!r}"
        )
    ring_u32 = Int32(4 * hb)
    e_late = (Int32(4) * lane + Int32(4 + 128)) * Int32(hb)
    i_last = (e_late - Int32(1)) >> Int32(5)
    last = i_last - ring_u32 * (i_last >= ring_u32).to(Int32)
    prev = last - Int32(1) + ring_u32 * (last == Int32(0)).to(Int32)
    s_late = (i_last + Int32(1)) * Int32(32) - e_late
    return prev, last, s_late


@cute.jit
def trellis128_pair_lane_geom(
    lane: Int32,
    pair_offset: cutlass.Constexpr[int],
    pair_count: cutlass.Constexpr[int],
):
    """Ring geometry for ``pair_count`` pairs starting at ``pair_offset``.

    A ``p25`` tile is a 640-bit ring of 20 uint32 words. Lane ``l`` owns
    symbols ``4*l + pair_offset .. + pair_count - 1``. Its four 16-bit windows
    span 31 bits, so the returned word indices and funnel shift always cover
    the complete span, including lanes whose span wraps the ring.
    """

    if cutlass.const_expr(int(pair_count) < 1):
        raise ValueError("a pair lane span needs at least one pair")
    ring_u32 = Int32(20)
    b1 = (Int32(4) * lane + Int32(pair_offset) + Int32(129)) * Int32(5)
    b0 = b1 - Int32(16)
    b2 = b1 + Int32((int(pair_count) - 1) * 5)
    i0 = b0 >> Int32(5)
    i2 = (b2 - Int32(1)) >> Int32(5)
    ia = i0 - ring_u32 * (i0 >= ring_u32).to(Int32)
    ib = i2 - ring_u32 * (i2 >= ring_u32).to(Int32)
    s2 = (i2 + Int32(1)) * Int32(32) - b2
    return ia, ib, s2
