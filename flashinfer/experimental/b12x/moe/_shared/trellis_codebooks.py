"""Trellis codebook and bitrate registry shared by preparation, planning, and kernels.

A ``trellis_t256`` tile stores 256 tail-biting codes whose 16-bit decode
windows are interpreted by one codebook. Supported uniform bitrates are integer
``2, 3, 4, 5, 6`` bpw and ExLlamaV3 half-bit ``1.5, 2.5, 3.5`` bpw (``mul1``
only). Four checkpoint-declarable codebooks and one W4A8 release law are
defined:

- ``mcg``: multiplicative congruential decode (multiplier ``0xCBAC1FED``)
  with a lop3 mask/or into two added fp16 halves; defined for integer
  K2/K3/K4/K5/K6.
- ``mul1``: ExLlamaV3 ``cb == 2`` table-free decode (multiplier ``0x83DCD12D``,
  four-byte sum via ``dp4a`` biased by ``0x6400``, affine FP16 FMA with
  ``0x1eee`` and ``0xc931``); defined for integer K2/K3/K4/K5/K6 and half-bit
  K1.5/K2.5/K3.5.
- ``lut_e4m3``: integer permutation of each decode window followed by a
  fixed E4M3 value table; defined for K2/K3/K4.
- ``lut_fp16``: integer permutation followed by a piecewise-linear FP16 value
  law; defined for uniform K5/K6.
- ``procedural_npk``: table-free integer decode to E4M3, defined for
  K2/K3/K4/K5. The same state law as ``mcg`` (multiplier ``0xCBAC1FED``, lop3
  mask/or, two added fp16 halves) plus an alpha-2 compander, converted to
  E4M3 instead of widened to fp16.

``CODEBOOKS`` is the set a checkpoint may declare to the preparation path.
``procedural_npk`` is deliberately not in it: it is a W4A8 trellis-arm
selection (``MoEDynamicKernelBackend(trellis_codebook="procedural_npk")``),
not a payload the W4A16 preparation/execution path can decode, and letting a
checkpoint declare it there would route it to a decoder that does not
implement it.

This module is torch-free. Kernel modules embed the ids and canonical bitrates
as compile-time constants, so they participate in kernel cache keys.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import TypeAlias

TrellisBits: TypeAlias = int | float

TRELLIS256_INTEGER_BITS: tuple[int, ...] = (2, 3, 4, 5, 6)
TRELLIS256_HALF_BITS: tuple[float, ...] = (1.5, 2.5, 3.5)
TRELLIS256_BITS: tuple[int | float, ...] = (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)

MCG = "mcg"
MUL1 = "mul1"
LUT_E4M3 = "lut_e4m3"
LUT_FP16 = "lut_fp16"
PROCEDURAL_NPK = "procedural_npk"

CODEBOOKS: tuple[str, ...] = (MCG, MUL1, LUT_E4M3, LUT_FP16)

# The laws the W4A8 trellis arm decodes to E4M3 operands (the ``mcg``, ``mul1``,
# and ``lut_fp16`` decoders produce fp16/bf16 operands for the W4A16 family).
W4A8_ARM_CODEBOOKS: tuple[str, ...] = (LUT_E4M3, PROCEDURAL_NPK)

MCG_MULTIPLIER = 0xCBAC1FED
MUL1_MULTIPLIER = 0x83DCD12D
CODEBOOK_SENTINELS: dict[int, str] = {
    MCG_MULTIPLIER: MCG,
    MUL1_MULTIPLIER: MUL1,
}


def is_canonical_trellis_bits(
    bits: object, *, allowed: tuple[int | float, ...] = TRELLIS256_BITS
) -> bool:
    """Return True when ``bits`` has exact canonical type and value in ``allowed``.

    Integer bitrates must be ``int`` (rejecting ``bool`` and integer-valued
    floats such as ``3.0``); half-bit bitrates must be finite ``float``.
    """

    if type(bits) is int:
        return any(type(v) is int and v == bits for v in allowed)
    if type(bits) is float:
        return math.isfinite(bits) and any(
            type(v) is float and v == bits for v in allowed
        )
    return False


def normalize_trellis_bits(
    bits: object, *, allowed: tuple[int | float, ...] = TRELLIS256_BITS
) -> int | float:
    """Validate and canonicalize a trellis bitrate.

    Integer-valued inputs (such as ``3`` or ``3.0``) canonicalize to ``int`` so
    integer cache keys, hashes, and JSON remain identical to historical ``int``
    keys. Half-integer rates canonicalize to ``float`` (``1.5``, ``2.5``,
    ``3.5``). Booleans, non-numeric values, non-finite floats, and rates not
    in ``allowed`` raise ``ValueError``.
    """

    if isinstance(bits, bool):
        raise ValueError(
            f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
        )
    if isinstance(bits, numbers.Integral):
        canonical: int | float = int(bits)
    elif isinstance(bits, float):
        if not math.isfinite(bits):
            raise ValueError(
                f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
            )
        doubled = bits * 2.0
        if not doubled.is_integer():
            raise ValueError(
                f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
            )
        half = int(doubled)
        if bits != half / 2.0:
            raise ValueError(
                f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
            )
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    elif isinstance(bits, numbers.Rational):
        denom = int(bits.denominator)
        if denom not in (1, 2):
            raise ValueError(
                f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
            )
        half = int(bits.numerator) * (2 // denom)
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    else:
        raise ValueError(
            f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
        )
    if not is_canonical_trellis_bits(canonical, allowed=allowed):
        raise ValueError(
            f"unsupported trellis bitrate {bits!r}; expected one of {allowed}"
        )
    return canonical


def trellis_half_bits(bits: TrellisBits) -> int:
    """Return ``2 * bits`` as an exact integer (e.g. ``2.5 -> 5``, ``3 -> 6``)."""

    canonical = normalize_trellis_bits(bits)
    return canonical * 2 if isinstance(canonical, int) else int(canonical * 2)


def is_half_bit_trellis(bits: TrellisBits) -> bool:
    """Return True when ``bits`` is a half-integer bitrate (1.5, 2.5, or 3.5)."""

    return trellis_half_bits(bits) % 2 == 1


def trellis_tile_i16(bits: TrellisBits) -> int:
    """Number of int16 words per 256-code tile (``8 * half_bits``)."""

    return 8 * trellis_half_bits(bits)


def trellis_tile_u32(bits: TrellisBits) -> int:
    """Number of uint32 words per 256-code tile (``4 * half_bits``)."""

    return 4 * trellis_half_bits(bits)


def trellis_tile_bytes(bits: TrellisBits) -> int:
    """Number of bytes per 256-code tile (``16 * half_bits``)."""

    return 16 * trellis_half_bits(bits)


def trellis_unit_bytes(bits: TrellisBits) -> int:
    """Number of bytes per 32-code staged unit (``2 * half_bits``)."""

    return 2 * trellis_half_bits(bits)


def trellis_planner_weight_bits(bits: TrellisBits) -> int:
    """Conservative integer weight-bit width for W4A16 tile-config planning."""

    return max(4, (trellis_half_bits(bits) + 1) // 2)


def mixed_trellis_max_planner_bits(
    tier_bits: Sequence[TrellisBits] | None, *, default: int = 5
) -> int:
    """Conservative W4A16 tile-planner bit width across a mixed-Trellis tier tuple."""

    if tier_bits:
        return max(trellis_planner_weight_bits(b) for b in tier_bits)
    return int(default)


def mixed_trellis_max_route_block_size(
    tier_bits: Sequence[TrellisBits] | None, *, default: int = 48
) -> int:
    """Maximum packed route block size supported by mixed-Trellis shared memory."""

    if tier_bits is not None and len(tier_bits) == 4 and max(tier_bits) >= 5:
        return 32
    return int(default)


def encode_trellis_rate_nibble(bits: TrellisBits) -> int:
    """Encode a supported trellis bitrate into one 4-bit rate-table nibble.

    Integer bitrates 2..6 store their integer value (bit 3 clear). Half-bit
    rates 1.5, 2.5, 3.5 set bit 3 alongside ``half_bits`` (3, 5, 7 -> 0xB, 0xD,
    0xF), remaining disjoint from all integer and pair-kind nibbles.
    """

    canonical = normalize_trellis_bits(bits)
    if isinstance(canonical, int):
        return canonical
    return 0x8 | trellis_half_bits(canonical)


def decode_trellis_rate_nibble(nibble: int) -> int | float:
    """Decode one 4-bit rate-table nibble to its canonical bitrate."""

    if (
        isinstance(nibble, bool)
        or not isinstance(nibble, int)
        or not (0 <= nibble <= 0xF)
    ):
        raise ValueError(
            f"trellis rate nibble must be an integer in 0..15, got {nibble!r}"
        )
    if nibble & 0x8:
        half = nibble & 0x7
        if half in (3, 5, 7):
            return half / 2.0
        raise ValueError(f"unsupported trellis rate nibble {nibble:#x}")
    if nibble in TRELLIS256_INTEGER_BITS:
        return nibble
    raise ValueError(f"unsupported trellis rate nibble {nibble:#x}")


def trellis_uniform_rate_byte(bits: TrellisBits) -> int:
    """Encode one uniform trellis bitrate into its symmetric uint8 rate byte."""

    nibble = encode_trellis_rate_nibble(bits)
    return (nibble << 4) | nibble


def codebook_requires_lut(codebook: str) -> bool:
    """Return True when ``codebook`` reads an execution lookup table."""
    return str(codebook).strip().lower() in (LUT_E4M3, LUT_FP16)


def normalize_codebook(codebook: str | int) -> str:
    """Return the canonical codebook id for ``codebook``.

    Integers are checkpoint sentinels (the MCG or MUL1 multiplier); strings are
    matched case-insensitively against the canonical ids.
    """

    if isinstance(codebook, int):
        normalized = CODEBOOK_SENTINELS.get(int(codebook) & 0xFFFFFFFF)
        if normalized is None:
            raise ValueError(
                "unsupported trellis codebook sentinel "
                f"{int(codebook) & 0xFFFFFFFF:#010x}; expected MCG 0xcbac1fed "
                "or MUL1 0x83dcd12d"
            )
        return normalized
    text = str(codebook).strip().lower()
    if text in CODEBOOKS:
        return text
    raise ValueError(
        f"unsupported trellis codebook {codebook!r}; expected "
        "'mcg', 'mul1', 'lut_e4m3', or 'lut_fp16'"
    )


def normalize_w4a8_arm_codebook(codebook: str) -> str:
    """Return the canonical id of a W4A8 trellis-arm decode law.

    ``lut_e4m3`` (default) and ``procedural_npk`` are the laws that decode a
    t256 ring window to an E4M3 operand byte for the W4A8 MMA. The ``mcg`` and
    ``lut_fp16`` ids name the W4A16 widening decoders, whose output is
    fp16/bf16, so they are rejected here rather than silently selecting a
    different arithmetic.
    """

    text = str(codebook).strip().lower()
    if text in W4A8_ARM_CODEBOOKS:
        return text
    raise ValueError(
        f"unsupported trellis_codebook {codebook!r}; the W4A8 trellis arm "
        f"decodes {W4A8_ARM_CODEBOOKS[0]!r} or {W4A8_ARM_CODEBOOKS[1]!r}"
    )


def validate_codebook_bits(codebook: str, bits: TrellisBits) -> None:
    """Reject (codebook, bitrate) pairs the decoders do not define.

    Half-bit rates (1.5, 2.5, 3.5 bpw) are defined only for ``mul1``. Integer
    ``mcg`` and ``mul1`` decode K2..K6; the lookup-table and procedural-NPK
    codebooks are defined only on their construction ranges.
    """

    if codebook == LUT_E4M3:
        try:
            canonical = normalize_trellis_bits(bits)
        except ValueError as exc:
            raise ValueError(
                f"lut_e4m3 is defined only for K2/K3/K4, got {bits!r}"
            ) from exc
        if is_half_bit_trellis(canonical):
            raise ValueError(
                f"half-bit trellis rate {canonical} bpw is defined only for 'mul1', "
                f"got codebook {codebook!r}"
            )
        if canonical not in (2, 3, 4):
            raise ValueError("lut_e4m3 is defined only for K2/K3/K4")
        return
    if codebook == LUT_FP16:
        try:
            canonical = normalize_trellis_bits(bits)
        except ValueError as exc:
            raise ValueError(
                f"lut_fp16 is defined only for uniform K5/K6, got {bits!r}"
            ) from exc
        if is_half_bit_trellis(canonical):
            raise ValueError(
                f"half-bit trellis rate {canonical} bpw is defined only for 'mul1', "
                f"got codebook {codebook!r}"
            )
        if canonical not in (5, 6):
            raise ValueError("lut_fp16 is defined only for uniform K5/K6")
        return
    if codebook == PROCEDURAL_NPK:
        try:
            canonical = normalize_trellis_bits(bits)
        except ValueError as exc:
            raise ValueError(
                f"procedural_npk is defined only for K2/K3/K4/K5, got {bits!r}"
            ) from exc
        if is_half_bit_trellis(canonical):
            raise ValueError(
                f"half-bit trellis rate {canonical} bpw is defined only for 'mul1', "
                f"got codebook {codebook!r}"
            )
        if canonical not in (2, 3, 4, 5):
            raise ValueError("procedural_npk is defined only for K2/K3/K4/K5")
        return
    canonical = normalize_trellis_bits(bits)
    if is_half_bit_trellis(canonical) and codebook != MUL1:
        raise ValueError(
            f"half-bit trellis rate {canonical} bpw is defined only for 'mul1', "
            f"got codebook {codebook!r}"
        )
