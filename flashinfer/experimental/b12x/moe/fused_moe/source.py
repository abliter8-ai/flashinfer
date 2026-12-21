"""Checkpoint-side fused-MoE weight representations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

from .._shared.trellis_codebooks import (
    TRELLIS256_BITS,
    is_canonical_trellis_bits,
    normalize_trellis_bits,
    validate_codebook_bits,
)
from .config import RateGranularity, TrellisConfig


class PackedSourceFormat(str, Enum):
    """Packed checkpoint encoding, including its scale-grid contract."""

    MXFP4_E8M0_K32 = "fp4_e8m0_k32"
    MODELOPT_NVFP4 = "modelopt_nvfp4"
    COMPRESSED_TENSORS_FP4 = "compressed_tensors"
    MXFP6_E8M0_K32 = "mxfp6_e2m3"
    MXFP8_E8M0_K32 = "mxfp8_e8m0_k32"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    NRV1 = "nrv1"
    NRV2 = "nrv2"


class W13Layout(str, Enum):
    """Logical order of the two gated FC1 projections."""

    W13 = "w13"
    W31 = "w31"


@dataclass(frozen=True, kw_only=True)
class PackedSource:
    """Source encoding and packing of one ordinary MoE checkpoint."""

    format: PackedSourceFormat
    w13_layout: W13Layout = W13Layout.W13
    nrv2_group_size: int | None = None
    nrv1_codebook: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "format", PackedSourceFormat(self.format))
        object.__setattr__(self, "w13_layout", W13Layout(self.w13_layout))
        if self.format is PackedSourceFormat.NRV2:
            group = 128 if self.nrv2_group_size is None else self.nrv2_group_size
            if type(group) is not int or group not in (16, 32, 64, 128):
                raise ValueError("NRV2 scale group must be 16, 32, 64, or 128")
            object.__setattr__(self, "nrv2_group_size", group)
            if self.nrv1_codebook is not None:
                raise ValueError("nrv1_codebook requires NRV1 weights")
        elif self.format is PackedSourceFormat.NRV1:
            group = 128 if self.nrv2_group_size is None else self.nrv2_group_size
            if type(group) is not int or group != 128:
                raise ValueError("NRV1 scale group must be 128")
            object.__setattr__(self, "nrv2_group_size", group)
            codebook = (
                "dual32"
                if self.nrv1_codebook is None
                else str(self.nrv1_codebook).lower()
            )
            if codebook != "dual32":
                raise ValueError(
                    f"NRV1 codebook must be 'dual32'; got {self.nrv1_codebook!r}"
                )
            object.__setattr__(self, "nrv1_codebook", codebook)
        else:
            if self.nrv2_group_size is not None:
                raise ValueError("nrv2_group_size requires NRV2 or NRV1 weights")
            if self.nrv1_codebook is not None:
                raise ValueError("nrv1_codebook requires NRV1 weights")


@dataclass(frozen=True, kw_only=True)
class TrellisExtent:
    """Contiguous 32-channel slots in the checkpoint-global intermediate axis.

    Sign sequences are generated at ``global_intermediate_size`` and sliced,
    never regenerated using a tensor-parallel rank's shorter local length.
    """

    global_intermediate_size: int
    first_slot: int
    slot_count: int

    def __post_init__(self) -> None:
        for name in ("global_intermediate_size", "first_slot", "slot_count"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"TrellisExtent.{name} must be an integer")
        if self.global_intermediate_size <= 0 or self.global_intermediate_size % 32:
            raise ValueError(
                "global_intermediate_size must be a positive multiple of 32"
            )
        if self.first_slot < 0 or self.slot_count <= 0:
            raise ValueError(
                "a trellis extent requires first_slot >= 0 and slot_count > 0"
            )
        if 32 * (self.first_slot + self.slot_count) > self.global_intermediate_size:
            raise ValueError("trellis extent exceeds the global intermediate axis")

    @property
    def intermediate_size(self) -> int:
        return 32 * self.slot_count


TRELLIS_SOURCE_FORMATS: tuple[str, ...] = ("b12x_trellis", "trellismx")


@dataclass(frozen=True, kw_only=True)
class TrellisSource:
    """Container-independent trellis encoding and optional global coordinates.

    ``uniform_bits`` declares the scalar rate before weights are transferred;
    preparation verifies it against the rate tensor. Omitting it retains the
    native config's K3 LUT or K3/K4/K5 projection-tiered MCG contract.

    ``source_format`` names the *container* the tensors come from. Both values
    describe the same v2 config contract; they select the prepared layout:
    ``b12x_trellis`` produces the W4A16 trellis-native bundle, ``trellismx``
    produces the W4A8 trellis bundle with real UE8M0 K32 weight scales.
    """

    config: TrellisConfig
    uniform_bits: int | float | None = None
    tier_bits: tuple[int | float, ...] | None = None
    extent: TrellisExtent | None = None
    source_format: str = "b12x_trellis"

    def __post_init__(self) -> None:
        if not isinstance(self.config, TrellisConfig):
            raise TypeError("TrellisSource.config must be a TrellisConfig")
        object.__setattr__(self, "source_format", str(self.source_format).lower())
        if self.source_format not in TRELLIS_SOURCE_FORMATS:
            raise ValueError(
                "TrellisSource.source_format must be one of "
                f"{list(TRELLIS_SOURCE_FORMATS)}; got {self.source_format!r}"
            )
        if self.source_format == "trellismx":
            # TrellisMX is a uniform-rate, explicit-K container with the
            # procedural NPK codebook; anything else is a different release.
            if self.config.codebook.value != "procedural_npk":
                raise ValueError(
                    "trellismx requires codebook 'procedural_npk'; got "
                    f"{self.config.codebook.value!r}"
                )
            if self.uniform_bits is None:
                raise ValueError("trellismx requires an explicit uniform_bits")
            if self.config.rate.granularity is not RateGranularity.UNIFORM:
                raise ValueError("trellismx requires uniform rate granularity")
        if self.uniform_bits is not None:
            if not is_canonical_trellis_bits(self.uniform_bits):
                raise ValueError(
                    f"uniform_bits must be one of {TRELLIS256_BITS}, "
                    f"got {self.uniform_bits!r}"
                )
            if self.config.rate.granularity is not RateGranularity.UNIFORM:
                raise ValueError("uniform_bits requires uniform rate granularity")
            validate_codebook_bits(self.config.codebook.value, self.uniform_bits)
            if self.config.codebook.value == "mcg" and self.uniform_bits < 3:
                raise ValueError("MCG trellis execution requires at least K3")
        if self.tier_bits is not None:
            if self.uniform_bits is not None:
                raise ValueError("tier_bits and uniform_bits are mutually exclusive")
            if not isinstance(self.tier_bits, (tuple, list)):
                raise TypeError(
                    "TrellisSource.tier_bits must be a tuple of canonical bitrates"
                )
            raw_tiers = tuple(self.tier_bits)
            if not 2 <= len(raw_tiers) <= 4:
                raise ValueError(
                    f"tier_bits must contain 2, 3, or 4 distinct bitrates; got {raw_tiers!r}"
                )
            norm_list: list[int | float] = []
            for bit in raw_tiers:
                if not is_canonical_trellis_bits(bit):
                    raise ValueError(
                        f"tier_bits entries must be in {TRELLIS256_BITS}, got {bit!r}"
                    )
                cb = normalize_trellis_bits(bit)
                validate_codebook_bits(self.config.codebook.value, cb)
                if self.config.codebook.value == "mcg" and cb < 3:
                    raise ValueError("MCG trellis execution requires at least K3")
                norm_list.append(cb)
            if len(set(norm_list)) != len(norm_list):
                raise ValueError(
                    f"tier_bits must not contain duplicates; got {raw_tiers!r}"
                )
            if self.config.rate.granularity not in (
                RateGranularity.PER_EXPERT,
                RateGranularity.PER_EXPERT_PROJECTION,
            ):
                raise ValueError(
                    "tier_bits requires per_expert or per_expert_projection rate granularity"
                )
            object.__setattr__(self, "tier_bits", tuple(sorted(norm_list)))
        if self.tier_bits is not None:
            if self.uniform_bits is not None:
                raise ValueError("tier_bits and uniform_bits are mutually exclusive")
            if not isinstance(self.tier_bits, (tuple, list)):
                raise TypeError(
                    "TrellisSource.tier_bits must be a tuple of canonical bitrates"
                )
            raw_tiers = tuple(self.tier_bits)
            if not 2 <= len(raw_tiers) <= 4:
                raise ValueError(
                    f"tier_bits must contain 2, 3, or 4 distinct bitrates; got {raw_tiers!r}"
                )
            norm_list: list[int | float] = []
            for bit in raw_tiers:
                if not is_canonical_trellis_bits(bit):
                    raise ValueError(
                        f"tier_bits entries must be in {TRELLIS256_BITS}, got {bit!r}"
                    )
                cb = normalize_trellis_bits(bit)
                validate_codebook_bits(self.config.codebook.value, cb)
                if self.config.codebook.value == "mcg" and cb < 3:
                    raise ValueError("MCG trellis execution requires at least K3")
                norm_list.append(cb)
            if len(set(norm_list)) != len(norm_list):
                raise ValueError(
                    f"tier_bits must not contain duplicates; got {raw_tiers!r}"
                )
            if self.config.rate.granularity not in (
                RateGranularity.PER_EXPERT,
                RateGranularity.PER_EXPERT_PROJECTION,
            ):
                raise ValueError(
                    "tier_bits requires per_expert or per_expert_projection rate granularity"
                )
            object.__setattr__(self, "tier_bits", tuple(sorted(norm_list)))
        if self.extent is not None and not isinstance(self.extent, TrellisExtent):
            raise TypeError("TrellisSource.extent must be a TrellisExtent or None")


WeightSource: TypeAlias = PackedSource | TrellisConfig | TrellisSource


__all__ = [
    "TRELLIS_SOURCE_FORMATS",
    "TrellisExtent",
    "TrellisSource",
    "PackedSource",
    "PackedSourceFormat",
    "W13Layout",
    "WeightSource",
]
