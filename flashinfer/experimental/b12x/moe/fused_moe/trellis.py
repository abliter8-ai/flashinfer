"""Preparation of canonical ``b12x_trellis`` MoE checkpoint tensors."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedW4A16MoeWeights

from .._shared.trellis_codebooks import (
    decode_trellis_rate_nibble,
    is_half_bit_trellis,
    normalize_trellis_bits,
    trellis_half_bits,
    trellis_tile_i16,
    trellis_uniform_rate_byte,
)
from .config import (
    RateGranularity,
    ScaleGranularity,
    TrellisCodebook,
    TrellisConfig,
    TrellisScaleFactorsConfig,
)
from .weights import ScaleFactors, TrellisWeights
from .source import TrellisExtent, TrellisSource
from .trellis_layout import (
    TrellisStaging,
    append_intermediate_signs,
    assemble_uniform_slots,
)


_SLOT_CHANNELS = 32
_PROJECTIONS = 3
_TIERS = (3, 4, 5)


def resolve_mixed_trellis_tiers(
    codebook: str,
    tier_bits: tuple[int | float, ...] | None,
) -> tuple[int | float, ...]:
    """Return the concrete 3-tier or 4-tier bitrate tuple for mixed execution."""
    if tier_bits is None:
        return _TIERS
    normalized = tuple(sorted({normalize_trellis_bits(b) for b in tier_bits}))
    if len(normalized) == 2:
        candidates: tuple[int | float, ...] = (
            (3, 4, 5) if codebook == "mcg" else (2, 2.5, 3, 3.5, 4, 5, 6)
        )
        for candidate in candidates:
            if candidate not in normalized:
                normalized = tuple(sorted((*normalized, candidate)))
                break
    if len(normalized) not in (3, 4):
        raise ValueError(
            f"mixed Trellis execution requires 3 or 4 resolved tiers, got {normalized!r}"
        )
    return normalized


@dataclass(frozen=True)
class PreparedProjectionTrellisWeights:
    """Prepared 3-tier or 4-tier mixed-bitrate Trellis tiers and descriptor tables."""

    tiers: tuple[PreparedW4A16MoeWeights, ...]
    global_to_combined: torch.Tensor
    descriptor_map: torch.Tensor
    rotations: MixedTrellisRotations
    gate_counts: tuple[int, ...]
    up_counts: tuple[int, ...]
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor
    workspace: torch.Tensor
    hidden_size: int
    intermediate_size: int
    num_experts: int
    params_dtype: torch.dtype
    tier_bits: tuple[int | float, ...] = _TIERS
    source_format: str = "b12x_trellis"
    w13_layout: str = "trellis_t256_proj"
    weight_layout: str = "trellis_mixed3"
    scale_format: str = "e4m3_k32"
    trellis_codebook: str = "mcg"


def _coalesce_payloads(
    tensors: tuple[torch.Tensor, ...],
    *,
    allocate=None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Place differently shaped tier payloads in one canonical allocation."""

    if not tensors:
        raise ValueError("at least one tier payload is required")
    total = sum(int(tensor.numel()) for tensor in tensors)
    if allocate is None:
        combined = torch.cat(
            tuple(tensor.reshape(-1) for tensor in tensors)
        ).contiguous()
    else:
        combined = allocate((total,), dtype=tensors[0].dtype, device=tensors[0].device)
        cursor = 0
        for tensor in tensors:
            count = int(tensor.numel())
            combined.narrow(0, cursor, count).copy_(tensor.reshape(-1))
            cursor += count
    views: list[torch.Tensor] = []
    cursor = 0
    for tensor in tensors:
        count = int(tensor.numel())
        views.append(combined.narrow(0, cursor, count).view_as(tensor))
        cursor += count
    return combined, tuple(views)


def _require_cuda_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def _selected_scale_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    return _require_cuda_tensor(tensor, name=name, dtype=torch.float16, device=device)


def _validate_factor_presence(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    name: str,
) -> None:
    if declaration.gains is ScaleGranularity.NONE:
        if factors.gains is not None:
            raise ValueError(
                f"{name}.gains is declared 'none' but a tensor was supplied"
            )
    elif factors.gains is None:
        raise ValueError(f"{name}.gains requires a tensor")


def _expert_axis(granularity: ScaleGranularity) -> bool:
    return granularity is ScaleGranularity.PER_EXPERT


def _effective_input_scales(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    num_experts: int,
    hidden_size: int,
    device: torch.device,
    is_gated: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_factor_presence(factors, declaration, name="input_scales")
    vectors = _selected_scale_tensor(
        factors.vectors, name="input_scales.vectors", device=device
    )
    if not _expert_axis(declaration.vectors):
        if tuple(vectors.shape) in ((hidden_size,), (1, hidden_size)):
            vectors = vectors.reshape(1, 1, hidden_size)
        elif is_gated and tuple(vectors.shape) == (2, hidden_size):
            vectors = vectors.reshape(1, 2, hidden_size)
        else:
            raise ValueError(
                f"selected input scale vectors must be fp16 [H]{' or [2,H]' if is_gated else ''}"
            )
    else:
        if tuple(vectors.shape) in (
            (num_experts, hidden_size),
            (num_experts, 1, hidden_size),
        ):
            vectors = vectors.reshape(num_experts, 1, hidden_size)
        elif is_gated and tuple(vectors.shape) == (num_experts, 2, hidden_size):
            pass
        else:
            raise ValueError(
                f"per-expert input scale vectors must be fp16 [E,H]{' or [E,2,H]' if is_gated else ''}"
            )

    gains = factors.gains
    if gains is None:
        effective = vectors
    else:
        gains = _selected_scale_tensor(gains, name="input_scales.gains", device=device)
        gain_experts = num_experts if _expert_axis(declaration.gains) else 1
        if is_gated:
            allowed = (
                {(), (1,), (2,)}
                if gain_experts == 1
                else {(num_experts,), (num_experts, 2)}
            )
        else:
            allowed = {(), (1,)} if gain_experts == 1 else {(num_experts,)}
        if tuple(gains.shape) not in allowed:
            raise ValueError(
                f"selected input scale gains must have one of {sorted(allowed)}"
            )
        if gains.ndim == 0:
            gains = gains.reshape(1, 1)
        elif gains.ndim == 1:
            gains = gains.reshape(gain_experts, 1)
        effective = vectors * gains.unsqueeze(-1)

    if int(effective.shape[0]) not in (1, num_experts):
        effective = effective.expand(num_experts, -1, -1)
    if int(effective.shape[1]) == 1:
        shared = effective[:, 0].contiguous()
        return (shared, shared) if is_gated else (shared, None)
    return effective[:, 0].contiguous(), effective[:, 1].contiguous()


def _effective_intermediate_scales(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    num_experts: int,
    intermediate_size: int,
    device: torch.device,
    projections: int = 3,
) -> torch.Tensor:
    _validate_factor_presence(factors, declaration, name="intermediate_scales")
    vectors = _selected_scale_tensor(
        factors.vectors, name="intermediate_scales.vectors", device=device
    )
    if _expert_axis(declaration.vectors):
        expected = (num_experts, projections, intermediate_size)
        if tuple(vectors.shape) != expected:
            raise ValueError(
                f"per-expert intermediate scale vectors must be fp16 {expected}"
            )
    else:
        expected = (projections, intermediate_size)
        if tuple(vectors.shape) != expected:
            raise ValueError(
                f"selected intermediate scale vectors must be fp16 {expected}"
            )
        vectors = vectors.unsqueeze(0)

    gains = factors.gains
    if gains is not None:
        gains = _selected_scale_tensor(
            gains, name="intermediate_scales.gains", device=device
        )
        if _expert_axis(declaration.gains):
            if tuple(gains.shape) == (num_experts,):
                gains = gains.reshape(num_experts, 1)
            elif tuple(gains.shape) != (num_experts, projections):
                raise ValueError(
                    f"per-expert intermediate gains must be fp16 [E] or [E,{projections}]"
                )
        else:
            if gains.ndim == 0 or tuple(gains.shape) == (1,):
                gains = gains.reshape(1, 1)
            elif tuple(gains.shape) == (projections,):
                gains = gains.reshape(1, projections)
            else:
                raise ValueError(
                    f"selected intermediate gains must be fp16 [1] or [{projections}]"
                )
        vectors = vectors * gains.unsqueeze(-1)
    return vectors.expand(num_experts, -1, -1).contiguous()


def _effective_output_scales(
    factors: ScaleFactors,
    declaration: TrellisScaleFactorsConfig,
    *,
    num_experts: int,
    hidden_size: int,
    device: torch.device,
) -> torch.Tensor:
    _validate_factor_presence(factors, declaration, name="output_scales")
    vectors = _selected_scale_tensor(
        factors.vectors, name="output_scales.vectors", device=device
    )
    if _expert_axis(declaration.vectors):
        expected = (num_experts, hidden_size)
        if tuple(vectors.shape) != expected:
            raise ValueError(f"per-expert output scale vectors must be fp16 {expected}")
    else:
        expected = (hidden_size,)
        if tuple(vectors.shape) != expected:
            raise ValueError(f"selected output scale vectors must be fp16 {expected}")
        vectors = vectors.unsqueeze(0)

    gains = factors.gains
    if gains is not None:
        gains = _selected_scale_tensor(gains, name="output_scales.gains", device=device)
        if _expert_axis(declaration.gains):
            if tuple(gains.shape) != (num_experts,):
                raise ValueError("per-expert output gains must be fp16 [E]")
            gains = gains.reshape(num_experts, 1)
        else:
            if gains.numel() != 1:
                raise ValueError("selected output gains must contain one fp16 value")
            gains = gains.reshape(1, 1)
        vectors = vectors * gains
    return vectors.contiguous()


def _local_rate_matrix(
    config: TrellisConfig,
    rate: torch.Tensor,
    *,
    num_experts: int,
    device: torch.device,
    projections: int = _PROJECTIONS,
) -> torch.Tensor:
    _require_cuda_tensor(rate, name="rate", dtype=torch.uint8, device=device)
    if config.rate.group_size is not None:
        raise NotImplementedError(
            "grouped trellis rates are represented by the format but are not "
            "implemented by the fused MoE runtime"
        )
    granularity = config.rate.granularity
    if granularity in (RateGranularity.UNIFORM, RateGranularity.PER_LAYER):
        if rate.numel() != 1:
            raise ValueError("selected uniform/per-layer rate must contain one byte")
        return rate.reshape(1, 1).expand(num_experts, projections)
    if granularity is RateGranularity.PER_EXPERT:
        if tuple(rate.shape) != (num_experts,):
            raise ValueError(f"selected per-expert rate must be uint8[{num_experts}]")
        return rate.reshape(num_experts, 1).expand(-1, projections)
    expected = (num_experts, projections)
    if tuple(rate.shape) != expected:
        raise ValueError(f"selected per-expert-projection rate must be uint8{expected}")
    return rate


def _symmetric_bits(
    config: TrellisConfig,
    rates: torch.Tensor,
    *,
    uniform_bits: int | float | None = None,
    tier_bits: tuple[int | float, ...] | None = None,
) -> torch.Tensor:
    host = rates.detach().cpu().to(torch.int64)
    low = host & 0x0F
    high = host >> 4
    if not torch.equal(low, high):
        raise ValueError(
            "fused MoE trellis rates must encode symmetric K values (0xKK)"
        )
    if tier_bits is not None:
        allowed_tiers = tuple(normalize_trellis_bits(b) for b in tier_bits)
        decoded: list[float] = []
        for raw_nibble in low.reshape(-1).tolist():
            bit = decode_trellis_rate_nibble(int(raw_nibble))
            if bit not in allowed_tiers:
                observed = sorted(
                    {
                        decode_trellis_rate_nibble(int(v))
                        for v in low.reshape(-1).tolist()
                    }
                )
                raise ValueError(
                    f"{config.codebook.value} fused MoE rates must use "
                    f"K{allowed_tiers}; observed {observed}"
                )
            decoded.append(float(bit))
        return torch.tensor(decoded, dtype=torch.float64).reshape(low.shape)
    if uniform_bits is not None:
        canonical_uniform = normalize_trellis_bits(uniform_bits)
        if is_half_bit_trellis(canonical_uniform):
            if config.codebook is not TrellisCodebook.MUL1:
                raise ValueError(
                    f"half-bit fused MoE rate {canonical_uniform} requires mul1, "
                    f"got {config.codebook.value!r}"
                )
            expected_byte = trellis_uniform_rate_byte(canonical_uniform)
            if not torch.equal(host, torch.full_like(host, expected_byte)):
                observed = sorted(
                    {
                        decode_trellis_rate_nibble(int(v))
                        for v in low.reshape(-1).tolist()
                    }
                )
                raise ValueError(
                    f"{config.codebook.value} fused MoE rates must use "
                    f"K{(canonical_uniform,)}; observed {observed}"
                )
            return torch.full(low.shape, canonical_uniform, dtype=torch.float64)
        allowed: tuple[int | float, ...] = (canonical_uniform,)
    elif config.codebook is TrellisCodebook.MCG:
        allowed = (3, 4, 5)
    elif config.codebook in (TrellisCodebook.LUT_E4M3, TrellisCodebook.MUL1):
        allowed = (3,)
    elif config.codebook is TrellisCodebook.PROCEDURAL_NPK:
        allowed = (2, 3, 4)
    else:
        raise NotImplementedError(
            "lut_fp16 is represented by the v2 format but is not implemented "
            "by the config-only fused MoE planner"
        )
    if any(int(value) not in allowed for value in low.reshape(-1).tolist()):
        raise ValueError(
            f"{config.codebook.value} fused MoE rates must use K{allowed}; "
            f"observed {sorted(set(low.reshape(-1).tolist()))}"
        )
    return low


def _matrix_section_bytes(hidden_size: int, bits: int | float) -> int:
    return (hidden_size // 16) * 32 * trellis_half_bits(bits)


def _bundle_offsets(bits: torch.Tensor, hidden_size: int) -> list[list[int]]:
    offsets: list[list[int]] = []
    cursor = 0
    num_projections = int(bits.shape[1])
    for expert in range(int(bits.shape[0])):
        expert_offsets = []
        for projection in range(num_projections):
            expert_offsets.append(cursor)
            cursor += _matrix_section_bytes(
                hidden_size, normalize_trellis_bits(bits[expert, projection].item())
            )
        offsets.append(expert_offsets)
    return offsets


def _projection_native(
    codes: torch.Tensor,
    *,
    experts: list[int],
    projection: int,
    bits: int | float,
    offsets: list[list[int]],
    hidden_size: int,
    fc1: bool,
    device: torch.device | None = None,
) -> torch.Tensor:
    target_device = codes.device if device is None else device
    slots = int(codes.shape[0])
    hidden_tiles = hidden_size // 16
    tile_i16 = trellis_tile_i16(bits)
    section = _matrix_section_bytes(hidden_size, bits)
    if not experts:
        if fc1:
            return torch.zeros(
                (1, hidden_tiles, 2 * slots, tile_i16),
                dtype=torch.int16,
                device=target_device,
            )
        return torch.zeros(
            (1, 2 * slots, hidden_tiles, tile_i16),
            dtype=torch.int16,
            device=target_device,
        )
    sections = torch.stack(
        tuple(
            codes[
                :, offsets[expert][projection] : offsets[expert][projection] + section
            ]
            for expert in experts
        ),
        dim=1,
    )
    words = (
        sections.contiguous()
        .view(torch.int16)
        .reshape(slots, len(experts), 2, hidden_tiles, tile_i16)
    )
    if fc1:
        permuted = words.permute(1, 3, 0, 2, 4).reshape(
            len(experts), hidden_tiles, 2 * slots, tile_i16
        )
    else:
        permuted = words.permute(1, 0, 2, 3, 4).reshape(
            len(experts), 2 * slots, hidden_tiles, tile_i16
        )
    return permuted.contiguous().to(device=target_device)


def _intermediate_hadamard_rows(
    values: torch.Tensor,
    sign_patterns: torch.Tensor,
    *,
    intermediate_size: int,
    device: torch.device,
) -> torch.Tensor:
    return append_intermediate_signs(
        values.to(device=device),
        sign_patterns,
        extent=TrellisExtent(
            global_intermediate_size=intermediate_size,
            first_slot=0,
            slot_count=intermediate_size // 32,
        ),
    )


def _uniform_prepared(
    config: TrellisConfig,
    weights: TrellisWeights,
    bits: torch.Tensor,
    *,
    activation: str,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor | None,
    intermediate: torch.Tensor,
    down_svh: torch.Tensor,
    extent: TrellisExtent | None = None,
    staging: TrellisStaging = TrellisStaging(),
    tile_config: tuple[int, int, int, int] = (64, 256, 64, 256),
    dummy_scale: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    allocate=None,
) -> PreparedW4A16MoeWeights:
    unique = sorted(set(bits.reshape(-1).tolist()))
    if len(unique) != 1:
        raise ValueError("uniform trellis preparation requires one K value")
    bit = normalize_trellis_bits(unique[0])
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

    if allocate is not None:
        shared_suh = up_suh is not None and up_suh.data_ptr() == gate_suh.data_ptr()
        gate_suh = allocate(
            gate_suh.shape, dtype=gate_suh.dtype, device=gate_suh.device
        ).copy_(gate_suh)
        if up_suh is not None:
            up_suh = (
                gate_suh
                if shared_suh
                else allocate(
                    up_suh.shape, dtype=up_suh.dtype, device=up_suh.device
                ).copy_(up_suh)
            )
        down_svh = allocate(
            down_svh.shape, dtype=down_svh.dtype, device=down_svh.device
        ).copy_(down_svh)
    from b12x.moe._shared.kernels.w4a16.host import validate_activation

    is_gated = validate_activation(activation)
    w13, down = assemble_uniform_slots(
        weights.codes,
        num_experts=num_experts,
        hidden_size=hidden_size,
        bits=bit,
        device=gate_suh.device,
        staging=staging,
        allocate=allocate,
        projections=3 if is_gated else 2,
    )
    inter_flat = intermediate.reshape(num_experts, -1)
    if config.transform.expert.kind == "none" and allocate is not None:
        inter_flat = allocate(
            inter_flat.shape, dtype=inter_flat.dtype, device=inter_flat.device
        ).copy_(inter_flat)
    prepared = prepare_trellis256_moe_weights(
        w13=w13,
        w2=down,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        activation=activation,
        fc1_tile_n=tile_config[1],
        fc2_tile_n=tile_config[3],
        params_dtype=params_dtype,
        w13_layout="trellis_t256_proj" if is_gated else "packed",
        trellis_bits=bit,
        codebook=config.codebook.value,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=inter_flat,
        down_svh=down_svh,
        tile_config=tile_config,
        dummy_scale=dummy_scale,
        workspace=workspace,
        allocate=allocate,
    )
    if config.transform.expert.kind == "none":
        if weights.expert_sign_patterns is not None:
            raise ValueError(
                "expert_sign_patterns is invalid when expert transform is 'none'"
            )
        return prepared
    if config.codebook is TrellisCodebook.MUL1:
        raise ValueError(
            "MUL1 trellis weights do not support intermediate_hadamard expert transforms"
        )
    sign_patterns = weights.expert_sign_patterns
    if sign_patterns is None:
        raise ValueError(
            "intermediate_hadamard preparation requires expert_sign_patterns"
        )
    _require_cuda_tensor(
        sign_patterns,
        name="expert_sign_patterns",
        dtype=torch.uint8,
        device=gate_suh.device,
    )
    if tuple(sign_patterns.shape) != (num_experts,):
        raise ValueError(f"expert_sign_patterns must be uint8[{num_experts}]")
    if extent is None and torch.count_nonzero(sign_patterns).item():
        raise NotImplementedError(
            "rank-local intermediate_hadamard preparation currently requires "
            "all-zero expert_sign_patterns"
        )
    assert prepared.trellis is not None
    resolved_extent = extent or TrellisExtent(
        global_intermediate_size=intermediate_size,
        first_slot=0,
        slot_count=intermediate_size // 32,
    )
    from b12x.moe._shared.kernels.exl3_roofline_launch import exl3_roofline_enabled
    from .trellis_layout import intermediate_hadamard_sign_table

    if (
        exl3_roofline_enabled()
        and gate_suh.device.type == "cuda"
        and torch.cuda.get_device_capability(gate_suh.device)[0] == 12
        and config.codebook is TrellisCodebook.LUT_E4M3
        and bit == 2
        and activation == "situ"
        and hidden_size % 512 == 0
        and intermediate_size % 128 == 0
        and gate_suh.numel() == hidden_size
        and up_suh.data_ptr() == gate_suh.data_ptr()
        and down_svh.numel() == hidden_size
    ):
        patterns_cpu = sign_patterns.detach().cpu()
        if bool(torch.any(patterns_cpu > 7)):
            raise ValueError("expert_sign_patterns values must be in 0..7")
        gu_abs = intermediate[:, :2, :].abs()
        gu_const = bool(torch.equal(gu_abs, gu_abs[:, :, :1].expand_as(gu_abs)))
        if gu_const:
            # Bit-exact compact layout: [E, I + I//8 + 8] fp16
            #   [0 .. I-1]          : exact FP16 down rotations
            #   [I .. I + I//8 - 1] : packed uint16 sign bits for gate (I//16) + up (I//16)
            #   [I + I//8 + 0..1]   : exact FP16 positive magnitudes for gate, up
            packed_cols = intermediate_size + intermediate_size // 8 + 8
            alloc = torch.empty if allocate is None else allocate
            rot_scales = alloc(
                (num_experts, packed_cols),
                dtype=torch.float16,
                device=gate_suh.device,
            )
            rot_scales[:, :intermediate_size].copy_(intermediate[:, 2, :])
            bit_shifts = torch.arange(16, dtype=torch.int32, device=gate_suh.device)
            neg = (
                (intermediate[:, :2, :].view(torch.uint16).to(torch.int32) >> 15) & 1
            ).view(num_experts, 2 * (intermediate_size // 16), 16)
            sign_words = (
                (neg << bit_shifts).sum(dim=-1, dtype=torch.int32).to(torch.uint16)
            )
            rot_scales[
                :, intermediate_size : intermediate_size + intermediate_size // 8
            ].view(torch.uint16).copy_(sign_words)
            rot_scales[:, intermediate_size + intermediate_size // 8].copy_(
                intermediate[:, 0, 0].abs()
            )
            rot_scales[:, intermediate_size + intermediate_size // 8 + 1].copy_(
                intermediate[:, 1, 0].abs()
            )
            rot_scales[:, intermediate_size + intermediate_size // 8 + 2 :].zero_()
        else:
            rot_scales = intermediate.reshape(num_experts, -1)
            if allocate is not None:
                rot_scales = allocate(
                    rot_scales.shape, dtype=rot_scales.dtype, device=rot_scales.device
                ).copy_(rot_scales)
            else:
                rot_scales = rot_scales.contiguous()
        if allocate is not None:
            patterns_store = allocate(
                sign_patterns.shape, dtype=torch.uint8, device=gate_suh.device
            ).copy_(sign_patterns)
        else:
            patterns_store = sign_patterns.contiguous()
        sign_table = intermediate_hadamard_sign_table(
            extent=resolved_extent,
            device=gate_suh.device,
            allocate=allocate,
        )
        return replace(
            prepared,
            trellis=replace(
                prepared.trellis,
                intermediate_hadamard=True,
                intermediate_rotations=rot_scales,
                intermediate_sign_table=sign_table,
                intermediate_sign_patterns=patterns_store,
            ),
        )
    return replace(
        prepared,
        trellis=replace(
            prepared.trellis,
            intermediate_hadamard=True,
            intermediate_rotations=append_intermediate_signs(
                intermediate.reshape(num_experts, -1),
                sign_patterns,
                extent=resolved_extent,
                allocate=allocate,
            ),
        ),
    )


def _projection_prepared(
    config: TrellisConfig,
    weights: TrellisWeights,
    bits: torch.Tensor,
    *,
    activation: str = "silu",
    tier_bits: tuple[int | float, ...] | None = None,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor | None,
    intermediate: torch.Tensor,
    down_svh: torch.Tensor,
    device: torch.device | None = None,
    allocate=None,
) -> PreparedProjectionTrellisWeights:
    from b12x.moe._shared.kernels.w4a16.host import validate_activation
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        MixedTrellisRotations,
        build_projection_tiered_maps,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import (
        _finalize_prepared_trellis_weights,
    )

    if config.codebook not in (TrellisCodebook.MCG, TrellisCodebook.MUL1):
        raise ValueError(
            "projection-tiered trellis execution requires codebook 'mcg' or 'mul1'"
        )
    if tier_bits is None and config.codebook is not TrellisCodebook.MCG:
        raise ValueError(
            "projection-tiered trellis execution without tier_bits requires codebook 'mcg'"
        )
    if config.transform.expert.kind != "none":
        raise ValueError("projection-tiered trellis execution has no expert transform")
    if weights.expert_sign_patterns is not None:
        raise ValueError("expert_sign_patterns is invalid without an expert transform")

    target_device = gate_suh.device if device is None else device
    is_gated = validate_activation(activation)
    projections = 3 if is_gated else 2
    resolved_tiers = resolve_mixed_trellis_tiers(config.codebook.value, tier_bits)
    n_tiers = len(resolved_tiers)
    codebook_name = config.codebook.value

    def persist(tensor: torch.Tensor) -> torch.Tensor:
        if allocate is None:
            return tensor.contiguous()
        out = allocate(tensor.shape, dtype=tensor.dtype, device=target_device)
        out.copy_(tensor)
        return out

    offsets = _bundle_offsets(bits, hidden_size)
    memberships = tuple(
        tuple(
            [
                expert
                for expert in range(num_experts)
                if normalize_trellis_bits(bits[expert, projection].item()) == bit
            ]
            for projection in range(projections)
        )
        for bit in resolved_tiers
    )
    broadcast_input = int(gate_suh.shape[0]) == 1
    broadcast_output = int(down_svh.shape[0]) == 1
    rot_inter = persist(
        torch.cat((intermediate,) * n_tiers, dim=0).reshape(n_tiers * num_experts, -1)
    )
    rot_gate_suh = persist(
        gate_suh if broadcast_input else torch.cat((gate_suh,) * n_tiers, dim=0)
    )
    if up_suh is None:
        rot_up_suh = None
    elif is_gated and up_suh.data_ptr() == gate_suh.data_ptr():
        rot_up_suh = rot_gate_suh
    else:
        rot_up_suh = persist(
            up_suh if broadcast_input else torch.cat((up_suh,) * n_tiers, dim=0)
        )
    rot_down_svh = persist(
        down_svh if broadcast_output else torch.cat((down_svh,) * n_tiers, dim=0)
    )
    tier_gate_suh = rot_gate_suh if broadcast_input else rot_gate_suh[:num_experts]
    tier_up_suh = (
        None
        if rot_up_suh is None
        else (rot_up_suh if broadcast_input else rot_up_suh[:num_experts])
    )
    tier_inter = rot_inter[:num_experts]
    tier_down_svh = rot_down_svh if broadcast_output else rot_down_svh[:num_experts]

    alloc = torch.empty if allocate is None else allocate
    dummy_scale = alloc((4,), dtype=torch.uint8, device=target_device)
    dummy_scale.zero_()
    shared_workspace: torch.Tensor | None = None
    tiers: list[PreparedW4A16MoeWeights] = []
    for tier_index, bit in enumerate(resolved_tiers):
        if is_gated:
            gate_ids, up_ids, down_ids = memberships[tier_index]
        else:
            gate_ids, down_ids = memberships[tier_index]
            up_ids = []
        gate = _projection_native(
            weights.codes,
            experts=gate_ids,
            projection=0,
            bits=bit,
            offsets=offsets,
            hidden_size=hidden_size,
            fc1=True,
            device=target_device,
        )
        if is_gated:
            up = _projection_native(
                weights.codes,
                experts=up_ids,
                projection=1,
                bits=bit,
                offsets=offsets,
                hidden_size=hidden_size,
                fc1=True,
                device=target_device,
            )
            down = _projection_native(
                weights.codes,
                experts=down_ids,
                projection=2,
                bits=bit,
                offsets=offsets,
                hidden_size=hidden_size,
                fc1=False,
                device=target_device,
            )
            if gate_ids or up_ids:
                w13 = torch.cat(
                    tuple(
                        value for value, ids in ((gate, gate_ids), (up, up_ids)) if ids
                    )
                ).contiguous()
            else:
                w13 = gate
        else:
            down = _projection_native(
                weights.codes,
                experts=down_ids,
                projection=1,
                bits=bit,
                offsets=offsets,
                hidden_size=hidden_size,
                fc1=False,
                device=target_device,
            )
            w13 = gate.contiguous()
        prepared = _finalize_prepared_trellis_weights(
            context=f"{codebook_name.upper()} K{bit} projection-tier preparation",
            device=target_device,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            params_dtype=params_dtype,
            w13=w13,
            w2=down,
            gate_suh=tier_gate_suh,
            up_suh=tier_up_suh,
            intermediate_rotations=tier_inter,
            down_svh=tier_down_svh,
            rotation_columns=projections * intermediate_size,
            tile_config=(128, 128, 128, 128),
            required_fc1_tile_n=128,
            dummy_scale=dummy_scale,
            workspace=shared_workspace,
            codebook=codebook_name,
            trellis_bits=bit,
            fc1_pair_kind=None,
            fc2_pair_kind=None,
            fc1_pair_modes=None,
            fc2_pair_modes=None,
            allocate=None,
        )
        del gate, down, w13
        if is_gated:
            del up
        if shared_workspace is None:
            shared_workspace = prepared.workspace
        tiers.append(prepared)

    w2_counts = [
        max(len(memberships[idx][2] if is_gated else memberships[idx][1]), 1)
        for idx in range(n_tiers)
    ]
    w2_strides = [((count + 3) // 4) * 4 for count in w2_counts]
    combined_w2_global = alloc(
        (sum(w2_strides),), dtype=torch.float32, device=target_device
    )
    combined_w2_global.fill_(1.0)
    tier_w2_gs = []
    w2_offset = 0
    for count, stride in zip(w2_counts, w2_strides, strict=True):
        tier_w2_gs.append(combined_w2_global[w2_offset : w2_offset + count])
        w2_offset += stride
    shared_w13_global = alloc((num_experts,), dtype=torch.float32, device=target_device)
    shared_w13_global.fill_(1.0)
    combined_w13, tier_w13 = _coalesce_payloads(
        tuple(tier.w13 for tier in tiers), allocate=allocate
    )
    tiers = [replace(tier, w13=w13) for tier, w13 in zip(tiers, tier_w13, strict=True)]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    combined_w2, tier_w2 = _coalesce_payloads(
        tuple(tier.w2 for tier in tiers), allocate=allocate
    )
    rebound = [
        replace(
            tier,
            w13=w13,
            w2=w2,
            w13_global_scale=shared_w13_global,
            w2_global_scale=gs2,
        )
        for tier, w13, w2, gs2 in zip(tiers, tier_w13, tier_w2, tier_w2_gs, strict=True)
    ]
    tier_tuple = tuple(rebound)
    del tiers, rebound, tier_w13, tier_w2
    assert len(tier_tuple) in (3, 4)

    tier_ids = {bit: index for index, bit in enumerate(resolved_tiers)}
    gate_tiers = [
        tier_ids[normalize_trellis_bits(value.item())] for value in bits[:, 0]
    ]
    if is_gated:
        up_tiers: list[int] | None = [
            tier_ids[normalize_trellis_bits(value.item())] for value in bits[:, 1]
        ]
        down_tiers = [
            tier_ids[normalize_trellis_bits(value.item())] for value in bits[:, 2]
        ]
    else:
        up_tiers = None
        down_tiers = [
            tier_ids[normalize_trellis_bits(value.item())] for value in bits[:, 1]
        ]
    route, descriptor = build_projection_tiered_maps(
        gate_tiers,
        up_tiers,
        down_tiers,
        tier_slots=(num_experts,) * n_tiers,
        device=target_device,
    )
    mt_counts = descriptor._mt_projection_counts
    if allocate is not None:
        route = persist(route)
        descriptor = persist(descriptor)
        descriptor._mt_projection_counts = mt_counts
    rotations = MixedTrellisRotations(
        intermediate=rot_inter,
        gate_suh=rot_gate_suh,
        up_suh=rot_up_suh,
        down_svh=rot_down_svh,
    )
    gate_counts = tuple(len(tier[0]) for tier in memberships)
    up_counts = (
        tuple(len(tier[1]) for tier in memberships) if is_gated else (0,) * n_tiers
    )
    return PreparedProjectionTrellisWeights(
        tiers=tier_tuple,
        global_to_combined=route,
        descriptor_map=descriptor,
        rotations=rotations,
        gate_counts=gate_counts,
        up_counts=up_counts,
        w13=combined_w13,
        w2=combined_w2,
        w13_scale=dummy_scale,
        w2_scale=dummy_scale,
        w13_global_scale=shared_w13_global,
        w2_global_scale=combined_w2_global,
        workspace=tier_tuple[0].workspace,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        params_dtype=params_dtype,
        tier_bits=resolved_tiers,
        w13_layout="trellis_t256_proj" if is_gated else "packed",
        weight_layout="trellis_mixed4" if n_tiers == 4 else "trellis_mixed3",
        trellis_codebook=codebook_name,
    )


def prepare_trellis_weights(
    source: TrellisSource | TrellisConfig,
    weights: TrellisWeights,
    *,
    activation: str,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device | str | None = None,
    staging: TrellisStaging | None = None,
    tile_config: tuple[int, int, int, int] | None = None,
    dummy_scale: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    allocate=None,
) -> PreparedW4A16MoeWeights | PreparedProjectionTrellisWeights:
    """Prepare one rank-local canonical Trellis MoE layer."""

    if isinstance(source, TrellisConfig):
        source = TrellisSource(config=source)
    config = source.config
    codes = weights.codes
    if codes.dtype != torch.uint8:
        raise TypeError(f"codes must be torch.uint8, got {codes.dtype}")
    device = torch.device(device) if device is not None else codes.device
    if device.type != "cuda":
        raise ValueError("CPU trellis payloads require an explicit CUDA destination")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if codes.device.type != "cpu" and codes.device != device:
        raise ValueError(
            "trellis codes must reside on CPU or the destination CUDA device"
        )
    if codes.ndim != 2 or codes.stride(1) != 1:
        raise ValueError("codes must have contiguous uint8 logical rows")
    uniform = source.tier_bits is None and (
        source.uniform_bits is not None or config.codebook is not TrellisCodebook.MCG
    )
    if (
        not uniform
        and source.tier_bits is None
        and (codes.device != device or not codes.is_contiguous())
    ):
        raise ValueError(
            "projection-tiered MCG preparation requires contiguous CUDA codes"
        )
    if not uniform and not codes.is_contiguous():
        raise ValueError("tiered trellis preparation requires contiguous codes")
    if not uniform and staging is not None:
        raise ValueError("bounded host staging is supported only for uniform rates")
    staging = staging or TrellisStaging()
    if not isinstance(staging, TrellisStaging):
        raise TypeError("staging must be a TrellisStaging")
    if (
        source.extent is not None
        and source.extent.intermediate_size != intermediate_size
    ):
        raise ValueError(
            "trellis extent width differs from the local intermediate size"
        )
    if int(codes.shape[0]) * _SLOT_CHANNELS != intermediate_size:
        raise ValueError(
            "codes first dimension must equal intermediate_size/32: "
            f"got {int(codes.shape[0])} rows for I={intermediate_size}"
        )
    # `block_size` is a preparation-time gate only: it has no other use in this
    # module, and the W4A16 kernels take the hidden-axis rotation as an
    # already-applied A operand rather than rotating inside the GEMM.
    #
    # TrellisMX's outer block is 512 and its boundary is EXTERNAL: the caller's
    # boundary kernel applies bf16 -> fp16 -> H512 -> *gate_up_suh -> H128
    # before the GEMM (and H128 -> *down_svh after), so the GEMM must see an
    # identity projection. Accept that container, gated on the source format,
    # instead of accepting 512 as a generic scaled_hadamard block.
    external_boundary = bool(
        str(getattr(source, "source_format", "")).lower() == "trellismx"
        and config.transform.projection.kind == "scaled_hadamard"
        and int(config.transform.projection.block_size) == 512
    )
    if not external_boundary and (
        config.transform.projection.kind != "scaled_hadamard"
        or config.transform.projection.block_size != 128
    ):
        raise NotImplementedError(
            "fused MoE trellis preparation implements scaled_hadamard(128)"
        )

    from b12x.moe._shared.kernels.w4a16.host import validate_activation

    is_gated = validate_activation(activation)
    projections = 3 if is_gated else 2
    rate_tensor = (
        weights.rate.contiguous()
        if weights.rate.device.type == "cuda"
        else weights.rate.to(device=device).contiguous()
    )
    rates = _local_rate_matrix(
        config,
        rate_tensor,
        num_experts=num_experts,
        device=rate_tensor.device,
        projections=projections,
    )
    bits = _symmetric_bits(
        config,
        rates,
        uniform_bits=source.uniform_bits,
        tier_bits=source.tier_bits,
    )
    offsets = _bundle_offsets(bits, hidden_size)
    required_row_bytes = max(
        offset
        + _matrix_section_bytes(
            hidden_size, normalize_trellis_bits(bits[expert, projection].item())
        )
        for expert, expert_offsets in enumerate(offsets)
        for projection, offset in enumerate(expert_offsets)
    )
    if int(codes.shape[1]) != required_row_bytes:
        raise ValueError(
            f"codes row_stride={int(codes.shape[1])} does not match the "
            f"canonical projection payload ({required_row_bytes} bytes)"
        )

    def move_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        if tensor.device.type != "cpu" and tensor.device != device:
            raise ValueError(
                "trellis metadata must reside on CPU or the destination device"
            )
        return tensor.to(device=device)

    def move_scales(factors: ScaleFactors) -> ScaleFactors:
        return ScaleFactors(move_tensor(factors.vectors), move_tensor(factors.gains))

    weights = replace(
        weights,
        input_scales=move_scales(weights.input_scales),
        intermediate_scales=move_scales(weights.intermediate_scales),
        output_scales=move_scales(weights.output_scales),
        expert_sign_patterns=move_tensor(weights.expert_sign_patterns),
    )
    scale = config.scale
    gate_suh, up_suh = _effective_input_scales(
        weights.input_scales,
        scale.input_scales,
        num_experts=num_experts,
        hidden_size=hidden_size,
        device=device,
        is_gated=is_gated,
    )
    intermediate = _effective_intermediate_scales(
        weights.intermediate_scales,
        scale.intermediate_scales,
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        device=device,
        projections=projections,
    )
    down_svh = _effective_output_scales(
        weights.output_scales,
        scale.output_scales,
        num_experts=num_experts,
        hidden_size=hidden_size,
        device=device,
    )

    if uniform:
        return _uniform_prepared(
            config,
            weights,
            bits,
            activation=activation,
            params_dtype=params_dtype,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate=intermediate,
            down_svh=down_svh,
            extent=source.extent,
            staging=staging,
            tile_config=tile_config
            or (
                (64, 256, 64, 256)
                if intermediate_size % 256 == 0 and hidden_size % 256 == 0
                else (64, 128, 64, 128)
            ),
            dummy_scale=dummy_scale,
            workspace=workspace,
            allocate=allocate,
        )
    return _projection_prepared(
        config,
        weights,
        bits,
        activation=activation,
        tier_bits=source.tier_bits,
        params_dtype=params_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate=intermediate,
        down_svh=down_svh,
        device=device,
        allocate=allocate,
    )


__all__ = ["PreparedProjectionTrellisWeights", "prepare_trellis_weights"]
