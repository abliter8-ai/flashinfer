"""CPU contracts, bit-exact ring geometry, and GPU parity tests for half-bit EXL3 MUL1."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from b12x._lib.intrinsics.trellis import (
    packed_decode_trellis_mul1_e4m3_to_e4m3x8,
    packed_dequant_mul1_to_bfloat2x4,
    packed_dequant_mul1_to_half2x4,
    packed_dequant_trellis_to_half2x4,
)
from b12x.gemm import trellis_linear
from b12x.gemm.trellis_linear._tuning import (
    TUNING as TRELLIS_LINEAR_TUNING,
    TrellisQuery,
)
from b12x.moe import fused_moe
from b12x.moe._shared.exl3_schema import (
    Exl3Manifest,
    bundle_bytes,
    matrix_slot_bytes,
    rate_code,
    rate_code_bits,
)
from b12x.moe._shared.kernels.w4a16.exl3 import (
    read_exl3_layer,
    read_exl3_manifest,
)
from b12x.moe._shared.kernels.w4a16.exl3_synth import (
    Exl3SynthConfig,
    write_exl3_checkpoint,
)
from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config
from b12x.moe._shared.kernels.w4a16.kernel import execution as w4a16_execution
from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    compile_mixed_trellis,
    compile_mixed_trellis3,
)
from b12x.moe._shared.kernels.w4a16.prepare import (
    prepare_trellis256_moe_weights,
)
from b12x.moe._shared.trellis_codebooks import (
    LUT_E4M3,
    LUT_FP16,
    MCG,
    MUL1,
    MUL1_MULTIPLIER,
    PROCEDURAL_NPK,
    TRELLIS256_BITS,
    TRELLIS256_HALF_BITS,
    TRELLIS256_INTEGER_BITS,
    decode_trellis_rate_nibble,
    encode_trellis_rate_nibble,
    is_canonical_trellis_bits,
    is_half_bit_trellis,
    normalize_trellis_bits,
    trellis_half_bits,
    trellis_planner_weight_bits,
    trellis_tile_bytes,
    trellis_tile_i16,
    trellis_tile_u32,
    trellis_uniform_rate_byte,
    trellis_unit_bytes,
    validate_codebook_bits,
)
from b12x.moe.checkpoints.exl3 import trellis_from_exl3
from b12x.moe.fused_moe import (
    ActivationMode,
    ActivationSpec,
    ExecutionCapacity,
    MoEGeometry,
    RoutingSpec,
    TrellisConfig,
    TrellisSource,
)
from b12x.moe.fused_moe._impl import (
    _PreparedW4A8TrellisWeights,
    _workspace_pool_key,
    plan_b12x_fp4_moe_weights,
)
from b12x.moe.fused_moe._tuning import TUNING as MOE_TUNING, MoeDecodeQuery
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.session import _coalesce_requests

_MUL1_MULT = np.uint64(0x83DCD12D)
_MUL1_K_INV = np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]
_MUL1_K_BIAS = np.array([0xC931], dtype=np.uint16).view(np.float16)[0]


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


requires_sm12x = pytest.mark.skipif(
    not _sm12x_available(), reason="requires an SM120/SM121 GPU"
)


def _mul1_trellis_config() -> TrellisConfig:
    return TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": MUL1,
            "rate": {"granularity": "uniform"},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )


def _decode_mul1_fp16_numpy(states: np.ndarray) -> np.ndarray:
    """Independent pure-NumPy ExLlamaV3 cb==2 MUL1 decode (exact FP16)."""
    product = ((states.astype(np.uint64) * _MUL1_MULT) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )
    byte_sum = (
        (product & np.uint32(0xFF))
        + ((product >> np.uint32(8)) & np.uint32(0xFF))
        + ((product >> np.uint32(16)) & np.uint32(0xFF))
        + ((product >> np.uint32(24)) & np.uint32(0xFF))
    )
    acc_fp16 = (byte_sum + np.uint32(0x6400)).astype(np.uint16).view(np.float16)
    exact = acc_fp16.astype(np.float64) * np.float64(_MUL1_K_INV) + np.float64(
        _MUL1_K_BIAS
    )
    return exact.astype(np.float16)


def _mul1_lut_fp16_torch(device: torch.device) -> torch.Tensor:
    states = np.arange(65536, dtype=np.uint32)
    decoded = _decode_mul1_fp16_numpy(states)
    return torch.from_numpy(decoded.copy()).to(device=device)


def _pack_exl3_half_bit_tile(codes_256: np.ndarray, bits: float) -> np.ndarray:
    """Pure-Python ExLlamaV3 frac.cu MSB-first half-bit ring packer (MASK=0xAAAA).

    Even indices ``2p`` consume ``KA = int(bits)`` bits; odd indices ``2p + 1``
    consume ``KA + 1`` bits. The resulting ``128 * (2*KA + 1)`` bits pack
    MSB-first into ``4 * (2*KA + 1)`` uint32 words viewed as ``int16``.
    """
    half_bits = trellis_half_bits(bits)
    assert half_bits in (3, 5, 7)
    ka = half_bits // 2
    assert len(codes_256) == 256
    bitstream: list[int] = []
    for idx, code in enumerate(codes_256.tolist()):
        width = ka if (idx & 1) == 0 else ka + 1
        assert 0 <= int(code) < (1 << width)
        for bit_pos in range(width - 1, -1, -1):
            bitstream.append((int(code) >> bit_pos) & 1)
    ring_bits = 128 * half_bits
    assert len(bitstream) == ring_bits
    ring_u32 = 4 * half_bits
    words = np.zeros(ring_u32, dtype=np.uint32)
    for w in range(ring_u32):
        val = 0
        for b in range(32):
            val = (val << 1) | bitstream[w * 32 + b]
        words[w] = np.uint32(val)
    return words.view(np.int16).copy()


def _extract_half_bit_windows_bitstream(
    tile_i16: np.ndarray, bits: float
) -> np.ndarray:
    """Direct cyclic bitstream reference extractor for ExLlamaV3 half-bit tiles."""
    half_bits = trellis_half_bits(bits)
    ka = half_bits // 2
    ring_u32 = 4 * half_bits
    ring_bits = 128 * half_bits
    words = tile_i16.view(np.uint32)
    assert words.shape == (ring_u32,)
    bitstream = np.empty(ring_bits, dtype=np.uint8)
    for w in range(ring_u32):
        val = int(words[w])
        for b in range(32):
            bitstream[w * 32 + b] = (val >> (31 - b)) & 1
    windows = np.empty(256, dtype=np.uint16)
    for idx in range(256):
        pair = idx >> 1
        end_bit = pair * half_bits + ka if (idx & 1) == 0 else (pair + 1) * half_bits
        win = 0
        for offset in range(-16, 0):
            win = (win << 1) | int(bitstream[(end_bit + offset) % ring_bits])
        windows[idx] = np.uint16(win)
    return windows


def _extract_half_bit_windows_lane_groups(
    tile_i16: np.ndarray, bits: float
) -> np.ndarray:
    """Lane-group funnel-shift model matching trellis256_half_lane_geom_bits."""
    half_bits = trellis_half_bits(bits)
    ka = half_bits // 2
    gspan = 18 + 3 * ka
    ring_u32 = 4 * half_bits
    words = tile_i16.view(np.uint32)
    windows = np.empty(256, dtype=np.uint16)
    shifts = (3 * ka + 2, 2 * ka + 1, ka + 1, 0)
    for lane in range(32):
        for group_idx, pair_end_offset in enumerate((2, 4)):
            e = (4 * lane + pair_end_offset + 128) * half_bits
            i0 = (e - gspan) >> 5
            i2 = (e - 1) >> 5
            ia = i0 - ring_u32 * int(i0 >= ring_u32)
            ib = i2 - ring_u32 * int(i2 >= ring_u32)
            s = (i2 + 1) * 32 - e
            assert s == ((-e) & 31)
            assert 0 <= i2 - i0 <= 1
            merged = (int(words[ia]) << 32) | int(words[ib])
            t = (merged >> s) & 0xFFFFFFFF
            base = lane * 8 + group_idx * 4
            for local_w, shift in enumerate(shifts):
                windows[base + local_w] = np.uint16((t >> shift) & 0xFFFF)
    return windows


def _reconstruct_mul1_matrix(
    trellis: torch.Tensor,
    *,
    bits: int | float,
    codebook_lut: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct ``[K, N]`` weight matrix from integer or half-bit native i16 tiles."""
    device = trellis.device
    k_tiles, n_tiles, tile_i16 = trellis.shape
    half_bits = trellis_half_bits(bits)
    assert tile_i16 == 8 * half_bits
    width = 4 * half_bits
    words = (
        trellis.view(torch.uint16).to(torch.int64).reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)

    idx = torch.arange(256, device=device, dtype=torch.int64)
    if is_half_bit_trellis(bits):
        ka = int(bits)
        pair = idx >> 1
        end_bit = (
            torch.where((idx & 1) == 0, pair * half_bits + ka, (pair + 1) * half_bits)
            + 128 * half_bits
        )
    else:
        end_bit = (idx + 257) * int(bits)
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit

    first = tile_u32[:, :, first_word]
    last = tile_u32[:, :, last_word]
    merged = (first << 32) | last
    states = (merged >> shift) & 0xFFFF
    vals = codebook_lut[states].to(compute_dtype)

    lanes = idx // 8
    j = idx % 8
    r = lanes % 4
    n_local = 2 * (lanes // 8) + ((lanes >> 2) & 1) + torch.where(j >= 4, 8, 0)
    k_offsets = torch.stack((2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9), dim=-1)
    k_local = k_offsets[torch.arange(256, device=device), j % 4]

    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=compute_dtype, device=device)
    blocks[:, :, k_local, n_local] = vals
    return blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()


def _hadamard_matrix(order: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < order:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / (order**0.5)).to(device=device, dtype=torch.float32)


def _apply_h128(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    return (x.reshape(-1, shape[-1] // 128, 128).float() @ h128).reshape(shape)


def _reference_full_rotation_mul1_moe(
    x: torch.Tensor,
    *,
    w13_proj: torch.Tensor,
    w2: torch.Tensor,
    bits: int | float,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    compute_dtype: torch.dtype,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Independent FP32 full-rotation SwiGLU MoE reference for integer or half-bit MUL1."""
    device = x.device
    m, hidden = x.shape
    intermediate = intermediate_rotations.shape[1] // 3
    h128 = _hadamard_matrix(128, device)
    lut = _mul1_lut_fp16_torch(device)

    gate_svh = intermediate_rotations[:, :intermediate]
    up_svh = intermediate_rotations[:, intermediate : 2 * intermediate]
    down_suh = intermediate_rotations[:, 2 * intermediate :]

    x_f32 = x.float()
    out = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    unique_experts = sorted({int(e) for e in topk_ids.reshape(-1).tolist()})
    w_gate_cache: dict[int, torch.Tensor] = {}
    w_up_cache: dict[int, torch.Tensor] = {}
    w_down_cache: dict[int, torch.Tensor] = {}
    for expert in unique_experts:
        w_gate_cache[expert] = _reconstruct_mul1_matrix(
            w13_proj[0, expert],
            bits=bits,
            codebook_lut=lut,
            compute_dtype=compute_dtype,
        ).float()
        w_up_cache[expert] = _reconstruct_mul1_matrix(
            w13_proj[1, expert],
            bits=bits,
            codebook_lut=lut,
            compute_dtype=compute_dtype,
        ).float()
        w_down_cache[expert] = _reconstruct_mul1_matrix(
            w2[expert], bits=bits, codebook_lut=lut, compute_dtype=compute_dtype
        ).float()

    for token in range(m):
        x_row = x_f32[token : token + 1]
        for slot in range(topk_ids.shape[1]):
            expert = int(topk_ids[token, slot].item())
            weight = float(topk_weights[token, slot].item())
            x_gate = _apply_h128(x_row * gate_suh[expert].float(), h128)
            x_up = _apply_h128(x_row * up_suh[expert].float(), h128)
            gate = (
                _apply_h128(x_gate @ w_gate_cache[expert], h128)
                * gate_svh[expert].float()
            )
            up = _apply_h128(x_up @ w_up_cache[expert], h128) * up_svh[expert].float()
            if swiglu_limit is not None:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
            inter = torch.nn.functional.silu(gate) * up
            inter_rot = _apply_h128(inter * down_suh[expert].float(), h128)
            down = (
                _apply_h128(inter_rot @ w_down_cache[expert], h128)
                * down_svh[expert].float()
            )
            out[token] += weight * down[0]
    return out


# =============================================================================
# CPU mathematical & contract tests
# =============================================================================


@pytest.mark.parametrize("bits", TRELLIS256_HALF_BITS)
def test_half_bit_frac_cu_ring_geometry_all_32_lanes_bit_exact(bits: float) -> None:
    """Verify frac.cu MSB-first packing and lane-group funnel shifts across all 32 lanes."""
    rng = np.random.default_rng(1000 + int(bits * 10))
    half_bits = trellis_half_bits(bits)
    ka = int(bits)

    # Confirm both lo == hi and wrap-around (ia > ib) lanes occur and are covered.
    saw_same_word = False
    saw_wrap = False
    ring_u32 = 4 * half_bits
    gspan = 18 + 3 * ka
    for lane in range(32):
        for pair_end_offset in (2, 4):
            e = (4 * lane + pair_end_offset + 128) * half_bits
            i0 = (e - gspan) >> 5
            i2 = (e - 1) >> 5
            ia = i0 - ring_u32 * int(i0 >= ring_u32)
            ib = i2 - ring_u32 * int(i2 >= ring_u32)
            if ia == ib:
                saw_same_word = True
            if ia > ib:
                saw_wrap = True
    assert saw_wrap, f"expected ring wrap-around at {bits} bpw"
    assert saw_same_word, f"expected same-word lo == hi span at {bits} bpw"

    for _ in range(16):
        codes = np.array(
            [
                int(rng.integers(0, 1 << (ka if (i & 1) == 0 else ka + 1)))
                for i in range(256)
            ],
            dtype=np.uint16,
        )
        tile_i16 = _pack_exl3_half_bit_tile(codes, bits)
        assert tile_i16.shape == (trellis_tile_i16(bits),)
        win_ref = _extract_half_bit_windows_bitstream(tile_i16, bits)
        win_lane = _extract_half_bit_windows_lane_groups(tile_i16, bits)
        np.testing.assert_array_equal(win_lane, win_ref)

        # Every code index must carry its packed symbol in the low width bits.
        for i in range(256):
            width = ka if (i & 1) == 0 else ka + 1
            mask = (1 << width) - 1
            assert int(win_ref[i]) & mask == int(codes[i])


def test_normalize_trellis_bits_and_geometry_helpers() -> None:
    """Verify canonical bitrate normalization, geometry helpers, and strict rejections."""
    assert TRELLIS256_INTEGER_BITS == (2, 3, 4, 5, 6)
    assert TRELLIS256_HALF_BITS == (1.5, 2.5, 3.5)
    assert TRELLIS256_BITS == (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)

    for b in TRELLIS256_INTEGER_BITS:
        norm_i = normalize_trellis_bits(b)
        norm_f = normalize_trellis_bits(float(b))
        assert type(norm_i) is int and norm_i == b
        assert type(norm_f) is int and norm_f == b
        assert is_canonical_trellis_bits(b)
        assert not is_canonical_trellis_bits(float(b))
        assert not is_half_bit_trellis(b)
        assert trellis_half_bits(b) == 2 * b
        assert trellis_tile_i16(b) == 16 * b
        assert trellis_tile_u32(b) == 8 * b
        assert trellis_tile_bytes(b) == 32 * b
        assert trellis_unit_bytes(b) == 4 * b
        assert trellis_planner_weight_bits(b) == max(4, b)
        assert decode_trellis_rate_nibble(encode_trellis_rate_nibble(b)) == b
        assert trellis_uniform_rate_byte(b) == (b << 4) | b

    expected_half = {
        1.5: (3, 24, 12, 48, 6, 4, 0xBB),
        2.5: (5, 40, 20, 80, 10, 4, 0xDD),
        3.5: (7, 56, 28, 112, 14, 4, 0xFF),
    }
    for b, (hb, i16, u32, nbytes, unit_b, planner_b, rbyte) in expected_half.items():
        norm = normalize_trellis_bits(b)
        assert type(norm) is float and norm == b
        assert is_canonical_trellis_bits(b)
        assert is_half_bit_trellis(b)
        assert trellis_half_bits(b) == hb
        assert trellis_tile_i16(b) == i16
        assert trellis_tile_u32(b) == u32
        assert trellis_tile_bytes(b) == nbytes
        assert trellis_unit_bytes(b) == unit_b
        assert trellis_planner_weight_bits(b) == planner_b
        assert decode_trellis_rate_nibble(encode_trellis_rate_nibble(b)) == b
        assert trellis_uniform_rate_byte(b) == rbyte

    for bad in (
        True,
        False,
        None,
        "2.5",
        0,
        0.5,
        1,
        2.25,
        2.500001,
        4.5,
        5.5,
        7,
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
        assert not is_canonical_trellis_bits(bad)
        with pytest.raises(ValueError):
            normalize_trellis_bits(bad)


def test_half_bit_codebook_and_unsupported_paths_fail_closed() -> None:
    """Half-bit rates are accepted only on MUL1 W4A16 paths and fail closed elsewhere."""
    for bits in TRELLIS256_HALF_BITS:
        validate_codebook_bits(MUL1, bits)
        for bad_cb in (MCG, LUT_E4M3, LUT_FP16, PROCEDURAL_NPK):
            with pytest.raises(ValueError, match="half-bit"):
                validate_codebook_bits(bad_cb, bits)

        # W4A8 / MCG / non-MUL1 intrinsics reject half-bit fail-closed (no int() truncation).
        with pytest.raises(ValueError):
            packed_decode_trellis_mul1_e4m3_to_e4m3x8(0, 0, bits)
        with pytest.raises(ValueError):
            packed_dequant_trellis_to_half2x4(0, 0, bits)

        # W4A8 prepared weights reject half-bit.
        dummy = torch.zeros(1, dtype=torch.int16)
        dummy_f16 = torch.zeros(1, dtype=torch.float16)
        dummy_f32 = torch.zeros(1, dtype=torch.float32)
        with pytest.raises(ValueError, match="W4A8 trellis bits"):
            _PreparedW4A8TrellisWeights(
                w13=dummy,
                w2=dummy,
                w13_scale=dummy_f32,
                w2_scale=dummy_f32,
                w13_sfb=dummy_f32,
                w2_sfb=dummy_f32,
                intermediate_rotations=dummy_f16,
                gate_suh=dummy_f16,
                up_suh=dummy_f16,
                down_svh=dummy_f16,
                w13_global_scale=dummy_f32,
                w2_global_scale=dummy_f32,
                num_experts=1,
                hidden_size=128,
                intermediate_size=128,
                params_dtype=torch.bfloat16,
                trellis_bits=bits,  # type: ignore[arg-type]
                trellis_alphabet="e4m3",
            )

        # Trellis pair kinds accept integer K3 (positive control) and reject half-bit
        # across all 6 pair kinds with the pair-bitrate specialization error.
        for pair_kind in ("P24", "P33", "P43", "P44", "PDYNAMIC", "P33_P43"):
            if bits == TRELLIS256_HALF_BITS[0]:
                k3_gemm = W4A16GemmKernel(
                    size_m=8,
                    size_n=256,
                    size_k=256,
                    num_experts=1,
                    top_k=1,
                    mul_topk_weights=False,
                    tile_n=256,
                    tile_k=64,
                    moe_block_size=8,
                    max_m_blocks=1,
                    element_dtype="fp16",
                    weight_layout="trellis_t256",
                    scale_format="e4m3_k32",
                    w13_layout="packed",
                    trellis_bits=3,
                    trellis_codebook=MUL1,
                    trellis_pair_kind=pair_kind,
                    trellis_rate_axis="n",
                )
                assert k3_gemm.trellis_bits == 3
                k3_fused = W4A16FusedMoeKernel(
                    size_m=8,
                    hidden_size=256,
                    intermediate_size=256,
                    num_experts=4,
                    top_k=2,
                    activation="silu",
                    apply_router_weight_on_input=False,
                    zero_fc2_output=True,
                    fc1_tile_n=256,
                    fc1_tile_k=64,
                    fc2_tile_n=256,
                    fc2_tile_k=64,
                    moe_block_size=8,
                    max_m_blocks=2,
                    element_dtype="fp16",
                    weight_layout="trellis_t256",
                    scale_format="e4m3_k32",
                    w13_layout="trellis_t256_proj",
                    trellis_bits=3,
                    trellis_codebook=MUL1,
                    fc1_trellis_pair_kind=pair_kind,
                    fc2_trellis_pair_kind=pair_kind,
                )
                assert k3_fused.trellis_bits == 3

            with pytest.raises(ValueError, match="trellis_bits=3"):
                W4A16GemmKernel(
                    size_m=8,
                    size_n=256,
                    size_k=256,
                    num_experts=1,
                    top_k=1,
                    mul_topk_weights=False,
                    tile_n=256,
                    tile_k=64,
                    moe_block_size=8,
                    max_m_blocks=1,
                    element_dtype="fp16",
                    weight_layout="trellis_t256",
                    scale_format="e4m3_k32",
                    w13_layout="packed",
                    trellis_bits=bits,
                    trellis_codebook=MUL1,
                    trellis_pair_kind=pair_kind,
                    trellis_rate_axis="n",
                )
            with pytest.raises(ValueError, match="trellis_bits=3"):
                W4A16FusedMoeKernel(
                    size_m=8,
                    hidden_size=256,
                    intermediate_size=256,
                    num_experts=4,
                    top_k=2,
                    activation="silu",
                    apply_router_weight_on_input=False,
                    zero_fc2_output=True,
                    fc1_tile_n=256,
                    fc1_tile_k=64,
                    fc2_tile_n=256,
                    fc2_tile_k=64,
                    moe_block_size=8,
                    max_m_blocks=2,
                    element_dtype="fp16",
                    weight_layout="trellis_t256",
                    scale_format="e4m3_k32",
                    w13_layout="trellis_t256_proj",
                    trellis_bits=bits,
                    trellis_codebook=MUL1,
                    fc1_trellis_pair_kind=pair_kind,
                    fc2_trellis_pair_kind=pair_kind,
                )

        # Mixed-trellis compilers reject half-bit (even on MCG).
        with pytest.raises(ValueError):
            compile_mixed_trellis(
                size_m=4,
                hidden_size=512,
                intermediate_size=256,
                tier0_num_experts=4,
                tier1_num_experts=4,
                top_k=2,
                max_m_blocks=8,
                sms=48,
                max_shared_mem=101376,
                force_tile_config=(128, 128, 128, 128),
                trellis_codebook=MCG,
                tier0_bits=bits,  # type: ignore[arg-type]
                tier1_bits=4,
            )
        with pytest.raises(ValueError):
            compile_mixed_trellis3(
                size_m=4,
                hidden_size=512,
                intermediate_size=256,
                tier0_num_experts=2,
                tier1_num_experts=2,
                tier2_num_experts=2,
                top_k=2,
                max_m_blocks=8,
                sms=48,
                max_shared_mem=101376,
                force_tile_config=(128, 128, 128, 128),
                trellis_codebook=MCG,
                tier0_bits=bits,  # type: ignore[arg-type]
                tier1_bits=4,
                tier2_bits=5,
            )

        # TrellisSource rejects half-bit on MCG.
        mcg_cfg = TrellisConfig.from_dict(
            {**_mul1_trellis_config().to_dict(), "codebook": MCG}
        )
        with pytest.raises(ValueError, match="half-bit"):
            TrellisSource(config=mcg_cfg, uniform_bits=bits)


def test_half_bit_tuning_queries_choices_and_workspace_pool_keys() -> None:
    """Verify TrellisQuery, MoeDecodeQuery, TUNING contracts, and workspace-pool keys."""
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    for bits in TRELLIS256_HALF_BITS:
        for effort in ("off", "default", "audit"):
            q = TrellisQuery(
                max_rows=16,
                in_features=512,
                out_features=512,
                input_dtype="bfloat16",
                compute_dtype="float16",
                output_dtype="bfloat16",
                codebook=MUL1,
                bits=bits,
                autotune_effort=effort,
            )
            TRELLIS_LINEAR_TUNING.validate_query(q, sm121)
            default_cfg = TRELLIS_LINEAR_TUNING.default_config(q, sm121)
            TRELLIS_LINEAR_TUNING.validate_config(q, default_cfg, sm121)
            configured = TRELLIS_LINEAR_TUNING.configure(
                q, device=sm121, search=(effort != "off")
            )
            assert configured.default == default_cfg
            if effort != "off":
                configured.space.validate(
                    TRELLIS_LINEAR_TUNING.config_payload(default_cfg)
                )

        # Wrong codebook rejected on TrellisQuery.
        with pytest.raises(ValueError):
            TRELLIS_LINEAR_TUNING.validate_query(
                TrellisQuery(
                    max_rows=16,
                    in_features=512,
                    out_features=512,
                    input_dtype="bfloat16",
                    compute_dtype="float16",
                    output_dtype="bfloat16",
                    codebook=MCG,
                    bits=bits,
                ),
                sm121,
            )
    for bad_bits in (True, 3.0, 2.25, 4.5, math.nan):
        with pytest.raises(ValueError):
            TRELLIS_LINEAR_TUNING.validate_query(
                TrellisQuery(
                    max_rows=16,
                    in_features=512,
                    out_features=512,
                    input_dtype="bfloat16",
                    compute_dtype="float16",
                    output_dtype="bfloat16",
                    codebook=MUL1,
                    bits=bad_bits,  # type: ignore[arg-type]
                ),
                sm121,
            )

    # MoeDecodeQuery accepts canonical half-bit with MUL1 and distinguishes 2 vs 2.5 vs 3 vs 3.5.
    base_moe = dict(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="exl3",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=8,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
        num_tokens=64,
        routed_rows=128,
        route_num_experts=None,
        route_logits_dtype="float32",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w31",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        trellis_codebook=MUL1,
    )
    encoded_by_bits = {}
    for bits in (1.5, 2, 2.5, 3, 3.5, 4):
        q = MoeDecodeQuery(**{**base_moe, "trellis_bits": bits})
        MOE_TUNING.validate_query(q, sm121)
        d = q.to_dict()
        assert d["trellis_bits"] == bits
        assert type(d["trellis_bits"]) is type(bits)
        encoded_by_bits[bits] = d["trellis_bits"]
    assert len(set(encoded_by_bits.values())) == 6

    for bad_override in (
        {"trellis_bits": True},
        {"trellis_bits": 3.0},
        {"trellis_bits": 2.25},
        {"trellis_bits": 4.5},
        {"trellis_bits": 2.5, "trellis_codebook": MCG},
        {"trellis_bits": 1.5, "trellis_codebook": LUT_E4M3},
    ):
        with pytest.raises(ValueError):
            MOE_TUNING.validate_query(
                MoeDecodeQuery(**{**base_moe, **bad_override}), sm121
            )

    # Workspace pool keys must never collapse 2 vs 2.5 vs 3 vs 3.5.
    common = dict(
        implementation="w4a16",
        quant_mode="w4a16",
        activation="silu",
        state_E=8,
        weight_E=8,
        max_rows=64,
        k=512,
        n=256,
        num_topk=2,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        source_format="exl3",
        trellis_codebook=MUL1,
        trellis_tile_config=(64, 128, 64, 128),
    )
    pool_keys = [
        _workspace_pool_key(**common, trellis_bits=b) for b in (1.5, 2, 2.5, 3, 3.5, 4)
    ]
    assert len(set(pool_keys)) == 6
    assert _workspace_pool_key(**common, trellis_bits=3.0) == _workspace_pool_key(
        **common, trellis_bits=3
    )

    # plan_b12x_fp4_moe_weights preserves half-bit MUL1 without int() truncation.
    for bits in TRELLIS256_HALF_BITS:
        wp = plan_b12x_fp4_moe_weights(
            num_experts=8,
            hidden_size=512,
            intermediate_size=384,
            activation="silu",
            params_dtype=torch.bfloat16,
            quant_modes="w4a16",
            source_format="exl3",
            trellis_bits=bits,
            trellis_codebook=MUL1,
        )
        assert wp.trellis_bits == bits
        assert type(wp.trellis_bits) is float
        assert wp.trellis_tile_config == (64, 128, 64, 128)


@pytest.mark.parametrize("bits", TRELLIS256_HALF_BITS)
def test_half_bit_exl3_checkpoint_cpu_roundtrip(tmp_path, bits: float) -> None:
    """Verify EXL3 schema, synth checkpoint writer, reader, and trellis_from_exl3 for half-bit MUL1."""
    assert rate_code_bits(rate_code(bits, bits)) == (bits, bits)
    assert matrix_slot_bytes(256, bits, bits) == (256 // 16) * 32 * trellis_half_bits(
        bits
    )
    assert bundle_bytes(256, rate_code(bits, bits), rate_code(bits, bits)) == (
        3 * matrix_slot_bytes(256, bits, bits)
    )

    cfg = Exl3SynthConfig(
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        moe_layer_indices=(0,),
        codebook=MUL1,
        bits=bits,
        intermediate_hadamard=False,
        seed=300 + int(bits * 10),
    )
    import hashlib

    from b12x.moe._shared.kernels.w4a16.exl3_synth import synth_layer_payloads

    # Construct non-256-periodic, uniquely tagged gate/up/down and low/high plane
    # payloads BEFORE writer assembly, then verify the untouched serialized file
    # (including its manifest SHA-256 digest) round-trips byte-for-byte.
    payloads = synth_layer_payloads(cfg, 0)
    hidden_tiles = cfg.hidden_size // 16
    tile_i16 = trellis_tile_i16(bits)
    section_bytes = matrix_slot_bytes(cfg.hidden_size, bits, bits)
    assert section_bytes == hidden_tiles * 32 * trellis_half_bits(bits)
    logical_row_bytes = cfg.num_experts * 3 * section_bytes
    expected_rows = torch.empty((cfg.num_slots, logical_row_bytes), dtype=torch.uint8)
    word_idx = torch.arange(hidden_tiles * tile_i16, dtype=torch.int64)
    unique_payloads: set[bytes] = set()
    for slot in range(cfg.num_slots):
        cursor = 0
        for expert in range(cfg.num_experts):
            for matrix in range(3):
                plane_pair: list[torch.Tensor] = []
                for plane_id in (0, 1):
                    # Injective plane index over all (expert, slot, matrix, plane) with
                    # non-256-periodic word mixing.
                    plane_uid = (
                        (expert * cfg.num_slots + slot) * 3 + matrix
                    ) * 2 + plane_id
                    tag = ((plane_uid + 1) * 257 + word_idx * 131) & 0xFFFF
                    plane_i16 = (
                        (tag - 0x8000).to(torch.int16).reshape(hidden_tiles, tile_i16)
                    )
                    plane_pair.append(plane_i16)
                    raw = plane_i16.contiguous().view(torch.uint8).reshape(-1)
                    unique_payloads.add(bytes(raw.tolist()))
                    expected_rows[slot, cursor : cursor + raw.numel()] = raw
                    cursor += raw.numel()
                payloads.planes[(expert, slot, matrix)] = (plane_pair[0], plane_pair[1])
    assert len(unique_payloads) == cfg.num_experts * cfg.num_slots * 3 * 2

    write_exl3_checkpoint(tmp_path, cfg, layer_payloads={0: payloads})
    manifest = read_exl3_manifest(tmp_path)
    assert manifest.codebook == MUL1
    assert manifest.codebook_seed == MUL1_MULTIPLIER
    assert manifest.rates.bits == bits
    assert manifest.rates.uniform_code() == trellis_uniform_rate_byte(bits)
    layer_file = tmp_path / "exl3-layer-00000.safetensors"
    assert (
        hashlib.sha256(layer_file.read_bytes()).hexdigest() == manifest.layers[0].sha256
    )

    layer = read_exl3_layer(tmp_path, manifest, 0, first_slot=0, slot_count=8)
    source, weights = trellis_from_exl3(layer)
    assert source.uniform_bits == bits
    assert int(weights.rate.item()) == trellis_uniform_rate_byte(bits)
    assert tuple(weights.codes.shape) == (8, logical_row_bytes)
    assert torch.equal(weights.codes, expected_rows)

    tp_layer = read_exl3_layer(tmp_path, manifest, 0, first_slot=4, slot_count=4)
    tp_source, tp_weights = trellis_from_exl3(tp_layer)
    assert tp_source.uniform_bits == bits
    assert tuple(tp_weights.codes.shape) == (4, logical_row_bytes)
    assert torch.equal(tp_weights.codes, expected_rows[4:8])

    # Verify uniform 4-slot tail geometries (I=128 -> 4 slots, I=384 -> 12 slots)
    # synthesize and round-trip cleanly without pair-table out-of-bounds indexing.
    for tail_intermediate in (128, 384):
        tail_dir = tmp_path / f"tail_{tail_intermediate}"
        tail_cfg = Exl3SynthConfig(
            num_experts=2,
            hidden_size=256,
            intermediate_size=tail_intermediate,
            moe_layer_indices=(0,),
            codebook=MUL1,
            bits=bits,
            intermediate_hadamard=False,
            seed=700 + tail_intermediate + int(bits * 10),
        )
        tail_manifest = write_exl3_checkpoint(tail_dir, tail_cfg)
        tail_layer = read_exl3_layer(
            tail_dir,
            tail_manifest,
            0,
            first_slot=0,
            slot_count=tail_cfg.num_slots,
        )
        tail_source, tail_weights = trellis_from_exl3(tail_layer)
        assert tail_source.uniform_bits == bits
        assert tuple(tail_weights.codes.shape) == (
            tail_cfg.num_slots,
            tail_cfg.num_experts * 3 * section_bytes,
        )

    import json

    bad_dict = json.loads((tmp_path / "exl3-manifest.json").read_text())
    bad_dict["codebook"] = MCG
    bad_dict["codebook_seed"] = 0xCBAC1FED
    with pytest.raises(ValueError, match="half-bit"):
        Exl3Manifest.from_dict(bad_dict)


def test_half_bit_fail_closed_regressions_across_all_boundaries() -> None:
    """Regression coverage for fail-closed rate boundaries across W4A8, P8, NPK,
    TrellisMX, exl3_schema, tuning/planning, fused/mixed/gemm constructors, and
    dense launch validation.
    """
    from fractions import Fraction

    from dataclasses import replace
    from b12x.moe._shared.kernels.npk_state_law import packed_decode_npk_to_e4m3x8
    from b12x.moe._shared.kernels.trellis_materialize import (
        IntermediateHadamardUniformMaterializer,
        compile_intermediate_hadamard_uniform_down_materializer,
        compile_intermediate_hadamard_uniform_upstream_materializer,
    )
    from b12x.moe._shared.kernels.trellis_ring import (
        TRELLIS_RATE_P25,
        TrellisRateDescriptor,
    )
    from b12x.moe._shared.kernels.w4a16.kernel import (
        fused_launch as w4a16_fused_launch,
        gemm_launch as w4a16_gemm_launch,
    )
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        W4A16MixedTrellis3Kernel,
        W4A16MixedTrellisKernel,
    )
    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
    from b12x.moe._shared.p8.plan import P8ProgramSpec
    from b12x.moe.fused_moe.trellismx import TrellisMxMetadata

    # #1: trellis_materialize rejects bool and half-bit before int() truncation.
    for bad_bits in (True, 1.5, 2.5, 3.5):
        with pytest.raises(ValueError, match="K2 or K3"):
            IntermediateHadamardUniformMaterializer(
                experts=2,
                k=512,
                n=128,
                bits=bad_bits,  # type: ignore[arg-type]
                hidden_axis="k",
            )
        with pytest.raises(ValueError, match="K2 or K3"):
            compile_intermediate_hadamard_uniform_upstream_materializer(
                experts=2,
                hidden=512,
                intermediate=128,
                bits=bad_bits,  # type: ignore[arg-type]
                device="cpu",
            )
        with pytest.raises(ValueError, match="K2 or K3"):
            compile_intermediate_hadamard_uniform_down_materializer(
                experts=2,
                hidden=512,
                intermediate=128,
                bits=bad_bits,  # type: ignore[arg-type]
                device="cpu",
            )

    # #2: TrellisRateDescriptor, W4A8 phase1/2, NPK, P8, TrellisMX reject half-bit;
    # TRELLIS_RATE_P25 remains intact and distinct.
    assert TRELLIS_RATE_P25 == TrellisRateDescriptor(5, 2)
    assert TRELLIS_RATE_P25.tile_u32 == 20
    assert (
        W4A8MaterializedPhase1Kernel(trellis_bits=TRELLIS_RATE_P25).trellis_rate
        == TRELLIS_RATE_P25
    )
    assert (
        W4A8MaterializedPhase2Kernel(trellis_bits=TRELLIS_RATE_P25).trellis_rate
        == TRELLIS_RATE_P25
    )
    for bad_bits in (True, 1.5, 2.5, 3.5):
        with pytest.raises(ValueError, match="scalar trellis rate"):
            TrellisRateDescriptor.scalar(bad_bits)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TrellisRateDescriptor(bad_bits, 1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="scalar trellis rate"):
            W4A8MaterializedPhase1Kernel(
                num_topk=2,
                trellis_bits=bad_bits,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="scalar trellis rate"):
            W4A8MaterializedPhase2Kernel(
                trellis_bits=bad_bits,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="procedural_npk"):
            packed_decode_npk_to_e4m3x8(0, 0, bits=bad_bits)  # type: ignore[arg-type]
        p8_common = dict(
            rate_set=None,
            experts=8,
            hidden=512,
            intermediate=256,
            topk=2,
            swiglu_limit=0.0,
            full_coupled=True,
            scale_sandwich=False,
            mac_override=None,
            deterministic_output=False,
            small_m_scheduler=False,
            force_materialized=None,
            rp2_direct_max_tokens=8,
            rp2_skip_input_clear=False,
            prefill_chunk_tokens=64,
            compact_input_storage=False,
            csf_inline_scales=False,
            p8_down_remainder=False,
            dx2_phases="both",
            p8_dx2_rowpack=False,
            p8_input_rowpack=False,
            p8_epi_par=False,
            fc1_tile_n=128,
            rp2_direct_tile_m=8,
            grouped_tile_m=64,
            rp2_stride=1,
            fc1_warps=8,
            fc1_pipeline_stages=3,
            fc1_broadcast_a=False,
        )
        assert P8ProgramSpec(trellis_bits=2, **p8_common).rate_set == ("k2",)
        with pytest.raises(ValueError):
            P8ProgramSpec(
                trellis_bits=bad_bits,  # type: ignore[arg-type]
                **p8_common,
            )

    base_sidecar = {
        "law": "procedural-npk",
        "compander_scale": "2.0",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "activation": "silu-cap10",
        "hidden": "512",
        "experts_start": "0",
        "experts_end": "8",
        "intermediate_per_rank": "256",
        "topk": "2",
        "world_size": "1",
        "slice_begin": "0",
        "slice_end": "256",
        "schema": "test-trellismx-sidecar.v1",
    }
    assert (
        TrellisMxMetadata.from_sidecar(
            {**base_sidecar, "bits": 3},
            num_experts=8,
            hidden_size=512,
            intermediate_size=256,
            top_k=2,
        ).bits
        == 3
    )
    for bad_sidecar_bits in (2.5, "2.5", True):
        with pytest.raises(ValueError, match="integer"):
            TrellisMxMetadata.from_sidecar(
                {**base_sidecar, "bits": bad_sidecar_bits},
                num_experts=8,
                hidden_size=512,
                intermediate_size=256,
                top_k=2,
            )

    # #3: rate_code / rate_code_bits / trellis_uniform_rate_byte share one canonical
    # nibble codec and reject aliases (11/13/15) and out-of-range codes (-1, 0x1DD).
    for alias in (11, 13, 15, 0, 1, 7, True):
        with pytest.raises(ValueError):
            rate_code(alias, alias)
    assert rate_code(Fraction(5, 2), Fraction(5, 2)) == trellis_uniform_rate_byte(
        Fraction(5, 2)
    )
    assert rate_code(Fraction(5, 2), Fraction(5, 2)) == 0xDD
    for bad_code in (-1, 0x1DD, 0x100, True, 0x00, 0x11, 0x88, 0xAA):
        with pytest.raises(ValueError):
            rate_code_bits(bad_code)  # type: ignore[arg-type]

    # #4: MoeDecodeQuery & MoEWeightPreparationPlan reject impossible half-bit combos.
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    base_moe = dict(
        num_tokens=16,
        routed_rows=32,
        num_experts=8,
        route_num_experts=8,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="exl3",
        io_dtype="bfloat16",
        activation="silu",
        route_logits_dtype="float32",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w31",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        trellis_codebook=MUL1,
        trellis_bits=2.5,
    )
    MOE_TUNING.validate_query(MoeDecodeQuery(**base_moe), sm121)
    for bad_override in (
        {"trellis_codebook": None},
        {"quant_mode": "w4a8", "quant_modes": ("w4a8",)},
        {"quant_mode": "w4a16", "quant_modes": ("w4a16", "w4a8")},
        {"trellis_rate_granularity": "per_expert"},
        {"trellis_rate_granularity": "per_layer"},
        {"trellis_rate_granularity": "per_expert_pair"},
        {"trellis_pair_kinds": ("P33",)},
        {"intermediate_hadamard": True},
    ):
        with pytest.raises(ValueError):
            MOE_TUNING.validate_query(
                MoeDecodeQuery(**{**base_moe, **bad_override}), sm121
            )

    valid_wp = plan_b12x_fp4_moe_weights(
        num_experts=8,
        hidden_size=512,
        intermediate_size=256,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="exl3",
        trellis_bits=2.5,
        trellis_codebook=MUL1,
    )
    for bad_gran in ("per_layer", "per_expert", "per_expert_pair"):
        with pytest.raises(ValueError, match="uniform"):
            replace(
                valid_wp,
                trellis_rate_granularity=bad_gran,
                trellis_pair_kinds=(
                    frozenset({"P33"}) if bad_gran == "per_expert_pair" else None
                ),
            )

    # #5: Direct W4A16FusedMoeKernel, fused_launch, and mixed_trellis constructors
    # reject mul1 + intermediate_hadamard and mul1 / half-bit mixed tiers.
    with pytest.raises(ValueError, match="intermediate Hadamard"):
        W4A16FusedMoeKernel(
            size_m=8,
            hidden_size=512,
            intermediate_size=256,
            num_experts=4,
            top_k=2,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=True,
            fc1_tile_n=256,
            fc1_tile_k=64,
            fc2_tile_n=256,
            fc2_tile_k=64,
            moe_block_size=8,
            max_m_blocks=2,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=2.5,
            trellis_codebook=MUL1,
            intermediate_rotation=True,
            full_rotation=True,
            intermediate_hadamard=True,
        )
    with pytest.raises(ValueError, match="intermediate_hadamard"):
        w4a16_fused_launch.compile_w4a16_fused_moe(
            size_m=8,
            hidden_size=512,
            intermediate_size=256,
            num_experts=4,
            top_k=2,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=True,
            moe_block_size=8,
            max_m_blocks=2,
            sms=48,
            max_shared_mem=101376,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=2.5,
            trellis_codebook=MUL1,
            intermediate_rotation=True,
            full_rotation=True,
            intermediate_hadamard=True,
        )

    mul1_k25_moe = W4A16FusedMoeKernel(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=True,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=2.5,
        trellis_codebook=MUL1,
        intermediate_rotation=True,
        full_rotation=True,
    )
    with pytest.raises(ValueError, match="mul1"):
        W4A16MixedTrellisKernel(
            driver=mul1_k25_moe, tier0=mul1_k25_moe, tier1=mul1_k25_moe
        )
    with pytest.raises(ValueError, match="match the sum"):
        W4A16MixedTrellis3Kernel(
            driver=mul1_k25_moe,
            tier0=mul1_k25_moe,
            tier1=mul1_k25_moe,
            tier2=mul1_k25_moe,
        )

    # #6: Non-trellis weight_layout rejects non-default trellis_bits in GEMM/Fused
    # constructors & launchers, and dense execution checks launch.kernel.weight_layout.
    for bad_bits in (2.5, 4, True):
        with pytest.raises(ValueError, match="trellis_t256"):
            W4A16GemmKernel(
                size_m=8,
                size_n=256,
                size_k=256,
                num_experts=1,
                top_k=1,
                mul_topk_weights=False,
                tile_n=128,
                tile_k=64,
                moe_block_size=8,
                max_m_blocks=1,
                element_dtype="bf16",
                weight_layout="packed",
                scale_format="e4m3_k16",
                trellis_bits=bad_bits,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="trellis_t256"):
            w4a16_gemm_launch.compile_w4a16_gemm(
                size_m=8,
                size_n=256,
                size_k=256,
                num_experts=1,
                top_k=1,
                mul_topk_weights=False,
                tile_n=128,
                tile_k=64,
                moe_block_size=8,
                max_m_blocks=1,
                element_dtype="bf16",
                weight_layout="packed",
                scale_format="e4m3_k16",
                trellis_bits=bad_bits,  # type: ignore[arg-type]
            )

    # #7: Codebook-specific error messages stay intact for out-of-range integer rates.
    for bad_npk in (1, 6):
        with pytest.raises(ValueError, match="procedural_npk"):
            validate_codebook_bits(PROCEDURAL_NPK, bad_npk)
    with pytest.raises(ValueError, match="lut_e4m3"):
        validate_codebook_bits(LUT_E4M3, 1)
    with pytest.raises(ValueError, match="lut_fp16"):
        validate_codebook_bits(LUT_FP16, 1)


def test_half_bit_launcher_plan_and_rate_boundaries(tmp_path) -> None:
    """Verify fail-closed launcher, plan, and rate-encoding boundary checks:
    direct fused launcher & custom-op guards, remaining scalar-rate truncation
    callers, MoEWeightPreparationPlan/MoeDecodeQuery half-bit contracts,
    PreparedW4A16MoeWeights annex consistency, exact Rational normalization,
    and EXL3 rate-table dtype enforcement.
    """
    from dataclasses import replace
    from fractions import Fraction

    from safetensors import safe_open
    from safetensors.torch import save_file

    from b12x.moe._shared.kernels.w4a16.kernel import (
        fused_launch as w4a16_fused_launch,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import (
        PreparedW4A16MoeWeights,
        TrellisWeightState,
    )
    from b12x.moe._shared.p8.kernels.route_hoist_fc1 import (
        P8H128FC1Kernel,
        P8H128NarrowFC1Kernel,
    )
    from b12x.moe._shared.p8.plan import P8ProgramSpec
    from b12x.moe._shared.p8.rates import uniform_rate_assignment_sha256
    from b12x.moe.fused_moe.trellismx import TrellisMxBoundaryOps

    # Direct fused launch validates explicit launcher metadata and
    # uniform trellis payload byte lengths, and registered custom ops reject trellis_t256.
    dummy_i32 = torch.zeros((4,), dtype=torch.int32)
    valid_ws = torch.zeros((48 * 4 + 2,), dtype=torch.int32)
    dummy_f16 = torch.zeros((1, 256), dtype=torch.float16)
    dummy_f32 = torch.zeros((4,), dtype=torch.float32)
    valid_w13 = torch.zeros(
        (2 * 2 * (256 // 16) * (256 // 16) * trellis_tile_u32(2.5),),
        dtype=torch.int32,
    )
    valid_w2 = torch.zeros(
        (2 * (256 // 16) * (256 // 16) * trellis_tile_u32(2.5),),
        dtype=torch.int32,
    )
    wrong_w13_k2 = torch.zeros(
        (2 * 2 * (256 // 16) * (256 // 16) * trellis_tile_u32(2),),
        dtype=torch.int32,
    )
    common_flat = dict(
        a_input=dummy_f16,
        w13_arg=valid_w13,
        w2_arg=valid_w2,
        fc1_out=dummy_f16,
        activated=dummy_f16,
        fc2_out=dummy_f16,
        w13_scale_i32=dummy_i32,
        w2_scale_i32=dummy_i32,
        w13_global_scale=dummy_f32,
        w2_global_scale=dummy_f32,
        packed_route_indices=dummy_i32,
        block_expert_ids=dummy_i32,
        packed_route_count=dummy_i32,
        activation_amax=None,
        layer_idx=0,
        topk_weights=dummy_f32,
        fc1_scratch=dummy_f32,
        fc2_scratch=dummy_f32,
        workspace=valid_ws,
        m=1,
        size_m=1,
        hidden_size=256,
        intermediate_size=256,
        num_experts=2,
        topk=1,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=True,
        moe_block_size=8,
        max_m_blocks=1,
        element_dtype="fp16",
        fast_math=True,
        sms=48,
        max_shared_mem=101376,
        has_swiglu_limit=False,
        swiglu_limit_value=0.0,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        fc1_tile_k=64,
        fc1_tile_n=256,
        fc2_tile_k=64,
        fc2_tile_n=256,
        direct_topk_routes=False,
        tc_decode_fused_sum=False,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=False,
        stream_int=0,
        trellis_bits=2.5,
        trellis_codebook=MUL1,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.types import W4A16FusedMoeCompileResult

    spy_calls: list[tuple] = []

    def _spy_compiled(*args):
        spy_calls.append(args)

    matching_launcher = W4A16FusedMoeCompileResult(
        compiled=_spy_compiled,
        size_m=1,
        hidden_size=256,
        intermediate_size=256,
        num_experts=2,
        top_k=1,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=True,
        element_dtype="fp16",
        fast_math=True,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        fc1_tile_n=256,
        fc1_tile_k=64,
        fc2_tile_n=256,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=1,
        blocks_per_sm=1,
        weight_layout="trellis_t256",
        w13_layout="trellis_t256_proj",
        direct_topk_routes=False,
        use_expert_map=False,
        scale_format="e4m3_k32",
        tc_decode_fused_sum=False,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=False,
        intermediate_rotation=False,
        trellis_bits=2.5,
        trellis_codebook=MUL1,
        fc1_trellis_pair_kind=None,
        fc2_trellis_pair_kind=None,
        full_rotation=False,
        external_input_boundary=False,
        intermediate_hadamard=False,
        rotation_input_dtype="fp16",
        broadcast_suh=False,
    )
    mismatched_launcher = replace(matching_launcher, trellis_bits=2)
    with pytest.raises(ValueError, match="launcher metadata"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **common_flat,
            launcher=mismatched_launcher,
        )
    with pytest.raises(ValueError, match="byte size"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{**common_flat, "w13_arg": wrong_w13_k2},
            launcher=matching_launcher,
        )
    assert not spy_calls
    with pytest.raises(NotImplementedError, match="trellis_t256"):
        w4a16_fused_launch._w4a16_fused_moe_launch_op(
            dummy_f16,
            valid_w13,
            valid_w2,
            dummy_f16,
            dummy_f16,
            dummy_f16,
            dummy_i32,
            dummy_i32,
            dummy_f32,
            dummy_f32,
            dummy_i32,
            dummy_i32,
            dummy_i32,
            dummy_f32,
            dummy_f32,
            dummy_f32,
            dummy_i32,
            1,
            1,
            256,
            256,
            2,
            1,
            "silu",
            False,
            True,
            8,
            1,
            "fp16",
            True,
            48,
            101376,
            False,
            0.0,
            False,
            1.0,
            0.0,
            "trellis_t256",
            "e4m3_k32",
            "trellis_t256_proj",
            64,
            256,
            64,
            256,
            False,
            False,
            0,
        )
    with pytest.raises(NotImplementedError, match="trellis_t256"):
        w4a16_fused_launch._w4a16_fused_moe_calibrated_launch_op(
            dummy_f16,
            valid_w13,
            valid_w2,
            dummy_f16,
            dummy_f16,
            dummy_f16,
            dummy_i32,
            dummy_i32,
            dummy_f32,
            dummy_f32,
            dummy_i32,
            dummy_i32,
            dummy_i32,
            dummy_f32,
            0,
            dummy_f32,
            dummy_f32,
            dummy_f32,
            dummy_i32,
            1,
            1,
            256,
            256,
            2,
            1,
            "silu",
            False,
            True,
            8,
            1,
            "fp16",
            True,
            48,
            101376,
            False,
            0.0,
            False,
            1.0,
            0.0,
            "trellis_t256",
            "e4m3_k32",
            "trellis_t256_proj",
            64,
            256,
            64,
            256,
            0,
        )

    # P8ProgramSpec with populated rate_set still rejects bad trellis_bits;
    # P8H128FC1Kernel/Narrow, uniform_rate_assignment_sha256, TrellisMxBoundaryOps reject half-bit.
    p8_valid = P8ProgramSpec(
        rate_set=("k2",),
        trellis_bits=2,
        experts=8,
        hidden=512,
        intermediate=256,
        topk=2,
        swiglu_limit=0.0,
        full_coupled=True,
        scale_sandwich=False,
        mac_override=None,
        deterministic_output=False,
        small_m_scheduler=False,
        force_materialized=None,
        rp2_direct_max_tokens=8,
        rp2_skip_input_clear=False,
        prefill_chunk_tokens=64,
        compact_input_storage=False,
        csf_inline_scales=False,
        p8_down_remainder=False,
        dx2_phases="both",
        p8_dx2_rowpack=False,
        p8_input_rowpack=False,
        p8_epi_par=False,
        fc1_tile_n=128,
        rp2_direct_tile_m=8,
        grouped_tile_m=64,
        rp2_stride=1,
        fc1_warps=8,
        fc1_pipeline_stages=3,
        fc1_broadcast_a=False,
    )
    for bad_bits in (2.5, True):
        with pytest.raises(ValueError):
            replace(p8_valid, trellis_bits=bad_bits)  # type: ignore[arg-type]
    for bad_bits in (3.5, 2.5, True):
        with pytest.raises(ValueError):
            P8H128FC1Kernel(trellis_bits=bad_bits)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            P8H128NarrowFC1Kernel(64, trellis_bits=bad_bits)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            uniform_rate_assignment_sha256(
                experts=8,
                hidden=512,
                intermediate=256,
                trellis_bits=bad_bits,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            TrellisMxBoundaryOps(
                hidden_size=512,
                intermediate_size=256,
                bits=bad_bits,  # type: ignore[arg-type]
                gate_up_suh=torch.ones((512,), dtype=torch.float16),
                down_svh=torch.ones((512,), dtype=torch.float16),
            )

    # MoEWeightPreparationPlan rejects non-W4A16 quant_modes for half-bit, and
    # MoeDecodeQuery rejects bad source_format/weight_layouts/scale_format/hadamard_blocks/amax.
    valid_w4a8_plan = plan_b12x_fp4_moe_weights(
        num_experts=8,
        hidden_size=512,
        intermediate_size=256,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a8_mx",
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=LUT_E4M3,
    )
    with pytest.raises(ValueError, match="W4A16-only"):
        replace(valid_w4a8_plan, trellis_bits=2.5, trellis_codebook=MUL1)

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    base_moe = dict(
        num_tokens=16,
        routed_rows=32,
        num_experts=8,
        route_num_experts=8,
        hidden_size=512,
        intermediate_size=256,
        top_k=2,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="exl3",
        io_dtype="bfloat16",
        activation="silu",
        route_logits_dtype="float32",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w31",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        trellis_codebook=MUL1,
        trellis_bits=2.5,
    )
    for bad_override in (
        {"source_format": "trellismx"},
        {"weight_layouts": ("packed",)},
        {"w4a16_weight_layout": "packed"},
        {"w4a16_scale_format": "e4m3_k16"},
        {"intermediate_hadamard_blocks": (512, 128)},
        {"collect_activation_amax": True},
    ):
        with pytest.raises(ValueError):
            MOE_TUNING.validate_query(
                MoeDecodeQuery(**{**base_moe, **bad_override}), sm121
            )

    # PreparedW4A16MoeWeights rejects conflicting weight_layout and trellis annex.
    base_pw = dict(
        w13=dummy_i32,
        w13_scale=dummy_i32,
        w13_global_scale=dummy_f32,
        w2=dummy_i32,
        w2_scale=dummy_i32,
        w2_global_scale=dummy_f32,
        workspace=dummy_i32,
        hidden_size=256,
        intermediate_size=256,
        num_experts=2,
        is_gated=True,
        params_dtype=torch.float16,
        fc1_tile_n=128,
        fc2_tile_n=128,
    )
    with pytest.raises(ValueError, match="TrellisWeightState"):
        PreparedW4A16MoeWeights(**base_pw, weight_layout="trellis_t256", trellis=None)
    with pytest.raises(ValueError, match="TrellisWeightState"):
        PreparedW4A16MoeWeights(
            **base_pw,
            weight_layout="packed",
            trellis=TrellisWeightState(codebook=MUL1, bits=2.5),
        )

    # Exact Rational rejection when denominator exceeds 2 (even within float64 ULP).
    near_2p5 = Fraction(5, 2) + Fraction(1, 1 << 64)
    with pytest.raises(ValueError):
        normalize_trellis_bits(near_2p5)
    assert normalize_trellis_bits(Fraction(5, 2)) == 2.5
    assert type(normalize_trellis_bits(Fraction(6, 2))) is int

    # EXL3 reader rejects non-uint8 (e.g. float32) rate tables.
    pair_dir = tmp_path / "pair_bad_dtype"
    rates_tbl = torch.full((1, 2), rate_code(3, 3), dtype=torch.uint8)
    pair_cfg = Exl3SynthConfig(
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
        moe_layer_indices=(0,),
        codebook=MCG,
        bits=None,
        rate_tables={0: (rates_tbl, rates_tbl.clone())},
        intermediate_hadamard=False,
        seed=42,
    )
    pair_manifest = write_exl3_checkpoint(pair_dir, pair_cfg)
    pair_file = pair_dir / "exl3-layer-00000.safetensors"
    with safe_open(str(pair_file), framework="pt") as sf:
        st_meta = sf.metadata()
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    tensors["rates_fc1"] = tensors["rates_fc1"].to(torch.float32) + 0.5
    save_file(tensors, str(pair_file), metadata=st_meta)
    with pytest.raises(ValueError, match="uint8"):
        read_exl3_layer(pair_dir, pair_manifest, 0, first_slot=0, slot_count=8)


def test_half_bit_storage_specialization_and_payload_boundaries(tmp_path) -> None:
    """Verify storage, launcher specialization, and synthetic payload invariants:
    - int16 views and zero-stride expanded tensors fail closed at flat launch and run_w4a16_moe
    - explicit fused launchers enforce full specialization parity (intermediate_size, w13_layout)
    - external_input_boundary mismatches fail closed at flat launch and run_w4a16_moe
    - PreparedTrellis256DenseWeight rejects bitwidth changes that exceed payload capacity
    - duck-typed weights with weight_layout='trellis_t256' and no trellis attribute fail closed
    - trellismx rejects near-integer Rationals and scalar NPK decoders reject fractional bitrates
    - exl3_synth rejects layer_payloads whose shapes conflict with the configured bitrate
    """
    from dataclasses import replace
    from fractions import Fraction
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.w4a16.exl3_synth import (
        assemble_code_rows,
        synth_layer_payloads,
    )
    from b12x.moe._shared.kernels.w4a16.kernel import (
        fused_launch as w4a16_fused_launch,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.types import W4A16FusedMoeCompileResult
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
    from b12x.moe._shared.p8.kernels.npk_decode import (
        packed_decode_npk_scalar32_fast_to_e2m1x8,
        packed_decode_npk_scalar32_fast_to_e4m3x8,
        packed_decode_npk_scalar_fast_to_e4m3x8,
    )
    from b12x.moe.fused_moe.trellismx import TrellisMxMetadata

    spy_calls: list[tuple] = []

    def _spy_compiled(*args):
        spy_calls.append(args)

    dummy_i32 = torch.zeros((4,), dtype=torch.int32)
    valid_ws = torch.zeros((48 * 4 + 2,), dtype=torch.int32)
    dummy_f16 = torch.zeros((1, 256), dtype=torch.float16)
    dummy_f32 = torch.zeros((4,), dtype=torch.float32)
    valid_w13 = torch.zeros(
        (2 * 2 * (256 // 16) * (256 // 16) * trellis_tile_u32(2.5),),
        dtype=torch.int32,
    )
    valid_w2 = torch.zeros(
        (2 * (256 // 16) * (256 // 16) * trellis_tile_u32(2.5),),
        dtype=torch.int32,
    )
    base_launcher = W4A16FusedMoeCompileResult(
        compiled=_spy_compiled,
        size_m=1,
        hidden_size=256,
        intermediate_size=256,
        num_experts=2,
        top_k=1,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=True,
        element_dtype="fp16",
        fast_math=True,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        fc1_tile_n=256,
        fc1_tile_k=64,
        fc2_tile_n=256,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=1,
        blocks_per_sm=1,
        weight_layout="trellis_t256",
        w13_layout="trellis_t256_proj",
        direct_topk_routes=False,
        use_expert_map=False,
        scale_format="e4m3_k32",
        tc_decode_fused_sum=False,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=False,
        intermediate_rotation=False,
        trellis_bits=2.5,
        trellis_codebook=MUL1,
        fc1_trellis_pair_kind=None,
        fc2_trellis_pair_kind=None,
        full_rotation=False,
        external_input_boundary=False,
        intermediate_hadamard=False,
        rotation_input_dtype="fp16",
        broadcast_suh=False,
    )
    common_flat = dict(
        a_input=dummy_f16,
        w13_arg=valid_w13,
        w2_arg=valid_w2,
        fc1_out=dummy_f16,
        activated=dummy_f16,
        fc2_out=dummy_f16,
        w13_scale_i32=dummy_i32,
        w2_scale_i32=dummy_i32,
        w13_global_scale=dummy_f32,
        w2_global_scale=dummy_f32,
        packed_route_indices=dummy_i32,
        block_expert_ids=dummy_i32,
        packed_route_count=dummy_i32,
        activation_amax=None,
        layer_idx=0,
        topk_weights=dummy_f32,
        fc1_scratch=dummy_f32,
        fc2_scratch=dummy_f32,
        workspace=valid_ws,
        m=1,
        size_m=1,
        hidden_size=256,
        intermediate_size=256,
        num_experts=2,
        topk=1,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=True,
        moe_block_size=8,
        max_m_blocks=1,
        element_dtype="fp16",
        fast_math=True,
        sms=48,
        max_shared_mem=101376,
        has_swiglu_limit=False,
        swiglu_limit_value=0.0,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        fc1_tile_k=64,
        fc1_tile_n=256,
        fc2_tile_k=64,
        fc2_tile_n=256,
        direct_topk_routes=False,
        tc_decode_fused_sum=False,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=False,
        stream_int=0,
        trellis_bits=2.5,
        trellis_codebook=MUL1,
    )

    # int16 view and zero-stride expanded tensor fail closed.
    with pytest.raises(ValueError, match="32-bit integer dtype"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{**common_flat, "w13_arg": valid_w13.view(torch.int16)},
            launcher=base_launcher,
        )
    expanded_w13 = torch.zeros((1,), dtype=torch.int32).expand(valid_w13.numel())
    with pytest.raises(ValueError, match="contiguous"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{**common_flat, "w13_arg": expanded_w13},
            launcher=base_launcher,
        )

    # Mismatched intermediate_size and w13_layout in an explicit launcher fail closed.
    with pytest.raises(ValueError, match="launcher metadata"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **common_flat,
            launcher=replace(base_launcher, intermediate_size=512),
        )
    with pytest.raises(ValueError, match="launcher metadata"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **common_flat,
            launcher=replace(base_launcher, w13_layout="packed"),
        )

    # external_input_boundary mismatch fails closed in flat launch (including full_rotation=True).
    rot_scales = torch.ones((2, 3 * 256), dtype=torch.float16)
    suh = torch.ones((2, 256), dtype=torch.float16)
    full_rot_launcher = replace(
        base_launcher,
        intermediate_rotation=True,
        full_rotation=True,
        external_input_boundary=False,
    )
    with pytest.raises(ValueError, match="launcher metadata"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **common_flat,
            rot_scales=rot_scales,
            intermediate_rotation=True,
            full_rotation=True,
            external_input_boundary=True,
            rotation_input=dummy_f16,
            suh_gate_table=suh,
            suh_up_table=suh,
            launcher=full_rot_launcher,
        )
    assert not spy_calls

    # Updating trellis_bits via dataclasses.replace to exceed payload capacity fails closed.
    trellis_1p5 = torch.zeros(
        ((128 // 16) * (128 // 16) * trellis_tile_u32(1.5),), dtype=torch.int32
    )
    dense_1p5 = PreparedTrellis256DenseWeight(
        trellis=trellis_1p5,
        suh=torch.ones((128,), dtype=torch.float16),
        svh=torch.ones((128,), dtype=torch.float16),
        scale=torch.ones((1,), dtype=torch.uint8),
        global_scale=torch.ones((1,), dtype=torch.float32),
        workspace=torch.zeros((1,), dtype=torch.int32),
        in_features=128,
        out_features=128,
        params_dtype=torch.float16,
        trellis_bits=1.5,
        trellis_codebook=MUL1,
    )
    with pytest.raises(ValueError, match="byte size"):
        replace(dense_1p5, trellis_bits=3.5)

    # Duck-typed object with weight_layout='trellis_t256' and no trellis attribute fails closed.
    duck_prepared = SimpleNamespace(
        weight_layout="trellis_t256",
        params_dtype=torch.float16,
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
    )
    with pytest.raises(ValueError, match="trellis annex"):
        w4a16_execution.run_w4a16_moe(
            dummy_f16,
            duck_prepared,
            torch.ones((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.int32),
            activation="silu",
            intermediate_cache13=dummy_f16,
            intermediate_cache2=dummy_f16,
            output=dummy_f16.clone(),
        )

    # Exact Rational rejection in trellismx and fractional bitrate rejection in scalar NPK decoders.
    base_sidecar = {
        "law": "procedural-npk",
        "compander_scale": "2.0",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "activation": "silu-cap10",
        "hidden": "512",
        "experts_start": "0",
        "experts_end": "8",
        "intermediate_per_rank": "256",
        "topk": "2",
        "world_size": "1",
        "slice_begin": "0",
        "slice_end": "256",
        "schema": "test-trellismx-sidecar.v1",
    }
    near_3 = Fraction(3, 1) + Fraction(1, 1 << 64)
    with pytest.raises(ValueError, match="integer"):
        TrellisMxMetadata.from_sidecar(
            {**base_sidecar, "bits": near_3},
            num_experts=8,
            hidden_size=512,
            intermediate_size=256,
            top_k=2,
        )
    for bad_bits in (3.5, 2.5, True):
        with pytest.raises(ValueError):
            packed_decode_npk_scalar_fast_to_e4m3x8(
                0,
                0,
                0,
                bad_bits,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            packed_decode_npk_scalar32_fast_to_e4m3x8(
                0,
                0,
                0,
                0,
                0,
                bad_bits,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            packed_decode_npk_scalar32_fast_to_e2m1x8(
                0,
                0,
                0,
                0,
                0,
                bad_bits,  # type: ignore[arg-type]
            )

    # exl3_synth rejects mismatched layer_payloads (1.5 bpw payloads in a 2.5 bpw config).
    cfg_1p5 = Exl3SynthConfig(
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        moe_layer_indices=(0,),
        codebook=MUL1,
        bits=1.5,
        intermediate_hadamard=False,
        seed=11,
    )
    cfg_2p5 = replace(cfg_1p5, bits=2.5)
    payloads_1p5 = synth_layer_payloads(cfg_1p5, 0)
    with pytest.raises(ValueError, match="payload plane"):
        assemble_code_rows(cfg_2p5, 0, payloads_1p5)
    with pytest.raises(ValueError, match="payload plane"):
        write_exl3_checkpoint(
            tmp_path / "mismatched_ckpt", cfg_2p5, layer_payloads={0: payloads_1p5}
        )

    # Paired dense and MoE payloads enforce exact/bounded byte lengths (never bypassing capacity).
    dense_2p5_u32 = (256 // 16) * (256 // 16) * trellis_tile_u32(2.5)
    dense_2p5 = PreparedTrellis256DenseWeight(
        trellis=torch.zeros((dense_2p5_u32,), dtype=torch.int32),
        suh=torch.ones((256,), dtype=torch.float16),
        svh=torch.ones((256,), dtype=torch.float16),
        scale=torch.zeros((4,), dtype=torch.int32),
        global_scale=torch.ones((1,), dtype=torch.float32),
        workspace=torch.zeros((4,), dtype=torch.int32),
        in_features=256,
        out_features=256,
        params_dtype=torch.float16,
        trellis_bits=2.5,
        trellis_codebook=MUL1,
    )
    with pytest.raises(ValueError, match="byte size"):
        replace(
            dense_2p5,
            trellis_bits=3,
            trellis_pair_kind="P33",
            trellis_rate_axis="n",
        )
    # Valid P33 dense weight succeeds.
    dense_p33_u32 = (256 // 16) * (256 // 16) * 24
    dense_p33 = replace(
        dense_2p5,
        trellis=torch.zeros((dense_p33_u32,), dtype=torch.int32),
        trellis_bits=3,
        trellis_pair_kind="P33",
        trellis_rate_axis="n",
    )
    assert dense_p33.trellis_pair_kind == "P33"

    # Empty W2 payload with matching P33 flat launcher fails closed.
    p33_w13 = torch.zeros((2 * 2 * (256 // 16) * (256 // 16) * 24,), dtype=torch.int32)
    p33_launcher = replace(
        base_launcher,
        trellis_bits=3,
        trellis_codebook=MCG,
        fc1_trellis_pair_kind="P33",
        fc2_trellis_pair_kind="P33",
        barrier_workspace_words=48 * 4 + 2,
    )
    with pytest.raises(ValueError, match="byte size"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33",
                "fc2_trellis_pair_kind": "P33",
                "w13_arg": p33_w13,
                "w2_arg": torch.empty((0,), dtype=torch.int32),
            },
            launcher=p33_launcher,
        )

    # 16-byte alignment check rejects 4-byte-shifted int32 slices for cp.async.
    unaligned_dense = torch.empty((dense_2p5_u32 + 1,), dtype=torch.int32)[1:]
    assert int(unaligned_dense.data_ptr()) % 16 == 4
    with pytest.raises(ValueError, match="16-byte aligned"):
        replace(dense_2p5, trellis=unaligned_dense)
    unaligned_w13 = torch.empty((valid_w13.numel() + 1,), dtype=torch.int32)[1:]
    assert int(unaligned_w13.data_ptr()) % 16 == 4
    with pytest.raises(ValueError, match="16-byte aligned"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{**common_flat, "w13_arg": unaligned_w13},
            launcher=base_launcher,
        )

    # trellis_weight_scale_row_rotation mismatch fails closed on explicit flat launcher.
    for compiled_rot, req_rot in ((None, 0), (0, 256), (256, None)):
        rot_launcher = replace(
            base_launcher,
            trellis_weight_scale_row_rotation=compiled_rot,
            barrier_workspace_words=48 * 4 + 2,
        )
        with pytest.raises(ValueError, match="Trellis launcher metadata"):
            w4a16_fused_launch._w4a16_fused_moe_launch_flat(
                **{
                    **common_flat,
                    "trellis_weight_scale_row_rotation": req_rot,
                },
                launcher=rot_launcher,
            )

    # Compiled 48-SM launcher reused under 16-SM stream with 66-word workspace fails closed.
    launcher_48sm = replace(base_launcher, barrier_workspace_words=48 * 4 + 2)
    ws_16sm = torch.zeros((16 * 4 + 2,), dtype=torch.int32)
    with pytest.raises(ValueError, match="barrier workspace"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{**common_flat, "sms": 16, "workspace": ws_16sm},
            launcher=launcher_48sm,
        )

    # Flat launch rejects missing a_input_up when intermediate_rotation=True, full_rotation=False.
    with pytest.raises(ValueError, match="a_input_up"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "intermediate_rotation": True,
                "full_rotation": False,
                "rot_scales": torch.ones((3, 256), dtype=torch.float16),
                "a_input_up": None,
            },
            launcher=replace(
                base_launcher,
                intermediate_rotation=True,
                dual_a=True,
                barrier_workspace_words=48 * 4 + 2,
            ),
        )

    # exl3_synth rejects reversed rate tables and extra plane keys on overridden layer_payloads.
    p33_p24_rates = torch.tensor(
        [[rate_code(3, 3), rate_code(2, 4)]], dtype=torch.uint8
    )
    p24_p33_rates = torch.tensor(
        [[rate_code(2, 4), rate_code(3, 3)]], dtype=torch.uint8
    )
    cfg_mixed_pair = Exl3SynthConfig(
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
        moe_layer_indices=(0,),
        codebook=MCG,
        bits=None,
        rate_tables={0: (p33_p24_rates, p33_p24_rates)},
        intermediate_hadamard=False,
        seed=13,
    )
    payloads_mixed = synth_layer_payloads(cfg_mixed_pair, 0)
    reversed_payloads = replace(
        payloads_mixed, rates_fc1=p24_p33_rates, rates_fc2=p24_p33_rates
    )
    with pytest.raises(ValueError, match="rates_fc1"):
        assemble_code_rows(cfg_mixed_pair, 0, reversed_payloads)
    extra_planes = dict(payloads_mixed.planes)
    extra_planes[(99, 0, 0)] = next(iter(payloads_mixed.planes.values()))
    with pytest.raises(ValueError, match="keys mismatch"):
        assemble_code_rows(
            cfg_mixed_pair, 0, replace(payloads_mixed, planes=extra_planes)
        )

    # _exact_trellis_int rejects fractional/bool/near-integer Rational values for half_bits.
    from b12x.moe._shared.kernels.trellis_ring import _exact_trellis_int

    for bad_hb in (3.5, True, False, Fraction(3, 1) + Fraction(1, 2**64), float("nan")):
        with pytest.raises(ValueError, match="exact integer"):
            _exact_trellis_int(bad_hb, name="half-bit trellis half_bits")

    # Compact P33_P43 descriptor span rejects a truncated W2 pool (49,152B < 53,248B
    # addressed by descriptors [0, 12289]) and canonicalizes lowercase "p33_p43" to Int64 ABI.
    p33_p43_fc1_desc = torch.tensor([0, (6144 << 1) | 1], dtype=torch.int64)
    p33_p43_fc2_desc = torch.tensor([0, (6144 << 1) | 1], dtype=torch.int64)
    assert p33_p43_fc2_desc.tolist() == [0, 12289]
    p33_p43_w13_full = torch.zeros((2 * (6144 + 7168),), dtype=torch.int32)
    p33_p43_w2_trunc = torch.zeros((49152 // 4,), dtype=torch.int32)
    p33_p43_w2_full = torch.zeros((53248 // 4,), dtype=torch.int32)
    p33_p43_launcher = replace(
        base_launcher,
        trellis_bits=3,
        trellis_codebook=MCG,
        fc1_trellis_pair_kind="P33_P43",
        fc2_trellis_pair_kind="P33_P43",
        barrier_workspace_words=48 * 4 + 2,
    )
    with pytest.raises(ValueError, match="descriptor requirement"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": p33_p43_fc2_desc,
            },
            launcher=p33_p43_launcher,
        )
    # Lowercase "p33_p43" succeeds with full pool and binds Int64 descriptor pointers.
    import cutlass

    spy_calls.clear()
    w4a16_fused_launch._w4a16_fused_moe_launch_flat(
        **{
            **common_flat,
            "trellis_bits": 3,
            "trellis_codebook": MCG,
            "fc1_trellis_pair_kind": "p33_p43",
            "fc2_trellis_pair_kind": "p33_p43",
            "w13_arg": p33_p43_w13_full,
            "w2_arg": p33_p43_w2_full,
            "w13_scale_i32": p33_p43_fc1_desc,
            "w2_scale_i32": p33_p43_fc2_desc,
        },
        launcher=p33_p43_launcher,
    )
    assert len(spy_calls) == 1
    assert spy_calls[0][10].dtype == cutlass.Int64
    assert spy_calls[0][11].dtype == cutlass.Int64

    # Fractional trellis_weight_scale_row_rotation fails closed.
    for bad_rr in (0.5, True, Fraction(1, 2)):
        with pytest.raises(ValueError, match="exact integer"):
            w4a16_fused_launch._w4a16_fused_moe_launch_flat(
                **{
                    **common_flat,
                    "trellis_weight_scale_row_rotation": bad_rr,  # type: ignore[arg-type]
                },
                launcher=base_launcher,
            )

    # Single-A packed layout with intermediate_rotation=True, full_rotation=False
    # accepts a_input_up=None with valid (3, 256) rotation scales and rejects undersized (2, 256).
    packed_rot_launcher = replace(
        base_launcher,
        w13_layout="packed",
        intermediate_rotation=True,
        dual_a=False,
        full_rotation=False,
        barrier_workspace_words=48 * 4 + 2,
    )
    with pytest.raises(ValueError, match="rot_scales length"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "w13_layout": "packed",
                "intermediate_rotation": True,
                "full_rotation": False,
                "rot_scales": torch.ones((2, 256), dtype=torch.float16),
                "a_input_up": None,
            },
            launcher=packed_rot_launcher,
        )
    spy_calls.clear()
    w4a16_fused_launch._w4a16_fused_moe_launch_flat(
        **{
            **common_flat,
            "w13_layout": "packed",
            "intermediate_rotation": True,
            "full_rotation": False,
            "rot_scales": torch.ones((3, 256), dtype=torch.float16),
            "a_input_up": None,
        },
        launcher=packed_rot_launcher,
    )
    assert len(spy_calls) == 1

    # TrellisMxBoundaryOps accepts K5 (matching TrellisMxBoundarySpec) and rejects 2.5.
    from b12x.moe.fused_moe.trellismx import TrellisMxBoundaryOps

    suh_512 = torch.ones((512,), dtype=torch.float16)
    ops_k5 = TrellisMxBoundaryOps(
        hidden_size=512,
        intermediate_size=256,
        bits=5,
        gate_up_suh=suh_512,
        down_svh=suh_512,
    )
    assert ops_k5.bits == 5
    with pytest.raises(ValueError, match="unsupported trellis bitrate"):
        TrellisMxBoundaryOps(
            hidden_size=512,
            intermediate_size=256,
            bits=2.5,  # type: ignore[arg-type]
            gate_up_suh=suh_512,
            down_svh=suh_512,
        )

    # Authenticated TrellisCompactSpanBinding prevents forged required_bytes,
    # cross-geometry reuse, and post-binding descriptor mutation.
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        TrellisCompactSpanBinding,
        _OpaqueCompactDescriptor,
        _bind_p33_p43_descriptor_span,
        _trellis_pair_modes_binding,
        _verify_p33_p43_compact_span,
        _w4a16_stream_int_is_capturing,
    )

    _, fc1_span = _bind_p33_p43_descriptor_span(
        p33_p43_fc1_desc,
        num_experts=2,
        size_k=256,
        size_n=512,
        projection_major=True,
        name="test fc1",
    )
    mutable_fc2_desc = torch.tensor([0, 6144 << 1], dtype=torch.int64)
    _, valid_fc2_span = _bind_p33_p43_descriptor_span(
        mutable_fc2_desc,
        num_experts=2,
        size_k=256,
        size_n=256,
        projection_major=False,
        name="test fc2",
    )
    # Tampering required_bytes via dataclasses.replace fails MAC authentication.
    forged_replace_span = replace(valid_fc2_span, required_bytes=49152 - 4096)
    with pytest.raises(ValueError, match="failed authentication"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": mutable_fc2_desc,
                "fc1_compact_span": fc1_span,
                "fc2_compact_span": forged_replace_span,
            },
            launcher=p33_p43_launcher,
        )
    # Externally forged TrellisCompactSpanBinding fails MAC authentication.
    forged_exec_handle = _OpaqueCompactDescriptor(
        p33_p43_fc2_desc,
        expected_ptr=int(p33_p43_fc2_desc.data_ptr()),
        expected_version=int(p33_p43_fc2_desc._version),
    )
    forged_ext_span = TrellisCompactSpanBinding(
        tensor_id=id(p33_p43_fc2_desc),
        data_ptr=int(p33_p43_fc2_desc.data_ptr()),
        version=int(p33_p43_fc2_desc._version),
        required_bytes=49152,
        num_experts=2,
        size_k=256,
        size_n=256,
        pair_kind="P33_P43",
        projection_major=False,
        _exec_handle=forged_exec_handle,
        _exec_data_ptr=int(p33_p43_fc2_desc.data_ptr()),
        _exec_version=int(p33_p43_fc2_desc._version),
        _nonce=b"\x00" * 16,
        _tag=b"\x00" * 32,
    )
    with pytest.raises(ValueError, match="failed authentication"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": p33_p43_fc2_desc,
                "fc1_compact_span": fc1_span,
                "fc2_compact_span": forged_ext_span,
            },
            launcher=p33_p43_launcher,
        )
    # Reusing a legitimate span minted for H=128 on H=256 fails geometry verification.
    _, small_h_span = _bind_p33_p43_descriptor_span(
        p33_p43_fc2_desc,
        num_experts=2,
        size_k=256,
        size_n=128,
        projection_major=False,
        name="small h fc2",
    )
    with pytest.raises(ValueError, match="geometry/layout does not match"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": p33_p43_fc2_desc,
                "fc1_compact_span": fc1_span,
                "fc2_compact_span": small_h_span,
            },
            launcher=p33_p43_launcher,
        )
    # Mutating mutable_fc2_desc to [0, 12289] invalidates valid_fc2_span and fails closed.
    mutable_fc2_desc[1] = 12289
    with pytest.raises(ValueError, match="replaced or mutated"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": mutable_fc2_desc,
                "fc1_compact_span": fc1_span,
                "fc2_compact_span": valid_fc2_span,
            },
            launcher=p33_p43_launcher,
        )

    # Compact P33_P43 descriptor with misaligned offset (offset_u32 = 6145, not % 4 == 0)
    # fails closed for 16-byte cp.async alignment.
    misaligned_fc2_desc = torch.tensor([0, 12290], dtype=torch.int64)
    assert (int(misaligned_fc2_desc[1].item()) >> 1) == 6145
    with pytest.raises(ValueError, match="multiple of 4"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_full,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": misaligned_fc2_desc,
            },
            launcher=p33_p43_launcher,
        )

    # stream_int == 0 still queries cuStreamIsCapturing when the current Torch stream
    # is non-default, failing closed on CUDA_ERROR_STREAM_CAPTURE_IMPLICIT.
    import cuda.bindings.driver as cuda_driver

    orig_cur_cap = torch.cuda.is_current_stream_capturing
    orig_cur_stream = torch.cuda.current_stream
    orig_cu_cap = cuda_driver.cuStreamIsCapturing
    queried_handles: list[int] = []

    def _fake_cu_cap(handle):
        queried_handles.append(int(handle))
        return (cuda_driver.CUresult.CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, 0)

    torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
    torch.cuda.current_stream = lambda _dev=None: SimpleNamespace(cuda_stream=999)  # type: ignore[assignment]
    cuda_driver.cuStreamIsCapturing = _fake_cu_cap  # type: ignore[assignment]
    try:
        assert _w4a16_stream_int_is_capturing(0, device=torch.device("cuda", 0)) is True
    finally:
        torch.cuda.is_current_stream_capturing = orig_cur_cap
        torch.cuda.current_stream = orig_cur_stream
        cuda_driver.cuStreamIsCapturing = orig_cu_cap
    assert queried_handles == [0]

    # Compact preparation inside torch.inference_mode() materializes version-tracked
    # descriptors without RuntimeError and still detects subsequent mutation.
    from b12x.moe._shared.kernels.w4a16.prepare import (
        _finalize_prepared_trellis_weights,
    )

    with torch.inference_mode():
        inf_desc = torch.tensor([0, 12289], dtype=torch.int64)
        assert inf_desc.is_inference()
        with pytest.raises(ValueError, match="inference_mode"):
            _trellis_pair_modes_binding(inf_desc)
        inf_prepared = _finalize_prepared_trellis_weights(
            context="inference-mode P33_P43 test",
            device=torch.device("cpu"),
            hidden_size=256,
            intermediate_size=256,
            num_experts=2,
            params_dtype=torch.float16,
            w13=p33_p43_w13_full,
            w2=p33_p43_w2_full,
            gate_suh=torch.ones((1, 256), dtype=torch.float16),
            up_suh=torch.ones((1, 256), dtype=torch.float16),
            intermediate_rotations=torch.ones((2, 3 * 256), dtype=torch.float16),
            down_svh=torch.ones((1, 256), dtype=torch.float16),
            rotation_columns=3 * 256,
            tile_config=(64, 256, 64, 256),
            required_fc1_tile_n=256,
            dummy_scale=torch.zeros(4, dtype=torch.uint8),
            workspace=valid_ws,
            codebook=MCG,
            trellis_bits=3,
            fc1_pair_kind="P33_P43",
            fc2_pair_kind="P33_P43",
            fc1_pair_modes=inf_desc,
            fc2_pair_modes=inf_desc,
        )
    assert inf_prepared.trellis is not None
    assert inf_prepared.trellis.fc2_pair_modes is not None
    assert not inf_prepared.trellis.fc2_pair_modes.is_inference()
    assert isinstance(inf_prepared.trellis.fc2_compact_span, TrellisCompactSpanBinding)
    assert inf_prepared.trellis.fc2_compact_span.required_bytes == 53248
    inf_req_bytes, inf_exec_handle = _verify_p33_p43_compact_span(
        inf_prepared.trellis.fc2_compact_span,
        inf_prepared.trellis.fc2_pair_modes,
        num_experts=2,
        size_k=256,
        size_n=256,
        pair_kind="P33_P43",
        projection_major=False,
        name="inf fc2",
    )
    assert inf_req_bytes == 53248
    import ctypes
    import dataclasses

    inf_exec_ptr = inf_exec_handle.acquire_launch_ptr(0)
    assert inf_exec_ptr != int(inf_prepared.trellis.fc2_pair_modes.data_ptr())
    assert list((ctypes.c_int64 * 2).from_address(inf_exec_ptr)) == [0, 12289]
    inf_prepared.trellis.fc2_pair_modes[0] = 2
    with pytest.raises(ValueError, match="replaced or mutated"):
        _verify_p33_p43_compact_span(
            inf_prepared.trellis.fc2_compact_span,
            inf_prepared.trellis.fc2_pair_modes,
            num_experts=2,
            size_k=256,
            size_n=256,
            pair_kind="P33_P43",
            projection_major=False,
            name="inf fc2",
        )

    # Explicit capturing stream_int blocks unbound P33_P43 without calling descriptor sync.
    orig_stream_cap = w4a16_fused_launch._w4a16_stream_int_is_capturing
    orig_desc_bytes = w4a16_fused_launch._p33_p43_descriptor_required_bytes
    seen_streams: list[int] = []
    desc_called = False

    def _fake_stream_capturing(stream_int: int, *, device: torch.device) -> bool:
        seen_streams.append(stream_int)
        return stream_int == 12345

    def _forbid_desc_sync(*_args, **_kwargs):
        nonlocal desc_called
        desc_called = True
        raise AssertionError("descriptor sync must not run during capture")

    w4a16_fused_launch._w4a16_stream_int_is_capturing = _fake_stream_capturing
    w4a16_fused_launch._p33_p43_descriptor_required_bytes = _forbid_desc_sync
    try:
        with pytest.raises(ValueError, match="CUDA graph capture"):
            w4a16_fused_launch._w4a16_fused_moe_launch_flat(
                **{
                    **common_flat,
                    "trellis_bits": 3,
                    "trellis_codebook": MCG,
                    "fc1_trellis_pair_kind": "P33_P43",
                    "fc2_trellis_pair_kind": "P33_P43",
                    "w13_arg": p33_p43_w13_full,
                    "w2_arg": p33_p43_w2_full,
                    "w13_scale_i32": p33_p43_fc1_desc,
                    "w2_scale_i32": p33_p43_fc2_desc,
                    "stream_int": 12345,
                },
                launcher=p33_p43_launcher,
            )
    finally:
        w4a16_fused_launch._w4a16_stream_int_is_capturing = orig_stream_cap
        w4a16_fused_launch._p33_p43_descriptor_required_bytes = orig_desc_bytes
    assert seen_streams == [12345]
    assert not desc_called

    # inference_mode view mutations on the exposed descriptor tensor cannot alter
    # the opaque private validated descriptor owned by TrellisCompactSpanBinding,
    # neither the binding nor its opaque handle exposes a writable torch.Tensor field,
    # and _record_cuda_launch_stream is invoked on both bound and unbound private descriptors.
    from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_kernel_config

    assert not hasattr(w4a16_kernel_config, "_COMPACT_SPAN_EXEC_DESCRIPTORS")
    exposed_fc2_desc = torch.tensor([0, 6144 << 1], dtype=torch.int64)
    _, isolated_fc2_span = _bind_p33_p43_descriptor_span(
        exposed_fc2_desc,
        num_experts=2,
        size_k=256,
        size_n=256,
        projection_major=False,
        name="isolated fc2",
    )
    assert not hasattr(isolated_fc2_span, "_exec_descriptors")
    assert not any(
        isinstance(getattr(isolated_fc2_span, f.name), torch.Tensor)
        for f in dataclasses.fields(isolated_fc2_span)
    )
    assert not any(
        isinstance(getattr(isolated_fc2_span._exec_handle, s), torch.Tensor)
        for s in isolated_fc2_span._exec_handle.__slots__
    )
    expected_private_ptr = isolated_fc2_span._exec_data_ptr
    assert expected_private_ptr != int(exposed_fc2_desc.data_ptr())
    assert list((ctypes.c_int64 * 2).from_address(expected_private_ptr)) == [0, 12288]

    # _OpaqueCompactDescriptor rejects attribute mutation/deletion, and even a
    # forced object.__setattr__ callback swap is rejected by MAC authentication
    # and the launch-time execution pointer check.
    with pytest.raises(AttributeError, match="immutable"):
        isolated_fc2_span._exec_handle._acquire = fc1_span._exec_handle._acquire  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del isolated_fc2_span._exec_handle._acquire  # type: ignore[misc]

    swap_desc = torch.tensor([0, 6144 << 1], dtype=torch.int64)
    _, swap_span = _bind_p33_p43_descriptor_span(
        swap_desc,
        num_experts=2,
        size_k=256,
        size_n=256,
        projection_major=False,
        name="swap fc2",
    )
    object.__setattr__(
        swap_span._exec_handle, "_acquire", fc1_span._exec_handle._acquire
    )
    with pytest.raises(ValueError, match="failed authentication"):
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": swap_desc,
                "fc1_compact_span": fc1_span,
                "fc2_compact_span": swap_span,
            },
            launcher=p33_p43_launcher,
        )
    orig_verify = w4a16_fused_launch._verify_p33_p43_compact_span

    def _stub_mismatched_handle(binding, descriptors, **kwargs):
        if kwargs.get("name") == "trellis_t256 w2":
            return int(binding.required_bytes), fc1_span._exec_handle
        return orig_verify(binding, descriptors, **kwargs)

    w4a16_fused_launch._verify_p33_p43_compact_span = _stub_mismatched_handle
    try:
        with pytest.raises(ValueError, match="execution pointer mismatch"):
            w4a16_fused_launch._w4a16_fused_moe_launch_flat(
                **{
                    **common_flat,
                    "trellis_bits": 3,
                    "trellis_codebook": MCG,
                    "fc1_trellis_pair_kind": "P33_P43",
                    "fc2_trellis_pair_kind": "P33_P43",
                    "w13_arg": p33_p43_w13_full,
                    "w2_arg": p33_p43_w2_trunc,
                    "w13_scale_i32": p33_p43_fc1_desc,
                    "w2_scale_i32": swap_desc,
                    "fc1_compact_span": fc1_span,
                    "fc2_compact_span": swap_span,
                },
                launcher=p33_p43_launcher,
            )
    finally:
        w4a16_fused_launch._verify_p33_p43_compact_span = orig_verify

    # Mutate exposed descriptor via inference_mode view without bumping _version.
    with torch.inference_mode():
        exposed_fc2_desc.view(torch.int64)[1] = 12289
        exposed_fc2_desc.view(torch.uint8).copy_(
            torch.tensor([0, 12290], dtype=torch.int64).view(torch.uint8)
        )
    assert exposed_fc2_desc.tolist() == [0, 12290]

    recorded_bound: list[tuple[int, int]] = []
    orig_rec_cfg = w4a16_kernel_config._record_cuda_launch_stream
    orig_rec_fl = w4a16_fused_launch._record_cuda_launch_stream

    def _spy_rec(tensor: torch.Tensor, stream_int: int) -> None:
        recorded_bound.append((int(tensor.data_ptr()), int(stream_int)))

    w4a16_kernel_config._record_cuda_launch_stream = _spy_rec
    w4a16_fused_launch._record_cuda_launch_stream = _spy_rec
    try:
        spy_calls.clear()
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_trunc,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": exposed_fc2_desc,
                "stream_int": 777,
                "fc1_compact_span": fc1_span,
                "fc2_compact_span": isolated_fc2_span,
            },
            launcher=p33_p43_launcher,
        )
        assert len(spy_calls) == 1
        launched_w2_ptr = int(
            str(spy_calls[0][11]).split("<", 1)[1].split("@", 1)[0], 16
        )
        assert launched_w2_ptr == expected_private_ptr
        assert launched_w2_ptr != int(exposed_fc2_desc.data_ptr())
        assert list((ctypes.c_int64 * 2).from_address(launched_w2_ptr)) == [0, 12288]
        assert (expected_private_ptr, 777) in recorded_bound

        # Unbound eager launch also records launch stream on its private snapshot.
        recorded_bound.clear()
        spy_calls.clear()
        w4a16_fused_launch._w4a16_fused_moe_launch_flat(
            **{
                **common_flat,
                "trellis_bits": 3,
                "trellis_codebook": MCG,
                "fc1_trellis_pair_kind": "P33_P43",
                "fc2_trellis_pair_kind": "P33_P43",
                "w13_arg": p33_p43_w13_full,
                "w2_arg": p33_p43_w2_full,
                "w13_scale_i32": p33_p43_fc1_desc,
                "w2_scale_i32": p33_p43_fc2_desc,
                "stream_int": 888,
            },
            launcher=p33_p43_launcher,
        )
        assert len(spy_calls) == 1
        unbound_w2_ptr = int(
            str(spy_calls[0][11]).split("<", 1)[1].split("@", 1)[0], 16
        )
        assert unbound_w2_ptr != int(p33_p43_fc2_desc.data_ptr())
        assert (unbound_w2_ptr, 888) in recorded_bound
    finally:
        w4a16_kernel_config._record_cuda_launch_stream = orig_rec_cfg
        w4a16_fused_launch._record_cuda_launch_stream = orig_rec_fl

    # Verify _record_cuda_launch_stream calls tensor.record_stream with ExternalStream / default_stream.
    rec_stream_calls: list[object] = []

    class _FakeCudaTensor:
        device = torch.device("cuda", 0)

        def record_stream(self, stream_obj) -> None:
            rec_stream_calls.append(stream_obj)

    orig_ext_s = torch.cuda.ExternalStream
    orig_def_s = torch.cuda.default_stream
    torch.cuda.ExternalStream = lambda handle, *, device=None: (
        "ext",
        int(handle),
        device,
    )  # type: ignore[assignment]
    torch.cuda.default_stream = lambda device=None: ("def", device)  # type: ignore[assignment]
    try:
        w4a16_kernel_config._record_cuda_launch_stream(_FakeCudaTensor(), 777)  # type: ignore[arg-type]
        w4a16_kernel_config._record_cuda_launch_stream(_FakeCudaTensor(), 0)  # type: ignore[arg-type]
    finally:
        torch.cuda.ExternalStream = orig_ext_s
        torch.cuda.default_stream = orig_def_s
    assert rec_stream_calls == [
        ("ext", 777, torch.device("cuda", 0)),
        ("def", torch.device("cuda", 0)),
    ]

    # Unbound CUDA descriptor reads enter torch.cuda.stream(selected_stream) before .to("cpu").
    import contextlib

    stream_events: list[tuple[str, object]] = []

    orig_stream_ctx = torch.cuda.stream
    orig_ext_stream = torch.cuda.ExternalStream
    orig_def_stream = torch.cuda.default_stream

    @contextlib.contextmanager
    def _rec_stream(stream_obj):
        stream_events.append(("enter", stream_obj))
        try:
            yield
        finally:
            stream_events.append(("exit", stream_obj))

    def _fake_ext_stream(handle, *, device=None):
        return ("external", int(handle), device)

    def _fake_def_stream(device=None):
        return ("default", device)

    # Verify _w4a16_launch_stream_context orders work on ExternalStream(777) and default_stream(0).
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _w4a16_launch_stream_context,
    )

    torch.cuda.stream = _rec_stream  # type: ignore[assignment]
    torch.cuda.ExternalStream = _fake_ext_stream  # type: ignore[assignment]
    torch.cuda.default_stream = _fake_def_stream  # type: ignore[assignment]
    try:
        with _w4a16_launch_stream_context(torch.device("cuda", 0), 777):
            stream_events.append(("copy", 777))
        with _w4a16_launch_stream_context(torch.device("cuda", 0), 0):
            stream_events.append(("copy", 0))
    finally:
        torch.cuda.stream = orig_stream_ctx
        torch.cuda.ExternalStream = orig_ext_stream
        torch.cuda.default_stream = orig_def_stream
    assert stream_events == [
        ("enter", ("external", 777, torch.device("cuda", 0))),
        ("copy", 777),
        ("exit", ("external", 777, torch.device("cuda", 0))),
        ("enter", ("default", torch.device("cuda", 0))),
        ("copy", 0),
        ("exit", ("default", torch.device("cuda", 0))),
    ]

    # execution.py shares _w4a16_stream_int_is_capturing with config.py and treats
    # CUDA_ERROR_STREAM_CAPTURE_IMPLICIT on stream 0 as active capture.
    import cuda.bindings.driver as cuda_drv

    assert not hasattr(w4a16_execution, "_w4a16_stream_is_capturing")
    assert (
        w4a16_execution._w4a16_stream_int_is_capturing
        is w4a16_kernel_config._w4a16_stream_int_is_capturing
    )
    orig_is_cur_cap = torch.cuda.is_current_stream_capturing
    orig_cu_cap = cuda_drv.cuStreamIsCapturing
    torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
    cuda_drv.cuStreamIsCapturing = lambda _stream: (  # type: ignore[assignment]
        cuda_drv.CUresult.CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
        0,
    )
    try:
        assert w4a16_execution._w4a16_stream_int_is_capturing(
            0,
            device=torch.device("cuda", 0),
            current_stream_handle=11,
        )
    finally:
        torch.cuda.is_current_stream_capturing = orig_is_cur_cap
        cuda_drv.cuStreamIsCapturing = orig_cu_cap

    # _w4a16_fused_moe_launch_flat normalizes w13_layout for non-modelopt/non-trellis
    # weight layouts and normalizes SwiGLU activation defaults before comparing against
    # the compiled launcher specialization.
    packed_launcher = replace(
        base_launcher,
        weight_layout="packed",
        w13_layout="packed",
        scale_format="e4m3_k16",
        trellis_bits=3,
        trellis_codebook=MCG,
    )
    spy_calls.clear()
    w4a16_fused_launch._w4a16_fused_moe_launch_flat(
        **{
            **common_flat,
            "weight_layout": "packed",
            "w13_layout": "w13",
            "scale_format": "e4m3_k16",
            "trellis_bits": 3,
            "trellis_codebook": MCG,
            "w13_arg": torch.zeros(128, dtype=torch.int32),
            "w2_arg": torch.zeros(128, dtype=torch.int32),
        },
        launcher=packed_launcher,
    )
    assert len(spy_calls) == 1

    swiglu_launcher = replace(
        base_launcher,
        activation="swigluoai_uninterleave",
        swiglu_limit=7.0,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
    )
    spy_calls.clear()
    w4a16_fused_launch._w4a16_fused_moe_launch_flat(
        **{
            **common_flat,
            "activation": "swigluoai_uninterleave",
            "has_swiglu_limit": False,
            "swiglu_limit_value": 0.0,
            "swiglu_alpha": 1.0,
            "swiglu_beta": 0.0,
        },
        launcher=swiglu_launcher,
    )
    assert len(spy_calls) == 1

    # Unbound P33_P43 run_w4a16_moe fallback with inference-mode descriptors delegates
    # validation to _w4a16_fused_moe_launch_flat once per projection (no double sync).
    from b12x.moe._shared.kernels.w4a16.prepare import (
        PreparedW4A16MoeWeights,
        TrellisWeightState,
    )

    assert not hasattr(w4a16_execution, "_p33_p43_descriptor_required_bytes")
    with torch.inference_mode():
        unbound_inf_fc1_desc = p33_p43_fc1_desc.clone()
        unbound_inf_fc2_desc = p33_p43_fc2_desc.clone()
    assert unbound_inf_fc1_desc.is_inference()
    assert unbound_inf_fc2_desc.is_inference()
    unbound_inf_prepared = PreparedW4A16MoeWeights(
        w13=p33_p43_w13_full,
        w13_scale=torch.empty(0, dtype=torch.int32),
        w13_global_scale=torch.ones(2, dtype=torch.float32),
        w2=p33_p43_w2_full,
        w2_scale=torch.empty(0, dtype=torch.int32),
        w2_global_scale=torch.ones(2, dtype=torch.float32),
        workspace=valid_ws,
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
        is_gated=True,
        params_dtype=torch.float16,
        fc1_tile_n=256,
        fc2_tile_n=256,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis=TrellisWeightState(
            bits=3,
            codebook=MCG,
            fc1_pair_kind="P33_P43",
            fc2_pair_kind="P33_P43",
            fc1_pair_modes=unbound_inf_fc1_desc,
            fc2_pair_modes=unbound_inf_fc2_desc,
            fc1_compact_span=None,
            fc2_compact_span=None,
        ),
    )
    desc_validation_names: list[str] = []
    orig_req_bytes = w4a16_fused_launch._p33_p43_descriptor_required_bytes
    orig_dev_props = torch.cuda.get_device_properties
    orig_cur_stream = w4a16_execution.current_cuda_stream
    orig_sm_count = w4a16_execution.get_active_sm_count
    orig_c_tmp = w4a16_execution._get_c_tmp
    orig_topk_sum = w4a16_execution._w4a16_topk_sum_launch_flat

    def _counting_req_bytes(*args, **kwargs):
        desc_validation_names.append(str(kwargs.get("name", "")))
        return orig_req_bytes(*args, **kwargs)

    unbound_p33_launcher = replace(
        p33_p43_launcher,
        tc_decode_fused_sum=False,
        zero_fc2_output=False,
    )
    w4a16_fused_launch._p33_p43_descriptor_required_bytes = _counting_req_bytes
    torch.cuda.get_device_properties = lambda _dev: SimpleNamespace(  # type: ignore[assignment]
        shared_memory_per_block_optin=101376
    )
    w4a16_execution.current_cuda_stream = lambda: cuda_drv.CUstream(0)  # type: ignore[assignment]
    w4a16_execution.get_active_sm_count = lambda _dev, stream=None: 48  # type: ignore[assignment]
    w4a16_execution._get_c_tmp = lambda n, **_kw: torch.zeros(  # type: ignore[assignment]
        n, dtype=torch.float32
    )
    w4a16_execution._w4a16_topk_sum_launch_flat = lambda *_a, **_kw: None  # type: ignore[assignment]
    try:
        spy_calls.clear()
        w4a16_execution.run_w4a16_moe(
            torch.zeros((1, 256), dtype=torch.float16),
            unbound_inf_prepared,
            torch.ones((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.int32),
            activation="silu",
            route_mode="packed",
            routes_packed=True,
            packed_route_indices=torch.zeros(8, dtype=torch.int32),
            block_expert_ids=torch.zeros(1, dtype=torch.int32),
            packed_route_count=torch.ones(1, dtype=torch.int32),
            intermediate_cache13=torch.zeros(512, dtype=torch.float16),
            intermediate_cache2=torch.zeros(256, dtype=torch.float16),
            output=torch.zeros((1, 256), dtype=torch.float16),
            fused_launch=unbound_p33_launcher,
            topk_sum_launch=SimpleNamespace(topk=1, hidden_size=256),
            route_pack_launches=SimpleNamespace(max_packed_routes=8),
            fast_math=True,
        )
        assert len(spy_calls) == 1
        assert desc_validation_names == [
            "trellis_t256 w13 P33_P43 descriptors",
            "trellis_t256 w2 P33_P43 descriptors",
        ]
    finally:
        w4a16_fused_launch._p33_p43_descriptor_required_bytes = orig_req_bytes
        torch.cuda.get_device_properties = orig_dev_props
        w4a16_execution.current_cuda_stream = orig_cur_stream
        w4a16_execution.get_active_sm_count = orig_sm_count
        w4a16_execution._get_c_tmp = orig_c_tmp
        w4a16_execution._w4a16_topk_sum_launch_flat = orig_topk_sum


# =============================================================================
# Live SM12x GPU tests
# =============================================================================


@requires_sm12x
@pytest.mark.parametrize("bits", TRELLIS256_HALF_BITS)
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_half_bit_mul1_kernel_ring_and_intrinsic_bit_exact_all_lanes(
    bits: float, out_dtype: torch.dtype
) -> None:
    """Bit-exact GPU check of trellis256_half_lane_geom_bits + MUL1 PTX across all 32 lanes."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x.moe._shared.kernels.trellis_ring import trellis256_half_lane_geom_bits

    half_bits = trellis_half_bits(bits)
    ring_u32 = 4 * half_bits
    is_bf16 = out_dtype == torch.bfloat16

    @cute.kernel
    def _decode_tiles(tile_u32, out_u32):
        lane = Int32(cute.arch.thread_idx()[0])
        tile_id = Int32(cute.arch.block_idx()[0])
        base = tile_id * Int32(ring_u32)

        ib0, ib1, sb = trellis256_half_lane_geom_bits(lane, 0, half_bits)
        ia0, ia1, sa = trellis256_half_lane_geom_bits(lane, 4, half_bits)

        b0 = Uint32(tile_u32[base + ib0])
        b1 = Uint32(tile_u32[base + ib1])
        a0 = Uint32(tile_u32[base + ia0])
        a1 = Uint32(tile_u32[base + ia1])

        wb = Uint32(((Int64(b0) << Int64(32)) | Int64(b1)) >> Int64(sb))
        wa = Uint32(((Int64(a0) << Int64(32)) | Int64(a1)) >> Int64(sa))

        if cutlass.const_expr(is_bf16):
            o0, o1, o2, o3 = packed_dequant_mul1_to_bfloat2x4(wa, wb, bits)
        else:
            o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(wa, wb, bits)

        out_base = (tile_id * Int32(32) + lane) * Int32(4)
        out_u32[out_base + Int32(0)] = o0.to(Int32)
        out_u32[out_base + Int32(1)] = o1.to(Int32)
        out_u32[out_base + Int32(2)] = o2.to(Int32)
        out_u32[out_base + Int32(3)] = o3.to(Int32)

    @cute.jit
    def _launch(tile_u32, out_u32, num_tiles):
        _decode_tiles(tile_u32, out_u32).launch(
            grid=(num_tiles, 1, 1), block=(32, 1, 1)
        )

    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(7000 + int(bits * 10))
    ka = int(bits)
    num_tiles = 64
    tiles_i16 = np.stack(
        [
            _pack_exl3_half_bit_tile(
                np.array(
                    [
                        int(rng.integers(0, 1 << (ka if (i & 1) == 0 else ka + 1)))
                        for i in range(256)
                    ],
                    dtype=np.uint16,
                ),
                bits,
            )
            for _ in range(num_tiles)
        ],
        axis=0,
    )
    tiles_i32_gpu = torch.from_numpy(tiles_i16.view(np.int32).reshape(-1).copy()).to(
        device=device
    )
    out_i32_gpu = torch.empty((num_tiles * 32 * 4,), dtype=torch.int32, device=device)

    compiled = cute.compile(
        _launch,
        from_dlpack(tiles_i32_gpu),
        from_dlpack(out_i32_gpu),
        Int32(num_tiles),
    )
    compiled(from_dlpack(tiles_i32_gpu), from_dlpack(out_i32_gpu), Int32(num_tiles))
    torch.cuda.synchronize(device)

    actual_bits = out_i32_gpu.view(torch.uint16).reshape(num_tiles, 256).cpu().numpy()

    ref_bits = np.empty((num_tiles, 256), dtype=np.uint16)
    for t in range(num_tiles):
        windows = _extract_half_bit_windows_bitstream(tiles_i16[t], bits)
        decoded_f16 = _decode_mul1_fp16_numpy(windows.astype(np.uint32))
        if is_bf16:
            decoded_bf16 = torch.from_numpy(decoded_f16.copy()).to(torch.bfloat16)
            ref_bits[t] = decoded_bf16.view(torch.uint16).numpy()
        else:
            ref_bits[t] = decoded_f16.view(np.uint16)

    np.testing.assert_array_equal(actual_bits, ref_bits)


@requires_sm12x
@pytest.mark.parametrize("bits", TRELLIS256_HALF_BITS)
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,k_dim,n_dim",
    [(1, 256, 256), (16, 512, 256), (64, 512, 512), (128, 256, 512)],
)
def test_trellis_linear_half_bit_mul1_parity_and_cuda_graph(
    bits: float,
    compute_dtype: torch.dtype,
    m: int,
    k_dim: int,
    n_dim: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dense trellis_linear half-bit MUL1 FP16/BF16 parity, NaN overwrite, and CUDAGraph."""

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(
            f"MUL1 dense linear must not allocate a LUT: {args} {kwargs}"
        )

    monkeypatch.setattr(w4a16_config, "_trellis256_execution_lut", _forbid_lut)

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(
        5000 + int(bits * 10) * 100 + m + k_dim // 16
    )
    tile_i16 = trellis_tile_i16(bits)
    trellis = torch.randint(
        -32768,
        32768,
        (k_dim // 16, n_dim // 16, tile_i16),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    suh = torch.ones((k_dim,), dtype=torch.float16, device=device)
    svh = torch.ones((n_dim,), dtype=torch.float16, device=device)
    marker = torch.tensor(MUL1_MULTIPLIER, dtype=torch.uint32, device=device)
    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, mul1=marker, params_dtype=compute_dtype
    )
    assert weight.trellis_codebook == MUL1
    assert weight.trellis_bits == bits

    x = (torch.randn((m, k_dim), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=compute_dtype
    )

    def _identity_hadamard(source, destination, _ls, _rs, _scale):
        destination.copy_(source)

    output = torch.full((m, n_dim), float("nan"), dtype=compute_dtype, device=device)
    gemm_output = torch.empty_like(output)
    rotated_f16 = torch.empty((m, k_dim), dtype=torch.float16, device=device)
    c_tmp = torch.empty((1 << 20,), dtype=torch.float32, device=device)
    kwargs = {
        "output": output,
        "gemm_output": gemm_output,
        "rotated_f16": rotated_f16,
    }
    if compute_dtype == torch.bfloat16:
        kwargs["input_f16"] = torch.empty(
            (m, k_dim), dtype=torch.float16, device=device
        )
        kwargs["rotated_compute"] = torch.empty_like(x)
        kwargs["gemm_output_f16"] = torch.empty(
            (m, n_dim), dtype=torch.float16, device=device
        )
        kwargs["output_f16"] = torch.empty(
            (m, n_dim), dtype=torch.float16, device=device
        )

    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=x.dtype,
        output_mode="provided",
        c_tmp_mode="provided",
        hadamard_128=_identity_hadamard,
        rotated_f16_provided=True,
        gemm_output_provided=True,
        input_f16_provided=(compute_dtype == torch.bfloat16),
        rotated_compute_provided=(compute_dtype == torch.bfloat16),
        gemm_output_f16_provided=(compute_dtype == torch.bfloat16),
        output_f16_provided=(compute_dtype == torch.bfloat16),
    )
    assert query.bits == bits
    plan = trellis_linear.plan(
        query, weight=weight, c_tmp=c_tmp, hadamard_128=_identity_hadamard
    )
    req = plan.request(
        name=f"trellis_mul1_half_{bits}_{compute_dtype}_m{m}",
        prepare_call=lambda state: PreparedCall(run=lambda: state.run(x, **kwargs)),
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((req,))
        output.fill_(float("nan"))
        eager = trellis_linear.run(x, plan=plan, **kwargs).clone()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            trellis_linear.run(x, plan=plan, **kwargs)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        captured = output.clone()

    assert torch.isfinite(eager).all()
    torch.testing.assert_close(captured, eager, atol=0.0, rtol=0.0)

    lut = _mul1_lut_fp16_torch(device)
    w_ref = _reconstruct_mul1_matrix(
        trellis, bits=bits, codebook_lut=lut, compute_dtype=compute_dtype
    ).float()
    ref = x.float() @ w_ref
    cos = torch.nn.functional.cosine_similarity(
        eager.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(eager.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    max_rel = 5e-3 if compute_dtype == torch.float16 else 1.5e-2
    min_cos = 0.99995 if compute_dtype == torch.float16 else 0.9998
    assert cos > min_cos, f"trellis_linear MUL1 {bits} bpw {compute_dtype} cosine={cos}"
    assert rel_l2 < max_rel, (
        f"trellis_linear MUL1 {bits} bpw {compute_dtype} rel_l2={rel_l2}"
    )


@requires_sm12x
@pytest.mark.parametrize("bits", TRELLIS256_HALF_BITS)
@pytest.mark.parametrize(
    "m,hidden,intermediate,route_mode,swiglu_limit",
    [
        (1, 256, 128, "direct", None),
        (8, 512, 256, "packed", 10.0),
        (64, 512, 384, "packed", 10.0),
    ],
)
def test_w4a16_half_bit_mul1_moe_parity_and_cuda_graph(
    bits: float,
    m: int,
    hidden: int,
    intermediate: int,
    route_mode: str,
    swiglu_limit: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W4A16 full-rotation MUL1 MoE parity (direct/packed, I=128/256/384, swiglu_limit, CUDAGraph)."""

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 MoE must not allocate a LUT: {args} {kwargs}")

    from b12x.moe._shared.kernels.w4a16.kernel import (
        fused_launch as w4a16_fused_launch,
    )

    monkeypatch.setattr(w4a16_config, "_trellis256_execution_lut", _forbid_lut)
    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    device = torch.device("cuda", torch.cuda.current_device())
    num_experts, top_k = 8, 2
    tile_config = (
        (64, 256, 64, 256)
        if hidden % 256 == 0 and intermediate % 256 == 0
        else (64, 128, 64, 128)
    )
    gen = torch.Generator(device="cpu").manual_seed(
        8000 + int(bits * 10) * 100 + m + intermediate
    )
    tile_i16 = trellis_tile_i16(bits)
    w13 = torch.randint(
        -32768,
        32768,
        (2, num_experts, hidden // 16, intermediate // 16, tile_i16),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32768,
        (num_experts, intermediate // 16, hidden // 16, tile_i16),
        generator=gen,
        dtype=torch.int16,
    ).to(device)

    def _scales(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.75 + 0.5 * torch.rand(shape, generator=gen, dtype=torch.float32)).to(
            device=device, dtype=torch.float16
        )

    gate_suh = _scales((num_experts, hidden))
    up_suh = _scales((num_experts, hidden))
    intermediate_rotations = _scales((num_experts, 3 * intermediate))
    down_svh = _scales((num_experts, hidden))

    prepared = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=num_experts,
        activation="silu",
        fc1_tile_n=tile_config[1],
        fc2_tile_n=tile_config[3],
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        codebook=MUL1,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        tile_config=tile_config,
    )
    assert prepared.trellis_bits == bits
    assert prepared.trellis_codebook == MUL1

    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)

    buffers = make_w4a16_packed_buffers(
        prepared,
        m=m,
        topk=top_k,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    output = torch.full((m, hidden), float("nan"), dtype=torch.float32, device=device)
    expert_map = (
        torch.arange(num_experts, dtype=torch.int32, device=device)
        if route_mode == "direct"
        else None
    )

    def _invoke() -> torch.Tensor:
        return w4a16_execution.run_w4a16_moe(
            x,
            prepared,
            topk_weights,
            topk_ids,
            activation="silu",
            swiglu_limit=swiglu_limit,
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=output,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            intermediate_rotation_scales=prepared.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=prepared.gate_suh,
            suh_up_table=prepared.up_suh,
            svh_table=prepared.down_svh,
            rotation_a_gate=buffers.rotation_a_gate,
            rotation_a_up=buffers.rotation_a_up,
            expert_map=expert_map,
            route_mode=route_mode,
        )

    output.fill_(float("nan"))
    eager = _invoke().clone()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _invoke()
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    captured = output.clone()

    assert torch.isfinite(eager).all()
    torch.testing.assert_close(captured, eager, atol=0.0, rtol=0.0)

    ref = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13,
        w2=w2,
        bits=bits,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
        swiglu_limit=swiglu_limit,
    )
    cos = torch.nn.functional.cosine_similarity(
        eager.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(eager.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.9999, f"W4A16 MUL1 {bits} bpw M={m} I={intermediate} cosine={cos}"
    assert rel_l2 < 1.5e-2, (
        f"W4A16 MUL1 {bits} bpw M={m} I={intermediate} rel_l2={rel_l2}"
    )


@requires_sm12x
def test_preparation_session_mixed_half_and_integer_bitrate_mul1_cuda() -> None:
    """Prepare 2.5, 3, and 2 bpw MUL1 MoE layers in one PreparationSession without collision."""
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, intermediate, num_experts, top_k, m = 512, 384, 8, 2, 16
    geom = MoEGeometry(
        num_experts=num_experts, hidden_size=hidden, intermediate_size=intermediate
    )
    act = ActivationSpec(
        mode=ActivationMode.A16,
        nonlinearity="silu",
        swiglu_limit=10.0,
        io_dtype=torch.bfloat16,
    )
    routing = RoutingSpec(
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        logits_dtype=torch.float32,
        deterministic_output=False,
    )
    cfg = _mul1_trellis_config()
    gen = torch.Generator(device="cpu").manual_seed(9876)
    slots = intermediate // 32

    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)
    topk_w = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

    def _alloc_scratch(specs):
        return {
            spec.name: torch.empty(spec.nbytes, dtype=torch.uint8, device=device)
            for spec in specs
        }

    layer_data: dict[int | float, tuple] = {}
    requests = []
    for bits in (2.5, 3, 2):
        wp = fused_moe.plan_weights(
            source=TrellisSource(config=cfg, uniform_bits=bits),
            activation=act,
            geometry=geom,
        )
        section = (hidden // 16) * 32 * trellis_half_bits(bits)
        codes = torch.randint(
            0, 256, (slots, num_experts * 3 * section), generator=gen, dtype=torch.uint8
        )
        scales_h = (
            0.75 + 0.5 * torch.rand((num_experts, 2, hidden), generator=gen)
        ).to(device=device, dtype=torch.float16)
        scales_i = (
            0.75 + 0.5 * torch.rand((num_experts, 3, intermediate), generator=gen)
        ).to(device=device, dtype=torch.float16)
        scales_o = (0.75 + 0.5 * torch.rand((num_experts, hidden), generator=gen)).to(
            device=device, dtype=torch.float16
        )
        tw = fused_moe.TrellisWeights(
            codes=codes,
            rate=torch.tensor([trellis_uniform_rate_byte(bits)], dtype=torch.uint8),
            input_scales=fused_moe.ScaleFactors(vectors=scales_h),
            intermediate_scales=fused_moe.ScaleFactors(vectors=scales_i),
            output_scales=fused_moe.ScaleFactors(vectors=scales_o),
        )
        experts = fused_moe.prepare_weights(plan=wp, weights=tw, device=device)
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=ExecutionCapacity(max_tokens=m, top_k=top_k),
            routing=routing,
        )

        def _make_prep(bound_experts):
            def _prep(state):
                sc = _alloc_scratch(state.scratch.scratch_specs())
                out = torch.full(
                    (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
                )
                binding = state.bind(
                    a=x,
                    experts=bound_experts,
                    topk_ids=topk_ids,
                    topk_weights=topk_w,
                    output=out,
                    scratch=sc,
                )
                return PreparedCall(
                    run=lambda: state.run(binding=binding),
                    output=out,
                    owners=(sc, binding),
                )

            return _prep

        req = plan.request(name=f"layer_k{bits}", prepare_call=_make_prep(experts))
        requests.append(req)
        layer_data[bits] = (plan, experts, codes, scales_h, scales_i, scales_o)

    # 2.5, 3, and 2 bpw must form three distinct coalesced obligation groups.
    groups = _coalesce_requests(requests)
    assert len(groups) == 3

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(requests)
        for bits, (
            plan,
            experts,
            codes,
            scales_h,
            scales_i,
            scales_o,
        ) in layer_data.items():
            assert plan.prepared is not None
            assert plan.query.trellis_bits == bits
            assert plan.query.trellis_codebook == MUL1

            sc = _alloc_scratch(plan.scratch_specs())
            out = torch.full(
                (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
            )
            binding = fused_moe.bind(
                plan=plan,
                a=x,
                experts=experts,
                topk_ids=topk_ids,
                topk_weights=topk_w,
                output=out,
                scratch=sc,
            )
            fused_moe.run(binding=binding)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()

            # Independent slot unpack directly from raw uint8 codes (not reusing
            # production assemble_uniform_slots).
            hidden_tiles = hidden // 16
            tile_i16 = trellis_tile_i16(bits)
            section_bytes = hidden_tiles * 32 * trellis_half_bits(bits)
            w13_i16 = torch.empty(
                (2, num_experts, hidden_tiles, 2 * slots, tile_i16),
                dtype=torch.int16,
                device=device,
            )
            w2_i16 = torch.empty(
                (num_experts, 2 * slots, hidden_tiles, tile_i16),
                dtype=torch.int16,
                device=device,
            )
            for s_idx in range(slots):
                cursor = 0
                for e_idx in range(num_experts):
                    for m_idx in range(3):
                        raw_sec = (
                            codes[s_idx, cursor : cursor + section_bytes]
                            .contiguous()
                            .view(torch.int16)
                            .reshape(2, hidden_tiles, tile_i16)
                            .to(device)
                        )
                        cursor += section_bytes
                        if m_idx < 2:
                            w13_i16[m_idx, e_idx, :, 2 * s_idx] = raw_sec[0]
                            w13_i16[m_idx, e_idx, :, 2 * s_idx + 1] = raw_sec[1]
                        else:
                            w2_i16[e_idx, 2 * s_idx] = raw_sec[0]
                            w2_i16[e_idx, 2 * s_idx + 1] = raw_sec[1]
            ref = _reference_full_rotation_mul1_moe(
                x,
                w13_proj=w13_i16,
                w2=w2_i16,
                bits=bits,
                gate_suh=scales_h[:, 0],
                up_suh=scales_h[:, 1],
                intermediate_rotations=scales_i.reshape(num_experts, 3 * intermediate),
                down_svh=scales_o,
                topk_weights=topk_w,
                topk_ids=topk_ids,
                compute_dtype=torch.float16,
                swiglu_limit=10.0,
            )
            cos = torch.nn.functional.cosine_similarity(
                out.float().reshape(-1), ref.reshape(-1), dim=0
            ).item()
            rel_l2 = (
                torch.linalg.norm(out.float() - ref)
                / torch.linalg.norm(ref).clamp_min(1e-6)
            ).item()
            assert cos > 0.9999, f"mixed-session MUL1 {bits} bpw cosine={cos}"
            assert rel_l2 < 1.5e-2, f"mixed-session MUL1 {bits} bpw rel_l2={rel_l2}"


@requires_sm12x
def test_dense_launch_rejects_mismatched_kernel_metadata_cuda() -> None:
    """Verify _run_trellis256_dense_current_device checks weight_layout, dense_route_fast_path,
    w13_layout, size_k, size_n, and num_experts."""
    from types import SimpleNamespace

    device = torch.device("cuda", torch.cuda.current_device())
    trellis = torch.zeros(
        (8, 8, trellis_tile_i16(2.5)), dtype=torch.int16, device=device
    )
    scale = torch.ones((128,), dtype=torch.float16, device=device)
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_dense_weight

    prepared = prepare_trellis256_dense_weight(
        trellis,
        suh=scale,
        svh=scale,
        params_dtype=torch.float16,
        codebook=MUL1,
    )
    valid_kernel = dict(
        weight_layout="trellis_t256",
        dense_route_fast_path=True,
        w13_layout="packed",
        size_k=128,
        size_n=128,
        num_experts=1,
        moe_block_size=8,
        max_m_blocks=1,
        trellis_bits=2.5,
        trellis_codebook=MUL1,
        trellis_pair_kind=None,
        trellis_rate_axis=None,
        tile_n=128,
    )
    for bad_override in (
        {"weight_layout": "packed"},
        {"dense_route_fast_path": False},
        {"w13_layout": "trellis_t256_proj"},
        {"size_k": 256},
        {"size_n": 256},
        {"num_experts": 2},
    ):
        fake_launch = SimpleNamespace(
            kernel=SimpleNamespace(**{**valid_kernel, **bad_override})
        )
        with pytest.raises(ValueError, match="launcher metadata"):
            w4a16_execution._run_trellis256_dense_current_device(
                torch.zeros((1, 128), dtype=torch.float16, device=device),
                prepared,
                launch=fake_launch,  # type: ignore[arg-type]
                execution_lut=None,
                grid_cap=1,
                hadamard_128=lambda inp, out, *_args: out.copy_(inp),
            )


@requires_sm12x
def test_half_bit_gpu_payload_boundaries_and_npk_k5_funnel_cuda() -> None:
    """Verify GPU dispatch payload/boundary checks and NPK K5 funnel compatibility:
    - run_w4a16_moe rejects external_input_boundary mismatches and expanded w13 tensors
    - _run_trellis256_dense_current_device rejects undersized trellis payloads
    - _w4a8_trellis_lane_geom rejects 3.5; npk_funnel_windows supports K5
      (ia=2, ib=3, s2=8) and rejects 2.5/3.5.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.intrinsics.memory import shared_ptr_to_u32
    from b12x.moe._shared.kernels.npk_state_law import npk_funnel_windows
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_dense_weight
    from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_trellis_lane_geom

    device = torch.device("cuda", torch.cuda.current_device())

    # Undersized 1.5-bpw payload tagged as 3.5 bpw via SimpleNamespace fails at dispatch.
    trellis_1p5 = torch.zeros(
        (8, 8, trellis_tile_i16(1.5)), dtype=torch.int16, device=device
    )
    scale = torch.ones((128,), dtype=torch.float16, device=device)
    prepared_1p5 = prepare_trellis256_dense_weight(
        trellis_1p5,
        suh=scale,
        svh=scale,
        params_dtype=torch.float16,
        codebook=MUL1,
    )
    spoofed_dense = SimpleNamespace(**{**prepared_1p5.__dict__, "trellis_bits": 3.5})
    matching_k35_launch = SimpleNamespace(
        kernel=SimpleNamespace(
            weight_layout="trellis_t256",
            dense_route_fast_path=True,
            w13_layout="packed",
            size_k=128,
            size_n=128,
            num_experts=1,
            moe_block_size=8,
            max_m_blocks=1,
            trellis_bits=3.5,
            trellis_codebook=MUL1,
            trellis_pair_kind=None,
            trellis_rate_axis=None,
            tile_n=128,
        )
    )
    with pytest.raises(ValueError, match="byte size"):
        w4a16_execution._run_trellis256_dense_current_device(
            torch.zeros((1, 128), dtype=torch.float16, device=device),
            spoofed_dense,
            launch=matching_k35_launch,  # type: ignore[arg-type]
            execution_lut=None,
            grid_cap=1,
            hadamard_128=lambda inp, out, *_args: out.copy_(inp),
        )

    # Preplanned fused launcher with external_input_boundary=False fails closed when
    # run_w4a16_moe is called with external_input_boundary=True.
    tile_i16 = trellis_tile_i16(2.5)
    w13 = torch.zeros((2, 4, 16, 8, tile_i16), dtype=torch.int16, device=device)
    w2 = torch.zeros((4, 8, 16, tile_i16), dtype=torch.int16, device=device)
    suh = torch.ones((4, 256), dtype=torch.float16, device=device)
    inter_rot = torch.ones((4, 3 * 128), dtype=torch.float16, device=device)
    prepared_moe = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=256,
        intermediate_size=128,
        num_experts=4,
        activation="silu",
        fc1_tile_n=128,
        fc2_tile_n=128,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=2.5,
        codebook=MUL1,
        gate_suh=suh,
        up_suh=suh,
        intermediate_rotations=inter_rot,
        down_svh=suh,
        tile_config=(64, 128, 64, 128),
    )
    buffers = make_w4a16_packed_buffers(
        prepared_moe,
        m=1,
        topk=2,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    x_fp16 = torch.zeros((1, 256), dtype=torch.float16, device=device)
    topk_w = torch.full((1, 2), 0.5, dtype=torch.float32, device=device)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    out_f32 = torch.zeros((1, 256), dtype=torch.float32, device=device)
    from b12x._lib.utils.device import get_active_sm_count

    active_sms = get_active_sm_count(device)
    launcher_ext_false = compile_w4a16_fused_moe(
        size_m=1,
        hidden_size=256,
        intermediate_size=128,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=8,
        max_m_blocks=4,
        element_dtype="fp16",
        fast_math=True,
        sms=active_sms,
        max_shared_mem=101376,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=2.5,
        trellis_codebook=MUL1,
        force_tile_config=(64, 128, 64, 128),
        intermediate_rotation=True,
        full_rotation=True,
        external_input_boundary=False,
        rotation_input_dtype="fp16",
    )
    assert launcher_ext_false.external_input_boundary is False
    with pytest.raises(RuntimeError, match="preplanned W4A16 fused MoE launch"):
        w4a16_execution.run_w4a16_moe(
            x_fp16,
            prepared_moe,
            topk_w,
            topk_ids,
            activation="silu",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=out_f32,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            intermediate_rotation_scales=prepared_moe.intermediate_rotations,
            full_rotation=True,
            external_input_boundary=True,
            suh_gate_table=prepared_moe.gate_suh,
            suh_up_table=prepared_moe.up_suh,
            svh_table=prepared_moe.down_svh,
            fused_launch=launcher_ext_false,
            route_mode="packed",
        )

    # Expanded zero-stride w13 fails closed in run_w4a16_moe.
    bad_expanded_moe = replace(
        prepared_moe,
        w13=torch.zeros((1,), dtype=torch.int32, device=device).expand(
            prepared_moe.w13.numel()
        ),
    )
    with pytest.raises(ValueError, match="contiguous"):
        w4a16_execution.run_w4a16_moe(
            x_fp16,
            bad_expanded_moe,
            topk_w,
            topk_ids,
            activation="silu",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=out_f32,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            intermediate_rotation_scales=prepared_moe.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=prepared_moe.gate_suh,
            suh_up_table=prepared_moe.up_suh,
            svh_table=prepared_moe.down_svh,
            rotation_a_gate=buffers.rotation_a_gate,
            rotation_a_up=buffers.rotation_a_up,
            fused_launch=launcher_ext_false,
            route_mode="packed",
        )

    # npk_funnel_windows supports K5 (ia=2, ib=3, s2=8) and rejects 2.5/3.5,
    # and _w4a8_trellis_lane_geom rejects 3.5.
    ring_words = torch.tensor(
        [0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF01],
        dtype=torch.uint32,
        device=device,
    )
    out_wins = torch.zeros((2,), dtype=torch.uint32, device=device)

    @cute.kernel
    def _k5_funnel_kernel(ring, out):
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout(4), byte_alignment=16
        )
        base = shared_ptr_to_u32(buf.iterator)
        for idx in cutlass.range_constexpr(4):
            buf[idx] = Uint32(ring[idx])
        wa, wb = npk_funnel_windows(base, Int32(0), Int32(2), Int32(3), Int32(8), 5)
        out[0] = wa
        out[1] = wb

    @cute.jit
    def _launch_k5(ring, out):
        _k5_funnel_kernel(ring, out).launch(grid=(1, 1, 1), block=(1, 1, 1))

    _launch_k5(from_dlpack(ring_words), from_dlpack(out_wins))
    torch.cuda.synchronize(device)
    merged = (0x99AABBCC << 32) | 0xDDEEFF01
    assert int(out_wins[0].item()) == ((merged >> 8) & 0xFFFFFFFF)
    assert int(out_wins[1].item()) == ((merged >> (8 + 20)) & 0xFFFFFFFF)

    for bad_bits in (2.5, 3.5):

        @cute.kernel
        def _bad_funnel(out):
            smem = cutlass.utils.SmemAllocator()
            buf = smem.allocate_tensor(
                cutlass.Uint32, cute.make_layout(4), byte_alignment=16
            )
            base = shared_ptr_to_u32(buf.iterator)
            wa, _ = npk_funnel_windows(
                base, Int32(0), Int32(0), Int32(1), Int32(0), bad_bits
            )
            out[0] = wa

        @cute.jit
        def _launch_bad_funnel(out):
            _bad_funnel(out).launch(grid=(1, 1, 1), block=(1, 1, 1))

        with pytest.raises(
            (ValueError, RuntimeError), match="unsupported trellis bitrate"
        ):
            _launch_bad_funnel(from_dlpack(out_wins))

    @cute.kernel
    def _bad_lane_geom(out):
        ia, _, _ = _w4a8_trellis_lane_geom(Int32(0), 3.5)
        out[0] = Uint32(ia)

    @cute.jit
    def _launch_bad_lane_geom(out):
        _bad_lane_geom(out).launch(grid=(1, 1, 1), block=(1, 1, 1))

    with pytest.raises((ValueError, RuntimeError), match="unsupported trellis bitrate"):
        _launch_bad_lane_geom(from_dlpack(out_wins))

    # Compiled launcher barrier workspace requirement is enforced in run_w4a16_moe.
    assert launcher_ext_false.barrier_workspace_words == active_sms * 4 + 2
    oversized_ws_launcher = replace(
        launcher_ext_false,
        barrier_workspace_words=max(
            int(prepared_moe.workspace.numel()) + 64, active_sms * 4 + 2
        ),
    )
    with pytest.raises(ValueError, match="workspace is too small"):
        w4a16_execution.run_w4a16_moe(
            x_fp16,
            prepared_moe,
            topk_w,
            topk_ids,
            activation="silu",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=out_f32,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            intermediate_rotation_scales=prepared_moe.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=prepared_moe.gate_suh,
            suh_up_table=prepared_moe.up_suh,
            svh_table=prepared_moe.down_svh,
            rotation_a_gate=buffers.rotation_a_gate,
            rotation_a_up=buffers.rotation_a_up,
            fused_launch=oversized_ws_launcher,
            route_mode="packed",
        )

    # trellis256_half_lane_geom_bits rejects fractional and near-integer Rational half_bits.
    from fractions import Fraction

    from b12x.moe._shared.kernels.trellis_ring import trellis256_half_lane_geom_bits

    for bad_hb in (3.5, Fraction(3, 1) + Fraction(1, 2**64)):

        @cute.kernel
        def _bad_half_geom(out):
            ia, _, _ = trellis256_half_lane_geom_bits(Int32(0), 0, bad_hb)
            out[0] = Uint32(ia)

        @cute.jit
        def _launch_bad_half_geom(out):
            _bad_half_geom(out).launch(grid=(1, 1, 1), block=(1, 1, 1))

        with pytest.raises((ValueError, RuntimeError), match="exact integer"):
            _launch_bad_half_geom(from_dlpack(out_wins))

    # P33_P43 prepared weights bind descriptor identity/version and reject truncated W2
    # or mutated/replaced descriptors in run_w4a16_moe without device sync.
    import tempfile

    from b12x.moe._shared.kernels.w4a16.exl3 import (
        prepare_exl3_moe_weights,
        read_exl3_layer,
    )

    p33_p43_rates = torch.tensor(
        [[rate_code(3, 3), rate_code(4, 3)]], dtype=torch.uint8
    )
    cfg_p33_p43 = Exl3SynthConfig(
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
        moe_layer_indices=(0,),
        codebook=MCG,
        bits=None,
        rate_tables={0: (p33_p43_rates, p33_p43_rates.clone())},
        intermediate_hadamard=False,
        seed=23,
    )
    with tempfile.TemporaryDirectory() as td:
        m_p33_p43 = write_exl3_checkpoint(td, cfg_p33_p43)
        l_p33_p43 = read_exl3_layer(td, m_p33_p43, 0, first_slot=0, slot_count=8)
    prep_p33_p43 = prepare_exl3_moe_weights(
        l_p33_p43,
        activation="silu",
        device=device,
        params_dtype=torch.float16,
        tile_config=(64, 256, 64, 256),
    )
    assert prep_p33_p43.trellis is not None
    assert prep_p33_p43.trellis.fc2_compact_span is not None
    assert prep_p33_p43.trellis.fc2_compact_span.required_bytes == 53248
    topk_w_p33 = torch.ones((1, 1), dtype=torch.float32, device=device)
    topk_ids_p33 = torch.zeros((1, 1), dtype=torch.int32, device=device)
    p33_p43_bufs = make_w4a16_packed_buffers(
        prep_p33_p43,
        m=1,
        topk=1,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    trunc_p33_p43 = replace(
        prep_p33_p43,
        w2=torch.zeros((49152 // 4,), dtype=torch.int32, device=device),
    )
    with pytest.raises(ValueError, match="descriptor requirement"):
        w4a16_execution.run_w4a16_moe(
            x_fp16,
            trunc_p33_p43,
            topk_w_p33,
            topk_ids_p33,
            activation="silu",
            intermediate_cache13=p33_p43_bufs.intermediate_cache13,
            intermediate_cache2=p33_p43_bufs.intermediate_cache2,
            output=out_f32,
            fc1_c_tmp=p33_p43_bufs.fc1_c_tmp,
            fc2_c_tmp=p33_p43_bufs.fc2_c_tmp,
            packed_route_indices=p33_p43_bufs.packed_route_indices,
            block_expert_ids=p33_p43_bufs.block_expert_ids,
            packed_route_count=p33_p43_bufs.packed_route_count,
            expert_offsets=p33_p43_bufs.expert_offsets,
            expert_counts=p33_p43_bufs.expert_counts,
            intermediate_rotation_scales=trunc_p33_p43.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=trunc_p33_p43.gate_suh,
            suh_up_table=trunc_p33_p43.up_suh,
            svh_table=trunc_p33_p43.down_svh,
            rotation_a_gate=p33_p43_bufs.rotation_a_gate,
            rotation_a_up=p33_p43_bufs.rotation_a_up,
            route_mode="packed",
        )
    # Replacing or mutating fc2_pair_modes after preparation fails closed.
    replaced_desc_moe = replace(
        prep_p33_p43,
        trellis=replace(
            prep_p33_p43.trellis,
            fc2_pair_modes=prep_p33_p43.trellis.fc2_pair_modes.clone(),
        ),
    )
    with pytest.raises(ValueError, match="replaced or mutated"):
        w4a16_execution.run_w4a16_moe(
            x_fp16,
            replaced_desc_moe,
            topk_w_p33,
            topk_ids_p33,
            activation="silu",
            intermediate_cache13=p33_p43_bufs.intermediate_cache13,
            intermediate_cache2=p33_p43_bufs.intermediate_cache2,
            output=out_f32,
            fc1_c_tmp=p33_p43_bufs.fc1_c_tmp,
            fc2_c_tmp=p33_p43_bufs.fc2_c_tmp,
            packed_route_indices=p33_p43_bufs.packed_route_indices,
            block_expert_ids=p33_p43_bufs.block_expert_ids,
            packed_route_count=p33_p43_bufs.packed_route_count,
            expert_offsets=p33_p43_bufs.expert_offsets,
            expert_counts=p33_p43_bufs.expert_counts,
            intermediate_rotation_scales=replaced_desc_moe.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=replaced_desc_moe.gate_suh,
            suh_up_table=replaced_desc_moe.up_suh,
            svh_table=replaced_desc_moe.down_svh,
            rotation_a_gate=p33_p43_bufs.rotation_a_gate,
            rotation_a_up=p33_p43_bufs.rotation_a_up,
            route_mode="packed",
        )


def test_half_bit_two_word_ring_geom_matches_four_word_across_all_lanes() -> None:
    """Two-word 1.5/2.5 bpw ring extraction matches the four-word path on all gspan bits across all 32 lanes."""
    import random

    rng = random.Random(20261215)
    for half_bits in (3, 5):
        ka = half_bits // 2
        gspan = 18 + 3 * ka
        mask = (1 << gspan) - 1
        ring_u32 = 4 * half_bits
        for _ in range(128):
            words = [rng.getrandbits(32) for _ in range(ring_u32)]
            for lane in range(32):
                # Reference four-word geometry (wo=0 and wo=4)
                e0 = (4 * lane + 2 + 128) * half_bits
                i0_a = (e0 - gspan) >> 5
                i0_b = (e0 - 1) >> 5
                ia0 = i0_a - ring_u32 * int(i0_a >= ring_u32)
                ib0 = i0_b - ring_u32 * int(i0_b >= ring_u32)
                s0 = (i0_b + 1) * 32 - e0
                ref_wb = (((words[ia0] << 32) | words[ib0]) >> s0) & 0xFFFFFFFF

                e4 = (4 * lane + 4 + 128) * half_bits
                i4_a = (e4 - gspan) >> 5
                i4_b = (e4 - 1) >> 5
                ia4 = i4_a - ring_u32 * int(i4_a >= ring_u32)
                ib4 = i4_b - ring_u32 * int(i4_b >= ring_u32)
                s4 = (i4_b + 1) * 32 - e4
                ref_wa = (((words[ia4] << 32) | words[ib4]) >> s4) & 0xFFFFFFFF

                # Two-word pair geometry
                i_last = (e4 - 1) >> 5
                last = i_last - ring_u32 * int(i_last >= ring_u32)
                prev = last - 1 + ring_u32 * int(last == 0)
                s_late = (i_last + 1) * 32 - e4
                s_early = s_late + 2 * half_bits
                assert s_early + gspan <= 64
                merged = (words[prev] << 32) | words[last]
                merged_i64 = merged - (1 << 64) if merged >= (1 << 63) else merged
                got_wa = (merged_i64 >> s_late) & 0xFFFFFFFF
                got_wb = (merged_i64 >> s_early) & 0xFFFFFFFF

                assert (got_wa & mask) == (ref_wa & mask)
                assert (got_wb & mask) == (ref_wb & mask)


@requires_sm12x
@pytest.mark.parametrize("bits", [1.5, 2.5])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_half_bit_two_word_pair_geom_and_intrinsic_bit_exact_all_lanes(
    bits: float, out_dtype: torch.dtype
) -> None:
    """Bit-exact GPU check of trellis256_half_lane_geom_pair + MUL1 PTX across all 32 lanes."""
    from fractions import Fraction
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x.moe._shared.kernels.trellis_ring import trellis256_half_lane_geom_pair

    half_bits = trellis_half_bits(bits)
    ring_u32 = 4 * half_bits
    is_bf16 = out_dtype == torch.bfloat16

    @cute.kernel
    def _decode_tiles_pair(tile_u32, out_u32):
        lane = Int32(cute.arch.thread_idx()[0])
        tile_id = Int32(cute.arch.block_idx()[0])
        base = tile_id * Int32(ring_u32)

        iprev, ilast, s_late = trellis256_half_lane_geom_pair(lane, half_bits)
        a = Uint32(tile_u32[base + iprev])
        b = Uint32(tile_u32[base + ilast])
        merged = (Int64(a) << Int64(32)) | Int64(b)
        wa = Uint32(merged >> Int64(s_late))
        wb = Uint32(merged >> Int64(s_late + Int32(2 * half_bits)))

        if cutlass.const_expr(is_bf16):
            o0, o1, o2, o3 = packed_dequant_mul1_to_bfloat2x4(wa, wb, bits)
        else:
            o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(wa, wb, bits)

        out_base = (tile_id * Int32(32) + lane) * Int32(4)
        out_u32[out_base + Int32(0)] = o0.to(Int32)
        out_u32[out_base + Int32(1)] = o1.to(Int32)
        out_u32[out_base + Int32(2)] = o2.to(Int32)
        out_u32[out_base + Int32(3)] = o3.to(Int32)

    @cute.jit
    def _launch_pair(tile_u32, out_u32, num_tiles):
        _decode_tiles_pair(tile_u32, out_u32).launch(
            grid=(num_tiles, 1, 1), block=(32, 1, 1)
        )

    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(8000 + int(bits * 10))
    num_tiles = 64
    tiles_u16 = rng.integers(0, 65536, size=(num_tiles, 8 * half_bits), dtype=np.uint16)
    tiles_i16 = tiles_u16.view(np.int16)
    tiles_i32_gpu = torch.from_numpy(tiles_u16.view(np.int32).reshape(-1).copy()).to(
        device
    )
    out_i32_gpu = torch.empty((num_tiles * 32 * 4,), dtype=torch.int32, device=device)

    compiled = cute.compile(
        _launch_pair,
        from_dlpack(tiles_i32_gpu),
        from_dlpack(out_i32_gpu),
        Int32(num_tiles),
    )
    compiled(from_dlpack(tiles_i32_gpu), from_dlpack(out_i32_gpu), Int32(num_tiles))
    torch.cuda.synchronize(device)

    actual_bits = out_i32_gpu.view(torch.uint16).reshape(num_tiles, 256).cpu().numpy()
    ref_bits = np.empty((num_tiles, 256), dtype=np.uint16)
    for t in range(num_tiles):
        windows = _extract_half_bit_windows_bitstream(tiles_i16[t], bits)
        decoded_f16 = _decode_mul1_fp16_numpy(windows.astype(np.uint32))
        if is_bf16:
            decoded_bf16 = torch.from_numpy(decoded_f16.copy()).to(torch.bfloat16)
            ref_bits[t] = decoded_bf16.view(torch.uint16).numpy()
        else:
            ref_bits[t] = decoded_f16.view(np.uint16)
    np.testing.assert_array_equal(actual_bits, ref_bits)

    if bits == 1.5 and out_dtype == torch.float16:
        out_one = torch.empty((1,), dtype=torch.uint32, device=device)
        for bad_hb, pattern in (
            (7, "half_bits in \(3, 5\)"),
            (3.5, "exact integer"),
            (Fraction(3, 1) + Fraction(1, 2**64), "exact integer"),
        ):

            @cute.kernel
            def _bad_pair(out):
                ip, _, _ = trellis256_half_lane_geom_pair(Int32(0), bad_hb)
                out[0] = Uint32(ip)

            @cute.jit
            def _launch_bad_pair(out):
                _bad_pair(out).launch(grid=(1, 1, 1), block=(1, 1, 1))

            with pytest.raises((ValueError, RuntimeError), match=pattern):
                _launch_bad_pair(from_dlpack(out_one))
